from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cache_utils import read_json, write_json
from make_short import safe_topic_name
from youtube_auth import load_credentials
from youtube_upload import upload_clip


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TOPICS_PATH = PROJECT_ROOT / "topics.txt"
DEFAULT_STATE_PATH = PROJECT_ROOT / "state" / "automation_state.json"
MAX_TOPIC_ATTEMPTS = 3
RETRY_COOLDOWN_SECONDS = 60 * 60
STALE_IN_PROGRESS_SECONDS = 2 * 60 * 60
STALE_LOCK_SECONDS = 6 * 60 * 60


@dataclass(frozen=True)
class Topic:
    text: str
    key: str
    index: int


def normalize_topic(topic: str) -> str:
    text = " ".join(topic.split()).casefold()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def read_topics(path: Path) -> list[Topic]:
    if not path.is_file():
        raise RuntimeError(f"Topic queue not found: {path}")
    topics: list[Topic] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        text = " ".join(line.split())
        key = normalize_topic(text)
        if not key or key in seen:
            continue
        seen.add(key)
        topics.append(Topic(text, key, len(topics)))
    if not topics:
        raise RuntimeError(f"No usable topics found in {path}")
    return topics


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _timestamp_seconds(value: Any) -> float:
    if not isinstance(value, str) or not value.strip():
        return 0.0
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return 0.0


def load_state(path: Path) -> dict[str, Any]:
    state = read_json(path, {})
    if not isinstance(state, dict):
        state = {}
    if not isinstance(state.get("topics"), dict):
        state["topics"] = {}
    state.setdefault("version", 1)
    return state


def save_state(path: Path, state: dict[str, Any]) -> None:
    write_json(path, state)


def _recover_stale(state: dict[str, Any]) -> bool:
    changed = False
    now = time.time()
    for record in state["topics"].values():
        if not isinstance(record, dict) or record.get("status") != "in_progress":
            continue
        last_attempt = _timestamp_seconds(record.get("last_attempt"))
        if last_attempt and now - last_attempt < STALE_IN_PROGRESS_SECONDS:
            continue
        record["status"] = "failed"
        record["attempts"] = int(record.get("attempts", 0)) + 1
        record["last_error"] = "The previous automation run did not finish."
        record["last_attempt"] = _now_iso()
        changed = True
    return changed


def _reset_failed(state: dict[str, Any]) -> int:
    count = 0
    for record in state["topics"].values():
        if not isinstance(record, dict) or record.get("status") != "failed":
            continue
        record["status"] = "failed"
        record["attempts"] = 0
        record["last_error"] = None
        record["last_attempt"] = None
        count += 1
    return count


def _topic_priority(record: dict[str, Any] | None) -> int:
    if not record:
        return 2
    status = record.get("status")
    if status == "generated":
        return 0
    if status == "failed":
        return 1
    return 3


def eligible_topics(
    topics: list[Topic], state: dict[str, Any], now: float | None = None
) -> list[Topic]:
    now = time.time() if now is None else now
    candidates: list[tuple[int, int, float, int, Topic]] = []
    for topic in topics:
        record = state["topics"].get(topic.key)
        if not isinstance(record, dict):
            candidates.append((2, 0, 0.0, topic.index, topic))
            continue
        status = record.get("status")
        if status == "uploaded":
            continue
        if status == "in_progress":
            continue
        attempts = int(record.get("attempts", 0))
        last_attempt = _timestamp_seconds(record.get("last_attempt"))
        if status == "failed":
            if attempts >= MAX_TOPIC_ATTEMPTS:
                continue
            if last_attempt and now - last_attempt < RETRY_COOLDOWN_SECONDS:
                continue
        elif status == "generated":
            attempts = 0
        candidates.append(
            (_topic_priority(record), attempts, last_attempt, topic.index, topic)
        )
    candidates.sort(key=lambda item: item[:4])
    return [item[4] for item in candidates]


def _relative_output_dir(output_dir: Path) -> str:
    try:
        return output_dir.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(output_dir)


def output_dir_for(topic: Topic) -> Path:
    return PROJECT_ROOT / "output" / safe_topic_name(topic.text)


def output_files(topic: Topic) -> tuple[Path, Path, Path, Path]:
    output_dir = output_dir_for(topic)
    return (
        output_dir / "short.mp4",
        output_dir / "metadata.json",
        output_dir / "upload.json",
        output_dir / "thumbnail_youtube.jpg",
    )


def _existing_clip(topic: Topic) -> tuple[Path, Path] | None:
    video_path, metadata_path, _, _ = output_files(topic)
    if (
        video_path.is_file()
        and video_path.stat().st_size > 0
        and metadata_path.is_file()
    ):
        return video_path, metadata_path
    return None


def _set_record(
    state: dict[str, Any], topic: Topic, **updates: Any
) -> dict[str, Any]:
    record = state["topics"].get(topic.key)
    if not isinstance(record, dict):
        record = {}
    record["topic"] = topic.text
    record.update(updates)
    state["topics"][topic.key] = record
    return record


def _mark_failed(state: dict[str, Any], topic: Topic, error: Exception) -> None:
    record = state["topics"].get(topic.key)
    attempts = int(record.get("attempts", 0)) if isinstance(record, dict) else 0
    _set_record(
        state,
        topic,
        status="failed",
        attempts=attempts + 1,
        last_attempt=_now_iso(),
        last_error=" ".join(str(error).split())[:1000],
        output_dir=_relative_output_dir(output_dir_for(topic)),
    )


def _mark_generated(state: dict[str, Any], topic: Topic) -> None:
    _set_record(
        state,
        topic,
        status="generated",
        last_attempt=_now_iso(),
        last_error=None,
        output_dir=_relative_output_dir(output_dir_for(topic)),
    )


def _mark_uploaded(state: dict[str, Any], topic: Topic, receipt: dict[str, Any]) -> None:
    _set_record(
        state,
        topic,
        status="uploaded",
        attempts=0,
        last_attempt=_now_iso(),
        last_error=None,
        output_dir=_relative_output_dir(output_dir_for(topic)),
        video_id=receipt.get("video_id"),
        video_url=receipt.get("video_url"),
        studio_url=receipt.get("studio_url"),
        uploaded_at=receipt.get("uploaded_at"),
    )


def _check_generation_environment() -> None:
    missing = [
        name
        for name in ("NVIDIA_API_KEY", "PIXABAY_API_KEY")
        if not os.environ.get(name, "").strip()
    ]
    if missing:
        raise RuntimeError(
            "Missing environment variable(s) for generation: " + ", ".join(missing)
        )


def generate_topic(topic: Topic, clips: int, whisper_model: str) -> None:
    _check_generation_environment()
    command = [
        sys.executable,
        str(PROJECT_ROOT / "make_short.py"),
        "--topic",
        topic.text,
        "--clips",
        str(clips),
        "--variants",
        "1",
        "--whisper-model",
        whisper_model,
    ]
    print(f"      Running: {' '.join(command[1:])}", flush=True)
    result = subprocess.run(command, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        raise RuntimeError(
            f"make_short.py exited with code {result.returncode} for '{topic.text}'."
        )
    if _existing_clip(topic) is None:
        raise RuntimeError(
            "Generation finished without short.mp4 and metadata.json; "
            "the topic will be retried."
        )


class AutomationLock:
    def __init__(self, path: Path):
        self.path = path

    def __enter__(self) -> "AutomationLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            age = time.time() - self.path.stat().st_mtime
            if age < STALE_LOCK_SECONDS:
                raise RuntimeError(
                    f"Another automation run appears to be active ({self.path}). "
                    "Delete the lock file only if no run is active."
                )
            self.path.unlink()
        try:
            fd = os.open(
                self.path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
        except FileExistsError as exc:
            raise RuntimeError(
                f"Another automation run just started ({self.path})."
            ) from exc
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                {"pid": os.getpid(), "started": _now_iso()},
                handle,
            )
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.path.unlink(missing_ok=True)


def _select_topics(
    args: argparse.Namespace,
    topics: list[Topic],
    state: dict[str, Any],
) -> list[Topic]:
    if args.topic:
        text = " ".join(args.topic.split())
        key = normalize_topic(text)
        for topic in topics:
            if topic.key == key:
                return [topic]
        return [Topic(text, key, len(topics))]
    return eligible_topics(topics, state)


def _describe_state(topic: Topic, state: dict[str, Any]) -> str:
    record = state["topics"].get(topic.key)
    if not isinstance(record, dict):
        return "new"
    status = record.get("status", "unknown")
    attempts = int(record.get("attempts", 0))
    if status == "failed":
        return f"failed, attempt {attempts}/{MAX_TOPIC_ATTEMPTS}"
    if status == "generated":
        return "generated, upload pending"
    return str(status)


def _run_one(
    topic: Topic,
    state: dict[str, Any],
    state_path: Path,
    args: argparse.Namespace,
    credentials: Any,
) -> bool:
    video_path, metadata_path, receipt_path, thumbnail_path = output_files(topic)
    existing = _existing_clip(topic)

    if existing is None:
        print(f"      Generating clip for: {topic.text}", flush=True)
        _set_record(
            state,
            topic,
            status="in_progress",
            last_attempt=_now_iso(),
            last_error=None,
            output_dir=_relative_output_dir(output_dir_for(topic)),
        )
        save_state(state_path, state)
        generate_topic(topic, args.clips, args.whisper_model)
        _mark_generated(state, topic)
        save_state(state_path, state)
    else:
        video_path, metadata_path = existing
        print("      Using existing generated clip.", flush=True)
        _mark_generated(state, topic)
        save_state(state_path, state)

    if args.no_upload:
        print("      --no-upload: leaving the clip unpublished.", flush=True)
        return True

    receipt = read_json(receipt_path, {})
    if isinstance(receipt, dict) and receipt.get("video_id"):
        _mark_uploaded(state, topic, receipt)
        save_state(state_path, state)
        print(
            f"      Already uploaded as private draft: {receipt['video_id']}",
            flush=True,
        )
        return True

    _set_record(
        state,
        topic,
        status="in_progress",
        last_attempt=_now_iso(),
        last_error=None,
        output_dir=_relative_output_dir(output_dir_for(topic)),
    )
    save_state(state_path, state)
    receipt = upload_clip(
        video_path,
        metadata_path,
        receipt_path,
        thumbnail_path=thumbnail_path,
        upload_thumbnail=args.upload_thumbnail,
        credentials=credentials,
    )
    _mark_uploaded(state, topic, receipt)
    save_state(state_path, state)
    return True


def run(args: argparse.Namespace) -> int:
    topics_path = args.topics_file.expanduser().resolve()
    state_path = args.state_file.expanduser().resolve()
    topics = read_topics(topics_path)
    state = load_state(state_path)

    if args.dry_run:
        if args.retry_failed:
            print("Dry run: --retry-failed would reset failed topic attempts.")
        selected = _select_topics(args, topics, state)
        if not selected:
            print("No eligible topics.")
            return 1
        print(f"Eligible topics ({len(selected)}):")
        for index, topic in enumerate(selected[: args.max_candidates], start=1):
            print(f"  {index}. {topic.text} [{_describe_state(topic, state)}]")
        return 0

    with AutomationLock(state_path.parent / "automation.lock"):
        state = load_state(state_path)
        recovered = _recover_stale(state)
        if recovered:
            print("Recovered an interrupted previous run as a failed attempt.")
        if args.retry_failed:
            reset = _reset_failed(state)
            print(f"Reset retry attempts for {reset} failed topic(s).")
        save_state(state_path, state)

        selected = _select_topics(args, topics, state)
        if not selected:
            print("No eligible topics. Add topics to topics.txt or use --retry-failed.")
            return 1

        credentials = None
        if not args.no_upload:
            credentials = load_credentials(interactive=False)

        success_count = 0
        attempted = 0
        for topic in selected:
            if success_count >= args.count or attempted >= args.max_candidates:
                break
            attempted += 1
            print(
                f"\n[{attempted}/{args.max_candidates}] {topic.text} "
                f"({_describe_state(topic, state)})",
                flush=True,
            )
            try:
                if _run_one(topic, state, state_path, args, credentials):
                    success_count += 1
            except Exception as exc:
                print(f"      Failed: {exc}", file=sys.stderr, flush=True)
                _mark_failed(state, topic, exc)
                save_state(state_path, state)

        print(
            f"\nAutomation finished: {success_count}/{args.count} clip(s) "
            f"completed; {attempted} topic(s) attempted.",
            flush=True,
        )
        if success_count < args.count:
            print(
                "Not all requested clips completed. Failed topics remain in "
                "state and will be retried; use --retry-failed to reset exhausted ones.",
                file=sys.stderr,
                flush=True,
            )
            return 1
        return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate clips from topics.txt and upload them as private YouTube drafts."
        )
    )
    parser.add_argument(
        "--count", type=int, default=3, help="Number of clips to complete (default: 3)."
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=0,
        help="Maximum topics to attempt, including failures (default: 2x count).",
    )
    parser.add_argument(
        "--clips", type=int, default=4, help="Scenes per Short (3-6; default: 4)."
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Caption model passed to make_short.py (default: base).",
    )
    parser.add_argument(
        "--topics-file",
        type=Path,
        default=DEFAULT_TOPICS_PATH,
        help="Topic queue file (default: topics.txt).",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=DEFAULT_STATE_PATH,
        help="Automation state file (default: state/automation_state.json).",
    )
    parser.add_argument(
        "--topic",
        help="Process one specific topic instead of selecting from the queue.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Reset failed topic attempts before selecting topics.",
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Generate clips but do not upload them.",
    )
    parser.add_argument(
        "--upload-thumbnail",
        action="store_true",
        help="Attach the 1280x720 thumbnail to each private draft (optional).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the topics that would be processed without generating or uploading.",
    )
    args = parser.parse_args()
    if args.count < 1 or args.count > 10:
        parser.error("--count must be between 1 and 10")
    if args.clips < 3 or args.clips > 6:
        parser.error("--clips must be between 3 and 6")
    if args.max_candidates <= 0:
        args.max_candidates = max(args.count * 2, args.count)
    return args


def main() -> int:
    args = parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        print("\nCancelled by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
