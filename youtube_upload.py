from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cache_utils import file_stamp, read_json, write_json
from youtube_auth import load_credentials


PRIVATE_STATUS = "private"
DEFAULT_CATEGORY_ID = "28"
MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_CHARS = 5000
MAX_TAG_CHARS = 500
UPLOAD_RETRIES = 5


class YouTubeUploadError(RuntimeError):
    pass


def _clean_title(title: str) -> str:
    title = " ".join(title.split())
    if not title:
        raise YouTubeUploadError("Metadata is missing a non-empty title.")
    if len(title) > MAX_TITLE_CHARS:
        title = title[: MAX_TITLE_CHARS - 1].rstrip() + "…"
    return title


def _clean_description(metadata: dict[str, Any]) -> str:
    description = metadata.get("upload_description") or metadata.get("description") or ""
    description = str(description).strip()
    if "#shorts" not in description.casefold():
        description = f"{description}\n\n#Shorts".strip()
    if len(description) > MAX_DESCRIPTION_CHARS:
        description = description[:MAX_DESCRIPTION_CHARS].rstrip()
    return description


def _clean_tags(metadata: dict[str, Any]) -> list[str]:
    raw_tags = metadata.get("hashtags")
    tags: list[str] = []
    if isinstance(raw_tags, list):
        for raw_tag in raw_tags:
            tag = re.sub(r"\s+", " ", str(raw_tag).strip().lstrip("#"))
            if tag and tag.casefold() not in {item.casefold() for item in tags}:
                tags.append(tag)
    if not any(tag.casefold() == "shorts" for tag in tags):
        tags.append("Shorts")

    selected: list[str] = []
    total = 0
    for tag in tags:
        if total + len(tag) > MAX_TAG_CHARS:
            break
        selected.append(tag)
        total += len(tag)
    return selected


def build_video_body(
    metadata: dict[str, Any], category_id: str = DEFAULT_CATEGORY_ID
) -> dict[str, Any]:
    """Build a YouTube videos.insert body that is always private."""
    if not isinstance(metadata, dict):
        raise YouTubeUploadError("Metadata must be a JSON object.")
    body = {
        "snippet": {
            "title": _clean_title(str(metadata.get("title", ""))),
            "description": _clean_description(metadata),
            "tags": _clean_tags(metadata),
            "categoryId": str(category_id),
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": PRIVATE_STATUS,
            "selfDeclaredMadeForKids": False,
        },
    }
    if body["status"]["privacyStatus"] != "private":
        raise YouTubeUploadError("Refusing to upload anything except a private draft.")
    return body


def _error_reason(exc: Any) -> str:
    content = getattr(exc, "content", b"")
    if isinstance(content, bytes):
        content = content.decode("utf-8", "ignore")
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return ""
    errors = payload.get("error", {}).get("errors", [])
    if errors and isinstance(errors[0], dict):
        return str(errors[0].get("reason", ""))
    return ""


def _error_message(exc: Any) -> str:
    status = getattr(getattr(exc, "resp", None), "status", "unknown")
    reason = _error_reason(exc)
    content = getattr(exc, "content", b"")
    if isinstance(content, bytes):
        content = content.decode("utf-8", "ignore")
    detail = ""
    try:
        payload = json.loads(content)
        detail = str(payload.get("error", {}).get("message", "")).strip()
    except (TypeError, ValueError):
        detail = str(content).strip()
    if detail:
        detail = " ".join(detail.split())[:500]
    suffix = f" ({reason})" if reason else ""
    return f"YouTube API error {status}{suffix}: {detail or 'upload failed'}"


def _is_retryable(exc: Any) -> bool:
    status = getattr(getattr(exc, "resp", None), "status", None)
    reason = _error_reason(exc).casefold()
    if status in {429, 500, 502, 503, 504}:
        return True
    if status == 403 and reason in {
        "ratelimitexceeded",
        "userratelimitexceeded",
        "backenderror",
    }:
        return True
    return False


def _execute_upload(request: Any) -> dict[str, Any]:
    retries = 0
    delay = 2.0
    while True:
        try:
            status, response = request.next_chunk()
            if status is not None:
                print(
                    f"      Upload progress: {int(status.progress() * 100)}%",
                    flush=True,
                )
            if response is not None:
                return response
        except (socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
            if retries < UPLOAD_RETRIES:
                retries += 1
                print(
                    f"      Network error; retrying in {delay:.0f}s "
                    f"({retries}/{UPLOAD_RETRIES})...",
                    flush=True,
                )
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
                continue
            raise YouTubeUploadError(f"Network error during upload: {exc}") from exc
        except Exception as exc:
            if _is_retryable(exc) and retries < UPLOAD_RETRIES:
                retries += 1
                print(
                    f"      Transient upload error; retrying in {delay:.0f}s "
                    f"({retries}/{UPLOAD_RETRIES})...",
                    flush=True,
                )
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
                continue
            if getattr(getattr(exc, "resp", None), "status", None) == 401:
                raise YouTubeUploadError(
                    "YouTube authorization expired. Run 'python youtube_auth.py' "
                    "and try again."
                ) from exc
            raise YouTubeUploadError(_error_message(exc)) from exc


def _upload_thumbnail(service: Any, video_id: str, thumbnail_path: Path) -> None:
    try:
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise YouTubeUploadError(
            "YouTube upload packages are missing. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc
    media = MediaFileUpload(str(thumbnail_path), mimetype="image/jpeg", resumable=False)
    service.thumbnails().set(videoId=video_id, media_body=media).execute()


def upload_clip(
    video_path: Path,
    metadata_path: Path,
    receipt_path: Path,
    thumbnail_path: Path | None = None,
    force: bool = False,
    upload_thumbnail: bool = False,
    credentials: Any = None,
) -> dict[str, Any]:
    """Upload one generated clip as a private YouTube draft.

    The video is never published publicly. An existing upload receipt makes
    repeated automation runs idempotent.
    """
    video_path = video_path.expanduser().resolve()
    metadata_path = metadata_path.expanduser().resolve()
    receipt_path = receipt_path.expanduser().resolve()
    if not video_path.is_file():
        raise YouTubeUploadError(f"Video not found: {video_path}")
    if not metadata_path.is_file():
        raise YouTubeUploadError(f"Metadata not found: {metadata_path}")

    existing = read_json(receipt_path, {})
    if (
        not force
        and isinstance(existing, dict)
        and existing.get("video_id")
    ):
        print(
            f"      Already uploaded as private draft: {existing['video_id']} "
            f"({receipt_path.name})",
            flush=True,
        )
        return {**existing, "skipped": True}

    metadata = read_json(metadata_path, None)
    if not isinstance(metadata, dict):
        raise YouTubeUploadError(f"Invalid metadata JSON: {metadata_path}")
    body = build_video_body(metadata)

    if credentials is None:
        credentials = load_credentials(interactive=False)

    try:
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise YouTubeUploadError(
            "YouTube upload packages are missing. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    service = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=8 * 1024 * 1024,
        resumable=True,
    )
    request = service.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
        notifySubscribers=False,
    )
    print(f"      Uploading private draft: {video_path.name}", flush=True)
    response = _execute_upload(request)
    video_id = str(response.get("id") or "").strip()
    if not video_id:
        raise YouTubeUploadError("YouTube did not return a video ID.")

    thumbnail_uploaded = False
    if upload_thumbnail and thumbnail_path is not None:
        thumbnail_path = thumbnail_path.expanduser().resolve()
        if thumbnail_path.is_file():
            try:
                _upload_thumbnail(service, video_id, thumbnail_path)
                thumbnail_uploaded = True
                print("      YouTube thumbnail attached.", flush=True)
            except Exception as exc:
                print(
                    f"      Warning: video uploaded, but thumbnail attachment "
                    f"failed ({exc}).",
                    flush=True,
                )
        else:
            print(f"      Warning: thumbnail not found: {thumbnail_path}", flush=True)

    receipt = {
        "video_id": video_id,
        "video_url": f"https://youtu.be/{video_id}",
        "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
        "privacy_status": PRIVATE_STATUS,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "title": body["snippet"]["title"],
        "video_file": file_stamp(video_path),
        "metadata_file": file_stamp(metadata_path),
        "thumbnail_uploaded": thumbnail_uploaded,
    }
    write_json(receipt_path, receipt)
    print(f"      Uploaded private draft: {receipt['studio_url']}", flush=True)
    return receipt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload a generated Short as a private YouTube draft."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Folder containing short.mp4 and metadata.json.",
    )
    parser.add_argument("--video", type=Path, help="Override the video path.")
    parser.add_argument("--metadata", type=Path, help="Override the metadata path.")
    parser.add_argument("--receipt", type=Path, help="Override the upload receipt path.")
    parser.add_argument(
        "--thumbnail",
        type=Path,
        help="Override the 1280x720 YouTube thumbnail path.",
    )
    parser.add_argument(
        "--upload-thumbnail",
        action="store_true",
        help="Attach the 16:9 thumbnail to the private draft (optional).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Upload again even if an upload receipt already exists.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    video_path = args.video or (output_dir / "short.mp4")
    metadata_path = args.metadata or (output_dir / "metadata.json")
    receipt_path = args.receipt or (output_dir / "upload.json")
    thumbnail_path = args.thumbnail or (output_dir / "thumbnail_youtube.jpg")
    try:
        result = upload_clip(
            video_path,
            metadata_path,
            receipt_path,
            thumbnail_path=thumbnail_path,
            force=args.force,
            upload_thumbnail=args.upload_thumbnail,
        )
        if result.get("skipped"):
            print(f"Already uploaded: {result.get('studio_url', '')}")
        else:
            print(f"Private draft: {result['video_url']}")
            print(f"Studio edit: {result['studio_url']}")
            print("Publishing is manual. The video was not made public.")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
