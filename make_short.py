from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from cache_utils import file_stamp, write_json
from captions import burn_captions
from generators import (
    fetch_research,
    generate_script,
    generate_voiceovers,
    variant_scenes,
)
from media import (
    PixabayClient,
    SCENE_RENDER_VERSION,
    SHOTS_PER_SCENE,
    check_tools,
    concatenate_scenes,
    create_montage_scene_video,
    mix_sound,
    probe_duration,
)
from viral import (
    build_post_text,
    ensure_thumbnail,
    ensure_youtube_thumbnail,
    thumbnail_text,
    upload_description,
)


MAX_VOICEOVER_SECONDS = 59.0
_TOPIC_QUERY_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "from", "by", "as", "is", "are", "was", "were", "be", "been", "that", "this",
    "it", "its", "you", "your", "we", "our", "my", "me", "i", "came", "come",
    "comes", "has", "have", "had", "can", "will", "does", "do", "did", "how",
    "why", "what", "when", "where", "who", "which",
}


def topic_search_query(topic: str) -> str:
    """Turn a long statement topic into a short stock-search phrase."""
    words = re.findall(r"[A-Za-z0-9]+", topic)
    if not words:
        return ""
    if len(words) <= 3 and len(" ".join(words)) <= 30:
        return " ".join(words)
    content = [word for word in words if word.casefold() not in _TOPIC_QUERY_STOPWORDS]
    return " ".join((content or words)[:3])


def clip_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--clips must be an integer") from exc
    if not 3 <= count <= 6:
        raise argparse.ArgumentTypeError("--clips must be between 3 and 6")
    return count


def variant_count(value: str) -> int:
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--variants must be an integer") from exc
    if not 1 <= count <= 5:
        raise argparse.ArgumentTypeError("--variants must be between 1 and 5")
    return count


def safe_topic_name(topic: str) -> str:
    """Make a topic safe to use as a single Windows directory name."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", topic)
    name = re.sub(r"\s+", "_", name.strip()).strip(" .")
    name = name[:80].rstrip(" .") or "short"
    device_numbers = [str(i) for i in range(1, 10)] + ["¹", "²", "³"]
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"{prefix}{number}" for prefix in ("COM", "LPT") for number in device_numbers)
    if name.split(".")[0].upper() in reserved:
        name = f"_{name}"
    return name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate researched, captioned 1080x1920 YouTube Shorts."
    )
    parser.add_argument("--topic", required=True, help="Topic for the Short")
    parser.add_argument(
        "--clips", type=clip_count, default=4, help="Number of scenes (3-6; default: 4)"
    )
    parser.add_argument(
        "--voice", default="en-US-AndrewNeural", help="edge-tts voice name"
    )
    parser.add_argument(
        "--variants", type=variant_count, default=1,
        help="Number of versions with different hooks (1-5; default: 1)",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="faster-whisper model size/name for captions (default: base)",
    )
    return parser.parse_args()


def output_paths(
    output_dir: Path, variant_index: int, total_variants: int
) -> tuple[Path, Path, Path, Path, Path, Path]:
    suffix = "" if total_variants == 1 else f"_{variant_index + 1:02d}"
    return (
        output_dir / f"short{suffix}.mp4",
        output_dir / f"metadata{suffix}.json",
        output_dir / f"sources{suffix}.txt",
        output_dir / f"post{suffix}.txt",
        output_dir / f"thumbnail{suffix}.jpg",
        output_dir / f"thumbnail{suffix}_youtube.jpg",
    )


def run(args: argparse.Namespace) -> None:
    print("[1/8] Checking tools and environment...", flush=True)
    check_tools()
    nvidia_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    pixabay_key = os.environ.get("PIXABAY_API_KEY", "").strip()
    missing = [
        name
        for name, value in (
            ("NVIDIA_API_KEY", nvidia_key),
            ("PIXABAY_API_KEY", pixabay_key),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(f"Missing environment variable(s): {', '.join(missing)}")

    output_dir = Path("output") / safe_topic_name(args.topic)
    cache_dir = output_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("[2/8] Researching the topic on Wikipedia...", flush=True)
    research = fetch_research(args.topic, cache_dir / "research.json")
    if not research.sources:
        raise RuntimeError(f"No Wikipedia source text found for '{args.topic}'.")

    print("[3/8] Generating the researched script with NVIDIA...", flush=True)
    script = generate_script(
        args.topic, args.clips, nvidia_key, research, cache_dir / "script.json"
    )
    print(f"      Title: {script.title}", flush=True)
    print(f"      Best hook: {script.hooks[0].text}", flush=True)

    completed: list[tuple[Path, float]] = []
    for variant_index in range(args.variants):
        label = f"Variant {variant_index + 1}/{args.variants}"
        hook, scenes = variant_scenes(script, variant_index)
        narration = " ".join(scene.narration for scene in scenes)
        (
            short_path,
            metadata_path,
            sources_path,
            post_path,
            thumbnail_path,
            youtube_thumbnail_path,
        ) = output_paths(output_dir, variant_index, args.variants)
        work_dir = cache_dir / f"variant_{variant_index + 1:02d}"
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n{label}: {hook.text}", flush=True)

        print(f"[4/8] {label}: creating and trimming voiceovers...", flush=True)
        voice_paths = generate_voiceovers(scenes, args.voice, work_dir)
        durations = [probe_duration(path) for path in voice_paths]
        total_duration = sum(durations)
        print(f"      Total voiceover length: {total_duration:.1f} seconds", flush=True)
        if total_duration >= MAX_VOICEOVER_SECONDS:
            raise RuntimeError(
                f"The narration is {total_duration:.1f}s, too long for a Short. "
                "Delete the script cache and generate a tighter script."
            )
        if not 34 <= total_duration <= 52:
            print("      Warning: narration is outside the approximate 35-50 second target.", flush=True)

        pixabay = PixabayClient(pixabay_key, cache_dir=cache_dir, work_dir=work_dir)
        fallback_keywords = [
            *scenes[0].keywords,
            *(keyword for scene in scenes[1:] for keyword in scene.keywords),
        ]
        topic_query = topic_search_query(args.topic)
        if topic_query:
            fallback_keywords.append(topic_query)
        scene_paths: list[Path] = []
        for index, (scene, voice_path, duration) in enumerate(
            zip(scenes, voice_paths, durations), start=1
        ):
            print(
                f"[5/8] {label}, scene {index}/{args.clips}: "
                f"finding footage for {', '.join(scene.keywords)}...",
                flush=True,
            )
            shots = pixabay.fetch_scene_footage(
                scene.keywords,
                work_dir,
                index,
                fallback_keywords=fallback_keywords,
                shots=SHOTS_PER_SCENE,
            )
            print(
                f"      Selected {len(shots)} shot(s): "
                + " | ".join(f"{shot.query} ({shot.kind})" for shot in shots),
                flush=True,
            )
            scene_path = work_dir / f"scene_{index:02d}.mp4"
            render_key = json.dumps(
                {
                    "version": SCENE_RENDER_VERSION,
                    "voice": file_stamp(voice_path),
                    "duration": round(duration, 3),
                    "shots": [
                        {
                            "kind": shot.kind,
                            "media": shot.url or file_stamp(shot.path),
                        }
                        for shot in shots
                    ],
                },
                sort_keys=True,
            )
            create_montage_scene_video(
                [(shot.path, shot.kind) for shot in shots],
                voice_path,
                duration,
                scene_path,
                render_key,
            )
            scene_paths.append(scene_path)

        print(f"[6/8] {label}: joining scenes...", flush=True)
        joined_path = concatenate_scenes(scene_paths, work_dir)

        print(f"[7/8] {label}: mixing sound and normalizing loudness...", flush=True)
        sound_path = mix_sound(joined_path, durations, Path("assets"), work_dir)

        base_duration = probe_duration(sound_path)
        if not 0 < base_duration < 60:
            raise RuntimeError(
                f"Output duration is {base_duration:.2f}s; expected under 60 seconds."
            )

        # Save the playable base short and upload pack before captioning so an
        # interrupted or failed caption pass never leaves an incomplete folder.
        if not short_path.exists() or short_path.stat().st_size == 0:
            short_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(joined_path, short_path)
            print(f"      Saved uncaptioned base short: {short_path.name}", flush=True)

        thumb_text = thumbnail_text(hook.text, script.title)
        thumbnail_name: str | None = None
        youtube_thumbnail_name: str | None = None
        try:
            thumbnail_name = ensure_thumbnail(
                sound_path,
                thumbnail_path,
                work_dir,
                hook.text,
                script.title,
                base_duration,
            )
        except Exception as exc:
            print(f"      Warning: vertical thumbnail generation failed ({exc}).", flush=True)
        try:
            youtube_thumbnail_name = ensure_youtube_thumbnail(
                sound_path,
                youtube_thumbnail_path,
                work_dir,
                hook.text,
                script.title,
                base_duration,
            )
        except Exception as exc:
            print(f"      Warning: YouTube thumbnail generation failed ({exc}).", flush=True)

        metadata = {
            "title": script.title,
            "alternative_titles": script.alternative_titles,
            "description": script.description,
            "upload_description": upload_description(script.description, script.hashtags),
            "hashtags": script.hashtags,
            "selected_hook": hook.text,
            "candidate_hooks": [asdict(candidate) for candidate in script.hooks],
            "variant": variant_index + 1,
            "thumbnail": thumbnail_name,
            "thumbnail_youtube": youtube_thumbnail_name,
            "thumbnail_text": thumb_text,
            "post_file": post_path.name,
        }
        write_json(metadata_path, metadata)
        post_path.write_text(
            build_post_text(
                script.title,
                script.alternative_titles,
                script.description,
                script.hashtags,
                hook.text,
                thumbnail_name,
                youtube_thumbnail_name,
            ),
            encoding="utf-8",
        )
        sources_path.write_text(
            "Wikipedia research sources\n\n"
            + "\n\n".join(f"{source.title}\n{source.url}" for source in research.sources)
            + "\n",
            encoding="utf-8",
        )
        print(
            f"      Saved viral upload pack: {post_path.name}, "
            f"{thumbnail_name or 'no vertical thumbnail'}, "
            f"{youtube_thumbnail_name or 'no YouTube thumbnail'}",
            flush=True,
        )

        print(f"[8/8] {label}: transcribing and rendering captions...", flush=True)
        caption_models = [args.whisper_model]
        if args.whisper_model != "tiny":
            caption_models.append("tiny")
        for attempt, model_name in enumerate(caption_models):
            try:
                burn_captions(
                    sound_path,
                    short_path,
                    work_dir,
                    model_name,
                    hook_text=hook.text,
                    hook_duration=min(3.5, durations[0]),
                    narration=narration,
                )
                break
            except Exception as exc:
                if attempt + 1 < len(caption_models):
                    print(
                        f"      Warning: captions with '{model_name}' failed ({exc}). "
                        "Retrying with 'tiny'...",
                        flush=True,
                    )
                elif short_path.exists():
                    print(
                        f"      Warning: caption rendering failed ({exc}); "
                        f"keeping the uncaptioned base video at {short_path.name}.",
                        flush=True,
                    )
                else:
                    raise
        final_duration = probe_duration(short_path)
        if not 0 < final_duration < 60:
            raise RuntimeError(
                f"Output duration is {final_duration:.2f}s; expected under 60 seconds."
            )
        completed.append((short_path, final_duration))
        print(f"      Saved: {short_path.resolve()}", flush=True)

    print(f"\nDone! Generated {len(completed)} variant(s).", flush=True)
    for path, duration in completed:
        print(f"{path.resolve()} ({duration:.2f}s)", flush=True)


def main() -> int:
    args = parse_args()
    try:
        run(args)
        return 0
    except KeyboardInterrupt:
        print("\nCancelled by user.", file=sys.stderr, flush=True)
        return 130
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
