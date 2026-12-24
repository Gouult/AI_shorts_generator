from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cache_utils import file_stamp, read_json, stamp_matches, write_json
from media import run_ffmpeg


THUMBNAIL_STYLE_VERSION = 1
YOUTUBE_THUMBNAIL_STYLE_VERSION = 1
_THUMBNAIL_TIME = 1.5
_THUMBNAIL_FONT = "Arial"
# Audio/video container probes can differ by a few milliseconds between the
# sound mix and the captioned render; treat that as the same thumbnail.
_DURATION_TOLERANCE = 0.05


@dataclass(frozen=True)
class _ThumbnailSpec:
    label: str
    width: int
    height: int
    content_width: int
    font_sizes: tuple[int, ...]
    center_y: int
    max_lines: int
    outline: int
    margin: int
    pre_filter: str
    manifest_name: str
    style_version: int


_VERTICAL_SPEC = _ThumbnailSpec(
    label="thumbnail",
    width=1080,
    height=1920,
    content_width=900,
    font_sizes=(112, 104, 96, 88, 80, 72),
    center_y=900,
    max_lines=4,
    outline=24,
    margin=80,
    pre_filter="",
    manifest_name="thumbnail.json",
    style_version=THUMBNAIL_STYLE_VERSION,
)

_YOUTUBE_SPEC = _ThumbnailSpec(
    label="YouTube thumbnail",
    width=1280,
    height=720,
    content_width=1120,
    font_sizes=(76, 68, 60, 52),
    center_y=360,
    max_lines=3,
    outline=18,
    margin=60,
    pre_filter="scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,",
    manifest_name="thumbnail_youtube.json",
    style_version=YOUTUBE_THUMBNAIL_STYLE_VERSION,
)


def thumbnail_text(hook_text: str, title: str) -> str:
    """Return the short text shown on the thumbnail."""
    text = " ".join(hook_text.split())
    if not text:
        text = " ".join(title.split())
    return text


def upload_description(description: str, hashtags: list[str]) -> str:
    """Return an upload-ready description with hashtags appended."""
    text = " ".join(description.split())
    tags = " ".join(hashtags)
    return f"{text}\n\n{tags}".strip()


def build_post_text(
    title: str,
    alternative_titles: list[str],
    description: str,
    hashtags: list[str],
    hook_text: str,
    thumbnail_name: str | None,
    youtube_thumbnail_name: str | None = None,
) -> str:
    """Build a copy-paste upload pack for the generated clip."""
    lines = [
        "TITLE",
        title,
        "",
        "ALTERNATIVE TITLES",
        *(f"- {alternative}" for alternative in alternative_titles),
        "",
        "DESCRIPTION",
        description,
        "",
        "HASHTAGS",
        " ".join(hashtags),
        "",
        "UPLOAD DESCRIPTION (DESCRIPTION + HASHTAGS)",
        upload_description(description, hashtags),
        "",
        "THUMBNAIL TEXT",
        hook_text,
    ]
    if thumbnail_name:
        lines.extend(["", "VERTICAL THUMBNAIL (1080x1920)", thumbnail_name])
    if youtube_thumbnail_name:
        lines.extend(["", "YOUTUBE THUMBNAIL (1280x720)", youtube_thumbnail_name])
    return "\n".join(lines) + "\n"


def _escape_ass(text: str) -> str:
    text = " ".join(text.split())
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def _wrap_thumbnail_text(text: str, max_chars: int, max_lines: int = 5) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if not current or len(candidate) <= max_chars:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    if len(lines) > max_lines:
        # Keep the thumbnail readable if a hook uses unusually long words.
        lines = lines[:max_lines]
        lines[-1] = lines[-1].rstrip(".,;:") + "..."
    return lines


def _thumbnail_layout(text: str, spec: _ThumbnailSpec) -> tuple[int, list[str]]:
    """Choose a font size and line breaks that fit the target frame."""
    for font_size in spec.font_sizes:
        max_chars = max(10, int(spec.content_width / (font_size * 0.56)))
        lines = _wrap_thumbnail_text(text, max_chars)
        if len(lines) <= spec.max_lines and all(
            len(line) <= max_chars for line in lines
        ):
            return font_size, lines
    font_size = spec.font_sizes[-1]
    max_chars = max(10, int(spec.content_width / (font_size * 0.56)))
    return font_size, _wrap_thumbnail_text(
        text, max_chars, max_lines=spec.max_lines + 1
    )


def _write_thumbnail_ass(path: Path, text: str, spec: _ThumbnailSpec) -> None:
    font_size, lines = _thumbnail_layout(text, spec)
    dialogue = r"\N".join(_escape_ass(line) for line in lines)
    content = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {spec.width}",
            f"PlayResY: {spec.height}",
            "WrapStyle: 2",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding",
            (
                f"Style: Thumb,{_THUMBNAIL_FONT},{font_size},&H0000FFFF,&H000000FF,"
                f"&H80000000,&H80000000,-1,0,0,0,100,100,0,0,3,{spec.outline},0,5,"
                f"{spec.margin},{spec.margin},0,1"
            ),
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
            "Effect, Text",
            (
                f"Dialogue: 0,0:00:00.00,0:00:10.00,Thumb,,0,0,0,,"
                rf"{{\pos({spec.width // 2},{spec.center_y})}}{dialogue}"
            ),
        ]
    ) + "\n"
    path.write_text(content, encoding="utf-8")


def _ensure_thumbnail(
    source_video: Path,
    output_path: Path,
    work_dir: Path,
    hook_text: str,
    title: str,
    duration: float,
    spec: _ThumbnailSpec,
) -> str:
    text = thumbnail_text(hook_text, title)
    manifest_path = work_dir / spec.manifest_name
    manifest = read_json(manifest_path, {})
    recorded_duration = manifest.get("duration")
    duration_matches = (
        isinstance(recorded_duration, (int, float))
        and not isinstance(recorded_duration, bool)
        and abs(float(recorded_duration) - round(duration, 3))
        <= _DURATION_TOLERANCE
    )
    cache_valid = (
        manifest.get("style_version") == spec.style_version
        and stamp_matches(source_video, manifest.get("input"))
        and stamp_matches(output_path, manifest.get("output"))
        and manifest.get("text") == text
        and duration_matches
    )
    if cache_valid:
        print(f"      Using cached {spec.label}: {output_path.name}", flush=True)
        return output_path.name

    timestamp = min(_THUMBNAIL_TIME, max(0.1, duration / 2))
    ass_path = work_dir / f"{spec.label.replace(' ', '_').lower()}.ass"
    _write_thumbnail_ass(ass_path, text, spec)

    temp_path = output_path.with_name(
        f"{output_path.stem}.rendering{output_path.suffix}"
    )
    temp_path.unlink(missing_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"      Rendering {spec.label}: {output_path.name}", flush=True)
    video_filter = f"{spec.pre_filter}subtitles={ass_path.name}"
    try:
        run_ffmpeg(
            [
                "-ss",
                f"{timestamp:.3f}",
                "-i",
                str(source_video.resolve()),
                "-vf",
                video_filter,
                "-frames:v",
                "1",
                "-q:v",
                "2",
                str(temp_path.resolve()),
            ],
            cwd=work_dir,
        )
        temp_path.replace(output_path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise

    write_json(
        manifest_path,
        {
            "style_version": spec.style_version,
            "input": file_stamp(source_video),
            "output": file_stamp(output_path),
            "text": text,
            "duration": round(duration, 3),
            "timestamp": round(timestamp, 3),
        },
    )
    return output_path.name


def ensure_thumbnail(
    source_video: Path,
    output_path: Path,
    work_dir: Path,
    hook_text: str,
    title: str,
    duration: float,
) -> str:
    """Render (or reuse) the vertical 1080x1920 thumbnail."""
    return _ensure_thumbnail(
        source_video, output_path, work_dir, hook_text, title, duration, _VERTICAL_SPEC
    )


def ensure_youtube_thumbnail(
    source_video: Path,
    output_path: Path,
    work_dir: Path,
    hook_text: str,
    title: str,
    duration: float,
) -> str:
    """Render (or reuse) the 1280x720 YouTube thumbnail."""
    return _ensure_thumbnail(
        source_video, output_path, work_dir, hook_text, title, duration, _YOUTUBE_SPEC
    )
