from __future__ import annotations

import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cache_utils import file_stamp, read_json, stamp_matches, write_json


WIDTH = 1080
HEIGHT = 1920
FPS = 30
FOOTAGE_SELECTION_VERSION = 8
SHOTS_PER_SCENE = 3
SCENE_RENDER_VERSION = 7
REUSED_QUERY_PENALTY = 0.55
MIN_PRIMARY_RELEVANCE = 0.60
# Green/blue-screen stock clips are rejected after download. A chroma backdrop
# is both strongly colored and nearly uniform; natural foliage, skies, and
# oceans vary too much in color to trip both checks.
CHROMA_KEY_MIN_FRACTION = 0.20
CHROMA_KEY_MAX_SPREAD = 28.0
# Near-black clips (for example dark prism/light-leak overlays with a few faint
# streaks) waste seconds of a Short. Night-sky and space clips keep bright
# highlights, so their 99th-percentile luminance stays well above this bar.
DARK_CLIP_MAX_MEAN_LUMA = 22.0
DARK_CLIP_MAX_P99_LUMA = 90.0
PIXABAY_CACHE_SECONDS = 24 * 60 * 60
PIXABAY_PER_PAGE = 30
PIXABAY_VIDEOS_URL = "https://pixabay.com/api/videos/"
PIXABAY_IMAGES_URL = "https://pixabay.com/api/"
AUDIO_MIX_VERSION = 2
MUSIC_VOLUME = 0.30
WHOOSH_VOLUME = 0.28
IMPACT_VOLUME = 0.42
REVEAL_IMPACT_VOLUME = 0.22
WHOOSH_LEAD_SECONDS = 0.30


@dataclass(frozen=True)
class Footage:
    path: Path
    kind: str
    query: str
    media_id: str = ""
    url: str = ""


def _requests_module() -> Any:
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "The requests package is missing. Run: python -m pip install -r requirements.txt"
        ) from exc
    return requests


def check_tools() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
    if missing:
        raise RuntimeError(
            f"{', '.join(missing)} not found on PATH. Install FFmpeg and ensure both "
            "ffmpeg.exe and ffprobe.exe are available, then restart the terminal."
        )

    def has_item(listing: str, name: str) -> bool:
        return any(
            len(parts) > 1 and parts[1] == name
            for parts in (line.split() for line in listing.splitlines())
        )

    encoders = run_process(["ffmpeg", "-hide_banner", "-encoders"]).stdout
    missing_encoders = [
        name for name in ("libx264", "libmp3lame") if not has_item(encoders, name)
    ]
    filters = run_process(["ffmpeg", "-hide_banner", "-filters"]).stdout
    missing_filters = [
        name for name in ("subtitles", "zoompan", "loudnorm") if not has_item(filters, name)
    ]
    if missing_encoders or missing_filters:
        requirements = missing_encoders + missing_filters
        raise RuntimeError(
            "This FFmpeg build is missing required capabilities: "
            + ", ".join(requirements)
            + ". Install the full Gyan.FFmpeg build as described in README.md."
        )


def run_process(command: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            command,
            cwd=str(cwd) if cwd else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"Could not start {command[0]}: {exc}") from exc

    if result.returncode != 0:
        details = result.stderr.strip() or result.stdout.strip() or "No error output"
        details = "\n".join(details.splitlines()[-20:])
        raise RuntimeError(f"{Path(command[0]).name} failed:\n{details}")
    return result


def run_ffmpeg(arguments: list[str], cwd: Path | None = None) -> None:
    run_process(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *arguments], cwd)


_LETTERBOX_CACHE: dict[tuple[str, int, int], tuple[int, int, int, int] | None] = {}


def _detect_letterbox_crop(source: Path) -> tuple[int, int, int, int] | None:
    """Return an even-pixel crop that removes baked-in letterbox/pillarbox bars.

    Stock clips often contain hard black bars, which become ugly vertical gaps
    after a 16:9 clip is cropped to 9:16. Detection uses sampled frames and only
    crops when opposite edges are consistently black across the clip. Dark space
    renders with a black background are left alone unless they are true bars.
    """
    try:
        stat = source.stat()
    except OSError:
        return None
    cache_key = (str(source.resolve()), stat.st_size, stat.st_mtime_ns)
    if cache_key in _LETTERBOX_CACHE:
        return _LETTERBOX_CACHE[cache_key]

    result: tuple[int, int, int, int] | None = None
    try:
        import av
        import numpy as np

        container = av.open(str(source))
        try:
            stream = container.streams.video[0]
            duration = 0.0
            if stream.duration and stream.time_base:
                duration = float(stream.duration * stream.time_base)
            if duration <= 0 and container.duration:
                duration = float(container.duration / av.time_base)
            if duration <= 0:
                _LETTERBOX_CACHE[cache_key] = None
                return None

            samples: list[tuple[float, float, float, float, int, int]] = []
            for fraction in (0.2, 0.35, 0.5, 0.65, 0.8):
                offset = duration * fraction
                try:
                    container.seek(
                        int(offset / float(stream.time_base)),
                        stream=stream,
                        backward=True,
                    )
                    frame = next(container.decode(stream), None)
                except Exception:
                    frame = None
                if frame is None or frame.width <= 0 or frame.height <= 0:
                    continue
                width, height = frame.width, frame.height
                sample_width = 270
                sample_height = max(2, round(sample_width * height / width / 2) * 2)
                gray = frame.reformat(
                    width=sample_width, height=sample_height, format="gray"
                ).to_ndarray()
                pixels = gray.astype(np.float32)
                if float(pixels.mean()) < 4.0:
                    continue
                row_mean = pixels.mean(axis=1)
                row_p99 = np.percentile(pixels, 99, axis=1)
                col_mean = pixels.mean(axis=0)
                col_p99 = np.percentile(pixels, 99, axis=0)
                black_rows = (row_mean < 10.0) & (row_p99 < 28.0)
                black_cols = (col_mean < 10.0) & (col_p99 < 28.0)

                def edge_bands(mask: Any) -> tuple[int, int]:
                    size = len(mask)
                    first = 0
                    while first < size and mask[first]:
                        first += 1
                    last = 0
                    while last < size - first and mask[size - 1 - last]:
                        last += 1
                    return first, last

                top_rows, bottom_rows = edge_bands(black_rows)
                left_cols, right_cols = edge_bands(black_cols)
                samples.append(
                    (
                        top_rows / sample_height,
                        bottom_rows / sample_height,
                        left_cols / sample_width,
                        right_cols / sample_width,
                        width,
                        height,
                    )
                )
        finally:
            container.close()

        if len(samples) >= 3:
            vertical = [
                (top, bottom)
                for top, bottom, left, right, _, _ in samples
                if top >= 0.03 and bottom >= 0.03 and left < 0.02 and right < 0.02
            ]
            horizontal = [
                (left, right)
                for top, bottom, left, right, _, _ in samples
                if left >= 0.03 and right >= 0.03 and top < 0.02 and bottom < 0.02
            ]
            threshold = max(2, round(len(samples) * 0.6))
            width, height = samples[0][4], samples[0][5]
            if len(vertical) >= threshold:
                top = float(np.median([item[0] for item in vertical]))
                bottom = float(np.median([item[1] for item in vertical]))
                keep = 1.0 - top - bottom
                if 0.5 <= keep <= 0.96:
                    crop_h = max(2, int(round(keep * height)) // 2 * 2)
                    crop_y = max(0, int(round(top * height)) // 2 * 2)
                    if crop_y + crop_h > height:
                        crop_h = (height - crop_y) // 2 * 2
                    if crop_h >= 2:
                        result = (width, crop_h, 0, crop_y)
            elif len(horizontal) >= threshold:
                left = float(np.median([item[0] for item in horizontal]))
                right = float(np.median([item[1] for item in horizontal]))
                keep = 1.0 - left - right
                if 0.5 <= keep <= 0.96:
                    crop_w = max(2, int(round(keep * width)) // 2 * 2)
                    crop_x = max(0, int(round(left * width)) // 2 * 2)
                    if crop_x + crop_w > width:
                        crop_w = (width - crop_x) // 2 * 2
                    if crop_w >= 2:
                        result = (crop_w, height, crop_x, 0)
    except Exception:
        result = None

    _LETTERBOX_CACHE[cache_key] = result
    if result is not None:
        crop_w, crop_h, crop_x, crop_y = result
        print(
            f"      Removing baked-in black borders from {source.name}: "
            f"{crop_w}x{crop_h}+{crop_x}+{crop_y}.",
            flush=True,
        )
    return result


def _video_border_crop(source: Path) -> str:
    crop = _detect_letterbox_crop(source)
    if crop is None:
        return ""
    return f"crop={crop[0]}:{crop[1]}:{crop[2]}:{crop[3]},"


def probe_duration(path: Path) -> float:
    result = run_process(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"Could not read the duration of {path.name}") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"Invalid duration reported for {path.name}: {duration}")
    return duration


def fallback_queries(keyword: str) -> list[str]:
    """Return shorter, filmable two-word fallbacks for a three-word keyword."""
    words = keyword.split()
    if len(words) <= 2:
        return []
    candidates = [" ".join(words[:2]), " ".join(words[-2:])]
    return list(
        dict.fromkeys(query for query in candidates if query.casefold() != keyword.casefold())
    )


_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "in",
    "on",
    "with",
    "for",
    "to",
    "at",
    "by",
    "from",
    "as",
    "is",
    "are",
    "it",
    "its",
    "this",
    "that",
    "very",
    "into",
    "over",
    "some",
    "any",
}


def _content_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in re.findall(r"[a-z0-9]+", text.casefold()):
        if raw in _STOPWORDS or raw.isdigit():
            continue
        if len(raw) > 4 and raw.endswith("ies"):
            raw = raw[:-3] + "y"
        elif len(raw) > 3 and raw.endswith("s") and not raw.endswith("ss"):
            raw = raw[:-1]
        tokens.append(raw)
    return tokens


def _tokens_match(left: str, right: str) -> bool:
    if left == right:
        return True
    return min(len(left), len(right)) >= 5 and left[:5] == right[:5]


_FILLER_TAG_TERMS = (
    "blank",
    "empty",
    "copy-space",
    "copy space",
    "copyspace",
    "template",
    "mockup",
    "mock-up",
    "placeholder",
    "green screen",
    "green-screen",
    "chroma key",
    "white background",
    "white-background",
    "plain background",
)
_TEXT_TAG_TERMS = (
    "chalkboard",
    "blackboard",
    "whiteboard",
    "diagram",
    "chart",
    "graph",
    "presentation",
    "slide",
    "paper",
    "document",
    "text",
    "words",
    "book",
    "notebook",
    "equation",
    "formula",
)
_SCHOOL_TAG_TERMS = ("school", "classroom", "teaching", "learning")
_CLUTTER_TAG_TERMS = (
    "cabin",
    "log-cabin",
    "house",
    "wooden-house",
    "building",
    "street",
    "city",
    "car",
    "vehicle",
    "room",
    "indoor",
    "office",
    "kitchen",
    "bedroom",
    "restaurant",
    "shop",
    "store",
    "hospital",
    "warehouse",
    "factory",
    "bathroom",
    "toilet",
)
_CLUTTER_KEYWORD_TERMS = (
    "cabin",
    "house",
    "home",
    "building",
    "street",
    "city",
    "car",
    "vehicle",
    "room",
    "indoor",
    "office",
    "kitchen",
    "bedroom",
    "restaurant",
    "shop",
    "store",
    "factory",
    "warehouse",
    "hospital",
)
_PERSON_TAG_TERMS = (
    "woman",
    "women",
    "man",
    "men",
    "person",
    "people",
    "girl",
    "boy",
    "model",
    "dress",
    "portrait",
    "face",
    "child",
    "kid",
    "couple",
    "family",
    "crowd",
)
_PERSON_KEYWORD_TERMS = (
    "woman",
    "women",
    "man",
    "men",
    "person",
    "people",
    "human",
    "humans",
    "girl",
    "boy",
    "model",
    "portrait",
    "face",
    "child",
    "kid",
    "couple",
    "family",
    "crowd",
    "scientist",
    "astronaut",
    "doctor",
    "student",
    "teacher",
    "worker",
    "dancer",
    "athlete",
    "player",
    "chef",
    "artist",
    "engineer",
)


def _normalized_tag(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _tag_penalty(tags: str, context: str = "") -> float:
    """Penalize stock filler/text tags and unrequested people in footage."""
    groups = [
        normalized
        for group in tags.split(",")
        if (normalized := _normalized_tag(group))
    ]
    normalized_context = f" {_normalized_tag(context)} "

    def count(terms: tuple[str, ...]) -> int:
        normalized_terms = tuple(_normalized_tag(term) for term in terms)
        return sum(
            1
            for group in groups
            if any(f" {term} " in f" {group} " for term in normalized_terms)
        )

    filler = count(_FILLER_TAG_TERMS)
    text = count(_TEXT_TAG_TERMS)
    school = count(_SCHOOL_TAG_TERMS) if (filler or text) else 0
    requests_people = any(
        f" {term} " in normalized_context for term in _PERSON_KEYWORD_TERMS
    )
    person = 0 if requests_people else count(_PERSON_TAG_TERMS)
    requests_clutter = any(
        f" {term} " in normalized_context for term in _CLUTTER_KEYWORD_TERMS
    )
    clutter = 0 if requests_clutter else count(_CLUTTER_TAG_TERMS)
    return min(
        0.5,
        0.12 * filler
        + 0.10 * text
        + 0.05 * school
        + 0.10 * person
        + 0.08 * clutter,
    )


def _tag_weights(tags: str) -> dict[str, float]:
    """Weight earlier Pixabay tags higher; the leading tags describe the subject."""
    weights: dict[str, float] = {}
    for index, group in enumerate(tags.split(",")):
        importance = max(0.15, 0.5 ** (index / 5.0))
        for token in _content_tokens(group):
            weights[token] = max(weights.get(token, 0.0), importance)
    return weights


def _tag_relevance(keyword: str, query: str, tags: str) -> float:
    """Measure how well a result's leading Pixabay tags cover the scene keyword."""
    keyword_tokens = list(dict.fromkeys(_content_tokens(keyword)))
    if not keyword_tokens:
        return 0.0
    query_tokens = list(dict.fromkeys(_content_tokens(query)))
    tag_weights = _tag_weights(tags)
    if not tag_weights:
        return 0.0

    def covered(tokens: list[str]) -> float:
        if not tokens:
            return 0.0
        # Longer, earlier keyword tokens describe the primary subject, so they
        # matter more than generic trailing words such as "grid" or "lights".
        token_weights = [
            max(1.0, len(token)) * (1.0 - 0.15 * index)
            for index, token in enumerate(tokens)
        ]
        total = sum(token_weights)
        matched = 0.0
        for weight, token in zip(token_weights, tokens):
            best = max(
                (
                    tag_weight
                    for tag, tag_weight in tag_weights.items()
                    if _tokens_match(token, tag)
                ),
                default=0.0,
            )
            matched += weight * best
        return matched / total if total else 0.0

    keyword_fraction = covered(keyword_tokens)
    query_fraction = covered(query_tokens) if query_tokens else keyword_fraction
    relevance = 0.75 * keyword_fraction + 0.25 * query_fraction
    normalized_keyword = " ".join(keyword_tokens)
    normalized_tags = " " + " ".join(_content_tokens(tags)) + " "
    if f" {normalized_keyword} " in normalized_tags:
        relevance = min(1.0, relevance + 0.1)
    return max(0.0, relevance - _tag_penalty(tags, f"{keyword} {query}"))


def _visual_score(width: int, height: int) -> float:
    """Prefer vertical frames that fill 9:16 and need little or no upscaling."""
    if width <= 0 or height <= 0:
        return 0.0
    aspect = width / height
    target_aspect = WIDTH / HEIGHT
    orientation = 1.0 if aspect <= target_aspect else target_aspect / aspect
    scale = max(WIDTH / width, HEIGHT / height)
    sharpness = min(1.0, 1.0 / scale)
    return 0.62 * orientation + 0.38 * sharpness


def _candidate_score(
    relevance: float,
    width: int,
    height: int,
    duration: float,
    keyword_index: int,
    exact_query: bool,
) -> float:
    duration_score = min(1.0, max(0.0, duration) / 8.0)
    if duration < 2.0:
        duration_score *= 0.25
    priority = max(0.0, 1.0 - 0.15 * keyword_index)
    score = (
        2.2 * relevance
        + 1.5 * _visual_score(width, height)
        + 0.3 * duration_score
        + 0.1 * priority
        + (0.05 if exact_query else 0.0)
    )
    return round(score, 4)


def _as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _as_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) and number > 0 else 0.0


def _chroma_key_stats(
    pixels: Any, np: Any
) -> tuple[float, float]:
    """Return (dominant chroma fraction, mean channel spread) for an RGB array."""
    data = pixels.astype(np.int16)
    r, g, b = data[..., 0], data[..., 1], data[..., 2]
    green_max = np.maximum(r, b)
    blue_max = np.maximum(r, g)
    green = (
        (g >= 110)
        & (r <= 115)
        & (b <= 125)
        & ((g - green_max) >= 55)
        & (g * 20 >= green_max * 29)
    )
    blue = (
        (b >= 110)
        & (r <= 115)
        & (g <= 125)
        & ((b - blue_max) >= 55)
        & (b * 20 >= blue_max * 29)
    )
    mask = green | blue
    fraction = float(mask.mean())
    if fraction <= 0:
        return 0.0, 0.0
    selected = data[mask].astype(np.float32)
    return fraction, float(np.mean(selected.std(axis=0)))


def _is_near_black_frame(pixels: Any, np: Any) -> bool:
    """Return True when a frame is dark overall with almost no highlights."""
    data = pixels.astype(np.float32)
    luminance = 0.2126 * data[..., 0] + 0.7152 * data[..., 1] + 0.0722 * data[..., 2]
    return bool(
        float(luminance.mean()) <= DARK_CLIP_MAX_MEAN_LUMA
        and float(np.percentile(luminance, 99)) <= DARK_CLIP_MAX_P99_LUMA
    )


def _clip_visual_issues(source: Path) -> list[str]:
    """Sample a clip once and report chroma-key or near-black defects."""
    try:
        import av
        import numpy as np
    except ImportError:
        return []

    container = None
    try:
        container = av.open(str(source))
        if not container.streams.video:
            return []
        stream = container.streams.video[0]
        if stream.time_base is None:
            return []
        duration = 0.0
        if stream.duration and stream.time_base:
            duration = float(stream.duration * stream.time_base)
        if duration <= 0 and container.duration:
            duration = float(container.duration / 1_000_000)
        if duration <= 0:
            duration = 4.0
        sample_count = 6 if duration >= 1.5 else 4
        required = max(2, sample_count // 3)
        chroma_flagged = 0
        dark_flagged = 0
        for index in range(sample_count):
            target = duration * (index + 0.5) / sample_count
            try:
                container.seek(
                    int(target / stream.time_base), stream=stream, backward=True
                )
            except Exception:
                pass
            frame = None
            for candidate in container.decode(stream):
                frame = candidate
                if candidate.time is None or candidate.time >= target - 0.05:
                    break
            if frame is None:
                continue
            image = frame.reformat(width=128, height=128, format="rgb24").to_ndarray()
            fraction, spread = _chroma_key_stats(image, np)
            if (
                fraction >= CHROMA_KEY_MIN_FRACTION
                and spread <= CHROMA_KEY_MAX_SPREAD
            ):
                chroma_flagged += 1
            if _is_near_black_frame(image, np):
                dark_flagged += 1
        issues: list[str] = []
        if chroma_flagged >= required:
            issues.append("chroma-key")
        if dark_flagged >= required:
            issues.append("near-black")
        return issues
    except Exception:
        return []
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass


def _is_chroma_key_clip(source: Path) -> bool:
    """Detect stock clips with a flat green/blue chroma-key backdrop."""
    return "chroma-key" in _clip_visual_issues(source)


def _is_near_black_clip(source: Path) -> bool:
    """Detect stock clips that are almost entirely black or faint light streaks."""
    return "near-black" in _clip_visual_issues(source)


def _pick_video_variant(hit: dict[str, Any]) -> tuple[str, str, int, int] | None:
    videos = hit.get("videos")
    if not isinstance(videos, dict):
        return None
    for quality in ("large", "medium", "small", "tiny"):
        variant = videos.get(quality)
        if not isinstance(variant, dict):
            continue
        url = variant.get("url")
        if not isinstance(url, str) or not url:
            continue
        if not urlsplit(url).path.lower().endswith(".mp4"):
            continue
        width = _as_int(variant.get("width"))
        height = _as_int(variant.get("height"))
        if width > 0 and height > 0:
            return quality, url, width, height
    return None


def _pick_image_url(hit: dict[str, Any]) -> tuple[str, str] | None:
    url = next(
        (
            hit.get(field)
            for field in ("largeImageURL", "fullHDURL", "webformatURL")
            if isinstance(hit.get(field), str) and hit.get(field)
        ),
        None,
    )
    if not url:
        return None
    suffix = urlsplit(url).path.lower()
    extension = next(
        (ext for ext in (".jpg", ".jpeg", ".png", ".webp") if suffix.endswith(ext)),
        ".jpg",
    )
    return url, extension


@dataclass(frozen=True)
class _VideoCandidate:
    hit_order: int
    media_id: str
    url: str
    quality: str
    width: int
    height: int
    duration: float
    relevance: float
    score: float
    query: str


@dataclass(frozen=True)
class _ImageCandidate:
    hit_order: int
    media_id: str
    url: str
    extension: str
    width: int
    height: int
    relevance: float
    score: float
    query: str


class PixabayClient:
    """Pixabay search/download client with a sliding-window API rate limiter."""

    def __init__(
        self, api_key: str, cache_dir: Path | None = None, work_dir: Path | None = None
    ) -> None:
        self.api_key = api_key.strip()
        self._search_cache_path = cache_dir / "pixabay_search.json" if cache_dir else None
        self._work_dir = work_dir
        self._request_times: deque[float] = deque()
        self._video_cache: dict[str, list[dict[str, Any]]] = {}
        self._image_cache: dict[str, list[dict[str, Any]]] = {}
        self._used_video_ids: set[str] = set()
        self._used_video_urls: set[str] = set()
        self._used_video_queries: set[str] = set()
        self._used_image_ids: set[str] = set()
        self._used_image_urls: set[str] = set()

    def _mark_used(self, kind: str, media_id: str, url: str) -> None:
        if kind == "video":
            if media_id:
                self._used_video_ids.add(media_id)
            if url:
                self._used_video_urls.add(url)
        elif kind == "photo":
            if media_id:
                self._used_image_ids.add(media_id)
            if url:
                self._used_image_urls.add(url)

    def _wait_for_rate_limit(self) -> None:
        now = time.monotonic()
        while self._request_times and now - self._request_times[0] >= 60:
            self._request_times.popleft()
        if len(self._request_times) >= 100:
            wait = max(0.0, 60 - (now - self._request_times[0])) + 0.05
            print(f"      Pixabay rate limit reached; waiting {wait:.1f}s...", flush=True)
            time.sleep(wait)
            now = time.monotonic()
            while self._request_times and now - self._request_times[0] >= 60:
                self._request_times.popleft()

    def _get_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        cache_key = hashlib.sha256(
            json.dumps(
                {"url": url, "params": {k: v for k, v in params.items() if k != "key"}},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        disk_cache = read_json(self._search_cache_path, {}) if self._search_cache_path else {}
        entry = disk_cache.get(cache_key) if isinstance(disk_cache, dict) else None
        if isinstance(entry, dict) and time.time() - float(entry.get("time", 0)) < PIXABAY_CACHE_SECONDS:
            payload = entry.get("payload")
            if isinstance(payload, dict):
                return payload

        requests = _requests_module()
        self._wait_for_rate_limit()
        self._request_times.append(time.monotonic())
        try:
            response = requests.get(url, params=params, timeout=(15, 45))
        except requests.RequestException as exc:
            raise RuntimeError(f"Pixabay network error: {type(exc).__name__}") from exc
        if response.status_code != 200:
            raise RuntimeError(f"Pixabay API returned HTTP {response.status_code}")
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError("Pixabay API returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Pixabay API returned an unexpected response")
        if self._search_cache_path:
            if not isinstance(disk_cache, dict):
                disk_cache = {}
            disk_cache[cache_key] = {"time": time.time(), "payload": payload}
            write_json(self._search_cache_path, disk_cache)
        return payload

    def _search_videos(self, query: str) -> list[dict[str, Any]]:
        cache_key = query.casefold()
        if cache_key in self._video_cache:
            return self._video_cache[cache_key]
        print(f"      Searching Pixabay videos for '{query}'...", flush=True)
        payload = self._get_json(
            PIXABAY_VIDEOS_URL,
            {"key": self.api_key, "q": query, "per_page": PIXABAY_PER_PAGE},
        )
        hits = payload.get("hits", [])
        if not isinstance(hits, list):
            raise RuntimeError("Pixabay video response did not contain a hits list")
        self._video_cache[cache_key] = hits
        return hits

    def _search_images(self, query: str) -> list[dict[str, Any]]:
        cache_key = query.casefold()
        if cache_key in self._image_cache:
            return self._image_cache[cache_key]
        print(f"      Searching Pixabay vertical photos for '{query}'...", flush=True)
        payload = self._get_json(
            PIXABAY_IMAGES_URL,
            {
                "key": self.api_key,
                "q": query,
                "image_type": "photo",
                "orientation": "vertical",
                "per_page": PIXABAY_PER_PAGE,
            },
        )
        hits = payload.get("hits", [])
        if not isinstance(hits, list):
            raise RuntimeError("Pixabay image response did not contain a hits list")
        self._image_cache[cache_key] = hits
        return hits

    @staticmethod
    def _download(url: str, destination: Path) -> None:
        requests = _requests_module()
        partial = destination.with_suffix(destination.suffix + ".part")
        partial.unlink(missing_ok=True)
        try:
            with requests.get(url, stream=True, timeout=(15, 180)) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"download returned HTTP {response.status_code}")
                with partial.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
            if partial.stat().st_size == 0:
                raise RuntimeError("download was empty")
            partial.replace(destination)
        except Exception as exc:
            partial.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            if isinstance(exc, RuntimeError):
                raise
            if isinstance(exc, requests.RequestException):
                raise RuntimeError(f"download network error: {type(exc).__name__}") from exc
            raise RuntimeError(f"could not save download: {exc}") from exc

    @staticmethod
    def _save_footage_manifest(
        work_dir: Path,
        scene_number: int,
        keywords: list[str],
        footage: Footage,
        details: dict[str, Any] | None = None,
        shot: int = 1,
        scene_keywords: list[str] | None = None,
    ) -> None:
        manifest: dict[str, Any] = {
            "selection_version": FOOTAGE_SELECTION_VERSION,
            "scene": scene_number,
            "shot": shot,
            "keywords": keywords,
            "scene_keywords": scene_keywords or keywords,
            "file": footage.path.name,
            "kind": footage.kind,
            "query": footage.query,
            "media_id": footage.media_id,
            "url": footage.url,
        }
        if details:
            manifest.update(details)
        write_json(work_dir / f"scene_{scene_number:02d}_shot_{shot}_footage.json", manifest)

    @staticmethod
    def _query_specs(keyword_list: list[str]) -> list[tuple[str, str, int]]:
        specs: list[tuple[str, str, int]] = []
        seen: set[str] = set()
        for keyword_index, keyword in enumerate(keyword_list):
            for query in (keyword, *fallback_queries(keyword)):
                normalized = query.casefold()
                if normalized in seen:
                    continue
                seen.add(normalized)
                specs.append((query, keyword, keyword_index))
        return specs

    @staticmethod
    def _rank_unique(
        candidates: dict[str, Any],
    ) -> list[Any]:
        ranked = sorted(
            candidates.values(), key=lambda item: (-item.score, item.hit_order)
        )
        unique: list[Any] = []
        seen_urls: set[str] = set()
        for candidate in ranked:
            if candidate.url in seen_urls:
                continue
            seen_urls.add(candidate.url)
            unique.append(candidate)
        return unique

    def _video_candidates(
        self, specs: list[tuple[str, str, int]], last_error: str
    ) -> tuple[list[_VideoCandidate], str]:
        candidates: dict[str, _VideoCandidate] = {}
        order = 0
        for query, keyword, keyword_index in specs:
            try:
                hits = self._search_videos(query)
            except RuntimeError as exc:
                print(f"      {exc}; trying the next fallback.", flush=True)
                last_error = str(exc)
                continue
            for hit in hits:
                order += 1
                if not isinstance(hit, dict):
                    continue
                media_id = str(hit.get("id") or hit.get("pageURL") or "")
                if media_id and media_id in self._used_video_ids:
                    continue
                picked = _pick_video_variant(hit)
                if picked is None:
                    continue
                quality, url, width, height = picked
                if url in self._used_video_urls:
                    continue
                relevance = _tag_relevance(
                    keyword, query, str(hit.get("tags") or "")
                )
                duration = _as_float(hit.get("duration"))
                score = _candidate_score(
                    relevance,
                    width,
                    height,
                    duration,
                    keyword_index,
                    query.casefold() == keyword.casefold(),
                )
                if query.casefold() in self._used_video_queries:
                    # Keep visuals varied: reuse an already-used search phrase only
                    # when no fresher candidate can fill the shot.
                    score = round(score - REUSED_QUERY_PENALTY, 4)
                candidate = _VideoCandidate(
                    order,
                    media_id,
                    url,
                    quality,
                    width,
                    height,
                    duration,
                    relevance,
                    score,
                    query,
                )
                key = media_id or url
                existing = candidates.get(key)
                if existing is None or candidate.score > existing.score:
                    candidates[key] = candidate
        return self._rank_unique(candidates), last_error

    def _image_candidates(
        self, specs: list[tuple[str, str, int]], last_error: str
    ) -> tuple[list[_ImageCandidate], str]:
        candidates: dict[str, _ImageCandidate] = {}
        order = 0
        for query, keyword, keyword_index in specs:
            try:
                hits = self._search_images(query)
            except RuntimeError as exc:
                print(f"      {exc}; trying the next fallback.", flush=True)
                last_error = str(exc)
                continue
            for hit in hits:
                order += 1
                if not isinstance(hit, dict):
                    continue
                media_id = str(hit.get("id") or hit.get("pageURL") or "")
                if media_id and media_id in self._used_image_ids:
                    continue
                picked = _pick_image_url(hit)
                if picked is None:
                    continue
                url, extension = picked
                if url in self._used_image_urls:
                    continue
                relevance = _tag_relevance(
                    keyword, query, str(hit.get("tags") or "")
                )
                width = _as_int(hit.get("imageWidth"))
                height = _as_int(hit.get("imageHeight"))
                if width <= 0 or height <= 0:
                    width, height = WIDTH, HEIGHT
                score = _candidate_score(
                    relevance,
                    width,
                    height,
                    8.0,
                    keyword_index,
                    query.casefold() == keyword.casefold(),
                )
                candidate = _ImageCandidate(
                    order,
                    media_id,
                    url,
                    extension,
                    width,
                    height,
                    relevance,
                    score,
                    query,
                )
                key = media_id or url
                existing = candidates.get(key)
                if existing is None or candidate.score > existing.score:
                    candidates[key] = candidate
        return self._rank_unique(candidates), last_error

    @staticmethod
    def _normalize_keyword_list(keywords: str | list[str] | None) -> list[str]:
        if keywords is None:
            return []
        items = [keywords] if isinstance(keywords, str) else keywords
        return list(
            dict.fromkeys(" ".join(item.split()) for item in items if item.strip())
        )

    def _search_with_subject_fallback(
        self,
        kind: str,
        primary_specs: list[tuple[str, str, int]],
        fallback_specs: list[tuple[str, str, int]],
        last_error: str,
    ) -> tuple[list[Any], str, bool]:
        """Prefer strong keyword matches; otherwise merge in subject-fallback matches."""
        search = self._video_candidates if kind == "video" else self._image_candidates
        candidates, last_error = search(primary_specs, last_error)
        strong = [
            item for item in candidates if item.relevance >= MIN_PRIMARY_RELEVANCE
        ]
        if strong:
            return strong, last_error, False
        if not fallback_specs:
            return candidates, last_error, False

        fallback_candidates, last_error = search(fallback_specs, last_error)
        merged: dict[str, Any] = {}
        for candidate in [*candidates, *fallback_candidates]:
            key = candidate.media_id or candidate.url
            existing = merged.get(key)
            if existing is None or candidate.score > existing.score:
                merged[key] = candidate
        ranked = self._rank_unique(merged)
        strong = [
            item for item in ranked if item.relevance >= MIN_PRIMARY_RELEVANCE
        ]
        return (strong or ranked), last_error, True

    def fetch_footage(
        self,
        keywords: str | list[str],
        work_dir: Path,
        scene_number: int,
        fallback_keywords: str | list[str] | None = None,
        shot: int = 1,
        scene_keywords: str | list[str] | None = None,
    ) -> Footage:
        keyword_list = self._normalize_keyword_list(keywords)
        if not keyword_list:
            raise RuntimeError(f"Scene {scene_number} has no footage keywords")
        fallback_list = self._normalize_keyword_list(fallback_keywords)
        scope_keywords = self._normalize_keyword_list(scene_keywords) or keyword_list
        stem = f"scene_{scene_number:02d}_shot_{shot}"

        manifest_path = work_dir / f"{stem}_footage.json"
        cached = read_json(manifest_path, {})
        cached_path = work_dir / Path(str(cached.get("file", ""))).name
        if (
            cached.get("selection_version") == FOOTAGE_SELECTION_VERSION
            and cached.get("shot") == shot
            and cached.get("keywords") == keyword_list
            and cached.get("kind") in ("video", "photo")
            and cached_path.exists()
            and cached_path.stat().st_size > 0
        ):
            footage = Footage(
                cached_path,
                str(cached["kind"]),
                str(cached.get("query", keyword_list[0])),
                str(cached.get("media_id", "")),
                str(cached.get("url", "")),
            )
            # Earlier shots are always fetched first, so marking cache hits as
            # used keeps every shot unique without letting stale manifests from
            # changed keywords block a fresh pick.
            self._mark_used(footage.kind, footage.media_id, footage.url)
            if footage.kind == "video" and footage.query:
                self._used_video_queries.add(footage.query.casefold())
            print(
                f"      Using cached {footage.kind} footage for scene "
                f"{scene_number} shot {shot}.",
                flush=True,
            )
            return footage

        primary_specs = self._query_specs(keyword_list)
        seen_queries = {query.casefold() for query, _, _ in primary_specs}
        fallback_specs = [
            spec
            for spec in self._query_specs(fallback_list)
            if spec[0].casefold() not in seen_queries
        ]
        last_error = "No matching results."

        videos, last_error, fallback_used = self._search_with_subject_fallback(
            "video", primary_specs, fallback_specs, last_error
        )
        if videos:
            scope = "using subject fallback" if fallback_used else f"across {len(primary_specs)} queries"
            print(
                f"      Ranked {len(videos)} video candidate(s) {scope}.",
                flush=True,
            )
        for candidate in videos:
            destination = work_dir / f"{stem}_source.mp4"
            print(
                f"      Downloading ranked {candidate.quality} video "
                f"({candidate.width}x{candidate.height}, tag match "
                f"{candidate.relevance:.0%}, score {candidate.score:.2f}) "
                f"for scene {scene_number} shot {shot}...",
                flush=True,
            )
            try:
                self._download(candidate.url, destination)
            except RuntimeError as exc:
                print(f"      Video {exc}; trying another ranked result.", flush=True)
                last_error = str(exc)
                continue
            issues = _clip_visual_issues(destination)
            if issues:
                labels = {
                    "chroma-key": "green/blue-screen",
                    "near-black": "near-black",
                }
                description = " and ".join(labels.get(item, item) for item in issues)
                print(
                    f"      Rejected {description} clip for scene "
                    f"{scene_number} shot {shot}; trying another ranked result.",
                    flush=True,
                )
                destination.unlink(missing_ok=True)
                last_error = f"Rejected a {description} clip."
                continue
            footage = Footage(
                destination,
                "video",
                candidate.query,
                candidate.media_id,
                candidate.url,
            )
            self._mark_used("video", footage.media_id, footage.url)
            if footage.query:
                self._used_video_queries.add(footage.query.casefold())
            self._save_footage_manifest(
                work_dir,
                scene_number,
                keyword_list,
                footage,
                {
                    "width": candidate.width,
                    "height": candidate.height,
                    "tag_relevance": round(candidate.relevance, 3),
                    "score": candidate.score,
                    "fallback_used": fallback_used,
                },
                shot=shot,
                scene_keywords=scope_keywords,
            )
            return footage

        print(
            f"      No unique usable video for scene {scene_number} shot {shot}; "
            "trying the photo fallback...",
            flush=True,
        )
        images, last_error, fallback_used = self._search_with_subject_fallback(
            "photo", primary_specs, fallback_specs, last_error
        )
        if images:
            scope = "using subject fallback" if fallback_used else "from keyword search"
            print(f"      Ranked {len(images)} photo candidate(s) {scope}.", flush=True)
        for candidate in images:
            destination = work_dir / f"{stem}_image{candidate.extension}"
            print(
                f"      Downloading ranked vertical photo "
                f"({candidate.width}x{candidate.height}, tag match "
                f"{candidate.relevance:.0%}, score {candidate.score:.2f}) "
                f"for scene {scene_number} shot {shot}...",
                flush=True,
            )
            try:
                self._download(candidate.url, destination)
            except RuntimeError as exc:
                print(f"      Photo {exc}; trying another ranked result.", flush=True)
                last_error = str(exc)
                continue
            footage = Footage(
                destination,
                "photo",
                candidate.query,
                candidate.media_id,
                candidate.url,
            )
            self._mark_used("photo", footage.media_id, footage.url)
            self._save_footage_manifest(
                work_dir,
                scene_number,
                keyword_list,
                footage,
                {
                    "width": candidate.width,
                    "height": candidate.height,
                    "tag_relevance": round(candidate.relevance, 3),
                    "score": candidate.score,
                    "fallback_used": fallback_used,
                },
                shot=shot,
                scene_keywords=scope_keywords,
            )
            return footage

        raise RuntimeError(
            f"No usable Pixabay footage for scene {scene_number} shot {shot} "
            f"({', '.join(keyword_list)}). {last_error}"
        )

    def fetch_scene_footage(
        self,
        keywords: str | list[str],
        work_dir: Path,
        scene_number: int,
        fallback_keywords: str | list[str] | None = None,
        shots: int = SHOTS_PER_SCENE,
    ) -> list[Footage]:
        """Fetch one distinct clip per scene keyword, ordered like the narration."""
        keyword_list = self._normalize_keyword_list(keywords)
        if not keyword_list:
            raise RuntimeError(f"Scene {scene_number} has no footage keywords")
        fallback_list = self._normalize_keyword_list(fallback_keywords)
        shot_count = max(1, min(shots, len(keyword_list)))
        results: list[Footage] = []
        for slot in range(shot_count):
            primary = [keyword_list[slot]]
            other_keywords = [
                keyword for index, keyword in enumerate(keyword_list) if index != slot
            ]
            footage = self.fetch_footage(
                primary,
                work_dir,
                scene_number,
                fallback_keywords=[*other_keywords, *fallback_list],
                shot=slot + 1,
                scene_keywords=keyword_list,
            )
            results.append(footage)
        return results


def create_scene_video(
    source: Path,
    kind: str,
    voice: Path,
    duration: float,
    destination: Path,
    cache_key: str = "",
) -> None:
    manifest_path = destination.with_suffix(".render.json")
    manifest = read_json(manifest_path, {})
    if (
        cache_key
        and manifest.get("key") == cache_key
        and stamp_matches(destination, manifest.get("output"))
    ):
        print(f"      Using cached render for {destination.stem}.", flush=True)
        return

    duration_text = f"{duration:.3f}"
    border_crop = _video_border_crop(source) if kind == "video" else ""
    crop_and_scale = (
        f"{border_crop}scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={WIDTH}:{HEIGHT}"
    )
    if kind == "video":
        source_args = ["-stream_loop", "-1", "-i", str(source)]
        # Keep the source's natural motion: no pulsing or snapping digital zoom.
        video_filter = (
            f"[0:v]{crop_and_scale},fps={FPS},setsar=1,format=yuv420p[v]"
        )
    elif kind == "photo":
        total_frames = max(1, math.ceil(duration * FPS))
        source_args = ["-loop", "1", "-framerate", str(FPS), "-i", str(source)]
        # Photos get a slow, continuous 1.01x-1.06x push-in that never snaps back.
        photo_push_in = (
            f"zoompan=z='1.01+0.05*on/{total_frames}':"
            "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d=1:s={WIDTH}x{HEIGHT}:fps={FPS}"
        )
        video_filter = (
            f"[0:v]{crop_and_scale},{photo_push_in},setsar=1,format=yuv420p[v]"
        )
    else:
        raise RuntimeError(f"Unknown footage kind: {kind}")

    audio_filter = f"[1:a]aresample=48000,apad,atrim=duration={duration_text}[a]"
    run_ffmpeg(
        [
            *source_args,
            "-i",
            str(voice),
            "-filter_complex",
            f"{video_filter};{audio_filter}",
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            duration_text,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(destination),
        ]
    )
    if cache_key:
        write_json(manifest_path, {"key": cache_key, "output": file_stamp(destination)})


def _montage_shot_durations(duration: float, count: int) -> list[float]:
    """Time each shot in a scene montage.

    The first cut arrives early (about 2.6s, capped at 28% of the scene) to give
    viewers a fast visual change, while the remaining shots split the rest.
    """
    if count <= 0:
        return []
    if count == 1:
        return [duration]
    if count == 2:
        first = min(2.6, duration * 0.45)
    else:
        first = min(2.6, duration * 0.28)
    first = max(0.5, min(first, duration - 0.6 * (count - 1)))
    remainder = duration - first
    durations = [first]
    for _ in range(count - 2):
        durations.append(remainder / (count - 1))
    durations.append(max(0.001, duration - sum(durations)))
    return durations


def create_montage_scene_video(
    shots: list[tuple[Path, str]],
    voice: Path,
    duration: float,
    destination: Path,
    cache_key: str = "",
) -> None:
    """Render one scene as ordered cuts across its footage shots."""
    if not shots:
        raise RuntimeError(f"No footage shots supplied for {destination.name}")
    manifest_path = destination.with_suffix(".render.json")
    manifest = read_json(manifest_path, {})
    if (
        cache_key
        and manifest.get("key") == cache_key
        and stamp_matches(destination, manifest.get("output"))
    ):
        print(f"      Using cached render for {destination.stem}.", flush=True)
        return

    duration_text = f"{duration:.3f}"
    shot_durations = _montage_shot_durations(duration, len(shots))
    input_args: list[str] = []
    filters: list[str] = []
    for index, ((source, kind), shot_duration) in enumerate(zip(shots, shot_durations)):
        shot_duration_text = f"{max(0.001, shot_duration):.3f}"
        border_crop = _video_border_crop(source) if kind == "video" else ""
        crop_and_scale = (
            f"{border_crop}scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={WIDTH}:{HEIGHT}"
        )
        if kind == "video":
            input_args.extend(["-stream_loop", "-1", "-i", str(source)])
            # Keep the source's natural motion: no pulsing or snapping digital zoom.
            chain = (
                f"[{index}:v]{crop_and_scale},fps={FPS},"
                f"trim=duration={shot_duration_text},setpts=PTS-STARTPTS,"
                f"setsar=1,format=yuv420p[s{index}]"
            )
        elif kind == "photo":
            total_frames = max(1, math.ceil(shot_duration * FPS))
            input_args.extend(["-loop", "1", "-framerate", str(FPS), "-i", str(source)])
            # Photos get a slow, continuous 1.01x-1.06x push-in that never snaps back.
            photo_push_in = (
                f"zoompan=z='1.01+0.05*on/{total_frames}':"
                "x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                f"d=1:s={WIDTH}x{HEIGHT}:fps={FPS}"
            )
            chain = (
                f"[{index}:v]{crop_and_scale},{photo_push_in},fps={FPS},"
                f"trim=duration={shot_duration_text},setpts=PTS-STARTPTS,"
                f"setsar=1,format=yuv420p[s{index}]"
            )
        else:
            raise RuntimeError(f"Unknown footage kind: {kind}")
        filters.append(chain)

    voice_index = len(shots)
    input_args.extend(["-i", str(voice)])
    concat_inputs = "".join(f"[s{index}]" for index in range(len(shots)))
    filters.append(f"{concat_inputs}concat=n={len(shots)}:v=1:a=0[v]")
    filters.append(
        f"[{voice_index}:a]aresample=48000,apad,atrim=duration={duration_text}[a]"
    )
    run_ffmpeg(
        [
            *input_args,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-t",
            duration_text,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(destination),
        ]
    )
    if cache_key:
        write_json(
            manifest_path,
            {
                "key": cache_key,
                "shots": len(shots),
                "output": file_stamp(destination),
            },
        )


def concatenate_scenes(scene_paths: list[Path], work_dir: Path) -> Path:
    joined = work_dir / "joined.mp4"
    manifest_path = work_dir / "joined.json"
    manifest = read_json(manifest_path, {})
    expected_stamps = [file_stamp(path) for path in scene_paths]
    if (
        manifest.get("scenes") == expected_stamps
        and stamp_matches(joined, manifest.get("output"))
    ):
        print("      Using cached scene assembly.", flush=True)
        return joined

    concat_list = work_dir / "concat.txt"
    concat_list.write_text(
        "".join(f"file '{path.name}'\n" for path in scene_paths), encoding="utf-8"
    )
    # Relative filenames in concat.txt avoid Windows drive-letter escaping issues.
    run_ffmpeg(
        [
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_list.name,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            joined.name,
        ],
        cwd=work_dir,
    )
    write_json(
        manifest_path,
        {"scenes": expected_stamps, "output": file_stamp(joined)},
    )
    return joined


AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}


def _audio_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )


def mix_sound(
    joined_path: Path, scene_durations: list[float], assets_dir: Path, work_dir: Path
) -> Path:
    """Mix optional music/SFX, duck music under speech, and target roughly -14 LUFS."""
    output = work_dir / "sound.mp4"
    manifest_path = work_dir / "sound.json"
    music_options = _audio_files(assets_dir / "music")
    sfx_options = _audio_files(assets_dir / "sfx")
    manifest = read_json(manifest_path, {})
    expected_options = {
        "music": [str(path) for path in music_options],
        "sfx": [str(path) for path in sfx_options],
    }
    selected = manifest.get("selected", {})
    selected_paths = [Path(value) for value in selected.values() if isinstance(value, str)]
    cache_valid = (
        manifest.get("version") == AUDIO_MIX_VERSION
        and stamp_matches(joined_path, manifest.get("input"))
        and stamp_matches(output, manifest.get("output"))
        and manifest.get("options") == expected_options
        and manifest.get("scene_durations") == scene_durations
        and all(path.exists() for path in selected_paths)
    )
    if cache_valid:
        print("      Using cached sound mix.", flush=True)
        return output

    total_duration = probe_duration(joined_path)
    music = random.choice(music_options) if music_options else None
    whooshes = [path for path in sfx_options if "whoosh" in path.stem.lower()]
    impacts = [path for path in sfx_options if "impact" in path.stem.lower()]
    if music:
        print(f"      Background music: {music.name}", flush=True)
    else:
        print("      No music assets found; skipping music.", flush=True)
    if not sfx_options:
        print("      No SFX assets found; skipping sound effects.", flush=True)
    elif not whooshes and not impacts:
        print("      SFX names need 'whoosh' or 'impact'; skipping sound effects.", flush=True)

    arguments = ["-i", str(joined_path)]
    filters = ["[0:a]aformat=channel_layouts=stereo,aresample=48000[voice]"]
    mix_labels = ["[voice]"]
    selected_files: dict[str, str] = {}

    if music:
        music_index = 1
        arguments.extend(["-stream_loop", "-1", "-i", str(music)])
        selected_files["music"] = str(music)
        filters[0] = "[0:a]aformat=channel_layouts=stereo,aresample=48000,asplit=2[voice][side]"
        filters.append(
            f"[{music_index}:a]aformat=channel_layouts=stereo,aresample=48000,"
            f"atrim=duration={total_duration:.3f},volume={MUSIC_VOLUME}[music]"
        )
        filters.append(
            "[music][side]sidechaincompress=threshold=0.05:ratio=4:"
            "attack=25:release=350[ducked]"
        )
        mix_labels.append("[ducked]")

    cut_times: list[float] = []
    elapsed = 0.0
    for duration in scene_durations[:-1]:
        elapsed += duration
        if elapsed < total_duration - 0.1:
            cut_times.append(elapsed)

    effects: list[tuple[Path, int, float]] = []
    if impacts:
        effects.append((random.choice(impacts), 0, IMPACT_VOLUME))
        if cut_times:
            # A softer second hit lands on the final scene's payoff.
            effects.append(
                (random.choice(impacts), round(cut_times[-1] * 1000), REVEAL_IMPACT_VOLUME)
            )
    if whooshes:
        for cut_time in cut_times:
            # Start slightly before the cut so the whoosh peaks on the transition.
            lead = max(0, round((cut_time - WHOOSH_LEAD_SECONDS) * 1000))
            effects.append((random.choice(whooshes), lead, WHOOSH_VOLUME))

    next_input_index = 2 if music else 1
    for effect_index, (path, delay_ms, volume) in enumerate(effects):
        input_index = next_input_index + effect_index
        arguments.extend(["-i", str(path)])
        selected_files[f"effect_{effect_index}"] = str(path)
        label = f"fx{effect_index}"
        filters.append(
            f"[{input_index}:a]aformat=channel_layouts=stereo,aresample=48000,"
            f"atrim=duration=1.5,volume={volume},adelay={delay_ms}:all=1[{label}]"
        )
        mix_labels.append(f"[{label}]")

    if len(mix_labels) > 1:
        filters.append(
            "".join(mix_labels)
            + f"amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:"
            "normalize=0[mixed]"
        )
        loudness_input = "[mixed]"
    else:
        loudness_input = "[voice]"
    filters.append(
        f"{loudness_input}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[out_audio]"
    )

    arguments.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "0:v:0",
            "-map",
            "[out_audio]",
            "-t",
            f"{total_duration:.3f}",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(output),
        ]
    )
    run_ffmpeg(arguments)
    write_json(
        manifest_path,
        {
            "version": AUDIO_MIX_VERSION,
            "input": file_stamp(joined_path),
            "output": file_stamp(output),
            "options": expected_options,
            "selected": selected_files,
            "scene_durations": scene_durations,
        },
    )
    return output
