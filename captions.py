from __future__ import annotations

import re
import shutil
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path

from cache_utils import file_stamp, read_json, stamp_matches, write_json
from media import run_ffmpeg


CAPTION_STYLE_VERSION = 4
_MATCH_SIMILARITY_THRESHOLD = 0.60

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float


def _transcribe_words(video_path: Path, model_size: str) -> list[Word]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "The faster-whisper package is missing. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    print(f"      Loading faster-whisper model '{model_size}'...", flush=True)
    try:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(
            str(video_path), word_timestamps=True, vad_filter=True
        )
        words: list[Word] = []
        for segment in segments:
            for item in segment.words or []:
                text = item.word.strip()
                if not text or item.start is None or item.end is None:
                    continue
                words.append(Word(text, max(0.0, float(item.start)), float(item.end)))
    except Exception as exc:
        raise RuntimeError(f"faster-whisper transcription failed: {exc}") from exc

    if not words:
        raise RuntimeError("faster-whisper found no word timestamps in the voiceover")
    return words


def _number_value(parts: list[str]) -> str | None:
    if len(parts) == 1:
        value = _NUMBER_WORDS.get(parts[0])
        return str(value) if value is not None else None
    if len(parts) == 2:
        tens = _NUMBER_WORDS.get(parts[0], -1)
        unit = _NUMBER_WORDS.get(parts[1], -1)
        if tens >= 20 and tens % 10 == 0 and 1 <= unit <= 9:
            return str(tens + unit)
    return None


def _normalize_token(text: str) -> str:
    cleaned = text.casefold().strip()
    if cleaned in {"%", "percent"}:
        return "percent"
    cleaned = cleaned.replace("\u2019", "'")
    pieces = re.findall(r"[a-z0-9]+", cleaned)
    if not pieces:
        return ""
    if all(piece.isalpha() for piece in pieces) and all(
        piece in _NUMBER_WORDS for piece in pieces
    ):
        number = _number_value(pieces)
        if number is not None:
            return number
    return "".join(pieces)


def _token_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def _align_tokens(
    expected_keys: list[str], spoken_keys: list[str]
) -> list[tuple[int | None, int | None]]:
    """Monotonic global alignment of narration tokens to spoken ASR tokens."""
    expected_count = len(expected_keys)
    spoken_count = len(spoken_keys)
    gap_score = -1.1
    scores = [[0.0] * (spoken_count + 1) for _ in range(expected_count + 1)]
    moves = [[0] * (spoken_count + 1) for _ in range(expected_count + 1)]
    for i in range(1, expected_count + 1):
        scores[i][0] = scores[i - 1][0] + gap_score
        moves[i][0] = 2
    for j in range(1, spoken_count + 1):
        scores[0][j] = scores[0][j - 1] + gap_score
        moves[0][j] = 3
    for i in range(1, expected_count + 1):
        expected_key = expected_keys[i - 1]
        for j in range(1, spoken_count + 1):
            similarity = _token_similarity(expected_key, spoken_keys[j - 1])
            substitution = (
                2.0 + 3.0 * similarity
                if similarity >= _MATCH_SIMILARITY_THRESHOLD
                else -0.8
            )
            diagonal = scores[i - 1][j - 1] + substitution
            up = scores[i - 1][j] + gap_score
            left = scores[i][j - 1] + gap_score
            if diagonal >= up and diagonal >= left:
                scores[i][j] = diagonal
                moves[i][j] = 1
            elif up >= left:
                scores[i][j] = up
                moves[i][j] = 2
            else:
                scores[i][j] = left
                moves[i][j] = 3

    pairs: list[tuple[int | None, int | None]] = []
    i, j = expected_count, spoken_count
    while i > 0 or j > 0:
        move = moves[i][j]
        if move == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif move == 2:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


def align_words(asr_words: list[Word], narration: str) -> list[Word]:
    """Display the known narration text using monotonic ASR word timestamps.

    Whisper can mishear domain terms (e.g. "nickel" as "nothing") or change
    capitalization and number words. Aligning its timestamps to the script
    keeps on-screen captions faithful to the narration while preserving the
    spoken timing.
    """
    expected_tokens = narration.split()
    if not expected_tokens or not asr_words:
        return asr_words

    spoken: list[Word] = []
    for word in asr_words:
        if not _normalize_token(word.text):
            if spoken:
                previous = spoken[-1]
                spoken[-1] = Word(
                    previous.text + word.text,
                    previous.start,
                    max(previous.end, word.end),
                )
            continue
        spoken.append(word)
    if not spoken:
        return asr_words

    expected_keys = [_normalize_token(token) for token in expected_tokens]
    spoken_keys = [_normalize_token(word.text) for word in spoken]
    pairs = _align_tokens(expected_keys, spoken_keys)
    unpaired_spoken = [
        spoken_index
        for expected_index, spoken_index in pairs
        if expected_index is None and spoken_index is not None
    ]

    starts: list[float | None] = [None] * len(expected_tokens)
    ends: list[float | None] = [None] * len(expected_tokens)
    paired_spoken: list[int | None] = [None] * len(expected_tokens)
    for expected_index, spoken_index in pairs:
        if expected_index is not None and spoken_index is not None:
            starts[expected_index] = spoken[spoken_index].start
            ends[expected_index] = spoken[spoken_index].end
            paired_spoken[expected_index] = spoken_index

    def allocate(indices: list[int], span_start: float, span_end: float) -> None:
        weights = [max(1, len(expected_keys[index])) for index in indices]
        total_weight = sum(weights)
        span = max(0.0, span_end - span_start)
        cursor = span_start
        for position, (index, weight) in enumerate(zip(indices, weights)):
            starts[index] = cursor
            if position + 1 == len(indices):
                ends[index] = max(cursor, span_end)
            else:
                ends[index] = cursor + span * weight / total_weight
                cursor = ends[index]

    index = 0
    while index < len(pairs):
        expected_index, spoken_index = pairs[index]
        if expected_index is None or spoken_index is not None:
            index += 1
            continue
        run_start = index
        while (
            index < len(pairs)
            and pairs[index][0] is not None
            and pairs[index][1] is None
        ):
            index += 1
        gap_indices = [pairs[k][0] for k in range(run_start, index) if pairs[k][0] is not None]
        prev_expected = gap_indices[0] - 1 if gap_indices[0] > 0 else None
        prev_spoken = paired_spoken[prev_expected] if prev_expected is not None else None
        next_expected = gap_indices[-1] + 1 if gap_indices[-1] + 1 < len(expected_tokens) else None
        next_spoken = paired_spoken[next_expected] if next_expected is not None else None
        low_index = 0 if prev_spoken is None else prev_spoken + 1
        high_index = len(spoken) - 1 if next_spoken is None else next_spoken - 1
        skipped_spoken = [
            spoken_index
            for spoken_index in unpaired_spoken
            if low_index <= spoken_index <= high_index
        ]

        if skipped_spoken:
            allocate(
                gap_indices,
                spoken[skipped_spoken[0]].start,
                spoken[skipped_spoken[-1]].end,
            )
            continue

        # An ASR token can merge several narration words ("shockwave" for
        # "shock wave"). Split its duration across the matched word and gap.
        if prev_spoken is not None and next_spoken == prev_spoken + 1:
            merged = [prev_expected, *gap_indices]
            if "".join(expected_keys[i] for i in merged) == spoken_keys[prev_spoken]:
                allocate(merged, spoken[prev_spoken].start, spoken[prev_spoken].end)
                continue
        if next_spoken is not None and prev_spoken == next_spoken - 1:
            merged = [*gap_indices, next_expected]
            if "".join(expected_keys[i] for i in merged) == spoken_keys[next_spoken]:
                allocate(merged, spoken[next_spoken].start, spoken[next_spoken].end)
                continue

        span_start = ends[prev_expected] if prev_expected is not None and ends[prev_expected] is not None else 0.0
        span_end = starts[next_expected] if next_expected is not None and starts[next_expected] is not None else spoken[-1].end
        allocate(gap_indices, span_start, max(span_start, span_end))

    aligned: list[Word] = []
    for token, start, end in zip(expected_tokens, starts, ends):
        if start is None or end is None:
            start = aligned[-1].end if aligned else 0.0
            end = start + 0.05
        start = max(0.0, start)
        if aligned:
            start = max(start, aligned[-1].start)
        end = max(end, start + 0.02)
        aligned.append(Word(token, start, end))
    for position in range(len(aligned) - 1):
        if aligned[position].end > aligned[position + 1].start:
            limit = max(aligned[position].start + 0.02, aligned[position + 1].start)
            aligned[position] = Word(
                aligned[position].text, aligned[position].start, limit
            )
    return aligned


def group_words(words: list[Word]) -> list[list[Word]]:
    """Group into 1-3 words, splitting groups of four as 2+2."""
    groups: list[list[Word]] = []
    index = 0
    while index < len(words):
        remaining = len(words) - index
        size = 2 if remaining == 4 else min(3, remaining)
        groups.append(words[index : index + size])
        index += size
    return groups


def split_hook_words(
    words: list[Word], hook_text: str
) -> tuple[list[Word], list[Word]]:
    """Separate the spoken opening hook from the words shown in captions.

    The hook is shown once at the top of the frame, so repeating its words in
    the bottom caption blocks would duplicate text and cover the footage.
    """
    hook_tokens = hook_text.split()
    if not hook_tokens or not words:
        return [], words
    if len(words) < len(hook_tokens):
        return [], words
    head = words[: len(hook_tokens)]
    expected = [_normalize_token(token) for token in hook_tokens]
    actual = [_normalize_token(word.text) for word in head]
    matches = sum(
        1
        for left, right in zip(expected, actual)
        if left == right or _token_similarity(left, right) >= 0.8
    )
    if matches < len(hook_tokens):
        return [], words
    return head, words[len(hook_tokens) :]


def _ass_time(seconds: float) -> str:
    centiseconds = max(0, round(seconds * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, hundredths = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{hundredths:02d}"


def _escape_ass(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def _ass_text(words: list[Word], highlight_index: int | None = None) -> str:
    parts: list[str] = []
    for index, word in enumerate(words):
        text = _escape_ass(word.text)
        if index == highlight_index:
            # ASS uses BGR: this is yellow, followed by a reset to white.
            parts.append("{\\c&H0000FFFF&}" + text + "{\\c&H00FFFFFF&}")
        else:
            parts.append(text)
    return " ".join(parts)


def write_ass(
    words: list[Word],
    destination: Path,
    hook_text: str = "",
    hook_duration: float = 3.5,
) -> None:
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
            "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
            "MarginL, MarginR, MarginV, Encoding"
        ),
        (
            # Bottom-center captions sit above the Shorts UI safe area instead
            # of covering the middle of the footage.
            "Style: Caption,Arial,84,&H00FFFFFF,&H000000FF,&H00000000,"
            "&H96000000,-1,0,0,0,100,100,0,0,1,7,2,2,70,70,430,1"
        ),
        (
            # Clean white outlined hook at the top; no opaque banner box.
            "Style: Hook,Arial,66,&H00FFFFFF,&H000000FF,&H00000000,"
            "&H78000000,-1,0,0,0,100,100,0,0,1,6,2,8,80,80,200,1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    if hook_text.strip():
        hook_end = max(0.05, float(hook_duration))
        lines.append(
            f"Dialogue: 1,{_ass_time(0)},{_ass_time(hook_end)},Hook,,0,0,0,,"
            f"{_escape_ass(hook_text)}"
        )

    for group in group_words(words):
        for index, current_word in enumerate(group):
            start = current_word.start
            end = (
                group[index + 1].start
                if index + 1 < len(group)
                else group[-1].end
            )
            end = max(end, start + 0.05)
            lines.append(
                f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Caption,,0,0,0,,"
                f"{_ass_text(group, index)}"
            )
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _cached_words(video_path: Path, work_dir: Path, model_size: str) -> list[Word]:
    cache_path = work_dir / "transcription.json"
    cached = read_json(cache_path, {})
    if cached.get("model") == model_size and stamp_matches(video_path, cached.get("input")):
        words = [
            Word(str(item["text"]), float(item["start"]), float(item["end"]))
            for item in cached.get("words", [])
            if isinstance(item, dict)
        ]
        if words:
            print("      Using cached word timestamps.", flush=True)
            return words

    words = _transcribe_words(video_path, model_size)
    print(f"      Transcribed {len(words)} words with faster-whisper.", flush=True)
    write_json(
        cache_path,
        {
            "model": model_size,
            "input": file_stamp(video_path),
            "words": [asdict(word) for word in words],
        },
    )
    return words


def burn_captions(
    joined_path: Path,
    output_path: Path,
    work_dir: Path,
    model_size: str,
    hook_text: str = "",
    hook_duration: float | None = None,
    narration: str = "",
) -> None:
    narration_text = " ".join(narration.split())
    fallback_hook_duration = 3.5 if hook_duration is None else float(hook_duration)
    render_manifest_path = work_dir / "final_render.json"
    render_manifest = read_json(render_manifest_path, {})
    cache_valid = (
        render_manifest.get("style_version") == CAPTION_STYLE_VERSION
        and stamp_matches(joined_path, render_manifest.get("input"))
        and stamp_matches(output_path, render_manifest.get("output"))
        and render_manifest.get("model") == model_size
        and render_manifest.get("hook") == hook_text
        and render_manifest.get("hook_duration") == fallback_hook_duration
        and render_manifest.get("narration") == narration_text
    )
    if cache_valid:
        print(f"      Using cached final video: {output_path.name}", flush=True)
        return

    # Always leave a complete, playable base short behind before captioning so
    # an interrupted or failed caption pass never loses the final output.
    if joined_path.resolve() != output_path.resolve():
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(joined_path, output_path)
        print(f"      Saved uncaptioned base short: {output_path.name}", flush=True)

    asr_words = _cached_words(joined_path, work_dir, model_size)
    words = align_words(asr_words, narration_text) if narration_text else asr_words
    if narration_text:
        print(
            f"      Aligned {len(words)} narration words to "
            f"{len(asr_words)} transcribed words.",
            flush=True,
        )
    hook_words, caption_words = split_hook_words(words, hook_text)
    if hook_words:
        hook_end = max(0.05, hook_words[-1].end)
    else:
        hook_end = max(0.05, fallback_hook_duration)
    if hook_text.strip():
        print(
            f"      Hook ends at {hook_end:.2f}s; "
            f"{len(hook_words)} hook words hidden from captions.",
            flush=True,
        )
    ass_path = work_dir / "captions.ass"
    write_ass(caption_words, ass_path, hook_text, hook_end)
    print(
        f"      Burning {len(group_words(caption_words))} highlighted caption groups...",
        flush=True,
    )

    # Render to a temp file first so an interruption cannot corrupt short.mp4.
    temp_path = output_path.with_name(
        f"{output_path.stem}.rendering{output_path.suffix}"
    )
    temp_path.unlink(missing_ok=True)
    try:
        # A relative ASS filename avoids Windows drive-colon/backslash filter escaping.
        run_ffmpeg(
            [
                "-i",
                joined_path.name,
                "-vf",
                "subtitles=captions.ass",
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(temp_path.resolve()),
            ],
            cwd=work_dir,
        )
        temp_path.replace(output_path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise
    print(f"      Captioned final video saved: {output_path.name}", flush=True)
    write_json(
        render_manifest_path,
        {
            "style_version": CAPTION_STYLE_VERSION,
            "input": file_stamp(joined_path),
            "output": file_stamp(output_path),
            "model": model_size,
            "hook": hook_text,
            "hook_duration": fallback_hook_duration,
            "hook_end": round(hook_end, 3),
            "narration": narration_text,
        },
    )
