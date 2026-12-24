from __future__ import annotations

import asyncio
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cache_utils import file_stamp, read_json, stamp_matches, write_json


NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "stepfun-ai/step-5-preview"
RESEARCH_VERSION = 2
SCRIPT_PROMPT_VERSION = 13
MIN_NARRATION_WORDS = 100
MAX_NARRATION_WORDS = 130
NVIDIA_MODEL_FALLBACKS = ("qwen/qwen4-35b-a3b", "poolside/laguna-xs-2.1")
DEFAULT_MODEL_TIMEOUT = 120.0
NVIDIA_MODEL_TIMEOUTS = {
    "stepfun-ai/step-5-preview": 30.0,
    "qwen/qwen4-35b-a3b": 90.0,
    "poolside/laguna-xs-2.1": 60.0,
}
JSON_OBJECT_MODELS = {"poolside/laguna-xs-2.1"}
QWEN_MODEL_PREFIXES = ("qwen/",)
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
MAX_SOURCE_CHARACTERS = 8000
MAX_RESEARCH_CHARACTERS = 45000
MAX_RESEARCH_SOURCES = 6
WIKIPEDIA_ATTEMPTS = 5
WIKIPEDIA_PAUSE_SECONDS = 0.35


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    text: str


@dataclass(frozen=True)
class Research:
    topic: str
    sources: list[Source]


@dataclass(frozen=True)
class Hook:
    text: str
    score: float


@dataclass(frozen=True)
class Scene:
    narration: str
    keywords: list[str]

    @property
    def keyword(self) -> str:
        return self.keywords[0]


@dataclass(frozen=True)
class GeneratedScript:
    title: str
    alternative_titles: list[str]
    description: str
    hashtags: list[str]
    hooks: list[Hook]
    scenes: list[Scene]


def research_to_dict(research: Research) -> dict[str, Any]:
    return asdict(research)


def script_to_dict(script: GeneratedScript) -> dict[str, Any]:
    return asdict(script)


_RESEARCH_RULES: tuple[dict[str, Any], ...] = (
    {
        "signals": (
            {"atom", "atoms", "element", "elements", "molecule", "molecules", "matter"},
            {"star", "stars", "stellar", "supernova", "supernovae", "sun", "universe", "cosmos", "cosmic"},
        ),
        "titles": (
            "Stellar nucleosynthesis",
            "Abundance of the chemical elements",
            "Supernova nucleosynthesis",
            "Big Bang nucleosynthesis",
            "Nucleosynthesis",
        ),
        "context": (
            "nucleosynthesis", "star", "stellar", "supernova", "big bang", "hydrogen",
            "helium", "carbon", "oxygen", "iron", "universe", "neutron star", "heavy elements",
        ),
    },
    {
        "signals": (
            {"atom", "atoms", "element", "elements", "molecule", "molecules", "cell", "cells", "water"},
            {"body", "human", "humans", "you", "your", "people"},
        ),
        "titles": ("Composition of the human body", "Human body"),
        "context": (
            "human body", "oxygen", "carbon", "hydrogen", "nitrogen", "calcium",
            "phosphorus", "water", "atoms", "mass", "elements",
        ),
    },
)
_RESEARCH_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "from", "by", "as", "is", "are", "was", "were", "be", "been", "being", "it",
    "its", "this", "that", "these", "those", "into", "than", "then", "so", "such",
    "can", "could", "may", "might", "will", "would", "should", "you", "your",
    "we", "our", "they", "their", "he", "she", "his", "her", "i", "my", "me",
}


def _wikipedia_get(params: dict[str, Any]) -> dict[str, Any]:
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError(
            "The requests package is missing. Run: python -m pip install -r requirements.txt"
        ) from exc

    headers = {"User-Agent": "ViralShotAI/2.0 (Windows CLI; Wikipedia research)"}
    last_error = "Wikipedia request failed"
    for attempt in range(WIKIPEDIA_ATTEMPTS):
        try:
            response = requests.get(
                WIKIPEDIA_API_URL,
                params=params,
                headers=headers,
                timeout=(15, 45),
            )
        except requests.RequestException as exc:
            last_error = f"Wikipedia network error: {type(exc).__name__}"
            if attempt + 1 < WIKIPEDIA_ATTEMPTS:
                time.sleep(min(8.0, 1.2 * (attempt + 1)))
                continue
            raise RuntimeError(last_error) from exc

        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError as exc:
                last_error = "Wikipedia returned invalid JSON"
                if attempt + 1 < WIKIPEDIA_ATTEMPTS:
                    time.sleep(min(8.0, 1.2 * (attempt + 1)))
                    continue
                raise RuntimeError(last_error) from exc
            if not isinstance(payload, dict):
                raise RuntimeError("Wikipedia returned an unexpected response")
            if isinstance(payload.get("error"), dict):
                code = str(payload["error"].get("code") or "unknown")
                raise RuntimeError(f"Wikipedia API error: {code}")
            return payload

        if response.status_code in (429, 500, 502, 503, 504):
            last_error = f"Wikipedia returned HTTP {response.status_code}"
            if attempt + 1 < WIKIPEDIA_ATTEMPTS:
                retry_after = response.headers.get("Retry-After")
                try:
                    wait = float(retry_after) if retry_after else 0.0
                except ValueError:
                    wait = 0.0
                wait = min(max(wait, 1.5 * (attempt + 1)), 20.0)
                time.sleep(wait)
                continue
            raise RuntimeError(last_error)

        raise RuntimeError(f"Wikipedia returned HTTP {response.status_code}")

    raise RuntimeError(last_error)


def _research_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in re.findall(r"[a-z]+", text.casefold()):
        if raw in _RESEARCH_STOPWORDS or len(raw) < 2:
            continue
        if len(raw) > 4 and raw.endswith("ies"):
            raw = raw[:-3] + "y"
        elif (
            len(raw) > 3
            and raw.endswith("s")
            and not raw.endswith(("ss", "us", "is"))
        ):
            raw = raw[:-1]
        if raw not in tokens:
            tokens.append(raw)
    return tokens


def _truncate_text(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    floor = int(limit * 0.78)
    for marker in ("\n\n", ". ", ".\n", "\n"):
        position = cut.rfind(marker, floor)
        if position > 0:
            end = position + 1 if marker == ". " else position
            return cut[:end].rstrip()
    return cut.rstrip()


def _source_excerpt(text: str, context: str, limit: int) -> str:
    """Keep the lead plus the sections most relevant to the topic and its concept expansion."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    parts = re.split(r"(?m)^== ([^=\n]+?) ==\s*$", text)
    if len(parts) < 3:
        return _truncate_text(text, limit)
    intro = parts[0].strip()
    blocks: list[tuple[str, str]] = []
    for index in range(1, len(parts), 2):
        heading = parts[index].strip()
        body = parts[index + 1].strip() if index + 1 < len(parts) else ""
        if body:
            blocks.append((heading, f"== {heading} ==\n{body}"))
    if not blocks:
        return _truncate_text(text, limit)
    if len(intro) >= limit - 300:
        return _truncate_text(intro, limit)

    context_tokens = _research_tokens(context)
    context_phrases = [
        re.sub(r"\s+", " ", phrase.strip().casefold())
        for phrase in context.split(",")
        if phrase.strip()
    ]
    ignored_headings = {
        "see also", "references", "external links", "further reading", "notes",
        "citations", "bibliography", "sources", "footnotes",
    }

    def block_score(block: tuple[str, str]) -> float:
        heading, content = block
        heading_low = heading.casefold()
        if any(term in heading_low for term in ignored_headings):
            return -10.0
        low = content.casefold()
        heading_hits = sum(5.0 for token in context_tokens if token in heading_low)
        phrase_bonus = sum(
            6.0
            for phrase in context_phrases
            if " " in phrase and phrase in heading_low
        )
        body_hits = sum(min(3, low.count(token)) for token in context_tokens)
        return float(heading_hits + phrase_bonus + body_hits)

    budget = limit - len(intro)
    # Do not let one huge section crowd every other relevant section out of the excerpt.
    block_cap = max(900, int(budget * 0.72))
    selected: dict[int, str] = {}
    used = 0
    scored = sorted(
        ((block_score(block), index, block) for index, block in enumerate(blocks)),
        key=lambda item: (-item[0], item[1]),
    )
    for score, index, (_, block) in scored:
        if score <= 0:
            continue
        available = min(budget - used - 2, block_cap)
        if available < 400:
            continue
        if len(block) <= available:
            selected[index] = block
            used += len(block) + 2
        elif available >= 900:
            piece = _truncate_text(block, available)
            if len(piece) >= 400:
                selected[index] = piece
                used += len(piece) + 2
    if used < budget * 0.55:
        for index, (_, block) in enumerate(blocks):
            if index in selected:
                continue
            available = min(budget - used - 2, block_cap)
            if available < 400:
                break
            if len(block) <= available:
                selected[index] = block
                used += len(block) + 2
            else:
                piece = _truncate_text(block, available)
                if len(piece) >= 400:
                    selected[index] = piece
                    used += len(piece) + 2
                break
    pieces = [intro, *(selected[index] for index in sorted(selected))]
    return "\n\n".join(pieces)[:limit].strip()


def _research_plan(topic: str) -> tuple[list[str], str]:
    tokens = set(re.findall(r"[a-z]+", topic.casefold()))
    titles: list[str] = []
    contexts: list[str] = []
    for rule in _RESEARCH_RULES:
        if all(tokens & signal for signal in rule["signals"]):
            for title in rule["titles"]:
                if title not in titles:
                    titles.append(title)
            for term in rule["context"]:
                if term not in contexts:
                    contexts.append(term)
    context = ", ".join([topic, *contexts])
    return titles, context


def _wikipedia_search_titles(query: str, limit: int = 6) -> list[str]:
    search = _wikipedia_get(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "utf8": 1,
            "srlimit": limit,
        }
    )
    results = search.get("query", {}).get("search", [])
    if not isinstance(results, list):
        return []
    titles: list[str] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        title = item.get("title")
        if isinstance(title, str) and title.strip() and title.strip() not in titles:
            titles.append(title.strip())
    return titles


def fetch_research(topic: str, cache_path: Path) -> Research:
    cached = read_json(cache_path)
    if (
        isinstance(cached, dict)
        and cached.get("version") == RESEARCH_VERSION
        and cached.get("topic", "").casefold() == topic.casefold()
    ):
        raw_sources = cached.get("sources")
        if isinstance(raw_sources, list):
            sources = [
                Source(str(item["title"]), str(item["url"]), str(item["text"]))
                for item in raw_sources
                if isinstance(item, dict)
                and item.get("title")
                and item.get("url")
                and str(item.get("text", "")).strip()
            ]
            if sources:
                print("      Using cached Wikipedia research.", flush=True)
                return Research(topic, sources)

    print("      Researching Wikipedia sources...", flush=True)
    preferred_titles, context = _research_plan(topic)
    candidate_titles = list(preferred_titles)
    if len(candidate_titles) < 4:
        search_queries = [topic]
        core = re.sub(r"^(?:the|a|an)\s+", "", topic.strip(), flags=re.IGNORECASE)
        core = core.strip(" ?!.")
        if core and core.casefold() != topic.casefold():
            search_queries.append(core)
        for query in search_queries:
            try:
                found = _wikipedia_search_titles(query)
            except RuntimeError as exc:
                print(f"      Wikipedia search failed ({exc}); continuing.", flush=True)
                continue
            for title in found:
                if title not in candidate_titles:
                    candidate_titles.append(title)
            if len(candidate_titles) >= 6:
                break
        if not candidate_titles:
            raise RuntimeError(f"No Wikipedia source text found for '{topic}'.")

    sources: list[Source] = []
    seen_titles: set[str] = set()
    total_characters = 0
    for index, title in enumerate(candidate_titles):
        if len(sources) >= MAX_RESEARCH_SOURCES:
            break
        remaining = MAX_RESEARCH_CHARACTERS - total_characters
        if remaining < 1200:
            break
        if index > 0:
            time.sleep(WIKIPEDIA_PAUSE_SECONDS)
        try:
            pages_payload = _wikipedia_get(
                {
                    "action": "query",
                    "prop": "extracts|info",
                    "explaintext": 1,
                    "inprop": "url",
                    "titles": title,
                    "format": "json",
                    "utf8": 1,
                    "redirects": 1,
                }
            )
        except RuntimeError as exc:
            print(f"      Skipped '{title}' ({exc}).", flush=True)
            continue
        pages = pages_payload.get("query", {}).get("pages", {})
        if not isinstance(pages, dict):
            continue
        for page in pages.values():
            if not isinstance(page, dict) or page.get("missing") is not None:
                continue
            resolved_title = str(page.get("title", "")).strip()
            raw_text = re.sub(r"\n{3,}", "\n\n", str(page.get("extract", ""))).strip()
            if not resolved_title or not raw_text or resolved_title.casefold() in seen_titles:
                continue
            url = str(page.get("fullurl") or "").strip()
            if not url:
                url = f"https://en.wikipedia.org/wiki/{quote(resolved_title.replace(' ', '_'))}"
            limit = min(MAX_SOURCE_CHARACTERS, remaining)
            # Keep the whole short article (e.g. body composition) and trim long ones by section.
            excerpt = raw_text if len(raw_text) <= limit else _source_excerpt(raw_text, context, limit)
            if not excerpt:
                continue
            seen_titles.add(resolved_title.casefold())
            sources.append(Source(resolved_title, url, excerpt))
            total_characters += len(excerpt)
            print(f"      Source: {resolved_title} ({len(excerpt):,} chars)", flush=True)
            break

    if not sources:
        raise RuntimeError(f"No Wikipedia source text found for '{topic}'.")

    research = Research(topic, sources)
    write_json(
        cache_path,
        {"version": RESEARCH_VERSION, **research_to_dict(research)},
    )
    return research


def _research_text(research: Research) -> str:
    return "\n\n".join(
        f"SOURCE: {source.title}\nURL: {source.url}\n{source.text}"
        for source in research.sources
    )


def _script_prompt(topic: str, clips: int, research: Research) -> list[dict[str, str]]:
    words_per_scene = max(16, round(116 / clips))
    return [
        {
            "role": "system",
            "content": (
                "You write accurate, high-retention YouTube Shorts scripts using only supplied "
                "research. Work efficiently and keep reasoning brief. Return only one valid "
                "JSON object in your final content, with no markdown or commentary."
            ),
        },
        {
            "role": "user",
            "content": f"""Create a high-retention YouTube Short that explains this topic:
{topic}

WIKIPEDIA SOURCE TEXT:
{_research_text(research)}

Return strict JSON with exactly this shape:
{{
  "title": "catchy factual title",
  "alternative_titles": ["alternative 1", "alternative 2", "alternative 3"],
  "description": "short engaging factual description",
  "hashtags": ["#tag1", "#tag2", "#tag3", "#tag4", "#tag5"],
  "hooks": [
    {{"text": "Why does ...?", "score": 95}},
    {{"text": "What ...?", "score": 90}},
    {{"text": "You ...", "score": 87}},
    {{"text": "How ...?", "score": 84}},
    {{"text": "Your ...", "score": 80}}
  ],
  "scenes": [
    {{"narration": "short spoken sentences", "keywords": ["footage keyword", "backup footage", "third backup"]}}
  ]
}}

Requirements:
- Use only facts explicitly stated in the Wikipedia source text. Do not add outside facts, dates, or numbers. Do not mention Wikipedia or the sources.
- Never overstate or oversimplify a fact. Keep caveats that matter: say "most" instead of "all" when the source does, and if different parts of the topic have different origins, say which is which. Titles, hooks, and narration must all be accurate. When you state a number of items, name them all correctly; if only some share an origin or trait, say which ones. Avoid vague quantifiers and absolute words like "almost everything", "nothing heavier", or "only" when the source names exceptions or specifics. Never add sweeping exclusivity phrases such as "and only that", "nothing else", or "that's it" unless the source states them. Use only numbers, timescales, and sizes stated in the source text; convert scientific notation carefully (for example, 7×10^27 means 7 followed by 27 zeros, never "seven trillion"), and never guess how long something took. Every hook must be literally true on its own; never invent, round, or exaggerate a statistic.
- Treat the topic as the video's central claim or question. Every scene must directly explain, escalate, or pay off that topic. Ignore tangential material (such as biographies of scientists, publication years, history-of-science asides, definitions, table trivia, or unrelated sections of a source), even if it appears in the research.
- Exactly 3 alternative titles and exactly 5 hashtags.
- Exactly 5 distinct candidate hooks, each scored 0-100 and sorted highest score first. Every hook must be at most 10 words.
- Every hook MUST use exactly one of these two formats:
  (1) A curiosity question starting with What, Why, How, Which, Who, Where, or When and ending with "?".
  (2) A direct statement starting with exactly "You ", "Your ", or "Imagine you ".
  Do not start a hook with any other word. Never write hooks like "Imagine crossing...", "Did you know...", "Here's why...", "Scientists...", "Black holes...", or a greeting.
- The highest-scoring hook (hooks[0]) MUST be an open-ended curiosity question in format (1). The other hooks must also be curiosity questions or direct "You/Your/Imagine you" statements. Score the clearest, most personal, truthful open loop highest. The top hook should point directly at the topic's central mystery or payoff, not at a side detail. Hooks must sound natural and punchy out loud; avoid stiff or bookish phrasing.
- Every hook must work as the opening line of scene 1, with the rest of scene 1 reading naturally after it.
- Keep every hook truthful and understated, with no clickbait, exaggeration, or false claims.
- Never open with a greeting. Do not answer the hook immediately: create an information gap that pays off near the end.
- Exactly {clips} scenes using this story engine:
  - Scene 1: the exact hook plus a concrete, personal stake or surprising fact that deepens the mystery. Never start with a definition or generic context.
  - Middle scenes: escalate with specific sourced facts, numbers, or cause-and-effect. Each scene should end on a line that pulls the viewer forward.
  - Final scene: deliver the payoff that resolves the opening question, then end with a complete, natural-sounding loop-ready sentence that echoes the opening hook (never awkward shorthand).
- Scene 1 narration must begin with the exact text of the highest-scoring hook (hooks[0]).
- Spoken style: direct second person, natural conversational English, punchy 5-12 word sentences, vivid concrete images. No filler or clichés such as "here's the twist", "but wait", "mind-blowing", "you won't believe", or "in conclusion". Prefer 2-4 specific sourced facts over many vague statements, and use a striking sourced number or scale when one is available (written the way a narrator would say it). About {words_per_scene} words per scene.
- Narration MUST total 100-130 words and take roughly 35-45 seconds to speak. Cut extra ideas rather than exceeding 130 words. Aim for about {words_per_scene} words per scene, and count the words before answering.
- Every scene needs 2-3 distinct, literal, filmable English stock-footage search phrases, each 2-3 words, ordered the way the narration unfolds. Each keyword becomes its own background shot, so every keyword in a scene must show a different real subject or story beat—never synonyms or variations of one generic space shot.
- Map keywords to the narration's concrete subjects. If the narration mentions the human body, a person, cells, or bones, include a literal human/body visual such as "human body scan", "human silhouette galaxy", "human cells", or "human skeleton". If it mentions the Big Bang, include "big bang". If it mentions stars forming or burning, include "star formation nebula", "sun surface", "sun plasma", or "solar surface". If it mentions a stellar explosion, collapsing star, or shock wave, include "supernova explosion" or "shockwave explosion". If it mentions planets or Earth, include "earth from space". If it mentions atoms or elements, include "atom model"; never write element names.
- Do not use generic space filler such as "deep space nebula", "nebula deep space", "space nebula", "cosmic dust clouds", "star field night", or "night sky stars" unless the narration specifically talks about that literal thing. Generic nebula shots make the video feel unrelated to the narration.
- Footage keywords must be plain, everyday visual nouns, not scientific jargon or abstract multi-concept descriptions. No element names (such as hydrogen, oxygen, carbon, or iron), no abbreviations, no single-letter words, and no abstract processes (such as fusion or nucleosynthesis). Good: "human body scan", "human silhouette galaxy", "atom model", "big bang", "star formation nebula", "sun surface", "sun plasma", "solar surface", "supernova explosion", "shockwave explosion", "supernova remnant", "earth from space", "human cells", "human skeleton". Bad: "glowing hydrogen gas", "star core fusion", "starry night sky", "deep space nebula", "cosmic dust clouds", "curved spacetime", "cosmic web", "spiraling light beams", "scientist explaining".
- Never use keywords centered on text, writing, or teaching props: no "chalkboard", "blackboard", "whiteboard", "paper", "document", "diagram", "chart", "graph", "presentation", "slide", "text", "words", "book", or "classroom". Stock sites return flat, off-topic school clips for those.
- Every keyword must describe something a camera could film as a full-screen cinematic shot with visible motion, light, scale, or texture. Avoid blank backgrounds, tiny floating objects, slides, mockups, and green screens.
- At least one keyword in scene 1 must clearly show the video's subject or the viewer's personal stake, and keywords must be distinct across all scenes.
- Output raw JSON only in the final content; do not use markdown fences.""",
        },
    ]


_KEYWORD_STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "with",
    "from",
    "by",
}
_GENERIC_FOOTAGE_REQUIREMENTS = {
    "deep space nebula": ("nebula",),
    "nebula deep space": ("nebula",),
    "space nebula": ("nebula",),
    "cosmic dust clouds": ("dust", "cloud"),
    "dust clouds space": ("dust", "cloud"),
    "star field night": ("star field", "night sky"),
    "night sky stars": ("night sky",),
    "night sky silhouette": ("night sky",),
}


def _normalize_keyword(raw_keyword: str) -> str:
    """Convert a model keyword into a clean 2-3 word Pixabay phrase."""
    cleaned = re.sub(r"['’]s\b", "", raw_keyword, flags=re.IGNORECASE)
    cleaned = re.sub(r"['’]", "", cleaned)
    cleaned = re.sub(r"[-_/–—]+", " ", cleaned)
    words = re.findall(r"[A-Za-z]+", cleaned)
    words = [word for word in words if word.casefold() not in _KEYWORD_STOPWORDS]
    if len(words) > 3:
        words = words[:3]
    return " ".join(words)


def _strip_markdown_fences(content: str) -> str:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _validate_script(data: Any, clips: int) -> GeneratedScript:
    if not isinstance(data, dict):
        raise ValueError("the top-level JSON value must be an object")

    title = data.get("title")
    description = data.get("description")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description must be a non-empty string")

    alternatives = data.get("alternative_titles")
    if not isinstance(alternatives, list) or len(alternatives) != 3:
        raise ValueError("alternative_titles must contain exactly 3 items")
    if any(not isinstance(item, str) or not item.strip() for item in alternatives):
        raise ValueError("every alternative title must be a non-empty string")

    raw_hashtags = data.get("hashtags")
    if not isinstance(raw_hashtags, list) or len(raw_hashtags) != 5:
        raise ValueError("hashtags must contain exactly 5 items")
    if any(not isinstance(tag, str) or not tag.strip() for tag in raw_hashtags):
        raise ValueError("every hashtag must be a non-empty string")
    hashtags = []
    for raw_tag in raw_hashtags:
        tag = raw_tag.strip()
        tag = tag if tag.startswith("#") else f"#{tag}"
        if re.search(r"\s", tag):
            raise ValueError("hashtags cannot contain spaces")
        hashtags.append(tag)

    raw_hooks = data.get("hooks")
    if not isinstance(raw_hooks, list) or len(raw_hooks) != 5:
        raise ValueError("hooks must contain exactly 5 items")
    hooks: list[Hook] = []
    for index, raw_hook in enumerate(raw_hooks, start=1):
        if not isinstance(raw_hook, dict):
            raise ValueError(f"hook {index} must be an object")
        text = raw_hook.get("text")
        score = raw_hook.get("score")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"hook {index} text must be a non-empty string")
        text = " ".join(text.split())
        if len(text.split()) > 10:
            raise ValueError(f"hook {index} exceeds 10 words")
        if re.match(r"^(hi|hello|hey)\b", text, flags=re.IGNORECASE):
            raise ValueError(f"hook {index} cannot be a greeting")
        is_curiosity_question = bool(
            re.match(r"^(what|why|how|which|who|where|when)\b", text, re.IGNORECASE)
            and text.endswith("?")
        )
        is_you_statement = bool(
            re.match(r"^(you|your|imagine you)\b", text, re.IGNORECASE)
        )
        if not (is_curiosity_question or is_you_statement):
            raise ValueError(
                f"hook {index} must be an open curiosity question or a direct you statement"
            )
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"hook {index} score must be a number")
        if not math.isfinite(float(score)) or not 0 <= float(score) <= 100:
            raise ValueError(f"hook {index} score must be between 0 and 100")
        hooks.append(Hook(text, float(score)))
    if len({hook.text.casefold() for hook in hooks}) != 5:
        raise ValueError("all candidate hooks must be distinct")
    hooks.sort(key=lambda hook: hook.score, reverse=True)
    if not re.match(
        r"^(what|why|how|which|who|where|when)\b", hooks[0].text, re.IGNORECASE
    ) or not hooks[0].text.endswith("?"):
        raise ValueError("the highest-scoring hook must be an open curiosity question")

    raw_scenes = data.get("scenes")
    if not isinstance(raw_scenes, list) or len(raw_scenes) != clips:
        raise ValueError(f"scenes must contain exactly {clips} items")
    scenes: list[Scene] = []
    used_keywords: set[str] = set()
    for index, raw_scene in enumerate(raw_scenes, start=1):
        if not isinstance(raw_scene, dict):
            raise ValueError(f"scene {index} must be an object")
        narration = raw_scene.get("narration")
        raw_keywords = raw_scene.get("keywords")
        if not isinstance(narration, str) or not narration.strip():
            raise ValueError(f"scene {index} narration must be a non-empty string")
        if not isinstance(raw_keywords, list) or not 2 <= len(raw_keywords) <= 3:
            raise ValueError(f"scene {index} needs 2-3 footage keywords")
        keywords: list[str] = []
        for raw_keyword in raw_keywords:
            if not isinstance(raw_keyword, str):
                raise ValueError(f"scene {index} keywords must be strings")
            keyword = _normalize_keyword(raw_keyword)
            if not re.fullmatch(r"[A-Za-z]+(?: [A-Za-z]+){1,2}", keyword):
                raise ValueError(f"scene {index} keywords must contain 2-3 English words")
            normalized = keyword.casefold()
            required_terms = _GENERIC_FOOTAGE_REQUIREMENTS.get(normalized)
            if required_terms and not any(
                term in narration.casefold() for term in required_terms
            ):
                raise ValueError(
                    f"scene {index} keyword '{keyword}' is generic space filler; "
                    "choose a visual that matches this scene's narration"
                )
            if normalized in used_keywords:
                raise ValueError("footage keywords must be distinct across the script")
            used_keywords.add(normalized)
            keywords.append(keyword)
        scenes.append(Scene(" ".join(narration.split()), keywords))

    total_words = sum(len(scene.narration.split()) for scene in scenes)
    if not MIN_NARRATION_WORDS <= total_words <= MAX_NARRATION_WORDS:
        raise ValueError(
            f"total narration must be {MIN_NARRATION_WORDS}-{MAX_NARRATION_WORDS} "
            f"words, got {total_words}"
        )

    best_hook = hooks[0].text
    if not scenes[0].narration.casefold().startswith(best_hook.casefold()):
        raise ValueError("scene 1 narration must open with the highest-scoring hook")

    return GeneratedScript(
        title.strip(),
        [item.strip() for item in alternatives],
        description.strip(),
        hashtags,
        hooks,
        scenes,
    )


def _parse_script(content: str, clips: int) -> GeneratedScript:
    cleaned = _strip_markdown_fences(content)
    try:
        data: Any = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start < 0:
            raise
        try:
            # Ignore harmless trailing characters some models add after the object.
            data, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        except json.JSONDecodeError:
            end = cleaned.rfind("}")
            if end <= start:
                raise
            data = json.loads(cleaned[start : end + 1])
    return _validate_script(data, clips)


def script_from_dict(data: Any, clips: int) -> GeneratedScript:
    return _validate_script(data, clips)


def variant_scenes(script: GeneratedScript, variant_index: int) -> tuple[Hook, list[Scene]]:
    selected = script.hooks[variant_index]
    best = script.hooks[0]
    first = script.scenes[0]
    suffix = first.narration[len(best.text) :]
    narration = first.narration if variant_index == 0 else selected.text + suffix
    scenes = [replace(first, narration=narration), *script.scenes[1:]]
    return selected, scenes


def _is_authorization_failure(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) != 403:
        return False
    body = getattr(exc, "body", None)
    if isinstance(body, dict) and "authorization failed" in str(body.get("detail", "")).lower():
        return True
    response = getattr(exc, "response", None)
    try:
        payload = response.json() if response is not None else {}
    except (ValueError, AttributeError):
        payload = {}
    return isinstance(payload, dict) and "authorization failed" in str(
        payload.get("detail", "")
    ).lower()


def generate_script(
    topic: str, clips: int, api_key: str, research: Research, cache_path: Path
) -> GeneratedScript:
    cached = read_json(cache_path)
    if (
        isinstance(cached, dict)
        and cached.get("version") == SCRIPT_PROMPT_VERSION
        and str(cached.get("topic", "")).casefold() == topic.casefold()
        and cached.get("clips") == clips
    ):
        try:
            script = script_from_dict(cached.get("script"), clips)
            print("      Using cached NVIDIA script.", flush=True)
            return script
        except (TypeError, ValueError):
            pass

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError(
            "The openai package is missing. Run: python -m pip install -r requirements.txt"
        ) from exc

    client = OpenAI(
        api_key=api_key.strip(),
        base_url=NVIDIA_BASE_URL,
        timeout=DEFAULT_MODEL_TIMEOUT,
        max_retries=0,
    )
    configured_model = os.environ.get("NVIDIA_MODEL", "").strip() or DEFAULT_NVIDIA_MODEL
    models = list(dict.fromkeys((configured_model, *NVIDIA_MODEL_FALLBACKS)))
    prompt = _script_prompt(topic, clips, research)
    errors: list[str] = []

    for model_index, model in enumerate(models):
        print(f"      Using NVIDIA model: {model}", flush=True)
        timeout = NVIDIA_MODEL_TIMEOUTS.get(model, DEFAULT_MODEL_TIMEOUT)
        model_client = (
            client.with_options(timeout=timeout) if hasattr(client, "with_options") else client
        )
        messages = list(prompt)
        has_next_model = model_index < len(models) - 1

        for attempt in range(2):
            request: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 6144 if attempt == 0 else 10240,
            }
            if model in JSON_OBJECT_MODELS:
                request["response_format"] = {"type": "json_object"}
            if model.casefold().startswith(QWEN_MODEL_PREFIXES):
                # Skip hidden reasoning tokens: much faster and avoids gateway timeouts.
                request["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }
            try:
                completion = model_client.chat.completions.create(**request)
                choice = completion.choices[0]
                # Only final content is parsed; reasoning_content is deliberately ignored.
                content = choice.message.content or ""
                finish_reason = choice.finish_reason
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code == 401 or _is_authorization_failure(exc):
                    raise RuntimeError(
                        "NVIDIA authorization failed. Generate a new NVIDIA_API_KEY "
                        "from NVIDIA Build with inference access, then set it in this terminal."
                    ) from exc
                if status_code in (403, 404, 410):
                    reason = f"returned HTTP {status_code}"
                elif status_code is not None:
                    reason = f"failed with HTTP {status_code}"
                else:
                    reason = f"request failed ({type(exc).__name__})"
                errors.append(f"{model}: {reason}")
                if has_next_model:
                    print(f"      {model} {reason}; trying the next model...", flush=True)
                    break
                raise RuntimeError(
                    f"NVIDIA API request failed for {model}: {reason}. "
                    "Check the API key and configured model access."
                ) from exc

            if not content.strip():
                reason = (
                    "returned no final JSON (reasoning used the token budget)"
                    if finish_reason == "length"
                    else f"returned empty content (finish reason: {finish_reason})"
                )
                errors.append(f"{model}: {reason}")
                if has_next_model:
                    print(f"      {model} {reason}; trying the next model...", flush=True)
                    break
                raise RuntimeError(f"{model} {reason}.")

            try:
                script = _parse_script(content, clips)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append(f"{model}: invalid script JSON ({exc})")
                if attempt == 0:
                    print(f"      Invalid JSON ({exc}); retrying once...", flush=True)
                    messages = [
                        *messages,
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": (
                                f"That response was invalid: {exc}. Return corrected raw JSON only, "
                                f"using only the supplied research and exactly {clips} scenes."
                            ),
                        },
                    ]
                    continue
                if has_next_model:
                    print(
                        f"      {model} returned an invalid script after one retry ({exc}); "
                        "trying the next model...",
                        flush=True,
                    )
                    break
                raise RuntimeError(
                    f"NVIDIA returned invalid script JSON after retries: {exc}"
                ) from exc

            write_json(
                cache_path,
                {
                    "version": SCRIPT_PROMPT_VERSION,
                    "topic": topic,
                    "clips": clips,
                    "script": script_to_dict(script),
                },
            )
            return script

    raise RuntimeError(
        "NVIDIA script generation failed for every model: " + "; ".join(errors)
    )


def _trim_voice_silence(source: Path, destination: Path) -> None:
    from media import run_ffmpeg

    silence_filter = (
        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,"
        "silenceremove=stop_periods=-1:stop_duration=0.65:stop_threshold=-50dB:"
        "stop_silence=0.18,areverse,"
        "silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.05,areverse"
    )
    run_ffmpeg(
        [
            "-i",
            str(source),
            "-af",
            silence_filter,
            "-c:a",
            "libmp3lame",
            "-q:a",
            "2",
            str(destination),
        ]
    )


def generate_voiceovers(scenes: list[Scene], voice: str, work_dir: Path) -> list[Path]:
    try:
        import edge_tts
    except ImportError as exc:
        raise RuntimeError(
            "The edge-tts package is missing. Run: python -m pip install -r requirements.txt"
        ) from exc

    paths = [work_dir / f"voice_{index:02d}.mp3" for index in range(1, len(scenes) + 1)]

    async def create_all() -> None:
        for index, (scene, path) in enumerate(zip(scenes, paths), start=1):
            raw_path = work_dir / f"voice_{index:02d}_raw.mp3"
            manifest_path = work_dir / f"voice_{index:02d}.json"
            manifest = read_json(manifest_path, {})
            cache_valid = (
                manifest.get("narration") == scene.narration
                and manifest.get("voice") == voice
                and stamp_matches(path, manifest.get("output"))
            )
            if cache_valid:
                print(f"      Voiceover {index}/{len(scenes)} (cached).", flush=True)
                continue

            print(f"      Voiceover {index}/{len(scenes)}...", flush=True)
            try:
                await edge_tts.Communicate(scene.narration, voice).save(str(raw_path))
            except Exception as exc:
                raw_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"edge-tts failed for scene {index}. Check the voice and connection: {exc}"
                ) from exc
            if not raw_path.exists() or raw_path.stat().st_size == 0:
                raise RuntimeError(f"edge-tts created an empty file for scene {index}")
            _trim_voice_silence(raw_path, path)
            raw_path.unlink(missing_ok=True)
            write_json(
                manifest_path,
                {
                    "narration": scene.narration,
                    "voice": voice,
                    "output": file_stamp(path),
                },
            )

    asyncio.run(create_all())
    return paths
