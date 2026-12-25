# Viral Shot AI Generator

Create researched **1080x1920 YouTube Shorts (under 60 seconds)** on Windows. The CLI combines curated Wikipedia research, an NVIDIA model (Poolside Laguna by default), Edge TTS, relevance-gated Pixabay footage with three literal shots per scene, bundled background music/SFX, and highlighted faster-whisper captions.

Every video opens with a scored curiosity question spoken as the first line and shown as clean white outlined text at the top of the frame for exactly as long as the hook is spoken. Captions sit in the bottom safe area so they do not cover the middle of the footage. The edit keeps momentum with ducked music, transition whooshes, earlier first cuts, and a softer impact on the final reveal, and it rejects weak footage matches in favor of strongly relevant clips.

## Setup on Windows

1. Install **Python 3.10+** and a full FFmpeg build with libx264 and libass/subtitles support. `ffmpeg.exe` and `ffprobe.exe` must be on `PATH`:

   ```powershell
   winget install Gyan.FFmpeg
   ```

   Reopen the terminal, then check `ffmpeg -version` and `ffprobe -version`.

2. Install packages in a virtual environment:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   `faster-whisper` is pinned to 1.2.1 and `av<19` is required because PyAV 19 is incompatible with that release.

3. Set keys in the current PowerShell session. They are never printed or written to cache files:

   ```powershell
   $env:NVIDIA_API_KEY = "your_nvidia_key"
   $env:PIXABAY_API_KEY = "your_pixabay_key"
   ```

   `NVIDIA_MODEL` defaults to `poolside/laguna-xs-2.1`. With the default configuration only Poolside is called; the fallback list is `("poolside/laguna-xs-2.1",)`. Poolside requests are streamed with JSON-object mode and a 120-second timeout, so the timeout applies between chunks instead of to the whole generation. If you explicitly set another model (for example `qwen/qwen4-35b-a3b`), the CLI tries it first and then falls back to Poolside. Qwen runs with hidden reasoning disabled and a 300-second timeout, but is no longer a default fallback because it has been unreliable on the gateway. Only final message content is parsed, never `reasoning_content`. Authorization failures stop with a clear error.

   Invalid script JSON gets up to 3 compact repair calls at low temperature. Repairs do not re-send the full research dump: they preserve the existing facts, include the validation error, guidance, and per-scene word counts, and add a short excerpt from the top 2 sources as a fact bank for expanding short scripts. Common model quirks are also handled deterministically before retrying: markdown fences, trailing characters, 4-word keywords, misspelled scene keys such as `"narcription"`/`"narific"`, and repeated, banned, generic, or abstract footage keywords such as `"galaxy comparison"`, `"energy conversion"`, `"fusion process"`, `"electromagnetic spectrum"`, `"quasar image"`, `"c quasar"`, or `"black hole feeding"` (dropped and refilled from keyword-specific repairs and narration-aware concrete visual pools).

## Usage

```powershell
python make_short.py --topic "black holes" --clips 4
```

Options:

- `--clips 3-6` — scenes per video; default `4`.
- `--voice` — Edge TTS voice; default `en-US-AndrewNeural`.
- `--variants 1-5` — versions using different ranked hooks; default `1`.
- `--whisper-model` — caption model; default `base` (`small` is slower but more accurate). If captioning with the requested model fails, the run retries once with `tiny`.

Example:

```powershell
python make_short.py --topic "black holes" --clips 4 --variants 3
```

For one variant, outputs are:

```text
output/black_holes/short.mp4
output/black_holes/metadata.json
output/black_holes/post.txt
output/black_holes/thumbnail.jpg
output/black_holes/thumbnail_youtube.jpg
output/black_holes/sources.txt
```

Multiple variants use separate files such as `short_01.mp4`, `metadata_01.json`, `post_01.txt`, `thumbnail_01.jpg`, `thumbnail_01_youtube.jpg`, and `sources_01.txt`. Metadata includes alternative titles, the description, the upload-ready description with hashtags, all scored hooks, the selected hook, the thumbnail text, both thumbnail filenames (`thumbnail`, `thumbnail_youtube`), and the variant number. `post.txt` is a copy-paste upload pack containing the title, alternative titles, description, hashtags, combined upload description, and thumbnail text. If Wikipedia has no usable source text, generation stops.

Each clip gets two JPEG thumbnails from the clean uncaptioned video frame around 1.5 seconds, with the selected hook wrapped in large bold yellow text inside a semi-transparent dark box:

- `thumbnail.jpg` — **1080x1920 vertical** cover for Shorts/TikTok/Reels.
- `thumbnail_youtube.jpg` — **1280x720 (16:9)** thumbnail for YouTube Studio.

Thumbnail rendering is cached by style version, source video, duration, and hook text; if one thumbnail fails, the run prints a warning and still finishes the video and metadata with the failed field set to `null`.

Research (v3) expands statement-style topics into relevant Wikipedia concepts instead of searching only the literal sentence, using curated research rules and domain hints, cleaned question-word-free search queries, and snippet scoring. Media, fiction, software, and list-junk pages are rejected, and pages mentioning the topic only incidentally are avoided. For example, `"The atoms in your body came from stars"` expands to stellar nucleosynthesis, elemental abundance, supernova and Big Bang nucleosynthesis, and human body composition. Chosen pages are fetched individually with retry/backoff for rate limits, trimmed to keep the introduction plus topic-relevant sections, and capped at 6 sources / about 45,000 characters total. The result is cached as research v3.

Scripts are generated only from cached Wikipedia text using prompt v14. Each script has a title, 3 alternative titles, a description, 5 hashtags, 5 scored hooks, and exactly `--clips` scenes. The prompt follows a 4-beat retention structure (hook/stakes → escalation → twist → payoff plus loop), targets 104-116 words (about 110), and asks for exactly 3 sentences of roughly 9-10 words per scene with a per-scene hard word budget. Every hook is an open curiosity question under 10 words or a direct `You`/`Your`/`Imagine you` statement; the highest-scoring hook must be a question and must open scene 1. Narration must total **100-130 words** (roughly 35-45 seconds) and is validated before voiceover generation; the CLI warns if spoken audio falls outside roughly 35-52 seconds and stops if the final output would reach 60 seconds. Footage keywords are 2-3 literal, filmable English phrases per scene, unique across the whole script; the prompt maps narration to concrete visuals such as `human body scan`, `sun surface`, `supernova explosion`, `star formation nebula`, `human cells`, and `human skeleton`, while banning text, chalkboard, paper, chart, classroom, scientific-jargon, and abstract stock-footage traps. Validation drops one-letter tokens and abstract process/noun words (`comparison`, `conversion`, `process`, `luminosity`, `spectrum`, `image`, `simulation`, and similar) plus vague phrases such as `active galaxy` or `distant space`, then refills those slots with concrete search phrases that still match the keyword's subject (for example `quasar animation`, `galaxy animation`, `atom model`, `prism light`, `radio telescope`).

Captions (style v4) are burned in from faster-whisper word timestamps: bold white words with a thick dark outline, bottom-center in the Shorts safe area (above the title/UI zone), with the active word highlighted in yellow. The known narration text is aligned to those timestamps before rendering, so captions stay faithful to the script even when Whisper mishears a domain term (for example, transcribing `nickel` as `nothing`) or changes capitalization and number words. The selected hook appears once at the top in clean white outlined text with no opaque banner box; it disappears at the actual aligned end of the final hook word, and the hook words are suppressed from the bottom caption groups so the opening is not shown twice.

Finalization is crash-safe: the uncaptioned sound mix is copied to `short.mp4` before transcription begins, captions render to a temporary file and atomically replace `short.mp4` only when complete, and a failed caption pass retries once with `tiny`. If every caption attempt fails, the run keeps the uncaptioned base `short.mp4` and reports a warning instead of leaving no final video. Progress messages are printed before and after transcription and before burning captions.

## Audio and SFX

Bundled assets:

```text
assets/music/curiosity_pulse.wav   # seamless background loop
assets/sfx/soft_whoosh.wav         # scene-transition whoosh
assets/sfx/deep_impact.wav         # opening impact and softer final-reveal hit
```

The CLI picks one music track at random, loops it, and ducks it under narration. An impact opens the video, a whoosh starts 0.30 seconds before each scene cut, and a softer second impact lands on the cut into the final scene. The mix (v2) is loudness-normalized toward **−14 LUFS** with a −1.5 dB true-peak target.

Add your own licensed files in these folders:

```text
assets/music/    # mp3, wav, m4a, aac, ogg, or flac
assets/sfx/      # filenames containing "whoosh" or "impact"
```

If all music or SFX files are removed, that layer is skipped and the voice track is still normalized. Custom files are never required; keep the bundled files for the default sound bed.

## Footage selection

For each scene the CLI picks **three background shots**, one per scene keyword in order. The first shot gets a short opening beat (about 2.6 seconds, capped at 28% of the scene for three shots or 45% for two), and the remaining shots split the rest of the scene, so the first visual cut arrives earlier and holds attention. It searches every scene keyword and its shorter 2-word fallbacks, ranks all candidates, and deduplicates by Pixabay media ID and URL so shots and scenes do not repeat footage.

Ranking (selection v8) uses:

- tag relevance to the scene keyword as the heaviest factor; leading Pixabay tags matter more
- vertical 9:16 framing that needs little or no upscaling
- longer usable clips
- earlier scene keywords
- a reuse penalty (`0.55`) when a search phrase was already used by another shot, so later shots prefer fresh queries

The search applies a strong-relevance gate: when any primary candidate for a shot reaches a tag relevance of `0.60`, only candidates at or above that threshold are eligible, so a weak high-resolution clip cannot beat an on-topic one. If nothing clears the gate, the CLI retries with the remaining scene keywords and a cleaned, short phrase derived from the topic before accepting weak footage. Selected fallback results are marked with `fallback_used` in that shot's footage manifest (`scene_XX_shot_Y_footage.json`).

Tags for blank, empty, copy-space, mockup, template, green-screen, or text-heavy surfaces (chalkboard, diagram, chart, paper, book, and similar), school/classroom terms on those clips, unrequested people, and clutter such as cabins, houses, buildings, streets, cars, and indoor rooms are penalized unless the keyword asks for them. After download, videos are sampled across their duration and rejected if at least two frames show a large, nearly uniform saturated green or blue backdrop (chroma-key/green-screen stock) or if at least two frames are near-black (mean luminance at or below 22 and 99th-percentile luminance at or below 90, so dark space shots with bright highlights still pass), and the next ranked candidate is tried. Photos are only a fallback and get a slow continuous 1.01x-1.06x push-in. Videos keep their natural motion with Lanczos scaling—no zoom pulse or frame snapping. Before scaling, video clips are sampled for baked-in letterbox/pillarbox bars; consistent black bars are cropped out (scene render v7) so footage fills the 1080x1920 frame instead of showing black gaps. Dark space renders without true bars are left alone. Every remaining source is center-cropped to 1080x1920, so clips with an off-center subject can lose it; centered, literal footage works best. Each scene is rendered as a three-shot montage with hard cuts, and its render cache key covers all selected shots.

## Resume cache

Each research, script, voiceover, Pixabay search, footage selection, scene render, scene assembly, sound mix, transcription, final render, and thumbnail render is cached under:

```text
output/<topic>/.cache/
```

Rerunning the same command resumes completed steps and avoids repeated network calls. Cache entries include prompt, footage-selection, audio-mix, caption-style, and render versions plus input stamps, so changing a version, voice, or source clip automatically regenerates the affected steps. Current cache versions are:

| Stage | Version |
| --- | --- |
| Wikipedia research | 3 |
| Script prompt | 14 |
| Footage selection | 8 |
| Audio mix | 2 |
| Caption style | 4 |
| Thumbnail style (vertical) | 1 |
| Thumbnail style (YouTube 16:9) | 1 |
| Scene render key | 7 |

Pixabay search responses are cached for 24 hours. API keys are never written to cache files. Caption rendering is keyed by the narration text as well as the audio and hook, so a script correction re-renders captions without re-transcribing. Thumbnail renders are keyed by the hook, source audio/video mix, and duration.

Delete the relevant `.cache` directory to force fresh research, script, footage, or captions. The first caption run downloads the selected Whisper model.

## Automated private YouTube drafts

The automation is **private-drafts only**. It uploads videos with `privacyStatus=private` and never publishes publicly. You review each draft in YouTube Studio, set/replace the thumbnail if desired, and publish manually.

### 1. Authorize YouTube once

The client JSON in `secrets/` is auto-detected (Desktop OAuth client, YouTube Data API v3 enabled).

```powershell
.venv\Scripts\python.exe youtube_auth.py
```

This opens a browser once and saves `secrets/youtube_token.json` (ignored by git). Verify later without opening a browser:

```powershell
.venv\Scripts\python.exe youtube_auth.py --check
```

If the Google Cloud OAuth app is in **Testing** mode, add your Google account as a test user; refresh tokens may expire about every 7 days, in which case rerun `youtube_auth.py`. Publishing/verifying the OAuth app avoids that.

### 2. Topic queue

Edit `topics.txt`: one topic per line, `#` starts a comment. The seeded list focuses on science, space, astronomy, astrophysics, and mind-blowing educational facts. Used topics, retry counts, errors, and video IDs are stored in `state/automation_state.json` (ignored by git).

- Uploaded topics are skipped permanently (duplicate protection).
- Failed generation/upload topics are **not** marked uploaded. They are retried automatically up to 3 attempts, then skipped until reset.
- `--retry-failed` resets failed attempts.
- Existing `short.mp4` + `metadata.json` in the output folder are reused without regenerating.
- An existing `upload.json` receipt prevents duplicate uploads even if the state file is lost.

### 3. Manual test run

```powershell
.venv\Scripts\python.exe automate_youtube.py --dry-run --count 3
.venv\Scripts\python.exe automate_youtube.py --topic "Why do auroras appear?" --no-upload
.venv\Scripts\python.exe automate_youtube.py --count 3
```

`--upload-thumbnail` optionally attaches `thumbnail_youtube.jpg` to the private draft. It is off by default, including in the daily scheduled run, so thumbnails stay manual unless you opt in. Even when attached, the video remains private.

Each upload writes `upload.json` in the clip folder with the video ID, YouTube URL, and Studio edit URL. The uploader never sets a public status or `publishAt`.

### 4. Daily 10:00 PM schedule

The scheduled runner needs `NVIDIA_API_KEY` and `PIXABAY_API_KEY` available to Task Scheduler. Either set them as persistent Windows user environment variables, or create `secrets/automation.env` (ignored by git):

```text
NVIDIA_API_KEY=your_key
PIXABAY_API_KEY=your_key
NVIDIA_MODEL=poolside/laguna-xs-2.1
```

Use `secrets/automation.env.example` as a template. `run_daily.ps1` loads that file if present, checks authorization, then runs `--count 3 --clips 4`, logging to `logs/automation_*.log`.

Register the daily task (runs at **10:00 PM local time** as the current user):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_schedule.ps1
```

The task name is `ViralShotAI-Daily-YouTube-Drafts`. It generates 3 Shorts and uploads all 3 as private drafts. If a generation or upload fails, the orchestrator tries the next eligible topic (up to 6 candidates) and keeps the failed topic in state for a future retry.

Quota note: each upload costs 1,600 units; 3 uploads/day use 4,800 of the default 10,000 daily units. Thumbnail attachment adds 50 units per video if enabled.
