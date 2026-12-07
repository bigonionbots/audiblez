# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

VibeTome converts `.epub` e-books into `.m4b` audiobooks and read-along EPUBs, with two voice engines: Kokoro-82M (`kokoro.KPipeline`, fast) and Qwen3-TTS (`tts_qwen.py`, natural, about 1x real time). It is a vibe-coded fork of [audiblez](https://github.com/santinic/audiblez) (MIT; keep the attribution in README "Credits", `LICENSE` and the `core.py` header). The Qwen engine was inspired by [Alexandria](https://github.com/Finrandojin/alexandria-audiobook); no code was copied from it. Entry points (`[project.scripts]` in `pyproject.toml`): `vibetome` (CLI, `vibetome/cli.py:cli_main`) and `vibetome-web` (FastAPI web UI, `vibetome/web/app.py:main`, installed with the `web` extra). The original wxPython GUI was removed.

## Setup and commands

Runtime system dependencies: `ffmpeg` (m4b output), `espeak-ng` (phonemizer), `sox` (qwen-tts). Python `>=3.10,<3.13`. Packaging uses poetry-core. Extras: `web` (FastAPI), `qwen` (`qwen-tts`, which pins `transformers==4.57.x`; Kokoro works with it, and `torchaudio` must come from the same index as torch).

```bash
docker compose up -d --build                     # web UI on :8300 with NVIDIA GPUs, plus Ollama
pip install -e ".[web,qwen]" && VIBETOME_DATA_DIR=./vibetome-data vibetome-web
vibetome book.epub -v af_sky -c                  # CLI; -p pick chapters, -s speed, -o output folder
vibetome book.epub -c --annotate --engine qwen -r word
```

### Tests

Tests are `unittest` classes in `test/` and **must be run from inside `test/`** (relative paths). The suites that need no model and no downloaded books run in the Docker image (it has every dependency):

```bash
docker run --rm -v $PWD:/src -w /src/test -e PYTHONPATH=/src vibetome \
  python -m unittest test_qwen test_integrations test_emotion test_text_edits test_annotation_edits test_readalong
```

`test_find_chapters`, `test_main` and `test_cli` need upstream's `epub/` fixture books (not in the repo; `*.epub` is gitignored). The fixture for the rest is `test/fixtures/emotion_story/`, an unzipped EPUB that `build_fixture_epub.py` zips. CI (`.github/workflows/git-clone-and-run.yml`) only installs the package and converts one DAISY test book.

## Architecture

- **`core.main()` is the whole pipeline**, shared by the CLI and the web UI:
  1. Read the epub with ebooklib. Extract title, creator, language and cover (`find_cover`).
  2. `find_document_chapters_and_extract_texts` turns every `ITEM_DOCUMENT` into plain text (only `title/p/h1-h4/li`, each ending in `.`), and sets `chapter.chapter_index`. The 1-based `#` in the chapter table is `chapter_index + 1`; sidecars and `--chapters` use it.
  3. Chapter selection: `selected_chapters` (web UI), `chapter_numbers` (`--chapters`), `pick_chapters` (`-p`), or the heuristic `find_good_chapters`/`is_chapter` (`test_find_chapters.py` pins it).
  4. Per chapter, by mode: plain Kokoro (`gen_audio_segments`, spaCy `xx_ent_wiki_sm` sentences), read-along Kokoro (`readalong.synthesize_chapter`), annotated Kokoro (`emotion.synthesize_chapter`, `*.emo.wav`), or Qwen (`tts_qwen.synthesize_chapter`, `*.qwen.wav`). Audio is 24 kHz.
  5. **Resumability:** an existing chapter wav is skipped. Annotated and Qwen chapters also need a matching `.fingerprint`, so edits regenerate exactly the changed chapters.
  6. If ffmpeg is present: `m4b_chapters` + `create_index_file` (chapter metadata), `create_m4b` (concat demuxer, single-pass AAC), then the read-along EPUB.
- **m4b chapters** (`toc.py`) follow the EPUB table of contents, not the sections: a TOC entry starts a chapter at its anchor's read-along block (time from `.timing.json`, or the `.marks.json` that annotated Kokoro and Qwen chapters always write, else estimated by text length); untitled sections continue the previous chapter; chapters under `MIN_SECONDS` join the next (titles joined; a first-line guessed title yields to a TOC title). Any failure falls back to numbered sections. The web job stores `chapters[].toc` and `has_toc` (filled for older jobs on load) for the Chapters table.
- **Voice → language (Kokoro):** the first letter of the voice is Kokoro's `lang_code` (`a` US English, `b` UK English, `e`, `f`, `h`, `i`, `j`, `p`, `z`). See `vibetome/voices.py`.
- **Progress events:** core calls `post_event(name, **kwargs)`: `CORE_STARTED`, `CORE_CHAPTER_STARTED`/`CORE_CHAPTER_FINISHED` (`chapter_index`), `CORE_PROGRESS` (`stats`), `CORE_ANNOTATION_PROGRESS`, `CORE_BUILDING` (`step='m4b'`, or `'epub'` with `done`/`total`), `CORE_FINISHED`. The web JobStore consumes them.
- `main()` also accepts `max_chapters`/`max_sentences` (for Qwen, `max_sentences` caps planned lines) to keep test runs short.

## Web UI (`vibetome/web/`)

- `app.py`: FastAPI routes under `/api/*`; serves `static/` (plain HTML/CSS/JS, no build step) at `/`. Configuration comes only from env vars: `VIBETOME_DEVICE` (`auto`/`cuda:N`/`cpu`; `cpu` also clears `CUDA_VISIBLE_DEVICES` before torch is imported), `VIBETOME_KEEP_WAVS`, `VIBETOME_MAX_UPLOAD_MB`, `VIBETOME_DATA_DIR`, `VIBETOME_QWEN_BASE_MODEL`/`VIBETOME_QWEN_DESIGN_MODEL`, `OLLAMA_URL`/`OLLAMA_MODEL`/`OLLAMA_CAST_MODEL`. `/api/info` reports devices, voices, Ollama and `engines` (Qwen availability, models and emotions).
- `jobs.py`: `JobStore` persists each job as `DATA_DIR/jobs/<id>/job.json` with `book.epub`, `cover`, `log.txt` and `out/`. **One worker thread per device** (each visible GPU plus `cpu`, each with its own queue) runs `core.main(..., device=..., engine=...)`. Cancelling raises `JobCancelled` inside `post_event`. `sys.stdout` is replaced once by `_ThreadTee`, which routes each worker thread's prints into its job's `log.txt`; never swap `sys.stdout` per job. Queued/running jobs are re-queued on startup and resume via skip-existing-wav.
- `VIBETOME_KEEP_WAVS=1` (set in `docker-compose.yml`) keeps per-chapter wav/timing/fingerprint files so re-runs only regenerate changed chapters. `JobStore.free_space` (`POST /api/jobs/{id}/free-space`) deletes them; `cache_bytes` reports their size.
- Uploads are saved as `book.epub`, so outputs are always `out/book.*`; the download filename comes from the epub title.
- **Section text editing** (`edits.py`): per-paragraph overrides keyed by `readalong.find_block_elements` block index in `<job>/edits.json`. `book.epub` is never modified; each run builds `<job>/edited/book.epub` and every mode runs from it. Saving edits deletes that section's chapter outputs. `AnnotationStore.find_entry` falls back to a text-hash match, so emptying a paragraph doesn't re-annotate the rest.
- **Annotation editor** (`annotation_edits.py`): the text dialog's Emotions view. Rebuilds a section's current paragraphs and matches them to sidecar entries by hash (`ok`/`invalid`/`stale`/`missing` plus review flags). Span edits keep the LLM's original as `llm_spans`/`llm_status` so `revert` restores it; `reannotate` runs one paragraph through the LLM. Edits are refused while the job is queued or running.
- **Voices panel** (`cast_edits.py`, Qwen only): see the Qwen section below. Routes: `GET/PUT /api/jobs/{id}/cast`, `POST .../cast/suggest`, `POST .../cast/preview`.
- **Connections** (`settings.py`, `vibetome/integrations/`): `DATA_DIR/settings.json` (0600; `public()` masks secrets; in `update()` a secret of None keeps it, "" clears it). `audiobookshelf.py` (stdlib http.client; streamed multipart `POST /api/upload`, `ABSConflict` on 409, `scan()` returns False when not admin) used by `JobStore.send_to_abs` in a background thread with progress in `job['abs']`. `opds.py` (Atom feeds, OpenSearch, Basic+Digest auth; `check_url` refuses any other scheme/host/port, redirects included). Routes: `/api/settings`, `/api/integrations/abs/test`, `/api/jobs/{id}/abs`, `/api/opds/{feed,search,image,import}`. Tests: `test_integrations.py` (fake local servers).
- `Dockerfile`: python:3.12-slim, torch (+ torchaudio) CUDA wheels from the PyTorch index (`TORCH_INDEX`/`TORCH_VERSION`), spaCy models, and Kokoro, Qwen3-TTS Base + VoiceDesign and the MMS aligner weights baked in (`HF_HOME=/opt/hf`, `TORCH_HOME=/opt/torch`) so the container runs with `HF_HUB_OFFLINE=1`. `--build-arg QWEN=0` leaves Qwen out.

## Read-along EPUB (`vibetome/readalong.py`)

`core.main(..., readalong='word'|'sentence'|'paragraph')` (CLI `-r`) also writes `<book>_readalong.epub` with EPUB 3 Media Overlays (assets in a `vibetome/` folder next to the OPF).
- Spoken text comes from `readalong.extract_blocks()` (innermost block elements of the raw XHTML, parsed with lxml after HTML named entities are rewritten), **not** from `find_document_chapters_and_extract_texts`. Each chapter's `*.timing.json` stores a digest of the block texts so a mismatch is detected.
- Timings are char ranges in a block's raw text. Kokoro word timings come from `KPipeline` result `tokens[].start_ts/end_ts` (English `a`/`b` only), matched back exactly, then on letters/digits only. Qwen word timings come from `align.Aligner` (torchaudio MMS_FA forced alignment of each line against its known text; numbers spelled out with num2words; unalignable words interpolated by `fill_gaps`).
- `build_epub` copies the original zip and rewrites only the narrated XHTML and the OPF. `wrap_ranges` inserts `<span id>`s, splitting inline elements a range cuts through. SMIL clips are made contiguous. The chapter-1 intro is in the audio but not covered by a clip. EPUB 2 sources are upgraded to 3.0.

## Emotion annotation (`segmenter.py`, `annotations.py`, `llm_ollama.py`, `emotion.py`)

`core.main(..., annotate=True | annotate_only=True)` (CLI `--annotate` / `--annotate-only`). Without these, the plain path is unchanged.
- `segmenter`: paragraphs from the same lxml block extraction as read-along (`paragraphs_from_xhtml`). `<hr/>`, empty `<p>`, image-only blocks and symbol lines like `***` are scene breaks. A paragraph starting mid-speech begins with dialogue. `split_spans` separates quoted dialogue from narration and marks short mid-sentence quotes as `quoted_term` (The “treatments” were…).
- `annotations`: engine-agnostic. JSON schema, prompt (neighbour paragraphs as context), `validate_spans` (the segmenter is authoritative for span count, type and text; `as_narration` defaults from `quoted_term`), one retry then neutral fallback, `merge_narration` (folds `as_narration` spans into surrounding narration before synthesis), the `AnnotationStore` sidecar (format `vibetome-annotations`; legacy `audiblez-annotations` files still load; keyed `chapters[#].paragraphs[pi]` + text hash; never overwrites an unparsable file), and `annotate_book`. `engine.check()` only runs when something is uncached.
- `llm_ollama`: the only module that does HTTP (stdlib urllib). Engines implement `name`, `describe()`, `check()`, `chat_json(system, user, schema, max_tokens=None)`. Every call caps the answer (`num_predict`, sized by the caller: 150 + `SPAN_TOKENS` per span for annotation) and its timeout is `LOAD_SECONDS` + max_tokens/10; `done_reason == 'length'` raises `LLMError` (retried, then neutral). Without the cap a model sometimes rambled until the old 300 s timeout.
- `emotion` (Kokoro): `EmotionMap` (packaged `emotion_map.default.yaml` deep-merged with the user's file) computes `render()` from intensity offsets around neutral. `VoiceBlender` caches weighted sums of voicepacks. `synthesize_chapter` inserts silences and records read-along timings via `Paragraph.block_index`/`raw_map`. The map fingerprint excludes the `qwen:` section.

## Qwen3-TTS engine (`tts_qwen.py`, `align.py`)

`core.main(..., engine='qwen')` (CLI `--engine qwen`). Without annotation, paragraphs are still segmented and the narrator reads everything.
- **Design then clone:** VoiceDesign (`design_model_id()`) speaks `REFERENCE_LINES[emotion]` (each ≥15 words) with a voice's description + the cast's accent + the emotion's style (`qwen.styles`), seeded by the voice's seed, so one voice's clips sound like one person. Base (`base_model_id()`) clones every line from the clip of `reference_emotion(span)` (neutral below `qwen.clone_min_intensity`, narration scaled by `narration_intensity`). Base takes no per-line instruct; VoiceDesign per line drifts between lines, which is why this split exists.
- `Cast` (version 2; version-1 preset casts are upgraded): `accent`, `narrator`/`other` voices, `characters` {name: description, seed, source user|auto, gender, age}, and `map` {speaker name: character | `@narrator` | `@other`}. `resolve` falls back to `@other`; a character's own name always wins over the map. `set_role` merges/unmerges (names mapped to a removed character follow it). `voice_id` hashes design model + description + accent + seed.
- Casting can use a different Ollama model (`cast_model` in `core.main`/the job, CLI `--cast-model`, env `OLLAMA_CAST_MODEL`; compose: 7B annotates, 14B casts). `core.switch_llm` unloads the annotation model first.
- `suggest_cast` (run by `core.prepare_cast` for undecided annotated speakers; pass `store=` the sidecar): one LLM call groups aliases and flags non-characters (→ `@other`); at most 40 new characters by line count; names the LLM omits are cast too. Then `describe_characters` writes each new character's description from `character_evidence` (adjacent narration, name mentions plus the two following sentences when they contain `CASTING_WORDS`, spread-out lines, book title), 4 characters per call, matching answers by any alias, retrying skipped ones singly; `tidy_description` strips "<Name> should have" and trims at sentence boundaries. `OllamaEngine` sends `num_ctx=8192` on every call (Ollama silently truncates long prompts otherwise).
- `VoiceBank`: clips at `<book>.voices/<voice id>/<emotion>.wav` (+ `meta.json`), created on demand; clone prompts cached per clip. `core.plan_qwen_chapters` plans every chapter first, so `bank.ensure` loads VoiceDesign only when clips are missing, then `release`s it before Base loads (both 1.7B; they don't fit together on 8 GB).
- `plan_chapter` → units (text, role, voice id, reference emotion, pauses; spans over `MAX_UNIT_CHARS` split at sentences). `chapter_fingerprint` hashes them, so a voice edit re-voices only chapters using that voice.
- `QwenModel.clone` forms batches lazily from the current limits (`batch_limits`: 12/1400 on 11 GB+ GPUs, 6/700 otherwise, measured), sorted by length; on CUDA OOM it retries the halves *outside* the except block (the traceback otherwise keeps the failed tensors alive) and lowers the limits for the rest of the run (arguments must be lists). `should_compile`: `torch.compile` of `speech_tokenizer.model` for 12-line batches (1.5x on a 3060, nothing at 6). Model loads (and the aligner) go through `_load_lock` (parallel loads fail with meta tensors); every model call runs in `torch.cuda.device(self.device)` and pool threads call `torch.cuda.set_device` (the current device is per thread).
- `core.synthesize_qwen_chapters`: the multi-GPU chapter pool (one thread per device, longest chapter first, a device that can't load sits out, an OOM'd chapter is requeued, errors/cancel stop all; `_ThreadTee.inherit` routes pool threads to the job log). JobStore's `gpus` pseudo-device (`ALL_GPUS`) has its own queue and holds every GPU's `device_locks` lock while running (single-GPU workers hold their own), passing `devices=` to core and `device=freest_gpu(...)` for single-device work. `core.release_llm` unloads the Ollama model (`OllamaEngine.unload`, only if loaded) after annotation/casting. `core.prepare_voices`: the Qwen part of annotate-only ("Prepare only"): cast, then design every voice's neutral clip. `shared_model(device, kind)` keeps one model per (device, kind) for jobs and previews (thread lock), unloaded after 15 idle minutes. `_local_path` resolves cached snapshots so loading works with `HF_HUB_OFFLINE=1`.
- Web: `cast_edits.py` (Voices panel: view, save, LLM suggest, preview = the actual reference clip, made on demand; new clips are refused while the job runs).
- Tests: `test_qwen.py` (fakes the models and aligner; includes an end-to-end `core.main(engine='qwen')` run).
