# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Audiblez converts `.epub` e-books into `.m4b` audiobooks using the Kokoro-82M TTS model (`kokoro.KPipeline`). It ships three entry points (see `[project.scripts]` in `pyproject.toml`): `audiblez` (CLI, `audiblez/cli.py:cli_main`), `audiblez-ui` (wxPython GUI, `audiblez/ui.py:main`) and `audiblez-web` (FastAPI web UI, `audiblez/web/app.py:main`, installed with the `web` extra).

## Setup and commands

System dependencies are required at runtime: `ffmpeg` (for m4b output) and `espeak-ng` (phonemizer backend). The GUI also needs `pip install pillow wxpython` (plus `libgtk-3-dev` on Debian/Ubuntu). Python must be `>=3.10,<3.13`. Packaging uses poetry-core; `deptry` is the only dev dependency.

```bash
pip install -e .                      # or: poetry install
audiblez book.epub -v af_sky          # CLI; -p pick chapters, -s speed, -c cuda, -o output folder
audiblez-ui                           # GUI
python -m audiblez.cli --help
```

```bash
pip install -e ".[web]" && AUDIBLEZ_DATA_DIR=./audiblez-data audiblez-web   # web UI on :8000
docker compose up -d --build                                                  # web UI in Docker with an NVIDIA GPU
```

### Tests

Tests are `unittest` classes in `test/`, and they **must be run from inside `test/`**: they use relative paths such as `../epub/gene.epub`, and `test_cli.py` shells out with `cd .. && python -m audiblez.cli ...`. The `epub/` fixture directory is not in the repo (`*.epub` is gitignored), so most tests need locally supplied epub files. `test_main.py` downloads its books with `wget` when they are missing.

```bash
cd test
python -m unittest test_find_chapters                                # one module
python -m unittest test_find_chapters.FindChaptersTest.test_gene     # one test
python -m unittest discover .                                        # all
```

The unit tests are disabled in CI. The GitHub workflows only run a smoke test: install the package, run `audiblez --help`, convert a DAISY test epub, and check that the `.m4b` exists (on Linux and Windows, Python 3.10–3.12).

## Architecture

- **Import quirk:** `audiblez/__init__.py` appends the package directory to `sys.path`. That is why `cli.py` does `from core import main` and `ui.py`'s `CoreThread` does `import core`, while other code uses `audiblez.core`. Don't "fix" one style without the other. Mixing them can import `core` twice as two different modules.
- **`core.main()` is the whole pipeline**, shared by the CLI and the GUI:
  1. Read the epub with ebooklib. Extract title, creator, and cover (`find_cover`).
  2. `find_document_chapters_and_extract_texts` turns every `ITEM_DOCUMENT` into plain text. It keeps only `title/p/h1-h4/li` tags and adds a trailing `.` to each so TTS pauses. It also sets `chapter.chapter_index`, which the GUI uses as the chapter ID.
  3. Chapter selection: either `selected_chapters` is passed in (GUI), or `pick_chapters` (interactive `pick`, CLI `-p`), or the heuristic `find_good_chapters`/`is_chapter`. The heuristic matches filenames like `chapter`, `part_N`, `ch_N`, `split_N` with more than 100 chars, and falls back to all non-empty docs. `test_find_chapters.py` pins this heuristic's expected output for real books.
  4. Per chapter: `gen_audio_segments` splits sentences with spaCy `xx_ent_wiki_sm` (auto-downloaded by `load_spacy`). For non-English voices it force-splits sentences over 400 chars, because Kokoro truncates them. Each sentence goes through `KPipeline`, and the audio is written to `<book>_chapter_<i>_<voice>_<xhtml>.wav` at 24 kHz.
  5. **Resumability:** an existing chapter wav is skipped. Re-running after an interruption continues where it left off. Delete the wavs to force regeneration.
  6. If ffmpeg is present: `create_index_file` writes ffmpeg chapter metadata, then `create_m4b` concatenates the wavs (concat demuxer) and muxes in the cover and chapters.
- **Voice → language:** the first letter of the voice name is Kokoro's `lang_code` (`a` US English, `b` UK English, `e`, `f`, `h`, `i`, `j`, `p`, `z`). The voice list and flags live in `audiblez/voices.py`. `set_espeak_library()` locates libespeak-ng per OS (`ESPEAK_LIBRARY` env var overrides it).
- **GUI ↔ core contract:** the GUI runs `core.main` in a `CoreThread` and passes a `post_event(name, **kwargs)` callback. Core emits `CORE_STARTED`, `CORE_CHAPTER_STARTED`/`CORE_CHAPTER_FINISHED` (with `chapter_index`), `CORE_PROGRESS` (with `stats`), and `CORE_FINISHED`. These map to wx custom events in `ui.py`'s `EVENTS` dict. To add an event, update both sides.
- `main()` also accepts `max_chapters`/`max_sentences`, which the tests use to keep runs short.
- CUDA: the CLI `-c` flag calls `torch.set_default_device('cuda')` before importing core. The ETA estimate assumes 500 chars/s on GPU and 50 chars/s on CPU.

## Web UI (`audiblez/web/`)

- `app.py`: FastAPI routes under `/api/*`. It serves `static/` (plain HTML/CSS/JS, no build step) at `/`. Configuration comes only from `AUDIBLEZ_*` env vars. `AUDIBLEZ_DEVICE` (`auto`/`cuda:N`/`cpu`) sets the default device for new jobs. `cpu` also clears `CUDA_VISIBLE_DEVICES` before torch is imported.
- `jobs.py`: `JobStore` persists each job as `DATA_DIR/jobs/<id>/job.json`, with `book.epub`, `cover`, `log.txt` and `out/` alongside it. **One worker thread per device** (each visible GPU plus `cpu`, each with its own queue; the job's `device` field picks it) runs `core.main(..., device=...)`, which passes it to `KPipeline(device=...)`. It with `output_folder=out/` and the user's `selected_chapters`. Progress arrives through the same `post_event` callback the wx GUI uses. Cancelling works by raising `JobCancelled` from inside `post_event`. `sys.stdout` is replaced once by `_ThreadTee`, which routes each worker thread's prints into that job's `log.txt`. Workers run concurrently, so never swap `sys.stdout` per job. Queued or running jobs are re-queued on startup and resume through core's skip-existing-wav behavior.
- Uploads are saved as `book.epub`, so core's output is always `out/book.m4b`. The download filename comes from the epub title.
- **Section text editing** (`edits.py`): per-paragraph overrides keyed by `find_block_elements` block index live in `<job>/edits.json`. `book.epub` is never modified. Each run builds `<job>/edited/book.epub` (same file name, so outputs stay `out/book.*`) and every mode runs from it. Saving edits deletes that section's chapter wav/timing/fingerprint files. `AnnotationStore.find_entry` falls back to a text-hash match, so emptying a paragraph doesn't re-annotate the rest of the chapter.
- **Annotation editor** (`annotation_edits.py`): the text dialog's Emotions view. It rebuilds a section's current paragraphs (original + edits, via `edits.chapter_xhtml`) and matches them to sidecar entries by hash, reporting each block as `ok`/`invalid`/`stale`/`missing` with review flags. Span edits store the LLM's original as `llm_spans`/`llm_status` (first edit only) so `revert` restores it; `reannotate` runs one paragraph through `annotations.annotate_paragraph`. JobStore refuses edits while a job is queued or running. Tests: `test_annotation_edits.py`.
- Core also emits `CORE_BUILDING` (`step='m4b'`, or `step='epub'` with `done`/`total` per chapter) while assembling outputs; it is registered in `ui.py`'s `EVENTS` too.
- `Dockerfile`: python:3.12-slim with torch CUDA wheels from the PyTorch index (`TORCH_INDEX`/`TORCH_VERSION` build args). The spaCy models and the Kokoro weights and voices are baked in (`HF_HOME=/opt/hf`), so the container runs with `HF_HUB_OFFLINE=1`.

## Read-along EPUB (`audiblez/readalong.py`)

`core.main(..., readalong='word'|'sentence'|'paragraph')` (CLI `-r`) also writes `<book>_readalong.epub` with EPUB 3 Media Overlays.
- In this mode the spoken text comes from `readalong.extract_blocks()` (innermost block elements of the raw XHTML, parsed with lxml after HTML named entities are rewritten), **not** from `find_document_chapters_and_extract_texts`. The same deterministic extraction runs again at build time. Each chapter's `*.timing.json` stores a digest of the block texts, so a mismatch is detected.
- `synthesize_chapter` calls Kokoro once per sentence. Timings are char ranges in a block's raw text. Word timings come from `KPipeline` result `tokens[].start_ts/end_ts`, which exist only for English (`a`/`b`). Tokens are matched back to the text exactly, then on letters/digits only (the G2P merges words and drops punctuation).
- `build_epub` copies the original zip and rewrites only the narrated XHTML files and the OPF. `wrap_ranges` inserts `<span id>` elements by flattening a block and rebuilding it, splitting inline elements a range cuts through (only the first copy keeps its `id`). SMIL clips are made contiguous (readers skip audio that isn't covered by a clip). The chapter-1 intro is in the audio but deliberately not covered by any clip. EPUB 2 sources are upgraded to 3.0 with a generated nav doc.
- Tests: `cd test && python -m unittest test_readalong` (pure, no model needed).

## Emotion annotation (`segmenter.py`, `annotations.py`, `llm_ollama.py`, `emotion.py`)

`core.main(..., annotate=True | annotate_only=True)` (CLI `--annotate` / `--annotate-only`). Without these flags, nothing in the plain path changes.
- `segmenter`: paragraphs come from the same lxml block extraction as read-along (`paragraphs_from_xhtml`). `<hr/>`, an empty `<p>`, image-only blocks (ornaments) and symbol lines like `***` mark scene breaks. A paragraph starting mid-speech (`”` before any opener) begins with dialogue. `split_spans` separates quoted dialogue from narration and keeps punctuation verbatim.
- `annotations`: engine-agnostic. It holds the JSON schema, the prompt (previous and next paragraph as context), `validate_spans` (the segmenter is authoritative for span count, type and text), one retry then neutral fallback, the `AnnotationStore` sidecar (keyed `chapters[ci].paragraphs[pi]` + text hash; it never overwrites an unparsable file), and `annotate_book` (tqdm bar, per-chapter emotion counts, `CORE_ANNOTATION_PROGRESS` events). `engine.check()` only runs when something is uncached, so hand-edited reruns work without Ollama.
- `llm_ollama`: the only module that does HTTP (stdlib urllib). Engines implement `name`, `describe()`, `check()`, `chat_json(system, user, schema)`. `LLMUnavailable` aborts the pass; other errors count as a failed attempt.
- `emotion`: the Kokoro side. `EmotionMap` (packaged `emotion_map.default.yaml` deep-merged with the user's file) computes `render()` from intensity offsets around neutral. `VoiceBlender` caches weighted sums of voicepacks; KPipeline accepts a CPU FloatTensor voice and still indexes `pack[len(ps)-1]`. `synthesize_chapter` inserts numpy-zero silences and, when given `timing={}` (read-along on), records sentence/word timings in `readalong`'s format. Positions map back to raw block text through `Paragraph.block_index`/`raw_map`, set by `segmenter.paragraphs_from_xhtml`. Annotated chapters are `*.emo.wav` plus a `.fingerprint` (annotations + map + voice + speed + scene-break positions). `narration_intensity` in the map scales narration spans' intensity.
- Tests: `cd test && python -m unittest test_emotion test_text_edits test_annotation_edits` (fixture: `test/fixtures/emotion_story/`, an unzipped EPUB; `build_fixture_epub.py` zips it).
