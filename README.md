# VibeTome: e-books into audiobooks and read-along EPUBs

> **VibeTome is vibe-coded.** Nearly all of it was written by an AI coding assistant ([Claude Code](https://claude.com/claude-code))
> under human direction, on top of [audiblez](https://github.com/santinic/audiblez) by Claudio Santini.
> It works for us and has tests, but it has not had a careful human code review. Read the code before you trust it
> with anything that matters, and see [Credits](#credits).

VibeTome turns an `.epub` into a chaptered `.m4b` audiobook and, in the same run, a **read-along EPUB**: the
original book with the audio built in, so reading apps highlight each word as it is spoken. It runs as a web app
in Docker on an NVIDIA GPU, with a CLI for scripting.

- **Two voice engines.** [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) is fast: a whole book in well under
  an hour. [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) sounds far more natural and
  gives each character their own voice, at about 1× real time (a 12-hour book takes about 12 hours).
- **Emotion annotation.** A local LLM ([Ollama](https://ollama.com)) labels each paragraph's narration and
  dialogue with a speaker, an emotion, an intensity and a pause. Kokoro renders that with voice blends, speed and
  pauses; Qwen3-TTS gets a spoken direction per line ("Very tense and urgent, low and controlled.").
- **Editors in the browser.** Read and fix each section's text before generating, review and correct the emotion
  annotations, and cast a voice for every character. Every edit can be reverted, and a re-run only regenerates the
  chapters you changed.

## Quick start (Docker, NVIDIA GPU)

You need Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
The image bakes in Kokoro, Qwen3-TTS (~4.3 GB) and the word aligner (~1.2 GB), so it runs offline.

```bash
docker compose up -d --build
docker exec ollama ollama pull qwen2.5:7b-instruct    # once, for emotion annotation
# then open http://localhost:8300
```

Upload an `.epub`, pick the engine, voice and chapters, and press **Start**. Jobs run in the background and their
state is kept in `./data`, so you can close the browser; unfinished jobs resume after a restart. When a book is
done you can play the `.m4b` in the browser and download it and the read-along EPUB.

The web UI has no authentication. Don't expose it to the internet without a reverse proxy with auth in front.

| Variable | Default | Meaning |
|---|---|---|
| `VIBETOME_DEVICE` | `auto` | default device for new books: `auto` (first GPU), `cuda:0`, `cuda:1`, … or `cpu` (`cpu` also hides the GPUs) |
| `VIBETOME_KEEP_WAVS` | `0` (`1` in `docker-compose.yml`) | keep each chapter's audio after the `.m4b` is built, so a re-run only regenerates changed chapters (about 170 MB per hour of audio). **Free up space** on a finished book deletes it |
| `VIBETOME_MAX_UPLOAD_MB` | `200` | upload size limit |
| `VIBETOME_DATA_DIR` | `/data` | where books, job state and outputs are stored |
| `VIBETOME_QWEN_MODEL` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | the Qwen3-TTS model (baked in at build time: `--build-arg QWEN_MODEL=…`) |
| `OLLAMA_URL` / `OLLAMA_MODEL` | `http://ollama:11434` / `qwen2.5:7b-instruct` | the LLM for emotion annotation and casting |

With several GPUs, each book has a **Device** setting. Books on different GPUs run in parallel; books on the same
GPU queue. Qwen3-TTS needs about 5 GB of GPU memory plus 1.2 GB for the word aligner, so give it a GPU that isn't
also running the LLM. Build without Qwen (about 6 GB smaller): `--build-arg QWEN=0`. CPU-only image:
`docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t vibetome .` and drop the `deploy:` blocks.

Without Docker: `pip install ".[web,qwen]"` (torchaudio from the same index as your torch), then `vibetome-web`.

## Voice engines

**Kokoro** (default) uses one voice for the whole book, picked from Kokoro's voices (the first letter is the
language: `a` US English, `b` UK English, `e` Spanish, `f` French, `h` Hindi, `i` Italian, `j` Japanese, `p`
Brazilian Portuguese, `z` Mandarin; see [Kokoro's voice list](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md)).
It takes a speed from 0.5× to 2×.

**Qwen3-TTS** reads every line in its speaker's voice from the book's **cast**, with a direction made from the
line's annotation. The cast uses Qwen's nine built-in voices (Ryan and Aiden are native English speakers; the
others are Chinese, Japanese and Korean voices that also speak English). In the web UI the **Voices** panel lists
every character found by emotion annotation, with a ▶ preview using one of their lines. A run picks voices for
characters that don't have one yet: the LLM groups names of the same character ("Roquat", "Lord Roquat", "the
gnome king") and guesses gender and age. Change any of them; changing a voice re-voices only the chapters where
that character speaks. Without annotation, the narrator reads everything.

The cast is stored as `<book>.cast.json` next to the audio and can be hand-edited:

```json
{"narrator": "serena", "dialogue": "aiden",
 "speakers": {"Roquat|Lord Roquat|the gnome king": {"voice": "uncle_fu", "source": "user"},
              "Evoldo": {"voice": "ryan", "source": "auto", "gender": "male", "age": "adult"}}}
```

Qwen3-TTS has no word timings of its own, so for read-along EPUBs each line is aligned to its text with
torchaudio's MMS forced aligner, which adds a fraction of a second per line.

## Read-along EPUBs

Each book can also produce a copy of the original e-book with EPUB 3 Media Overlays, so apps that support them
(Thorium, Apple Books, BookFusion, …) highlight the text as it is read. The speech is generated from the book's
own text, so no separate alignment tool (such as Storyteller) is needed. Choose **word** highlighting (default),
**paragraph**, or off. Kokoro's word timings exist only for English voices; other Kokoro languages highlight by
sentence. CLI: `--readalong word|sentence|paragraph`.

## Editing before you generate

Click **📖 Text** on a section to read it. Unlock it to fix or remove paragraphs; every edit can be reverted to
the original, and the uploaded file is never changed.

Switch to **Emotions** to review the annotations without touching JSON. Spans are tinted by emotion (deeper for
higher intensity, fainter for narration), long pauses show as ticks, and the legend counts and filters each
emotion. **⚑ Needs review** steps through dialogue without a speaker, paragraphs the LLM failed on, invalid
entries, and paragraphs whose text changed since annotation (**Re-annotate now** asks the LLM again for just that
paragraph). Unlock and click a span to change its emotion, intensity, pause or speaker, or to mark quoted text as
part of the narration (a quoted term such as *the "treatments" were…* is detected automatically). A hand-edited
paragraph keeps the LLM's version and can always be reverted to it.

## Emotion annotation

With `--annotate` (or **Emotion annotation** in the web UI), a local LLM first reads the book paragraph by
paragraph. Each paragraph is split into narration and dialogue (quoted text), and the LLM labels every span with a
speaker, an emotion, an intensity and a pause. Without it, nothing changes.

```bash
vibetome book.epub -c --annotate-only                    # LLM pass only: writes book.annotations.json
vibetome book.epub -c --annotate -r word                 # Kokoro, with emotion and read-along
vibetome book.epub -c --annotate -r word --engine qwen   # Qwen3-TTS with a cast
```

| Option | Meaning |
|---|---|
| `--annotate` / `--annotate-only` | run the annotation pass, then synthesize / stop after writing the sidecar |
| `--ollama-url` / `--ollama-model` | server and model (defaults: `$OLLAMA_URL` / `$OLLAMA_MODEL`, else `http://localhost:11434` and `qwen2.5:7b-instruct`) |
| `--emotion-map FILE` | YAML or JSON emotion map (see below) |
| `--annotations FILE` | sidecar path (default `<output>/<book>.annotations.json`) |
| `--engine kokoro\|qwen`, `--cast FILE`, `--qwen-model ID` | voice engine; Qwen cast file (default `<output>/<book>.cast.json`) |
| `--chapters 3,5-7` | only these chapters (numbers from the `#` column of the chapter table) |

**The annotation file** (`<book>.annotations.json`) is keyed by chapter number and paragraph index and stores a
hash of each paragraph's text. Reruns reuse it without calling the LLM, an interrupted run resumes, and you can
hand-edit it: an entry is only replaced when its paragraph's text changes. An invalid edit is reported and spoken
as neutral, but left in the file for you to fix. Each span looks like this:

```json
{"type": "dialogue", "speaker": "Mara", "emotion": "fearful", "intensity": 0.7,
 "pause_after_ms": 300, "text": "“That’s a ship,”"}
```

The emotions are `neutral, happy, sad, angry, fearful, tense, tender, excited, somber, whisper`. If the LLM
returns invalid JSON, the request is retried once and then falls back to neutral. All LLM access lives in
`vibetome/llm_ollama.py`.

**The emotion map** (`data/emotion_map.yaml` in Docker, created from the defaults on first start) sets how each
emotion sounds. For Kokoro, every value describes full intensity and the annotation's intensity scales the offset
from `neutral`:

- speed = UI speed × (neutral.speed + (emotion.speed − neutral.speed) × intensity)
- pause after a span = pause_after_ms + neutral.pause_ms + (emotion.pause_ms − neutral.pause_ms) × intensity
- gain = neutral.gain + (emotion.gain − neutral.gain) × intensity
- voice = base voice blended with the emotion's `voices` by `mix × intensity`

For Qwen3-TTS, the `qwen:` section words the directions, and the pauses above still apply:

```yaml
narrator_voice: af_heart              # Kokoro: null = the voice picked with -v / in the UI
speakers:                             # Kokoro per-character voices; "|" separates name variants
  "Dr. Lewis|the doctor": am_adam
paragraph_pause_ms: 450               # silence between paragraphs
scene_break_ms: 1600                  # at scene breaks: ***, <hr/>, ornament images, blank lines
narration_intensity: 0.5              # narrator half as emotional as the dialogue (default 1.0)

emotions:
  sad:     {speed: 0.88, pause_ms: 250, gain: 0.95, voices: {af_nicole: 1.0}, mix: 0.4}
  whisper: {speed: 0.90, pause_ms: 200, gain: 0.60}

qwen:
  narration: "Calm, even audiobook narration."
  styles:
    sad: "sad and subdued, voice heavy"
```

Keys you leave out keep the defaults in `vibetome/emotion_map.default.yaml`. Annotated chapters carry a
fingerprint, so editing the annotations, the map or the cast regenerates exactly the chapters that changed.

## CLI

```
vibetome book.epub -v af_sky -c                 # Kokoro on the GPU
vibetome book.epub -c --engine qwen --annotate  # Qwen3-TTS with emotion and a cast
vibetome --help
```

`-p` picks chapters interactively, `-s` sets Kokoro's speed, `-o` the output folder. The CLI needs `ffmpeg` and
`espeak-ng` installed for the `.m4b`.

## Credits

VibeTome is a vibe-coded project: designed by a human, written almost entirely by Claude Code.

- **[audiblez](https://github.com/santinic/audiblez)** by [Claudio Santini](https://claudio.uk) (MIT). VibeTome
  started as a fork of it, and its e-book parsing, chapter detection, Kokoro pipeline and `.m4b` assembly are
  still at the core. Thank you!
- **[Alexandria Audiobook Generator](https://github.com/Finrandojin/alexandria-audiobook)** by Finrandojin (MIT).
  Hearing what Qwen3-TTS can do there, with per-line voice directions and a voice per character, is what led to
  VibeTome's Qwen3-TTS engine and cast. No code was copied; the ideas were.
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) by hexgrad (Apache 2.0),
  [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by the Qwen team (Apache 2.0),
  [MMS](https://ai.meta.com/blog/multilingual-model-speech-recognition/) forced alignment via torchaudio, and
  [Ollama](https://ollama.com) for local LLMs.

Distributed under the MIT licence; see [LICENSE](LICENSE).
