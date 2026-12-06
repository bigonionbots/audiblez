# Audiblez: Generate  audiobooks from e-books

[![Installing via pip and running](https://github.com/santinic/audiblez/actions/workflows/pip-install.yaml/badge.svg)](https://github.com/santinic/audiblez/actions/workflows/pip-install.yaml)
[![Git clone and run](https://github.com/santinic/audiblez/actions/workflows/git-clone-and-run.yml/badge.svg)](https://github.com/santinic/audiblez/actions/workflows/git-clone-and-run.yml)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/audiblez)
![PyPI - Version](https://img.shields.io/pypi/v/audiblez)

### v4 Now with Graphical interface, CUDA support, and many languages!

![Audiblez GUI on MacOSX](./imgs/mac.png)

Audiblez generates `.m4b` audiobooks from regular `.epub` e-books,
using Kokoro's high-quality speech synthesis.

[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) is a recently published text-to-speech model with just 82M params and very natural sounding output.
It's released under Apache licence and it was trained on < 100 hours of audio.
It currently supports these languages: 🇺🇸 🇬🇧 🇪🇸 🇫🇷 🇮🇳 🇮🇹 🇯🇵 🇧🇷 🇨🇳

On a Google Colab's T4 GPU via Cuda, **it takes about 5 minutes to convert "Animal's Farm" by Orwell** (which is about 160,000 characters) to audiobook, at a rate of about 600 characters per second.

On my M2 MacBook Pro, on CPU, it takes about 1 hour, at a rate of about 60 characters per second.


## How to install the Command Line tool

If you have Python 3 on your computer, you can install it with pip.
You also need `espeak-ng` and `ffmpeg` installed on your machine:

```bash
sudo apt install ffmpeg espeak-ng                   # on Ubuntu/Debian 🐧
pip install audiblez
```

```bash
brew install ffmpeg espeak-ng                       # on Mac 🍏
pip install audiblez
```

Then you can convert an .epub directly with:

```
audiblez book.epub -v af_sky
```

It will first create a bunch of `book_chapter_1.wav`, `book_chapter_2.wav`, etc. files in the same directory,
and at the end it will produce a `book.m4b` file with the whole book you can listen with VLC or any
audiobook player.
It will only produce the `.m4b` file if you have `ffmpeg` installed on your machine.

## How to run the GUI

The GUI is a simple graphical interface to use audiblez.
You need some extra dependencies to run the GUI:

```
sudo apt install ffmpeg espeak-ng 
sudo apt install libgtk-3-dev        # just for Ubuntu/Debian 🐧, Windows/Mac don't need this
  
pip install audiblez pillow wxpython
```

Then you can run the GUI with:
```
audiblez-ui
```

## How to run the Web UI in Docker (with CUDA)

This fork adds a browser-based UI (`audiblez-web`, FastAPI) and a Docker image that runs it on an NVIDIA GPU.
You need Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
docker compose up -d --build
# then open http://localhost:8300
```

Upload an `.epub`, pick a voice, speed and chapters (you can preview the voice first), and press Start.
Click **📖 Text** on a section to read it. Unlock it to fix or remove paragraphs before generating; every edit
can be reverted to the original, and the uploaded file itself is never changed.
Jobs run one at a time in the background and their state is kept in `./data`, so you can close the browser.
If the container restarts, unfinished jobs resume from the last completed chapter.
When a book is done you can play the `.m4b` in the browser or download it.

### Read-along EPUBs

By default each book also produces a **read-along EPUB**: a copy of the original e-book with the audio built in
(EPUB 3 Media Overlays), so reading apps that support it (Thorium, Apple Books, BookFusion, …) highlight the text as it's read.
Because Audiblez generates the speech from the book's own text, the timings are exact, and no separate alignment
step (like StoryTeller's) is needed. In each book's settings you can choose **word** highlighting (the default),
**paragraph** highlighting, or turn it off. Kokoro only provides word timings for English voices, so other languages
highlight sentence by sentence. From the CLI use `--readalong word|sentence|paragraph`.

Settings (environment variables, see `docker-compose.yml`):

| Variable | Default | Meaning |
|---|---|---|
| `AUDIBLEZ_DEVICE` | `auto` | default device for new books: `auto` (first GPU), `cuda:0`, `cuda:1`, … or `cpu` (`cpu` also hides the GPUs) |
| `AUDIBLEZ_KEEP_WAVS` | `0` | `1` keeps the per-chapter `.wav` files after the `.m4b` is built |
| `AUDIBLEZ_MAX_UPLOAD_MB` | `200` | upload size limit |
| `AUDIBLEZ_DATA_DIR` | `/data` | where books, job state and outputs are stored |

With several GPUs, each book's settings include a **Device** dropdown (any GPU, or CPU). Books on different GPUs are generated in parallel, and books on the same GPU wait in that GPU's queue. By default all GPUs are passed to the container (`count: all`). Use `device_ids` in `docker-compose.yml` to expose only some of them. For a CPU-only image:
`docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu -t audiblez-web .` and drop the `deploy:` block.

The web UI has no authentication. Don't expose it to the internet without putting a reverse proxy with auth in front of it.

Without Docker: `pip install ".[web]"` and run `audiblez-web --host 0.0.0.0 --port 8000`.

## Emotion annotation (optional, local LLM)

Kokoro has no emotion input: it only takes phonemes, a voice (a style vector) and a speed. With
`--annotate`, a local LLM served by [Ollama](https://ollama.com) first reads the book, paragraph by
paragraph. Each paragraph is split into narration and dialogue (quoted text), and the LLM labels every
span with an emotion, an intensity and a pause. Each span is then spoken with its own **voice blend,
speed, loudness and pauses** taken from an emotion map. Without `--annotate`, nothing changes.

```bash
docker compose up -d ollama                              # or any Ollama server
docker exec ollama ollama pull qwen2.5:7b-instruct       # once

audiblez book.epub -v af_heart --annotate-only           # LLM pass only: writes book.annotations.json
# ...look at / hand-edit book.annotations.json...
audiblez book.epub -v af_heart --annotate --emotion-map my_emotions.yaml
```

| Option | Meaning |
|---|---|
| `--annotate` | run the annotation pass, then synthesize with it |
| `--annotate-only` | run the annotation pass and write the sidecar, no audio |
| `--ollama-url` / `--ollama-model` | server and model (defaults: `$OLLAMA_URL` / `$OLLAMA_MODEL`, else `http://localhost:11434` and `qwen2.5:7b-instruct`) |
| `--emotion-map FILE` | YAML or JSON emotion map (defaults below) |
| `--annotations FILE` | sidecar path (default `<output>/<book>.annotations.json`) |
| `--chapters 3,5-7` | only these chapters (numbers from the `#` column of the chapter table) |

In the web UI, the same options are under **Emotion annotation** in each book's settings. The emotion
map is `data/emotion_map.yaml`, created from the defaults on first start. You can also download the
annotation file there, edit it and upload it again.

To review annotations without touching JSON, open a section with **📖 Text** and switch to **Emotions**.
Spans are tinted by emotion (deeper for higher intensity, fainter for narration), long pauses show as ticks,
and the legend counts and filters each emotion. **⚑ Needs review** steps through dialogue without a speaker,
paragraphs the LLM failed on, invalid entries, and paragraphs whose text changed since annotation (hatched;
**Re-annotate now** asks Ollama for just that paragraph). Unlock the section and click a span to change its
emotion, intensity, pause or speaker. A hand-edited paragraph keeps the LLM's version and can always be
reverted to it. Edits change the chapter's fingerprint, so the next run re-voices only those chapters.

**The annotation file** (`<book>.annotations.json`) is keyed by chapter number (the `#` column of the chapter table) and paragraph index (from 0) and stores a
hash of each paragraph's text. Reruns reuse it without calling the LLM, an interrupted run resumes, and you can
hand-edit it: an entry is only replaced when its paragraph's text changes. An invalid edit (say, an unknown
emotion) is reported and spoken as neutral, but left in the file for you to fix. Each span looks like this:

```json
{"type": "dialogue", "speaker": "Mara", "emotion": "fearful", "intensity": 0.7,
 "pause_after_ms": 300, "text": "“That’s a ship,”"}
```

The emotions are `neutral, happy, sad, angry, fearful, tense, tender, excited, somber, whisper`. The file
doesn't depend on Kokoro, so another TTS engine could read the same annotations. If the LLM returns invalid
JSON, the request is retried once and then falls back to neutral. All LLM access lives in
`audiblez/llm_ollama.py`, so another LLM engine can be swapped in.

**The emotion map** sets how each emotion sounds. Every value describes full intensity, and the annotation's
intensity scales the offset from `neutral`:

- speed = UI speed × (neutral.speed + (emotion.speed − neutral.speed) × intensity)
- pause after a span = pause_after_ms + neutral.pause_ms + (emotion.pause_ms − neutral.pause_ms) × intensity
- gain = neutral.gain + (emotion.gain − neutral.gain) × intensity
- voice = base voice blended with the emotion's `voices` by `mix × intensity`

Blended voices are weighted sums of Kokoro voicepacks, cached per blend. Sample `emotion_map.yaml`:

```yaml
narrator_voice: af_heart              # null = the voice picked with -v / in the UI
dialogue_voice: {af_heart: 0.6, af_bella: 0.4}
speakers:                             # per-character voices; "|" separates name variants
  Mara: af_nicole
  "Dr. Lewis|the doctor": am_adam
  Captain Reyes: {am_onyx: 0.7, am_michael: 0.3}

paragraph_pause_ms: 450               # silence between paragraphs
scene_break_ms: 1600                  # at scene breaks: ***, <hr/>, ornament images, blank lines
narration_intensity: 0.5              # narrator half as emotional as the dialogue (default 1.0)

emotions:
  neutral: {speed: 1.00, pause_ms: 0,   gain: 1.00}
  happy:   {speed: 1.08, pause_ms: 0,   gain: 1.00, voices: {af_bella: 1.0}, mix: 0.3}
  sad:     {speed: 0.88, pause_ms: 250, gain: 0.95, voices: {af_nicole: 1.0}, mix: 0.4}
  angry:   {speed: 1.10, pause_ms: 100, gain: 1.10}
  fearful: {speed: 1.10, pause_ms: 150, gain: 0.95}
  tense:   {speed: 1.04, pause_ms: 200, gain: 1.00}
  tender:  {speed: 0.92, pause_ms: 150, gain: 0.90, voices: {af_nicole: 1.0}, mix: 0.3}
  excited: {speed: 1.15, pause_ms: 0,   gain: 1.05}
  somber:  {speed: 0.85, pause_ms: 350, gain: 0.95}
  whisper: {speed: 0.90, pause_ms: 200, gain: 0.60, voices: {af_nicole: 1.0}, mix: 0.6}
```

Keys you leave out keep the defaults in `audiblez/emotion_map.default.yaml`, which has no voice blends
because voices are language-specific. Annotated chapters are written as `*.emo.wav` with a fingerprint,
so editing the annotations or the map regenerates exactly the chapters that changed. Chapter markers in
the `.m4b` work as usual. Annotation combines with read-along EPUBs (`--annotate --readalong word`): the
highlighting follows the emotional delivery, pauses included.

## How to run on Windows

After many trials, on Windows we recommend to install audiblez in a Python venv:

1. Open a Windows terminal
2. Create anew folder: `mkdir audiblez`
3. Enter the folder: `cd audiblez`
4. Create a venv: `python -m venv venv`
5. Activate the venv: `.\venv\Scripts\Activate.ps1`
6. Install the dependencies: `pip install audiblez pillow wxpython`
7. Now you can run `audiblez` or `audiblez-ui`
8. For Cuda support, you need to install Pytorch accordingly: https://pytorch.org/get-started/locally/


## Speed

By default the audio is generated using a normal speed, but you can make it up to twice slower or faster by specifying a speed argument between 0.5 to 2.0:

```
audiblez book.epub -v af_sky -s 1.5
```

## Supported Voices

Use `-v` option to specify the voice to use. Available voices are listed here.
The first letter is the language code and the second is the gender of the speaker e.g. `im_nicola` is an italian male voice.

[For hearing samples of Kokoro-82M voices, go here](https://claudio.uk/posts/audiblez-v4.html)

| Language                  | Voices                                                                                                                                                                                                                                     |
|---------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 🇺🇸 American English     | `af_alloy`, `af_aoede`, `af_bella`, `af_heart`, `af_jessica`, `af_kore`, `af_nicole`, `af_nova`, `af_river`, `af_sarah`, `af_sky`, `am_adam`, `am_echo`, `am_eric`, `am_fenrir`, `am_liam`, `am_michael`, `am_onyx`, `am_puck`, `am_santa` |
| 🇬🇧 British English      | `bf_alice`, `bf_emma`, `bf_isabella`, `bf_lily`, `bm_daniel`, `bm_fable`, `bm_george`, `bm_lewis`                                                                                                                                          |
| 🇪🇸 Spanish              | `ef_dora`, `em_alex`, `em_santa`                                                                                                                                                                                                           |
| 🇫🇷 French               | `ff_siwis`                                                                                                                                                                                                                                 |
| 🇮🇳 Hindi                | `hf_alpha`, `hf_beta`, `hm_omega`, `hm_psi`                                                                                                                                                                                                |
| 🇮🇹 Italian              | `if_sara`, `im_nicola`                                                                                                                                                                                                                     |
| 🇯🇵 Japanese             | `jf_alpha`, `jf_gongitsune`, `jf_nezumi`, `jf_tebukuro`, `jm_kumo`                                                                                                                                                                         |
| 🇧🇷 Brazilian Portuguese | `pf_dora`, `pm_alex`, `pm_santa`                                                                                                                                                                                                           |
| 🇨🇳 Mandarin Chinese     | `zf_xiaobei`, `zf_xiaoni`, `zf_xiaoxiao`, `zf_xiaoyi`, `zm_yunjian`, `zm_yunxi`, `zm_yunxia`, `zm_yunyang`                                                                                                                                 |

For more detaila about voice quality, check this document: [Kokoro-82M voices](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md)

## How to run on GPU

By default, audiblez runs on CPU. If you pass the option `--cuda` it will try to use the Cuda device via Torch.

Check out this example: [Audiblez running on a Google Colab Notebook with Cuda ](https://colab.research.google.com/drive/164PQLowogprWQpRjKk33e-8IORAvqXKI?usp=sharing]).

We don't currently support Apple Silicon, as there is not yet a Kokoro implementation in MLX. As soon as it will be available, we will support it.

## Manually pick chapters to convert

Sometimes you want to manually select which chapters/sections in the e-book to read out loud.
To do so, you can use `--pick` to interactively choose the chapters to convert (without running the GUI).


## Help page

For all the options available, you can check the help page `audiblez --help`:

```
usage: audiblez [-h] [-v VOICE] [-p] [-s SPEED] [-c] [-o FOLDER] epub_file_path

positional arguments:
  epub_file_path        Path to the epub file

options:
  -h, --help            show this help message and exit
  -v VOICE, --voice VOICE
                        Choose narrating voice: a, b, e, f, h, i, j, p, z
  -p, --pick            Interactively select which chapters to read in the audiobook
  -s SPEED, --speed SPEED
                        Set speed from 0.5 to 2.0
  -c, --cuda            Use GPU via Cuda in Torch if available
  -o FOLDER, --output FOLDER
                        Output folder for the audiobook and temporary files

example:
  audiblez book.epub -l en-us -v af_sky

to use the GUI, run:
  audiblez-ui
```

## Author

by [Claudio Santini](https://claudio.uk) in 2025, distributed under MIT licence.

Related Article: [Audiblez v4: Generate Audiobooks from E-books](https://claudio.uk/posts/audiblez-v4.html)
