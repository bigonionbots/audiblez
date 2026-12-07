"""FastAPI web front end for VibeTome.

Run with `vibetome-web` (see main() below) or `uvicorn vibetome.web.app:app`.
Configuration via environment variables:
    VIBETOME_DATA_DIR    where uploads, jobs and outputs are stored (default ./vibetome-data)
    VIBETOME_DEVICE      default device for new jobs: 'auto' (first GPU, else CPU), 'cuda:N' or 'cpu'.
                         'cpu' also hides the GPUs entirely. Each job can pick its own device in the UI.
    VIBETOME_KEEP_WAVS   '1' keeps per-chapter wavs after the .m4b is built (default: delete them)
    VIBETOME_MAX_UPLOAD_MB  upload size limit (default 200)
    OLLAMA_URL / OLLAMA_MODEL  defaults for the optional emotion annotation pass
    OLLAMA_CAST_MODEL          default model for Qwen casting (empty: the annotation model)
The emotion map used for annotated books is DATA_DIR/emotion_map.yaml (created from the
packaged defaults on first start, so it can be edited).
"""
import argparse
import io
import json
import os
import re
import threading
from contextlib import asynccontextmanager
from pathlib import Path

if os.environ.get('VIBETOME_DEVICE', 'auto').lower() == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # must happen before torch is imported

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, Response, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from typing import Literal

from pydantic import BaseModel, Field

from vibetome.voices import voices, flags, flags_win
from vibetome.web.jobs import JobStore

STATIC_DIR = Path(__file__).parent / 'static'
DATA_DIR = Path(os.environ.get('VIBETOME_DATA_DIR', './vibetome-data')).resolve()
KEEP_WAVS = os.environ.get('VIBETOME_KEEP_WAVS', '0') == '1'
MAX_UPLOAD = int(os.environ.get('VIBETOME_MAX_UPLOAD_MB', '200')) * 1024 * 1024
ALL_VOICES = {v for vs in voices.values() for v in vs}
EMOTION_MAP = DATA_DIR / 'emotion_map.yaml'

store: JobStore = None
devices = []         # [{'id': 'cuda:0', 'name': ..., 'memory_gb': ...}, ..., {'id': 'cpu', ...}]
default_device = 'cpu'


def _detect_devices():
    import torch
    found = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        found.append({'id': f'cuda:{i}', 'kind': 'cuda', 'name': props.name,
                      'memory_gb': round(props.total_memory / 1024 ** 3, 1)})
    found.append({'id': 'cpu', 'kind': 'cpu', 'name': 'CPU', 'memory_gb': None})
    wanted = os.environ.get('VIBETOME_DEVICE', 'auto').lower()
    if wanted == 'cuda':
        wanted = 'cuda:0'
    ids = [d['id'] for d in found]
    if wanted not in ids:
        if wanted != 'auto':
            print(f'vibetome-web: VIBETOME_DEVICE={wanted} not available, using auto')
        wanted = ids[0]  # first GPU, or CPU if there is none
    return found, wanted


def _device_name(device_id):
    d = next((d for d in devices if d['id'] == device_id), None)
    return d['name'] if d else device_id


@asynccontextmanager
async def lifespan(_app):
    global store, devices, default_device
    import vibetome.core as core
    devices, default_device = _detect_devices()
    for d in devices:
        print(f"vibetome-web: device {d['id']}: {d['name']}" + (f" ({d['memory_gb']} GB)" if d['memory_gb'] else ''))
    print(f'vibetome-web: default device {default_device}, data in {DATA_DIR}')
    core.load_spacy()
    core.set_espeak_library()
    if not EMOTION_MAP.exists():
        import shutil
        from vibetome.emotion import DEFAULT_MAP_PATH
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DEFAULT_MAP_PATH, EMOTION_MAP)
        print(f'vibetome-web: wrote editable emotion map to {EMOTION_MAP}')
    store = JobStore(DATA_DIR, [d['id'] for d in devices], default_device, keep_wavs=KEEP_WAVS,
                     emotion_map=EMOTION_MAP)
    if 'gpus' in store.devices:  # a Qwen book can clone on every GPU at once
        gpus = [d for d in devices if d['kind'] == 'cuda']
        devices.insert(len(gpus), {'id': 'gpus', 'kind': 'multi', 'name': f'All {len(gpus)} GPUs',
                                   'memory_gb': round(sum(d['memory_gb'] for d in gpus), 1)})
    store.start_workers()
    yield


app = FastAPI(title='VibeTome', lifespan=lifespan)


def _job_or_404(job_id):
    try:
        return store.get(job_id)
    except KeyError:
        raise HTTPException(404, 'Job not found')


def _summary(job):
    return {k: v for k, v in job.items() if k != 'chapters'} | _extras(job) | {
        'selected_count': sum(1 for c in job['chapters'] if c['selected']),
        'done_count': sum(1 for c in job['chapters'] if c['status'] == 'done'),
    }


def _extras(job):
    return {
        'device_name': _device_name(job.get('device')),
        'queue_position': store.queue_position(job) if job['state'] == 'queued' else None,
        'cache_bytes': store.cache_size(job['id']),
    }


@app.get('/api/info')
def info():
    names = {'a': 'American English', 'b': 'British English', 'e': 'Spanish', 'f': 'French', 'h': 'Hindi',
             'i': 'Italian', 'j': 'Japanese', 'p': 'Brazilian Portuguese', 'z': 'Mandarin Chinese'}
    with store.lock:
        busy = {d: store.jobs[j]['title'] for d, j in store.running.items() if j in store.jobs}
    return {
        'devices': [d | {'busy_with': busy.get(d['id'])} for d in devices],
        'default_device': default_device,
        'languages': [{'code': code, 'name': names.get(code, flags_win.get(code, code)), 'flag': flags.get(code, ''),
                       'voices': vs} for code, vs in voices.items()],
        'default_voice': 'af_heart',
        'max_upload_mb': MAX_UPLOAD // (1024 * 1024),
        'ollama': {'url': os.environ.get('OLLAMA_URL') or 'http://localhost:11434',
                   'model': os.environ.get('OLLAMA_MODEL') or 'qwen2.5:7b-instruct',
                   'cast_model': os.environ.get('OLLAMA_CAST_MODEL') or ''},
        'emotion_map': str(EMOTION_MAP),
        'engines': _engines(),
    }


def _engines():
    from vibetome import tts_qwen
    return {
        'kokoro': {'available': True, 'label': 'Kokoro', 'speed': 'fast'},
        'qwen': {'available': tts_qwen.is_available(), 'label': 'Qwen3-TTS', 'speed': 'about 1x real time',
                 'models': [tts_qwen.base_model_id(), tts_qwen.design_model_id()],
                 'emotions': list(tts_qwen.REFERENCE_LINES)},
    }


@app.get('/api/ollama/models')
def ollama_models(url: str | None = None):
    """Models installed on an Ollama server, for the model picker."""
    from vibetome.llm_ollama import OllamaEngine, LLMError
    if url and not re.match(r'^https?://[^\s/]+(:\d+)?/?$', url):
        raise HTTPException(400, 'URL must look like http://host:11434')
    try:
        return {'models': OllamaEngine(url=url).list_models()}
    except LLMError as e:
        raise HTTPException(502, str(e))


@app.get('/api/jobs')
def list_jobs():
    return [_summary(j) for j in store.list()]


@app.post('/api/jobs')
async def upload(file: UploadFile = File(...)):
    if not (file.filename or '').lower().endswith('.epub'):
        raise HTTPException(400, 'Please upload an .epub file')
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f'File is larger than {MAX_UPLOAD // (1024 * 1024)} MB')
    try:
        return store.create_from_upload(file.filename, data)
    except Exception as e:
        raise HTTPException(400, f'Could not read this epub: {e}')


@app.get('/api/jobs/{job_id}')
def get_job(job_id: str):
    job = _job_or_404(job_id)
    return job | _extras(job)


class StartRequest(BaseModel):
    voice: str
    speed: float = Field(1.0, ge=0.5, le=2.0)
    chapters: list[int]
    device: str | None = None
    readalong: Literal['word', 'sentence', 'paragraph', 'off'] = 'word'
    annotate: bool = False
    annotate_only: bool = False
    ollama_url: str | None = Field(None, max_length=300)
    ollama_model: str | None = Field(None, max_length=200)
    cast_model: str | None = Field(None, max_length=200)   # casting with Qwen; empty = ollama_model
    engine: Literal['kokoro', 'qwen'] = 'kokoro'
    readalong_bitrate: Literal['32k', '48k', '64k'] = '48k'


@app.post('/api/jobs/{job_id}/start')
def start_job(job_id: str, req: StartRequest):
    _job_or_404(job_id)
    if req.voice not in ALL_VOICES:
        raise HTTPException(400, f'Unknown voice {req.voice}')
    if req.engine == 'qwen' and not _engines()['qwen']['available']:
        raise HTTPException(400, 'The Qwen3-TTS engine is not installed in this image')
    try:
        job = store.start(job_id, req.voice, req.speed, req.chapters, req.device,
                          None if req.readalong == 'off' else req.readalong,
                          annotation={'annotate': req.annotate, 'annotate_only': req.annotate_only,
                                      'ollama_url': req.ollama_url, 'ollama_model': req.ollama_model,
                                      'cast_model': req.cast_model},
                          engine=req.engine, readalong_bitrate=req.readalong_bitrate)
        return job | _extras(job)
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.post('/api/jobs/{job_id}/cancel')
def cancel_job(job_id: str):
    _job_or_404(job_id)
    job = store.cancel(job_id)
    return job | _extras(job)


@app.post('/api/jobs/{job_id}/free-space')
def free_space(job_id: str):
    """Delete a book's per-chapter audio (kept so re-runs only redo changed chapters)."""
    _job_or_404(job_id)
    try:
        freed = store.free_space(job_id)
    except ValueError as e:
        raise HTTPException(409, str(e))
    job = store.get(job_id)
    return job | _extras(job) | {'freed_bytes': freed}


@app.delete('/api/jobs/{job_id}')
def delete_job(job_id: str):
    _job_or_404(job_id)
    try:
        store.delete(job_id)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {'ok': True}


@app.get('/api/jobs/{job_id}/cover')
def cover(job_id: str):
    job = _job_or_404(job_id)
    path = store.dir(job_id) / 'cover'
    if not path.exists():
        raise HTTPException(404, 'No cover')
    return FileResponse(path, media_type=job.get('cover_type') or 'image/jpeg',
                        headers={'Cache-Control': 'max-age=86400'})


def _download_name(job):
    name = re.sub(r'[^\w\- .,()\'&]+', '', job['title']).strip() or 'audiobook'
    return f'{name[:120]}.m4b'


@app.get('/api/jobs/{job_id}/audio')
def audio(job_id: str, download: bool = False):
    job = _job_or_404(job_id)
    path = store.dir(job_id) / 'out' / 'book.m4b'
    if job['state'] != 'done' or not path.exists():
        raise HTTPException(404, 'Audiobook not ready')
    # FileResponse supports Range requests, so the browser player can seek.
    return FileResponse(path, media_type='audio/mp4',
                        filename=_download_name(job),
                        content_disposition_type='attachment' if download else 'inline')


@app.get('/api/jobs/{job_id}/epub')
def readalong_epub(job_id: str):
    job = _job_or_404(job_id)
    path = store.dir(job_id) / 'out' / 'book_readalong.epub'
    if job['state'] != 'done' or not job.get('epub_size') or not path.exists():
        raise HTTPException(404, 'Read-along EPUB not available')
    return FileResponse(path, media_type='application/epub+zip',
                        filename=_download_name(job)[:-4] + ' (read-along).epub')


@app.get('/api/jobs/{job_id}/chapters/{chapter_index}/text')
def get_chapter_text(job_id: str, chapter_index: int):
    _job_or_404(job_id)
    try:
        return store.chapter_text(job_id, chapter_index)
    except KeyError:
        raise HTTPException(404, 'Section not found')


class ChapterEdits(BaseModel):
    # block index -> text. Paragraphs left out are reverted to the original; {} reverts the section.
    paragraphs: dict[int, str] = Field(default_factory=dict)


@app.put('/api/jobs/{job_id}/chapters/{chapter_index}/text')
def put_chapter_text(job_id: str, chapter_index: int, req: ChapterEdits):
    _job_or_404(job_id)
    try:
        job = store.set_chapter_edits(job_id, chapter_index, req.paragraphs)
    except KeyError:
        raise HTTPException(404, 'Section not found')
    except ValueError as e:
        raise HTTPException(409, str(e))
    return {'job': job | _extras(job), 'text': store.chapter_text(job_id, chapter_index)}


@app.get('/api/jobs/{job_id}/chapters/{chapter_index}/annotations')
def get_chapter_annotations(job_id: str, chapter_index: int):
    _job_or_404(job_id)
    try:
        return store.chapter_annotations(job_id, chapter_index)
    except KeyError:
        raise HTTPException(404, 'Section not found')
    except ValueError as e:
        raise HTTPException(409, str(e))


def _annotation_action(job_id, chapter_index, action, block, **kw):
    from vibetome.llm_ollama import LLMError
    _job_or_404(job_id)
    try:
        return store.edit_annotation(job_id, chapter_index, action, block, **kw)
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'"))
    except LLMError as e:
        raise HTTPException(502, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


class SpanEdit(BaseModel):
    span: int
    emotion: str | None = None
    intensity: float | None = None
    pause_after_ms: int | None = None
    speaker: str | None = None
    clear_speaker: bool = False   # set the speaker to null
    as_narration: bool | None = None  # quoted text that is part of the narration, not speech


@app.put('/api/jobs/{job_id}/chapters/{chapter_index}/annotations/{block}')
def put_span(job_id: str, chapter_index: int, block: int, req: SpanEdit):
    fields = {k: v for k, v in req.model_dump().items() if v is not None and k not in ('span', 'clear_speaker')}
    if req.clear_speaker:
        fields['speaker'] = None
    return _annotation_action(job_id, chapter_index, 'update', block, span_index=req.span, fields=fields)


@app.post('/api/jobs/{job_id}/chapters/{chapter_index}/annotations/{block}/revert')
def revert_annotation(job_id: str, chapter_index: int, block: int):
    return _annotation_action(job_id, chapter_index, 'revert', block)


@app.post('/api/jobs/{job_id}/chapters/{chapter_index}/annotations/{block}/reannotate')
def reannotate(job_id: str, chapter_index: int, block: int):
    return _annotation_action(job_id, chapter_index, 'reannotate', block)


@app.get('/api/jobs/{job_id}/annotations')
def get_annotations(job_id: str):
    job = _job_or_404(job_id)
    path = store.dir(job_id) / 'out' / 'book.annotations.json'
    if not path.exists():
        raise HTTPException(404, 'No annotations yet')
    return FileResponse(path, media_type='application/json',
                        filename=_download_name(job)[:-4] + '.annotations.json')


@app.put('/api/jobs/{job_id}/annotations')
async def put_annotations(job_id: str, file: UploadFile = File(...)):
    """Replace the sidecar with a hand-edited copy. The next run uses it; paragraphs whose
    text no longer matches are re-annotated, invalid entries fall back to neutral."""
    from vibetome.annotations import FORMAT, LEGACY_FORMATS
    job = _job_or_404(job_id)
    if job['state'] in ('queued', 'running'):
        raise HTTPException(409, 'Wait for the job to finish (or cancel it) before uploading annotations')
    data = await file.read(20 * 1024 * 1024 + 1)
    try:
        parsed = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise HTTPException(400, f'Not valid JSON: {e}')
    if not isinstance(parsed, dict) or parsed.get('format') not in (FORMAT, *LEGACY_FORMATS) or not isinstance(parsed.get('chapters'), dict):
        raise HTTPException(400, 'This is not a VibeTome annotations file')
    path = store.dir(job_id) / 'out' / 'book.annotations.json'
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    with store.lock:
        job['annotations_size'] = len(data)
        store.save(job)
    return job | _extras(job)


@app.get('/api/jobs/{job_id}/log', response_class=PlainTextResponse)
def log(job_id: str, tail: int = 300):
    _job_or_404(job_id)
    path = store.dir(job_id) / 'log.txt'
    if not path.exists():
        return ''
    with open(path, 'rb') as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 256 * 1024))
        lines = f.read().decode('utf-8', errors='replace').splitlines()
    return '\n'.join(lines[-tail:])


class PreviewRequest(BaseModel):
    voice: str
    speed: float = Field(1.0, ge=0.5, le=2.0)
    text: str = Field(..., min_length=1, max_length=600)
    device: str | None = None


_pipelines = {}
_preview_lock = threading.Lock()


@app.post('/api/preview')
def preview(req: PreviewRequest):
    """Synthesize a short sample. Runs in FastAPI's threadpool, alongside the job workers."""
    if req.voice not in ALL_VOICES:
        raise HTTPException(400, f'Unknown voice {req.voice}')
    device = req.device or default_device
    if device not in {d['id'] for d in devices}:
        raise HTTPException(400, f'Unknown device {device}')
    if device == 'gpus':  # a preview runs on one card
        from vibetome.web.jobs import freest_gpu
        device = freest_gpu(store.gpus)
    import numpy as np
    import soundfile
    from kokoro import KPipeline
    import vibetome.core as core
    with _preview_lock:
        key = (req.voice[0], device)
        if key not in _pipelines:
            _pipelines[key] = KPipeline(lang_code=key[0], repo_id='hexgrad/Kokoro-82M', device=device)
        segments = core.gen_audio_segments(_pipelines[key], req.text, req.voice, req.speed)
    if not segments:
        raise HTTPException(400, 'Nothing to say')
    buf = io.BytesIO()
    soundfile.write(buf, np.concatenate(segments), core.sample_rate, format='WAV')
    return Response(buf.getvalue(), media_type='audio/wav')



# ---------- Qwen3-TTS cast ----------

class VoiceEdit(BaseModel):
    description: str | None = Field(None, max_length=400)
    reseed: bool = False


class CastEdit(BaseModel):
    accent: str | None = Field(None, max_length=120)
    narrator: VoiceEdit | None = None
    other: VoiceEdit | None = None
    # speaker name -> {"as": "own" | character name | "@narrator" | "@other" | null, "description", "reseed"}
    speakers: dict[str, dict] | None = None


class CastSuggest(BaseModel):
    ollama_url: str | None = Field(None, max_length=300)
    ollama_model: str | None = Field(None, max_length=200)


class CastPreview(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)   # a speaker, '@narrator' or '@other'
    emotion: str | None = None
    device: str | None = None


def _cast_action(job_id, action, **kw):
    _job_or_404(job_id)
    from vibetome.llm_ollama import LLMError
    try:
        return store.cast(job_id, action, **kw)
    except ValueError as e:
        raise HTTPException(409 if 'Wait for' in str(e) or 'once the run' in str(e) else 400, str(e))
    except LLMError as e:
        raise HTTPException(502, str(e))


@app.get('/api/jobs/{job_id}/cast')
def get_cast(job_id: str):
    return _cast_action(job_id, 'view')


@app.put('/api/jobs/{job_id}/cast')
def put_cast(job_id: str, req: CastEdit):
    return _cast_action(job_id, 'save', accent=req.accent,
                        narrator=req.narrator.model_dump() if req.narrator else None,
                        other=req.other.model_dump() if req.other else None, speakers=req.speakers)


@app.post('/api/jobs/{job_id}/cast/suggest')
def suggest_cast(job_id: str, req: CastSuggest):
    return _cast_action(job_id, 'suggest', ollama_url=req.ollama_url, ollama_model=req.ollama_model)


class CastDescribe(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    ollama_url: str | None = Field(None, max_length=300)
    ollama_model: str | None = Field(None, max_length=200)


@app.post('/api/jobs/{job_id}/cast/describe')
def describe_cast(job_id: str, req: CastDescribe):
    """Rewrite one character's voice description from the book (the LLM reads what the narration says about them)."""
    return _cast_action(job_id, 'describe', name=req.name, ollama_url=req.ollama_url, ollama_model=req.ollama_model)


@app.post('/api/jobs/{job_id}/cast/preview')
def preview_cast(job_id: str, req: CastPreview):
    """A voice's reference clip (the clip the run clones from). Creating a new one loads the
    VoiceDesign model the first time, which takes a while."""
    if not _engines()['qwen']['available']:
        raise HTTPException(400, 'The Qwen3-TTS engine is not installed in this image')
    if req.device and req.device not in {d['id'] for d in devices}:
        raise HTTPException(400, f'Unknown device {req.device}')
    path = _cast_action(job_id, 'preview', name=req.name, emotion=req.emotion, device=req.device)
    return FileResponse(path, media_type='audio/wav')


# ---------- connections: Audiobookshelf and OPDS ----------

class AbsSettings(BaseModel):
    url: str | None = Field(None, max_length=500)
    api_key: str | None = Field(None, max_length=2000)   # None keeps the stored key, "" clears it
    library_id: str | None = Field(None, max_length=200)
    folder_id: str | None = Field(None, max_length=200)
    include_epub: bool | None = None


class OpdsSettings(BaseModel):
    url: str | None = Field(None, max_length=500)
    username: str | None = Field(None, max_length=200)
    password: str | None = Field(None, max_length=500)   # None keeps the stored password, "" clears it


class SettingsEdit(BaseModel):
    abs: AbsSettings | None = None
    opds: OpdsSettings | None = None


@app.get('/api/settings')
def get_settings():
    from vibetome.web import settings as cfg
    return cfg.public(cfg.load(DATA_DIR))


@app.put('/api/settings')
def put_settings(req: SettingsEdit):
    from vibetome.web import settings as cfg
    changes = {k: v.model_dump(exclude_unset=True) for k, v in (('abs', req.abs), ('opds', req.opds)) if v}
    return cfg.public(cfg.update(DATA_DIR, changes))


class AbsTest(BaseModel):
    url: str | None = Field(None, max_length=500)
    api_key: str | None = Field(None, max_length=2000)


@app.post('/api/integrations/abs/test')
def abs_test(req: AbsTest):
    """Check a URL and key (or the saved ones) and list the book libraries with their folders."""
    from vibetome.integrations import audiobookshelf as absmod
    from vibetome.web import settings as cfg
    saved = cfg.load(DATA_DIR)['abs']
    try:
        client = absmod.Audiobookshelf(req.url or saved.get('url'), req.api_key or saved.get('api_key'))
        return {'user': client.me(), 'libraries': client.libraries()}
    except absmod.ABSError as e:
        raise HTTPException(502 if e.status is None else 400, str(e))


class AbsSend(BaseModel):
    overwrite: bool = False
    include_epub: bool | None = None


@app.post('/api/jobs/{job_id}/abs')
def send_to_abs(job_id: str, req: AbsSend):
    _job_or_404(job_id)
    try:
        job = store.send_to_abs(job_id, overwrite=req.overwrite, include_epub=req.include_epub)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return job | _extras(job)


def _opds():
    from vibetome.integrations import opds
    from vibetome.web import settings as cfg
    conf = cfg.load(DATA_DIR)['opds']
    try:
        return opds.OPDS(conf.get('url'), conf.get('username'), conf.get('password'))
    except opds.OPDSError as e:
        raise HTTPException(400, str(e))


def _opds_call(fn):
    from vibetome.integrations import opds
    try:
        return fn()
    except opds.OPDSError as e:
        raise HTTPException(502, str(e))


@app.get('/api/opds/feed')
def opds_feed(url: str | None = None):
    client = _opds()
    return _opds_call(lambda: client.feed(url))


@app.get('/api/opds/search')
def opds_search(q: str, url: str | None = None):
    if not q.strip():
        raise HTTPException(400, 'Type something to search for')
    client = _opds()
    return _opds_call(lambda: client.search(q.strip()[:200], url))


@app.get('/api/opds/image')
def opds_image(url: str):
    """Cover thumbnails, fetched with the catalog's login (the browser doesn't have it)."""
    client = _opds()
    data, ctype, _, _ = _opds_call(lambda: client.fetch(url, max_bytes=5 << 20))
    if not ctype.startswith('image/'):
        raise HTTPException(415, 'Not an image')
    return Response(data, media_type=ctype.split(';')[0], headers={'Cache-Control': 'private, max-age=86400'})


class OpdsImport(BaseModel):
    url: str = Field(..., max_length=2000)


@app.post('/api/opds/import')
def opds_import(req: OpdsImport):
    """Download an EPUB from the catalog and create a book from it, as an upload would."""
    client = _opds()
    name, data = _opds_call(lambda: client.download(req.url, MAX_UPLOAD))
    try:
        return store.create_from_upload(name, data)
    except Exception as e:
        raise HTTPException(400, f'Could not read this epub: {e}')


app.mount('/', StaticFiles(directory=STATIC_DIR, html=True), name='static')


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description='VibeTome web UI')
    parser.add_argument('--host', default=os.environ.get('VIBETOME_HOST', '127.0.0.1'))
    parser.add_argument('--port', type=int, default=int(os.environ.get('VIBETOME_PORT', '8000')))
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
