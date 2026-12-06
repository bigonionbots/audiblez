"""Qwen3-TTS as a second voice engine: natural, directable voices, about 1x real time.

Where Kokoro approximates emotion with voice blends, speed and gain (emotion.py), Qwen3-TTS
(CustomVoice model) takes a spoken direction per line, e.g. "Very tense and urgent, low and
controlled." This module turns the same emotion annotations into those directions and gives
each character a voice from the cast.

    QwenTTS(device)                 the model; batched generation that splits a batch on OOM
    Cast                            narrator / default dialogue / per-speaker preset voices
    instruct(span, emap)            annotation -> direction (wording in emotion_map 'qwen:')
    plan_chapter(...)               the chapter as units: text, voice, direction, pauses
    synthesize_chapter(...)         audio (+ read-along timings via align.Aligner)

The cast is stored next to the annotations as <book>.cast.json and is hand-editable:
    {"narrator": "serena", "dialogue": "aiden",
     "speakers": {"Roquat|Lord Roquat|the gnome king": {"voice": "uncle_fu", "source": "user"}}}
"""
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = 'Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice'
SAMPLE_RATE = 24000
MAX_UNIT_CHARS = 400        # longer spans are split at sentence boundaries
CHARS_PER_SEC = 13          # rough generation speed on a mid-range GPU, for the ETA

# The CustomVoice model's built-in speakers. Every voice speaks every supported language;
# 'native' is the language it sounds most natural in.
PRESETS = {
    'serena':   {'label': 'Serena', 'gender': 'female', 'age': 'young', 'native': 'Chinese',
                 'description': 'Warm, gentle young female voice'},
    'vivian':   {'label': 'Vivian', 'gender': 'female', 'age': 'young', 'native': 'Chinese',
                 'description': 'Bright, slightly edgy young female voice'},
    'sohee':    {'label': 'Sohee', 'gender': 'female', 'age': 'adult', 'native': 'Korean',
                 'description': 'Warm female voice with rich emotion'},
    'ono_anna': {'label': 'Ono Anna', 'gender': 'female', 'age': 'young', 'native': 'Japanese',
                 'description': 'Playful female voice with a light, nimble timbre'},
    'ryan':     {'label': 'Ryan', 'gender': 'male', 'age': 'adult', 'native': 'English',
                 'description': 'Dynamic male voice with strong rhythmic drive'},
    'aiden':    {'label': 'Aiden', 'gender': 'male', 'age': 'young', 'native': 'English',
                 'description': 'Sunny American male voice with a clear midrange'},
    'uncle_fu': {'label': 'Uncle Fu', 'gender': 'male', 'age': 'old', 'native': 'Chinese',
                 'description': 'Seasoned male voice with a low, mellow timbre'},
    'dylan':    {'label': 'Dylan', 'gender': 'male', 'age': 'young', 'native': 'Chinese',
                 'description': 'Youthful male voice with a clear, natural timbre'},
    'eric':     {'label': 'Eric', 'gender': 'male', 'age': 'adult', 'native': 'Chinese',
                 'description': 'Lively male voice with a slightly husky brightness'},
}
DEFAULT_NARRATOR = 'serena'
DEFAULT_DIALOGUE = 'aiden'
NARRATOR = 'narrator'  # a speaker's voice may be this: read in the narrator's voice

# Book language (dc:language) -> the model's language names.
LANGUAGES = {'en': 'English', 'zh': 'Chinese', 'fr': 'French', 'de': 'German', 'it': 'Italian', 'ja': 'Japanese',
             'ko': 'Korean', 'pt': 'Portuguese', 'ru': 'Russian', 'es': 'Spanish'}


def language_for(code):
    return LANGUAGES.get((code or 'en').split('-')[0].lower(), 'English')


def is_available():
    try:
        import importlib.util
        return importlib.util.find_spec('qwen_tts') is not None
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Cast
# ---------------------------------------------------------------------------

def check_voice(voice, allow_narrator=True):
    v = str(voice or '').strip().lower()
    if v in PRESETS or (allow_narrator and v == NARRATOR):
        return v
    raise ValueError(f'Unknown Qwen voice {voice!r} (choose from {", ".join(PRESETS)})')


class Cast:
    def __init__(self, data=None):
        data = data or {}
        self.narrator = check_voice(data.get('narrator') or DEFAULT_NARRATOR, allow_narrator=False)
        self.dialogue = check_voice(data.get('dialogue') or DEFAULT_DIALOGUE)
        self.speakers = {}  # "A|B" -> {"voice": ..., "source": "user"|"auto", ...}
        self._lookup = {}
        for names, entry in (data.get('speakers') or {}).items():
            if isinstance(entry, str):
                entry = {'voice': entry}
            entry = dict(entry, voice=check_voice(entry.get('voice')))
            self.speakers[names] = entry
            for name in str(names).split('|'):
                if name.strip():
                    self._lookup[name.strip().lower()] = entry['voice']

    def to_json(self):
        return {'narrator': self.narrator, 'dialogue': self.dialogue, 'speakers': self.speakers}

    def has(self, name):
        return (name or '').strip().lower() in self._lookup

    def voice_for(self, span):
        if span['type'] == 'narration' or span.get('as_narration'):
            return self.narrator
        v = self._lookup.get((span.get('speaker') or '').strip().lower(), self.dialogue)
        return self.narrator if v == NARRATOR else v


def cast_path(output_folder, book_stem):
    return Path(output_folder) / f'{book_stem}.cast.json'


def load_cast(path):
    path = Path(path)
    return Cast(json.loads(path.read_text(encoding='utf-8')) if path.exists() else None)


def save_cast(path, cast):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(cast.to_json(), ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def book_speakers(store, min_lines=1):
    """[(name, lines, sample line)] for dialogue speakers in the annotation sidecar, most
    frequent first. Quoted terms read as narration don't count."""
    counts, samples = {}, {}
    for ch in (store.data.get('chapters') or {}).values() if store else []:
        for para in (ch.get('paragraphs') or {}).values():
            for s in para.get('spans') or []:
                if isinstance(s, dict) and s.get('type') == 'dialogue' and not s.get('as_narration') \
                        and isinstance(s.get('speaker'), str) and s['speaker'].strip():
                    name = s['speaker'].strip()
                    counts[name] = counts.get(name, 0) + 1
                    if len(s.get('text', '')) > len(samples.get(name, '')) and len(s.get('text', '')) < 200:
                        samples[name] = s['text']
    return [(n, c, samples.get(n, '')) for n, c in sorted(counts.items(), key=lambda kv: -kv[1]) if c >= min_lines]


CAST_SCHEMA = {
    'type': 'object',
    'properties': {'characters': {'type': 'array', 'items': {
        'type': 'object',
        'properties': {'names': {'type': 'array', 'items': {'type': 'string'}},
                       'gender': {'type': 'string', 'enum': ['male', 'female', 'unknown']},
                       'age': {'type': 'string', 'enum': ['child', 'young', 'adult', 'old', 'unknown']}},
        'required': ['names', 'gender', 'age']}}},
    'required': ['characters'],
}
CAST_PROMPT = """You help cast voices for an audiobook. You get a list of speaker names as they were
labelled in the book, each with how many lines they speak and a sample line.
Group the names that refer to the same character (e.g. "Dr. Lewis", "the doctor", "Lewis"), and for
each character give their likely gender (male, female or unknown) and age (child, young, adult, old
or unknown), judging from the names, titles and lines. Use only the names given, spelled exactly as
given; put every given name in exactly one character. Return JSON: {"characters": [...]}"""


def _pick_voice(gender, age, used, exclude):
    """A preset for a character, preferring one not used yet. English-native voices first for males."""
    if gender == 'female':
        order = ['vivian', 'sohee', 'ono_anna', 'serena'] if age in ('child', 'young') else \
            ['sohee', 'serena', 'vivian', 'ono_anna']
    elif gender == 'male':
        order = ['uncle_fu', 'eric', 'ryan', 'aiden', 'dylan'] if age == 'old' else \
            ['aiden', 'dylan', 'ryan', 'eric'] if age in ('child', 'young') else \
            ['ryan', 'aiden', 'eric', 'dylan', 'uncle_fu']
    else:
        order = ['aiden', 'ryan', 'vivian', 'sohee', 'eric', 'dylan']
    order = [v for v in order if v not in exclude] or order
    fresh = [v for v in order if v not in used]
    return (fresh or order)[0]


def suggest_cast(cast, speakers, llm=None, max_characters=40, log=print):
    """Fill in voices for speakers the cast doesn't cover yet (source 'auto'). With an LLM
    engine (see llm_ollama.py), names of the same character are grouped and voices follow
    gender and age; without one, speakers get distinct voices in order. Hand-set entries
    (source 'user') are kept. Returns a new Cast."""
    data = cast.to_json()
    todo = [(n, c, s) for n, c, s in speakers if not cast.has(n)][:max_characters]
    if not todo:
        return Cast(data)
    groups = None
    if llm is not None:
        try:
            listing = '\n'.join(f'- {n} ({c} lines): {s}' for n, c, s in todo)
            result = llm.chat_json(CAST_PROMPT, f'SPEAKERS:\n{listing}', CAST_SCHEMA)
            result = json.loads(result) if isinstance(result, (str, bytes)) else result
            known = {n.lower(): n for n, _, _ in todo}
            groups, seen = [], set()
            for ch in result.get('characters') or []:
                names = [known[x.strip().lower()] for x in ch.get('names') or []
                         if isinstance(x, str) and x.strip().lower() in known and x.strip().lower() not in seen]
                seen.update(x.lower() for x in names)
                if names:
                    groups.append((names, ch.get('gender', 'unknown'), ch.get('age', 'unknown')))
            groups += [([n], 'unknown', 'unknown') for n, _, _ in todo if n.lower() not in seen]
        except Exception as e:
            log(f'Cast suggestion: the LLM failed ({e}); assigning voices in order')
            groups = None
    if groups is None:
        groups = [([n], 'unknown', 'unknown') for n, _, _ in todo]
    lines = {n: c for n, c, _ in todo}
    groups.sort(key=lambda g: -sum(lines.get(n, 0) for n in g[0]))
    used = {e['voice'] for e in data['speakers'].values()}
    for names, gender, age in groups:
        voice = _pick_voice(gender, age, used, exclude={data['narrator']})
        used.add(voice)
        data['speakers']['|'.join(names)] = {'voice': voice, 'source': 'auto', 'gender': gender, 'age': age}
    return Cast(data)


# ---------------------------------------------------------------------------
# Directions
# ---------------------------------------------------------------------------

def qwen_settings(emap):
    from vibetome.emotion import _load_file, DEFAULT_MAP_PATH
    defaults = _load_file(DEFAULT_MAP_PATH).get('qwen') or {}
    user = (emap.raw.get('qwen') or {}) if emap else {}
    merged = dict(defaults, **{k: v for k, v in user.items() if k != 'styles'})
    merged['styles'] = dict(defaults.get('styles') or {}, **(user.get('styles') or {}))
    return merged


def instruct(span, emap, settings=None):
    """The spoken direction for one span. Narration intensity is scaled by the map's
    narration_intensity, so the narrator stays steadier than the characters."""
    q = settings or qwen_settings(emap)
    narration = span['type'] == 'narration' or span.get('as_narration')
    i = float(span.get('intensity', 0)) * (emap.narration_intensity if narration and emap else 1.0)
    style = (q['styles'].get(span.get('emotion')) or '').strip()
    base = q['narration'] if narration else q['dialogue']
    if not style or i < q.get('min_intensity', 0.2):
        return base
    if narration:
        return f'{q["narration_prefix"]}{"slightly " if i < 0.45 else ""}{style}.'
    degree = 'Slightly ' if i < 0.35 else 'Very ' if i > 0.75 else ''
    return (degree + style)[0].upper() + (degree + style)[1:] + '.'


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def _local_path(model_id):
    """The cached snapshot folder for a Hub model id, so loading works offline: given a repo id,
    transformers 4.57's tokenizer loader asks the Hub API about it even when every file is
    cached (and fails with HF_HUB_OFFLINE=1). Falls back to the id when it isn't cached."""
    if Path(model_id).is_dir():
        return model_id
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(model_id, local_files_only=True)
    except Exception:
        return model_id


class QwenTTS:
    """Qwen3-TTS CustomVoice with batched generation. Lines are sorted by length so a batch
    pads little; a batch that runs out of GPU memory is split in half and retried."""

    def __init__(self, device=None, model_id=None, language='English', batch_size=6, max_batch_chars=700,
                 seed=1234):
        import torch
        from qwen_tts import Qwen3TTSModel
        self.torch = torch
        self.model_id = model_id or os.environ.get('VIBETOME_QWEN_MODEL') or DEFAULT_MODEL
        self.device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        if self.device == 'cuda':
            self.device = 'cuda:0'
        dtype = torch.bfloat16 if self.device.startswith('cuda') else torch.float32
        self.model = Qwen3TTSModel.from_pretrained(_local_path(self.model_id), device_map=self.device, dtype=dtype)
        self.language = language
        self.batch_size, self.max_batch_chars, self.seed = batch_size, max_batch_chars, seed
        self.sample_rate = SAMPLE_RATE
        self.lock = threading.Lock()  # generation is not thread-safe (jobs and previews share a model)

    def _generate(self, texts, voices, instructs):
        wavs, sr = self.model.generate_custom_voice(text=texts, speaker=voices, language=[self.language] * len(texts),
                                                    instruct=instructs)
        self.sample_rate = sr
        return [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs]

    def _run(self, batch, items):
        try:
            texts, voices, instructs = ([items[k][i] for k in batch] for i in range(3))  # lists: qwen_tts rejects tuples
            return self._generate(texts, voices, instructs)
        except self.torch.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(batch) == 1:
                raise
            h = len(batch) // 2
            return self._run(batch[:h], items) + self._run(batch[h:], items)

    def generate(self, items, on_batch=None):
        """items: [(text, voice, instruct)]. Returns float32 arrays in the same order.
        on_batch(chars) is called after each batch with the number of characters done."""
        order = sorted(range(len(items)), key=lambda k: len(items[k][0]))
        batches, cur = [], []
        for k in order:
            if cur and (len(cur) >= self.batch_size or
                        sum(len(items[j][0]) for j in cur) + len(items[k][0]) > self.max_batch_chars):
                batches.append(cur)
                cur = []
            cur.append(k)
        if cur:
            batches.append(cur)
        out = [None] * len(items)
        with self.lock:
            if self.seed is not None:
                self.torch.manual_seed(self.seed)
            for batch in batches:
                for k, audio in zip(batch, self._run(batch, items)):
                    out[k] = audio
                if self.device.startswith('cuda'):
                    self.torch.cuda.empty_cache()
                if on_batch:
                    on_batch(sum(len(items[k][0]) for k in batch))
        return out


_shared, _shared_lock = {}, threading.Lock()
IDLE_UNLOAD_SECONDS = 15 * 60


def shared_tts(device=None, model_id=None, language='English'):
    """One loaded model per (device, model), shared by jobs and voice previews in the web UI.
    It is unloaded after IDLE_UNLOAD_SECONDS without use, to give the GPU memory back."""
    import torch
    device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    device = 'cuda:0' if device == 'cuda' else device
    key = (device, model_id or os.environ.get('VIBETOME_QWEN_MODEL') or DEFAULT_MODEL)
    with _shared_lock:
        entry = _shared.get(key)
        if entry is None:
            entry = _shared[key] = {'tts': QwenTTS(device, key[1], language)}
            _start_reaper()
        entry['used'] = time.time()
        entry['tts'].language = language
        return entry['tts']


def touch(tts):
    with _shared_lock:
        for entry in _shared.values():
            if entry['tts'] is tts:
                entry['used'] = time.time()


_reaper = None


def _start_reaper():
    global _reaper
    if _reaper and _reaper.is_alive():
        return

    def loop():
        while True:
            time.sleep(60)
            with _shared_lock:
                for key, entry in list(_shared.items()):
                    tts = entry['tts']
                    if time.time() - entry['used'] > IDLE_UNLOAD_SECONDS and tts.lock.acquire(blocking=False):
                        del _shared[key]
                        tts.lock.release()
                        del tts, entry
                        import gc
                        gc.collect()
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                if not _shared:
                    return

    _reaper = threading.Thread(target=loop, name='qwen-unload', daemon=True)
    _reaper.start()


# ---------------------------------------------------------------------------
# Chapter synthesis
# ---------------------------------------------------------------------------

def _split_long(text, limit=MAX_UNIT_CHARS):
    """[(offset, piece)] splitting text at sentence boundaries into pieces of at most ~limit chars."""
    if len(text) <= limit:
        return [(0, text)]
    from vibetome import readalong as ra
    sents = [(s.start_char, s.end_char) for s in ra._get_nlp()(text).sents]
    pieces, start, end = [], None, None
    for a, b in sents:
        if start is not None and b - start > limit:
            pieces.append((start, end))
            start = None
        if start is None:
            start = a
        end = b
    if start is not None:
        pieces.append((start, end))
    out = []
    for a, b in pieces:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((a, text[a:b]))
    return out or [(0, text)]


def plan_chapter(emap, cast, paragraphs, annotations, intro_text=None, max_units=None):
    """The chapter as a list of units, each one TTS call:
    {'text', 'voice', 'instruct', 'pause_before_ms', 'pause_after_ms', 'para' (index or None), 'base'}
    'base' is the unit's offset in the paragraph text (for read-along), None for the intro."""
    settings = qwen_settings(emap)
    units = []
    if intro_text and intro_text.strip():
        units.append({'text': intro_text.strip(), 'voice': cast.narrator, 'instruct': settings['narration'],
                      'pause_before_ms': 0, 'pause_after_ms': 0, 'para': None, 'base': None})
    for k, (p, spans) in enumerate(zip(paragraphs, annotations)):
        first = True
        cursor = 0
        for n, span in enumerate(spans):
            if n < len(p.spans) and p.spans[n].text == span['text'] and len(spans) == len(p.spans):
                base = p.spans[n].start
            else:
                base = p.text.find(span['text'], cursor)
                base = None if base < 0 else base
            if base is not None:
                cursor = base + len(span['text'])
            voice, direction = cast.voice_for(span), instruct(span, emap, settings)
            pause = int(round(emap.render(span, 'af_heart').pause_ms))
            pieces = _split_long(span['text'])
            for j, (off, piece) in enumerate(pieces):
                before = 0
                if first and units:
                    before = int(emap.scene_break_ms if p.scene_break_before else emap.paragraph_pause_ms)
                units.append({'text': piece, 'voice': voice, 'instruct': direction, 'pause_before_ms': before,
                              'pause_after_ms': pause if j == len(pieces) - 1 else 0, 'para': k,
                              'base': None if base is None else base + off})
                first = False
        if max_units and len(units) >= max_units:
            return units[:max_units]
    return units


def chapter_fingerprint(units, model_id):
    """Changes whenever anything in the chapter's audio would change: text, voice, direction,
    pauses or the model. Cast edits only re-voice chapters where that character speaks."""
    payload = json.dumps([model_id, [[u['text'], u['voice'], u['instruct'], u['pause_before_ms'], u['pause_after_ms']]
                                     for u in units]], ensure_ascii=False)
    return 'qwen:' + hashlib.sha1(payload.encode('utf-8')).hexdigest()


def synthesize_chapter(tts, units, paragraphs, timing=None, aligner=None, on_progress=None):
    """Generate a planned chapter (plan_chapter). Returns a list of float32 arrays (audio and
    silences) to concatenate. timing: optional dict, filled with read-along timings in
    readalong's format; word times come from the aligner (proportional to length without one)."""
    audio = tts.generate([(u['text'], u['voice'], u['instruct']) for u in units], on_batch=on_progress)
    sr = tts.sample_rate
    out, total = [], 0
    sentences = [] if timing is not None else None
    intro_end = 0.0
    nlp = None
    for u, a in zip(units, audio):
        if u['pause_before_ms']:
            z = np.zeros(int(sr * u['pause_before_ms'] / 1000), dtype=np.float32)
            out.append(z)
            total += len(z)
        start = total / sr
        out.append(a)
        total += len(a)
        if u['para'] is None:
            intro_end = total / sr
        elif sentences is not None:
            p = paragraphs[u['para']]
            if p.raw_map is not None and u['base'] is not None:
                if nlp is None:
                    from vibetome import readalong as ra
                    nlp = ra._get_nlp()
                sentences.extend(_unit_timings(u, a, sr, start, p, aligner, nlp))
        if u['pause_after_ms']:
            z = np.zeros(int(sr * u['pause_after_ms'] / 1000), dtype=np.float32)
            out.append(z)
            total += len(z)
    if timing is not None:
        timing.update(sentences=sentences, intro_end=round(intro_end, 3), duration=round(total / sr, 3))
    return out


def _unit_timings(u, audio, sr, start, p, aligner, nlp):
    from vibetome import align
    text, base = u['text'], u['base']
    duration = len(audio) / sr
    words = None
    if aligner is not None:
        try:
            words = aligner.words(audio, sr, text)
        except Exception as e:  # never lose a chapter's audio over its highlighting
            print(f'Warning: word alignment failed ({e}); timing this line by length')
    if words is None:
        toks = align.tokenize(text)
        words = align.fill_gaps(toks, [None] * len(toks), duration)
    raw = lambda i: p.raw_map[base + i]
    sents = [(s.start_char, s.end_char) for s in nlp(text).sents] or [(0, len(text))]
    entries = []
    for n, (a, b) in enumerate(sents):
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b <= a:
            continue
        ws = [w for w in words if a <= w[0] < b]
        spoken = [w for w in ws if any(ch.isalnum() for ch in text[w[0]:w[1]])]
        t0 = start if not entries else (spoken[0][2] + start if spoken else entries[-1]['t1'])
        t1 = start + (spoken[-1][3] if spoken and n < len(sents) - 1 else duration)
        entries.append({'b': p.block_index, 's': raw(a), 'e': raw(b - 1) + 1, 't0': round(t0, 3),
                        't1': round(max(t1, t0), 3),
                        'w': [[raw(s), raw(e - 1) + 1, round(start + w0, 3), round(start + w1, 3)]
                              for s, e, w0, w1 in spoken]})
    return entries
