"""Emotion annotation pass: an LLM reads each paragraph and labels its spans.

Engine-agnostic. The LLM backend is any object implementing the interface described in
llm_ollama.py, and the annotation JSON is meant to be consumed by any TTS engine (Kokoro via
emotion.py today; e.g. Chatterbox's exaggeration or IndexTTS2 emotion prompts later).

Per span the annotation is:
    {"type": "narration"|"dialogue", "speaker": str|null, "emotion": <EMOTIONS>,
     "intensity": 0.0-1.0, "pause_after_ms": int, "text": <the span's text>}

plus, on a dialogue span, "as_narration": true when the quotes mark a term inside the narration
rather than speech (The “treatments” were…). The segmenter sets this by default for quoted terms
(Span.quoted_term); a stored true/false overrides it. Before synthesis, chapter_spans() merges
such spans into the narration around them, so the sentence is spoken in one piece.

Results are cached in a sidecar JSON (<book>.annotations.json), keyed by chapter number (the
'#' column of the chapter table), paragraph index and a hash of the paragraph text. Reruns skip the LLM, an interrupted run
resumes, and the file can be hand-edited: an entry is only replaced when its text changes.
"""
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

EMOTIONS = ['neutral', 'happy', 'sad', 'angry', 'fearful', 'tense', 'tender', 'excited', 'somber', 'whisper']
SPAN_TYPES = ['narration', 'dialogue']
MAX_PAUSE_MS = 5000
FORMAT = 'vibetome-annotations'
LEGACY_FORMATS = ('audiblez-annotations',)  # files written before the rename still load
VERSION = 1

# Lenient mapping of near-misses the model might produce. Anything else is invalid.
EMOTION_ALIASES = {
    'calm': 'neutral', 'none': 'neutral', 'normal': 'neutral',
    'joy': 'happy', 'joyful': 'happy', 'cheerful': 'happy', 'amused': 'happy',
    'sadness': 'sad', 'grief': 'sad', 'melancholy': 'somber',
    'anger': 'angry', 'furious': 'angry', 'frustrated': 'angry',
    'fear': 'fearful', 'afraid': 'fearful', 'scared': 'fearful', 'anxious': 'tense',
    'tension': 'tense', 'suspense': 'tense', 'nervous': 'tense',
    'gentle': 'tender', 'loving': 'tender', 'affectionate': 'tender', 'soft': 'tender',
    'excitement': 'excited', 'surprised': 'excited', 'eager': 'excited',
    'grave': 'somber', 'solemn': 'somber', 'serious': 'somber',
    'whispering': 'whisper', 'whispered': 'whisper', 'quiet': 'whisper', 'hushed': 'whisper',
}
NO_SPEAKER = {'', 'null', 'none', 'unknown', 'narrator', 'n/a', 'na',
              # pronouns aren't usable as speaker names
              'he', 'she', 'they', 'him', 'her', 'them', 'i', 'me', 'we', 'us', 'you', 'it'}

SCHEMA = {
    'type': 'object',
    'properties': {
        'spans': {
            'type': 'array',
            'items': {
                'type': 'object',
                'properties': {
                    'index': {'type': 'integer'},
                    'type': {'type': 'string', 'enum': SPAN_TYPES},
                    'speaker': {'type': ['string', 'null']},
                    'emotion': {'type': 'string', 'enum': EMOTIONS},
                    'intensity': {'type': 'number', 'minimum': 0, 'maximum': 1},
                    'pause_after_ms': {'type': 'integer', 'minimum': 0, 'maximum': MAX_PAUSE_MS},
                },
                'required': ['index', 'type', 'speaker', 'emotion', 'intensity', 'pause_after_ms'],
            },
        },
    },
    'required': ['spans'],
}

SPAN_TOKENS = 80  # answer budget per span (generous: a span's JSON is about 45 tokens)

SYSTEM_PROMPT = f"""You annotate novel text for an expressive audiobook narrator.
You receive the CURRENT paragraph already split into numbered spans (narration or dialogue),
plus the previous and next paragraphs as context. Annotate ONLY the spans of the current paragraph.

For each span return:
- index: the span number, in the same order
- type: copy the given type ("quoted term" spans are dialogue-shaped but part of the narration: copy "dialogue", speaker null, and the emotion of the surrounding narration)
- speaker: for dialogue, the character's name if it can be inferred from the text or context, otherwise null. Always null for narration. Use the fullest name the text gives (e.g. "Dr. Lewis", not "the doctor") and spell it the same way every time. Never use a pronoun.
- emotion: exactly one of {", ".join(EMOTIONS)}. Use "whisper" only when the text indicates whispering or hushed speech. Prefer "neutral" for plain description.
- intensity: 0.0 to 1.0, how strongly the emotion should color the delivery (0.2 subtle, 0.5 clear, 0.9 extreme)
- pause_after_ms: extra silence after the span. 0 when the text flows on; 150-400 for a beat; 500-1200 for a dramatic pause, a shock, or a scene-ending line.

Return JSON: {{"spans": [...]}} with exactly one item per span."""


class AnnotationError(ValueError):
    pass


def text_hash(text):
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]


def build_user_prompt(paragraph, prev_text=None, next_text=None):
    lines = [f'[{k}] ({"dialogue, quoted term" if s.quoted_term else s.type}) {s.text}'
             for k, s in enumerate(paragraph.spans)]
    return (f'PREVIOUS PARAGRAPH (context only):\n{prev_text or "(none)"}\n\n'
            f'CURRENT PARAGRAPH:\n{paragraph.text}\n\n'
            f'SPANS TO ANNOTATE ({len(paragraph.spans)}):\n' + '\n'.join(lines) + '\n\n'
            f'NEXT PARAGRAPH (context only):\n{next_text or "(none)"}')


def _number(value, what):
    if isinstance(value, bool) or value is None:
        raise AnnotationError(f'{what} must be a number')
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise AnnotationError(f'{what} must be a number, got {value!r}')
    if math.isnan(x) or math.isinf(x):
        raise AnnotationError(f'{what} must be finite')
    return x


def validate_spans(data, expected_spans):
    """Parse and validate an annotation for one paragraph.

    data: raw JSON text, {"spans": [...]}, or a list. expected_spans: the segmenter's
    Span list, which is authoritative for span count, type and text. Returns normalized
    span dicts or raises AnnotationError."""
    if isinstance(data, (str, bytes)):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as e:
            raise AnnotationError(f'invalid JSON: {e}')
    items = data.get('spans') if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise AnnotationError('expected a "spans" list')
    if len(items) != len(expected_spans):
        raise AnnotationError(f'expected {len(expected_spans)} spans, got {len(items)}')
    if all(isinstance(it, dict) and isinstance(it.get('index'), int) for it in items):
        if sorted(it['index'] for it in items) == list(range(len(items))):
            items = sorted(items, key=lambda it: it['index'])
    out = []
    for k, (item, exp) in enumerate(zip(items, expected_spans)):
        if not isinstance(item, dict):
            raise AnnotationError(f'span {k} is not an object')
        emotion = str(item.get('emotion', '')).strip().lower()
        emotion = EMOTION_ALIASES.get(emotion, emotion)
        if emotion not in EMOTIONS:
            raise AnnotationError(f'span {k}: unknown emotion {item.get("emotion")!r}')
        intensity = min(1.0, max(0.0, _number(item.get('intensity'), f'span {k} intensity')))
        pause = int(round(min(MAX_PAUSE_MS, max(0.0, _number(item.get('pause_after_ms'), f'span {k} pause_after_ms')))))
        speaker = item.get('speaker')
        speaker = speaker.strip() if isinstance(speaker, str) else None
        as_narration = item.get('as_narration')
        if as_narration is not None and not isinstance(as_narration, bool):
            raise AnnotationError(f'span {k}: as_narration must be true or false')
        if exp.type == 'narration' or (speaker or '').lower() in NO_SPEAKER:
            speaker = None
        span = {'type': exp.type, 'speaker': speaker, 'emotion': emotion,
                'intensity': round(intensity, 2), 'pause_after_ms': pause, 'text': exp.text}
        _set_as_narration(span, exp, as_narration)
        out.append(span)
    return out


def _set_as_narration(span, exp, explicit):
    """Store as_narration only when it is in effect, or when it overrides the segmenter's
    default, so annotations without quoted terms are unchanged (and so are their fingerprints)."""
    if exp.type != 'dialogue':
        return
    effective = getattr(exp, 'quoted_term', False) if explicit is None else explicit
    if effective:
        span['as_narration'] = True
        span['speaker'] = None
    elif getattr(exp, 'quoted_term', False):
        span['as_narration'] = False


def fallback_spans(expected_spans):
    out = []
    for s in expected_spans:
        span = {'type': s.type, 'speaker': None, 'emotion': 'neutral', 'intensity': 0.0,
                'pause_after_ms': 0, 'text': s.text}
        _set_as_narration(span, s, None)
        out.append(span)
    return out


def merge_narration(paragraph, spans):
    """Fold dialogue spans marked as_narration into the narration around them, so a sentence
    like 'The “treatments” were designed…' is one narration span. The merged span takes the
    emotion and intensity of its first real narration span (or of its first span when there is
    none) and the pause of its last span. spans must be aligned with paragraph.spans."""
    if not any(sp.get('as_narration') for sp in spans) or len(spans) != len(paragraph.spans):
        return spans
    out, run = [], []

    def flush():
        if not run:
            return
        if len(run) == 1 and not run[0][1].get('as_narration'):
            out.append(run[0][1])
        else:
            first, last = run[0][0], run[-1][0]
            lead = next((sp for _, sp in run if sp['type'] == 'narration'), run[0][1])
            out.append({'type': 'narration', 'speaker': None, 'emotion': lead['emotion'],
                        'intensity': lead['intensity'], 'pause_after_ms': run[-1][1]['pause_after_ms'],
                        'text': paragraph.text[first.start:last.end]})
        run.clear()

    for seg_span, sp in zip(paragraph.spans, spans):
        if sp['type'] == 'narration' or sp.get('as_narration'):
            run.append((seg_span, sp))
        else:
            flush()
            out.append(sp)
    flush()
    return out


def annotate_paragraph(engine, paragraph, prev_text=None, next_text=None, retries=1, log=print):
    """Returns (spans, status) where status is 'ok', 'retried' or 'fallback'.
    LLMUnavailable from the engine propagates, so the caller can abort the pass."""
    from vibetome.llm_ollama import LLMUnavailable
    user = build_user_prompt(paragraph, prev_text, next_text)
    max_tokens = 150 + SPAN_TOKENS * len(paragraph.spans)  # a span's JSON is about 45 tokens
    last_error = None
    for attempt in range(retries + 1):
        try:
            raw = engine.chat_json(SYSTEM_PROMPT, user, SCHEMA, max_tokens=max_tokens)
            return validate_spans(raw, paragraph.spans), ('ok' if attempt == 0 else 'retried')
        except LLMUnavailable:
            raise
        except Exception as e:  # AnnotationError or a per-request LLMError
            last_error = e
    log(f'  paragraph {paragraph.index}: annotation failed twice ({last_error}); using neutral')
    return fallback_spans(paragraph.spans), 'fallback'


class AnnotationStore:
    """The sidecar JSON. Loaded once, mutated in memory, flushed atomically."""

    def __init__(self, path, book=None, flush_every=20, flush_seconds=15):
        self.path = Path(path)
        self.flush_every = flush_every
        self.flush_seconds = flush_seconds
        self._dirty = 0
        self._last_flush = time.time()
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding='utf-8'))
            except json.JSONDecodeError as e:
                # Never overwrite a file the user may have hand-edited into a broken state.
                raise AnnotationError(f'{self.path} is not valid JSON ({e}). Fix or delete it and rerun.')
            if self.data.get('format') in LEGACY_FORMATS:
                self.data['format'] = FORMAT  # upgraded on the next save
            if self.data.get('format') != FORMAT:
                raise AnnotationError(f'{self.path} is not a VibeTome annotations file')
        else:
            self.data = {'format': FORMAT, 'version': VERSION, 'emotions': EMOTIONS, 'chapters': {}}
        if book:
            self.data['book'] = book

    def entry(self, chapter_index, paragraph_index):
        return self.data['chapters'].get(str(chapter_index), {}).get('paragraphs', {}).get(str(paragraph_index))

    def find_entry(self, chapter_index, paragraph):
        """(paragraph key, entry) for this paragraph's text: at its own index if the hash
        matches, otherwise any entry in the chapter with the same hash (paragraphs shift when
        an earlier one is removed). (None, None) if not cached."""
        h = text_hash(paragraph.text)
        paras = self.data['chapters'].get(str(chapter_index), {}).get('paragraphs', {})
        e = paras.get(str(paragraph.index))
        if e and e.get('hash') == h:
            return str(paragraph.index), e
        for k, e in sorted(paras.items(), key=lambda kv: abs(int(kv[0]) - paragraph.index)):
            if e.get('hash') == h:
                return k, e
        return None, None

    def lookup(self, chapter_index, paragraph, log=print):
        """Cached spans for a paragraph, or None if missing or its text changed.
        A hand-edited entry that fails validation is reported and returned as neutral
        (it is not overwritten, so the edit can be fixed)."""
        _, e = self.find_entry(chapter_index, paragraph)
        if not e:
            return None
        try:
            return validate_spans({'spans': e.get('spans')}, paragraph.spans)
        except AnnotationError as err:
            log(f'Warning: annotation for chapter {chapter_index} paragraph {paragraph.index} in {self.path.name} '
                f'is invalid ({err}); using neutral for it')
            return fallback_spans(paragraph.spans)

    def put(self, chapter_index, chapter_name, paragraph, spans, status):
        ch = self.data['chapters'].setdefault(str(chapter_index), {'name': chapter_name, 'paragraphs': {}})
        ch['name'] = chapter_name
        ch['paragraphs'][str(paragraph.index)] = {
            'hash': text_hash(paragraph.text),
            'scene_break_before': paragraph.scene_break_before,
            'status': status,
            'text': paragraph.text,
            'spans': spans,
        }
        self._dirty += 1
        if self._dirty >= self.flush_every or time.time() - self._last_flush > self.flush_seconds:
            self.save()

    def save(self, engine_info=None):
        if engine_info:
            self.data['engine'] = engine_info
        self.data['updated'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding='utf-8')
        os.replace(tmp, self.path)
        self._dirty = 0
        self._last_flush = time.time()


def chapter_spans(store, chapter_index, paragraphs, log=print):
    """Annotations for every paragraph of a chapter, for synthesis. Paragraphs missing from
    the sidecar get neutral spans. Quoted terms are merged into their narration (merge_narration),
    so the result is no longer aligned span-for-span with the segmenter."""
    out = []
    for p in paragraphs:
        spans = store.lookup(chapter_index, p, log=log)
        out.append(merge_narration(p, spans if spans is not None else fallback_spans(p.spans)))
    return out


def annotate_book(chapters, engine, store, post_event=None, log=print, progress=True):
    """chapters: list of (chapter_index, chapter_name, [Paragraph]).
    Annotates every paragraph that isn't cached. Returns totals as a dict."""
    todo = sum(1 for ci, _, ps in chapters for p in ps
               if _needs_llm(p) and store.lookup(ci, p, log=lambda *_: None) is None)
    totals = Counter()
    if todo:
        engine.check()  # fail fast with a clear message if the server or model is missing
    bar = None
    if progress and todo:
        from tqdm import tqdm
        bar = tqdm(total=todo, desc=f'Annotating ({getattr(engine, "model", engine.name)})', unit='para',
                   file=sys.stderr, dynamic_ncols=True)
        say = lambda m: bar.write(m, file=sys.stdout)  # keeps the bar intact
    else:
        say = log
    done = 0
    try:
        for ci, name, paragraphs in chapters:
            counts, status_counts = Counter(), Counter()
            for k, p in enumerate(paragraphs):
                spans = store.lookup(ci, p, log=say)
                if spans is not None:
                    status_counts['cached'] += 1
                    key, entry = store.find_entry(ci, p)
                    if key != str(p.index):  # paragraph moved: re-file it under its new index
                        store.put(ci, name, p, entry['spans'], entry.get('status', 'ok'))
                        entry = store.entry(ci, p.index)
                    if entry.get('scene_break_before') != p.scene_break_before:
                        entry['scene_break_before'] = p.scene_break_before  # keep the sidecar informative
                        store._dirty += 1
                elif not _needs_llm(p):
                    spans = fallback_spans(p.spans)
                    store.put(ci, name, p, spans, 'skipped')
                    status_counts['skipped'] += 1
                else:
                    prev_text = paragraphs[k - 1].text if k > 0 else None
                    next_text = paragraphs[k + 1].text if k + 1 < len(paragraphs) else None
                    spans, status = annotate_paragraph(engine, p, prev_text, next_text, log=say)
                    store.put(ci, name, p, spans, status)
                    status_counts[status] += 1
                    done += 1
                    if bar:
                        bar.update(1)
                    if post_event:
                        post_event('CORE_ANNOTATION_PROGRESS', done=done, total=todo, chapter_index=ci)
                counts.update(s['emotion'] for s in spans)
            n_spans = sum(counts.values())
            summary = ', '.join(f'{e} {c}' for e, c in counts.most_common())
            statuses = ', '.join(f'{v} {k}' for k, v in sorted(status_counts.items()))
            msg = (f'Chapter #{ci} ({name}): {len(paragraphs)} paragraphs, {n_spans} spans [{statuses}]'
                   f' | emotions: {summary or "none"}')
            say(msg)
            totals.update(status_counts)
            totals['spans'] += n_spans
    finally:
        if bar:
            bar.close()
        store.save(engine.describe() if todo else None)
    return dict(totals)


def _needs_llm(paragraph):
    return any(ch.isalpha() for ch in paragraph.text) and bool(paragraph.spans)
