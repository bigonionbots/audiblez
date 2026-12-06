"""Kokoro rendering of emotion annotations: voice blend, speed, gain and pauses per span.

Kokoro takes phonemes, a style voicepack ([510, 1, 256]: one 256-d style vector per phoneme
count) and a speed. A blended voice is a weighted sum of voicepack tensors. KPipeline accepts
the tensor directly and still picks pack[len(phonemes) - 1] itself, so the usual
row-by-phoneme-length lookup is unchanged. Blends are cached per weight set.

See emotion_map.default.yaml for the config format and the intensity formulas.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vibetome.annotations import EMOTIONS

SAMPLE_RATE = 24000
DEFAULT_MAP_PATH = Path(__file__).with_name('emotion_map.default.yaml')


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def parse_voice_spec(spec):
    """'af_heart' | 'af_heart,af_bella' (equal mix) | {'af_heart': 0.7, 'af_bella': 0.3}
    -> normalized {voice: weight} summing to 1."""
    if spec is None:
        return None
    if isinstance(spec, str):
        names = [v.strip() for v in spec.split(',') if v.strip()]
        weights = {n: 1.0 for n in names}
    elif isinstance(spec, dict):
        weights = {str(k).strip(): float(v) for k, v in spec.items()}
    else:
        raise ValueError(f'Invalid voice spec: {spec!r}')
    if not weights or any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError(f'Voice weights must be non-negative and not all zero: {spec!r}')
    total = sum(weights.values())
    return {k: v / total for k, v in weights.items() if v > 0}


def _load_file(path):
    path = Path(path)
    text = path.read_text(encoding='utf-8')
    if path.suffix.lower() == '.json':
        return json.loads(text)
    import yaml
    return yaml.safe_load(text) or {}


@dataclass
class Style:
    speed: float = 1.0
    pause_ms: float = 0.0
    gain: float = 1.0
    voices: dict = None  # normalized blend, or None
    mix: float = 0.0     # how much of `voices` replaces the base voice at intensity 1


@dataclass
class Render:
    voices: dict   # normalized {voice: weight}
    speed: float
    pause_ms: int
    gain: float


class EmotionMap:
    def __init__(self, data):
        self.raw = data
        self.narrator_voice = parse_voice_spec(data.get('narrator_voice'))
        self.dialogue_voice = parse_voice_spec(data.get('dialogue_voice'))
        # Keys may list aliases separated by "|", e.g. "Miss Marker|Marker".
        self.speakers = {}
        for names, spec in (data.get('speakers') or {}).items():
            voice = parse_voice_spec(spec)
            for name in str(names).split('|'):
                if name.strip():
                    self.speakers[name.strip().lower()] = voice
        self.paragraph_pause_ms = float(data.get('paragraph_pause_ms', 450))
        # Scales narration intensity, so the narrator can stay steadier than the dialogue.
        self.narration_intensity = min(1.0, max(0.0, float(data.get('narration_intensity', 1.0))))
        self.scene_break_ms = float(data.get('scene_break_ms', 1600))
        self.emotions = {}
        for name, cfg in (data.get('emotions') or {}).items():
            if name not in EMOTIONS:
                raise ValueError(f'Unknown emotion {name!r} in emotion map (allowed: {", ".join(EMOTIONS)})')
            cfg = cfg or {}
            voices = parse_voice_spec(cfg.get('voices'))
            self.emotions[name] = Style(speed=float(cfg.get('speed', 1.0)), pause_ms=float(cfg.get('pause_ms', 0)),
                                        gain=float(cfg.get('gain', 1.0)), voices=voices,
                                        mix=float(cfg.get('mix', 0.5 if voices else 0.0)))
        self.emotions.setdefault('neutral', Style())

    @classmethod
    def load(cls, path=None):
        """Packaged defaults, deep-merged with the user's file (YAML or JSON) if given."""
        data = _load_file(DEFAULT_MAP_PATH)
        if path:
            user = _load_file(path)
            for key, value in user.items():
                if key == 'emotions' and isinstance(value, dict):
                    for emo, cfg in value.items():
                        merged = dict(data['emotions'].get(emo) or {})
                        merged.update(cfg or {})
                        data['emotions'][emo] = merged
                else:
                    data[key] = value
        return cls(data)

    def fingerprint(self):
        # The 'qwen' section only affects the Qwen engine, whose fingerprint covers the actual
        # directions (tts_qwen.chapter_fingerprint), so it must not re-voice Kokoro chapters.
        raw = {k: v for k, v in self.raw.items() if k != 'qwen'}
        return hashlib.sha1(json.dumps(raw, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def base_voice(self, span, default_voice):
        default = parse_voice_spec(default_voice)
        narrator = self.narrator_voice or default
        if span['type'] == 'dialogue':
            speaker = (span.get('speaker') or '').strip().lower()
            if speaker and speaker in self.speakers:
                return self.speakers[speaker]
            return self.dialogue_voice or narrator
        return narrator

    def render(self, span, default_voice, speed=1.0):
        neutral = self.emotions['neutral']
        style = self.emotions.get(span['emotion'], neutral)
        i = float(span.get('intensity', 0.0))
        if span['type'] == 'narration':
            i *= self.narration_intensity
        base = self.base_voice(span, default_voice)
        voices = base
        if style.voices and style.mix > 0 and i > 0:
            voices = mix_weights(base, style.voices, min(1.0, style.mix * i))
        spd = speed * (neutral.speed + (style.speed - neutral.speed) * i)
        pause = span.get('pause_after_ms', 0) + neutral.pause_ms + (style.pause_ms - neutral.pause_ms) * i
        gain = neutral.gain + (style.gain - neutral.gain) * i
        return Render(voices=voices, speed=round(min(2.0, max(0.5, spd)), 3),
                      pause_ms=int(round(max(0.0, pause))), gain=round(max(0.0, gain), 3))


def mix_weights(base, other, amount):
    """(1 - amount) * base + amount * other, as normalized weight dicts."""
    out = {}
    for v, w in base.items():
        out[v] = out.get(v, 0.0) + w * (1 - amount)
    for v, w in other.items():
        out[v] = out.get(v, 0.0) + w * amount
    total = sum(out.values())
    return {v: w / total for v, w in out.items() if w > 0}


# ---------------------------------------------------------------------------
# Voice blending
# ---------------------------------------------------------------------------

def blend_packs(packs, weights):
    """Weighted sum of voicepack tensors. packs: {name: tensor}, weights: {name: weight}."""
    import torch
    total = sum(weights.values())
    out = None
    for name, w in weights.items():
        term = packs[name].float().cpu() * (w / total)
        out = term if out is None else out + term
    return out.to(torch.float32).cpu()


class VoiceBlender:
    """Builds and caches blended voicepacks for a KPipeline."""

    def __init__(self, pipeline, precision=2):
        self.pipeline = pipeline
        self.precision = precision
        self.cache = {}

    def key(self, weights):
        rounded = {v: round(w, self.precision) for v, w in weights.items()}
        rounded = {v: w for v, w in rounded.items() if w > 0}
        return tuple(sorted(rounded.items()))

    def get(self, weights):
        """A voice argument for KPipeline: a plain name for a single voice (Kokoro caches it),
        otherwise a cached blended tensor."""
        key = self.key(weights)
        if len(key) == 1:
            return key[0][0]
        if key not in self.cache:
            packs = {v: self.pipeline.load_voice(v) for v, _ in key}
            self.cache[key] = blend_packs(packs, dict(key))
        return self.cache[key]


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

def _to_numpy(audio):
    if hasattr(audio, 'detach'):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32)


def silence(ms):
    return np.zeros(int(round(SAMPLE_RATE * ms / 1000.0)), dtype=np.float32)


def synthesize_chapter(pipeline, blender, emap, paragraphs, annotations, voice, speed=1.0, intro_text=None,
                       on_progress=None, max_sentences=None, stats=None, timing=None):
    """Speak a chapter span by span. annotations[i] is the span list for paragraphs[i].
    Returns a list of float32 numpy arrays (audio and silences) to concatenate.

    timing: optional dict, filled with read-along timings in the format
    readalong.synthesize_chapter produces ('sentences', 'intro_end', 'duration'), so
    readalong.build_epub can turn emotion-annotated audio into a read-along EPUB. Sentence and
    word ranges are positions in each block's raw XHTML text (via Paragraph.raw_map). Times
    include the inserted silences; build_epub makes clips contiguous, so a pause belongs to
    the clip before it. Word timings exist only for English voices."""
    from vibetome import readalong as ra
    nlp = ra._get_nlp()
    english = voice[0] in 'ab'
    audio = []
    total = [0]  # samples emitted so far
    spoken = [0]
    used = stats if stats is not None else {}
    sentences = [] if timing is not None else None

    def push(a):
        audio.append(a)
        total[0] += len(a)

    def speak(text, voice_arg, spd, gain, para=None, base=None):
        """base: offset of `text` in para.text, when timings should be recorded."""
        record = sentences is not None and para is not None and para.raw_map is not None and base is not None
        raw = (lambda i: para.raw_map[base + i]) if record else None
        for sent in nlp(text).sents:
            lead = len(sent.text) - len(sent.text.lstrip())
            piece = sent.text.strip()
            if not piece or (max_sentences and spoken[0] >= max_sentences):
                continue
            off = sent.start_char + lead  # offset of `piece` in `text`
            chunks = [(0, len(piece))] if english or len(piece) <= 400 else ra._split_spans(piece, 400)
            for a, b in chunks:
                chunk = piece[a:b]
                t0, words, cursor = total[0], [], a
                for r in pipeline(chunk, voice=voice_arg, speed=spd, split_pattern=r'\n\n\n'):
                    if r.audio is None:
                        continue
                    if record:
                        for tok in (r.tokens or []):
                            if tok.start_ts is None or tok.end_ts is None or not ra._has_word_chars(tok.text):
                                continue
                            hit = ra._find_token(piece, tok.text, cursor, min(b, cursor + len(tok.text) + 40))
                            if hit is None:
                                continue
                            fs, cursor = hit
                            words.append([raw(off + fs), raw(off + cursor - 1) + 1,
                                          round((total[0] + tok.start_ts * SAMPLE_RATE) / SAMPLE_RATE, 3),
                                          round((total[0] + tok.end_ts * SAMPLE_RATE) / SAMPLE_RATE, 3)])
                    x = _to_numpy(r.audio)
                    if gain != 1.0:
                        x = np.clip(x * gain, -1.0, 1.0)
                    push(x)
                if record and total[0] > t0:
                    sentences.append({'b': para.block_index, 's': raw(off + a), 'e': raw(off + b - 1) + 1,
                                      't0': round(t0 / SAMPLE_RATE, 3), 't1': round(total[0] / SAMPLE_RATE, 3),
                                      'w': words})
                if on_progress:
                    on_progress(len(chunk))
            spoken[0] += 1

    if intro_text:
        speak(intro_text, blender.get(emap.narrator_voice or parse_voice_spec(voice)), speed, 1.0)
    intro_end = total[0]
    for k, (p, spans) in enumerate(zip(paragraphs, annotations)):
        if k > 0 or intro_text:
            push(silence(emap.scene_break_ms if p.scene_break_before else emap.paragraph_pause_ms))
        cursor = 0
        for n, span in enumerate(spans):
            # Where this span sits in the paragraph text (annotations are aligned with p.spans).
            if n < len(p.spans) and p.spans[n].text == span['text']:
                base = p.spans[n].start
            else:
                base = p.text.find(span['text'], cursor)
                base = None if base < 0 else base
            if base is not None:
                cursor = base + len(span['text'])
            r = emap.render(span, voice, speed)
            speak(span['text'], blender.get(r.voices), r.speed, r.gain, para=p, base=base)
            if r.pause_ms:
                push(silence(r.pause_ms))
            used[span['emotion']] = used.get(span['emotion'], 0) + 1
        if max_sentences and spoken[0] >= max_sentences:
            break
    if timing is not None:
        timing.update(sentences=sentences, intro_end=round(intro_end / SAMPLE_RATE, 3),
                      duration=round(total[0] / SAMPLE_RATE, 3))
    return audio


def chapter_fingerprint(emap, annotations, voice, speed, paragraphs=()):
    """Changes whenever anything that affects a chapter's annotated audio changes, including
    where the scene breaks are."""
    breaks = [p.index for p in paragraphs if p.scene_break_before]
    payload = json.dumps([emap.fingerprint(), voice, speed, annotations, breaks], sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()
