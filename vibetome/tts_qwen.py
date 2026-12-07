"""Qwen3-TTS engine: a designed voice per character, cloned per line from emotion-matched references.

Qwen3-TTS comes in variants. VoiceDesign creates a voice from a written description, but each
call is a fresh sample, so a character drifts from line to line. Base clones a voice from a short
reference clip and stays consistent, but takes no per-line direction. So VibeTome does both:

  1. Each voice (the narrator, "other characters", and every cast character) has a description and
     a seed. VoiceDesign speaks one reference line per emotion with that description and seed, so
     the clips sound like the same person in different moods (the voice bank).
  2. Every line is cloned by Base from the reference clip of its annotated emotion (neutral below
     qwen.clone_min_intensity; narration scaled by narration_intensity), which carries that
     emotion's delivery into the line.

    Cast                 who speaks with which voice; speaker names map to characters (merging
                         duplicates) or to the narrator / "other characters" voice
    VoiceBank            reference clips on disk, per voice and emotion, made on demand
    QwenModel            a loaded Base or VoiceDesign model; batched cloning that splits on OOM
    plan_chapter(...)    the chapter as units: text, voice, reference emotion, pauses
    synthesize_chapter   audio (+ read-along timings via align.Aligner)

The cast is <book>.cast.json next to the outputs (hand-editable):
    {"version": 2, "accent": "standard American English accent",
     "narrator": {"description": "A warm, clear female voice ...", "seed": 11},
     "other": {"description": "An adult man with a plain, neutral voice.", "seed": 41},
     "characters": {"Roquat": {"description": "An ancient, deep, gravelly voice ...", "seed": 37,
                               "source": "auto", "gender": "male", "age": "old"}},
     "map": {"Lord Roquat": "Roquat", "the gnome king": "Roquat", "the crowd": "@other"}}
"""
import hashlib
import json
import os
import random
import re
import threading
import time
from pathlib import Path

import numpy as np

BASE_MODEL = 'Qwen/Qwen3-TTS-12Hz-1.7B-Base'
DESIGN_MODEL = 'Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign'
SAMPLE_RATE = 24000
MAX_UNIT_CHARS = 400        # longer spans are split at sentence boundaries
CHARS_PER_SEC = 15          # rough cloning speed on one mid-range GPU, for the ETA (measured 15-26)
NARRATOR, OTHER = '@narrator', '@other'
DEFAULT_ACCENT = 'standard American English accent'
DEFAULT_VOICES = {
    NARRATOR: {'description': 'A warm, clear female voice in her late thirties; a rich, measured audiobook narrator.',
               'seed': 11},
    OTHER: {'description': 'An adult man with a plain, neutral, friendly voice.', 'seed': 41},
}
MAX_DESCRIPTION = 400

# One reference line per emotion (each at least 15 words, written to carry the emotion). The
# reference clip of a voice is VoiceDesign speaking this line with the voice's description.
REFERENCE_LINES = {
    'neutral': 'The road ran beside the river for several miles before it turned north toward the old stone bridge and the village beyond.',
    'happy': 'What a wonderful morning this is, the sun is shining, the bread is warm, and all of our friends are coming to visit.',
    'sad': 'I waited for you every single day, and now that you are finally here, I cannot remember why it ever mattered so much.',
    'angry': 'How dare you come back here after everything you have done! Get out of my sight before I lose my temper completely!',
    'fearful': 'Did you hear that? Something is moving out there in the dark, and I think it is coming closer to the door.',
    'tense': 'We have very little time left, so listen carefully, because if anyone sees us here, everything we planned is lost.',
    'tender': 'Come here, little one, it is all right now, you are safe with me and nothing in the dark can ever hurt you again.',
    'excited': 'They found it, they actually found it! Come quickly, everyone is gathering in the square and you have to see this!',
    'somber': 'We buried him on the hill at dawn, and for a long while nobody said a word as the cold wind moved through the grass.',
    'whisper': 'Keep your voice down and come closer, there is something hidden in these walls that nobody else must ever hear about.',
}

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


def base_model_id():
    return os.environ.get('VIBETOME_QWEN_BASE_MODEL') or BASE_MODEL


def design_model_id():
    return os.environ.get('VIBETOME_QWEN_DESIGN_MODEL') or DESIGN_MODEL


def name_seed(name):
    return int(hashlib.sha1(name.strip().lower().encode()).hexdigest()[:8], 16) % 2**31


def new_seed():
    return random.randrange(2**31)


def clean_description(text):
    text = ' '.join(str(text or '').split())[:MAX_DESCRIPTION]
    if not text:
        raise ValueError('A voice description cannot be empty')
    return text


# ---------------------------------------------------------------------------
# Cast
# ---------------------------------------------------------------------------

class Cast:
    def __init__(self, data=None):
        data = _upgrade(data or {})
        self.accent = ' '.join(str(data.get('accent') or DEFAULT_ACCENT).split())[:120]
        self.voices = {}
        for key in (NARRATOR, OTHER):
            v = data.get(key.lstrip('@')) or {}
            self.voices[key] = {'description': clean_description(v.get('description') or DEFAULT_VOICES[key]['description']),
                                'seed': int(v.get('seed', DEFAULT_VOICES[key]['seed']))}
        self.characters = {}
        for name, c in (data.get('characters') or {}).items():
            name = str(name).strip()
            if not name or name.startswith('@'):
                continue
            entry = dict(c or {})
            entry['description'] = clean_description(entry.get('description') or 'An adult with a natural, distinctive voice.')
            entry['seed'] = int(entry.get('seed', name_seed(name)))
            entry.setdefault('source', 'user')
            self.characters[name] = entry
        lower = {n.lower(): n for n in self.characters}
        self.map = {}
        for name, target in (data.get('map') or {}).items():
            name = str(name).strip()
            if not name or name.lower() in lower:
                continue  # a character's own name always means that character
            t = str(target or '').strip()
            if t in (NARRATOR, OTHER):
                self.map[name] = t
            elif t.lower() in lower:
                self.map[name] = lower[t.lower()]
            # targets that no longer exist are dropped: the name is undecided again
        self._lookup = {n.lower(): n for n in self.characters}
        self._lookup.update({n.lower(): t for n, t in self.map.items()})

    def to_json(self):
        return {'version': 2, 'accent': self.accent,
                'narrator': self.voices[NARRATOR], 'other': self.voices[OTHER],
                'characters': self.characters, 'map': self.map}

    def decided(self, name):
        return (name or '').strip().lower() in self._lookup

    def resolve(self, name):
        """A speaker name -> a character name, NARRATOR or OTHER (undecided names: OTHER)."""
        return self._lookup.get((name or '').strip().lower(), OTHER)

    def role_for(self, span):
        if span['type'] == 'narration' or span.get('as_narration'):
            return NARRATOR
        return self.resolve(span.get('speaker'))

    def voice(self, role):
        """{'description', 'seed'} for a role (a character name, NARRATOR or OTHER)."""
        return self.voices[role] if role in self.voices else self.characters[role]

    def voice_id(self, role):
        """Identifies a designed voice: changes when its description, seed or the accent changes."""
        v = self.voice(role)
        payload = json.dumps([design_model_id(), v['description'], self.accent, v['seed']], ensure_ascii=False)
        return hashlib.sha1(payload.encode()).hexdigest()[:12]

    # ----- edits (used by the web UI) -----

    def set_role(self, name, role, description=None):
        """role: 'own' (a character with its own voice), a character name (same voice as that
        character), NARRATOR, OTHER, or None (undecided: chosen on the next run)."""
        data = self.to_json()
        name = name.strip()
        chars, mapping = data['characters'], data['map']
        existing = {n.lower(): n for n in chars}
        current = existing.get(name.lower())
        if role == 'own':
            mapping.pop(name, None)
            if not current:
                chars[name] = {'description': clean_description(description or 'An adult with a natural, distinctive voice.'),
                               'seed': name_seed(name), 'source': 'user'}
            return Cast(data)
        if role not in (None, NARRATOR, OTHER):
            target = existing.get(str(role).lower())
            if not target:
                raise ValueError(f'No character called {role!r}')
            if current and target == current:
                return Cast(data)
            role = target
        if current:  # the character goes away; names mapped to it follow it
            del chars[current]
            for n, t in list(mapping.items()):
                if t == current:
                    if role is None:
                        del mapping[n]
                    else:
                        mapping[n] = role
        if role is None:
            mapping.pop(name, None)
        else:
            mapping[name] = role
        return Cast(data)

    def update_voice(self, role, description=None, reseed=False):
        data = self.to_json()
        target = data[role.lstrip('@')] if role in (NARRATOR, OTHER) else data['characters'][role]
        if description is not None:
            target['description'] = clean_description(description)
        if reseed:
            target['seed'] = new_seed()
        if role not in (NARRATOR, OTHER):
            target['source'] = 'user'
        return Cast(data)


def _upgrade(data):
    """Version 1 casts (preset voices) become version 2 (described voices)."""
    if data.get('version') == 2 or not data:
        return data
    def describe(preset):
        p = {'serena': 'A warm, gentle young woman', 'vivian': 'A bright, slightly edgy young woman',
             'sohee': 'A warm, emotional adult woman', 'ono_anna': 'A playful, light young woman',
             'ryan': 'A dynamic adult man with a strong rhythmic drive', 'aiden': 'A sunny young man with a clear midrange',
             'uncle_fu': 'An older man with a low, mellow timbre', 'dylan': 'A youthful man with a clear, natural voice',
             'eric': 'A lively adult man with a slightly husky brightness'}.get(str(preset).lower())
        return f'{p}.' if p else None
    out = {'version': 2, 'characters': {}, 'map': {}}
    if describe(data.get('narrator')):
        out['narrator'] = {'description': describe(data['narrator']), 'seed': DEFAULT_VOICES[NARRATOR]['seed']}
    if describe(data.get('dialogue')):
        out['other'] = {'description': describe(data['dialogue']), 'seed': DEFAULT_VOICES[OTHER]['seed']}
    for names, entry in (data.get('speakers') or {}).items():
        names = [n.strip() for n in str(names).split('|') if n.strip()]
        if not names:
            continue
        voice = entry.get('voice') if isinstance(entry, dict) else entry
        if voice == 'narrator':
            for n in names:
                out['map'][n] = NARRATOR
            continue
        out['characters'][names[0]] = {'description': describe(voice) or 'An adult with a natural, distinctive voice.',
                                       'seed': name_seed(names[0]), 'source': (entry or {}).get('source', 'user')
                                       if isinstance(entry, dict) else 'user'}
        for n in names[1:]:
            out['map'][n] = names[0]
    return out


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
                       'is_character': {'type': 'boolean'},
                       'gender': {'type': 'string', 'enum': ['male', 'female', 'unknown']},
                       'age': {'type': 'string', 'enum': ['child', 'young', 'adult', 'old', 'unknown']}},
        'required': ['names', 'is_character', 'gender', 'age']}}},
    'required': ['characters'],
}
CAST_PROMPT = """You prepare the cast of an audiobook. You get speaker names as an automatic tagger labelled
them in the book, each with how many lines they speak and a sample line.

1. Group the names that refer to the same character ("Dr. Lewis", "the doctor", "Lewis"). Put every
   given name in exactly one group, spelled exactly as given; never invent names.
2. is_character: false when the "speaker" is not one person with a voice of their own: a crowd,
   "everyone", "a voice", a sign or letter, a pronoun, or a tagging mistake. Otherwise true.
3. gender (male, female, unknown) and age (child, young, adult, old, unknown), judged from the
   names, titles and lines.
Return JSON: {"characters": [...]}"""

DESCRIBE_SCHEMA = {
    'type': 'object',
    'properties': {'characters': {'type': 'array', 'items': {
        'type': 'object',
        'properties': {'name': {'type': 'string'},
                       'gender': {'type': 'string', 'enum': ['male', 'female', 'unknown']},
                       'age': {'type': 'string', 'enum': ['child', 'young', 'adult', 'old', 'unknown']},
                       'voice': {'type': 'string'}},
        'required': ['name', 'gender', 'age', 'voice']}}},
    'required': ['characters'],
}
DESCRIBE_PROMPT = """You are the casting director for an audiobook. For each character you get what the book's
narration says around and about them, and some of the lines they speak.

For each character, write "voice": ONE descriptive phrase of at most 40 words for a voice actor,
starting with "A" or "An" and naming the kind of person. Only the form matters in this example, not
its content: "A wiry teenage girl with a bright, quick voice that cracks when she gets excited;
cheeky and restless." Cover age, pitch, texture (gravelly, breathy, clear, nasal...), pace and
temperament. Base it on the evidence: when the narration describes their voice, age, appearance or
manner, reuse the author's own descriptive words and images (quote them) rather than inventing new
ones. Where the book says nothing, infer from their role and how they talk. Never use the
character's name, and do not mention accent or nationality. Also give gender and age.
Return JSON: {"characters": [{"name": <exactly as given>, "gender", "age", "voice"}, ...]}"""

# Words that make a narration sentence useful for casting (voice, manner, age, look).
CASTING_WORDS = re.compile(
    r"\b(voice\w*|said|says|asked|repl\w+|whisper\w*|murmur\w*|mutter\w*|growl\w*|snarl\w*|shout\w*|yell\w*|"
    r"bark\w*|boom\w*|rumbl\w*|hiss\w*|purr\w*|laugh\w*|giggl\w*|chuckl\w*|sob\w*|stammer\w*|stutter\w*|drawl\w*|"
    r"tone|deep|low|high|soft|loud|gravel\w*|husky|hoarse|rasp\w*|shrill|squeak\w*|lilt\w*|smooth|harsh|gentle|"
    r"old|young|aged|elderly|ancient|child|girl|boy|woman|man|lady|lord|king|queen|prince\w*|witch|wizard|"
    r"tall|short|small|tiny|huge|giant|thin|stout|eyes|face|hair)\b", re.I)
SENTENCE_SPLIT = re.compile(r'(?<=[.!?…”"])\s+(?=[“"A-Z])')


def character_evidence(store, names, max_lines=4, max_narration=6, budget=900):
    """What the annotated book says around and about a character (any of `names`):
    {'lines': [...], 'narration': [...]}. Narration comes from attribution next to their lines and
    from sentences mentioning them, preferring ones about voice, manner, age and looks."""
    lower = {n.strip().lower() for n in names if n and n.strip()}
    patterns = [re.compile(r'(?<!\w)' + re.escape(n) + r'(?!\w)', re.I) for n in lower if len(n) > 1]
    lines, near, mentions, follow = [], [], [], []
    chapters = (store.data.get('chapters') or {}) if store else {}
    for ck in sorted(chapters, key=lambda k: int(k) if str(k).isdigit() else 0):
        paras = chapters[ck].get('paragraphs') or {}
        for pk in sorted(paras, key=lambda k: int(k) if str(k).isdigit() else 0):
            para = paras[pk]
            spans = [s for s in (para.get('spans') or []) if isinstance(s, dict)]
            mine = [k for k, s in enumerate(spans) if s.get('type') == 'dialogue' and not s.get('as_narration')
                    and str(s.get('speaker') or '').strip().lower() in lower]
            for k in mine:
                lines.append(spans[k].get('text', ''))
                for j in (k - 1, k + 1):
                    if 0 <= j < len(spans) and (spans[j].get('type') == 'narration' or spans[j].get('as_narration')):
                        near.append(spans[j].get('text', ''))
            text = para.get('text') or ''
            if not mine and patterns and any(p.search(text) for p in patterns):
                sents = SENTENCE_SPLIT.split(text)
                for i, sent in enumerate(sents):
                    if any(p.search(sent) for p in patterns):
                        mentions.append(sent)
                        # the next sentences often describe them by pronoun ("His voice was like...")
                        follow.extend(x for x in sents[i + 1:i + 3] if not any(p.search(x) for p in patterns))

    def score(sentence, bonus):
        return len(CASTING_WORDS.findall(sentence)) * 2 + bonus + (1 if any(p.search(sentence) for p in patterns) else 0)
    seen, candidates = set(), []
    for bonus, group in ((2, near), (0, mentions), (0, follow)):
        for sent in group:
            sent = ' '.join(sent.split())
            if len(sent.split()) < 3 or sent.lower() in seen or len(sent) > 400:
                continue
            if group is follow and not CASTING_WORDS.search(sent):
                continue  # a follow-up sentence only helps when it describes something
            seen.add(sent.lower())
            candidates.append((score(sent, bonus), sent))
    candidates.sort(key=lambda c: -c[0])
    narration, used = [], 0
    for _, sent in candidates:
        if len(narration) >= max_narration or used + len(sent) > budget:
            continue
        narration.append(sent)
        used += len(sent)
    spoken = [' '.join(t.split()) for t in lines if len(t.split()) >= 4 and len(t) <= 220]
    if len(spoken) > max_lines:  # spread across the book
        step = len(spoken) / max_lines
        spoken = [spoken[int(i * step)] for i in range(max_lines)]
    return {'lines': spoken or [' '.join(t.split()) for t in lines[:max_lines]], 'narration': narration}


def tidy_description(text, name_hints=(), limit=300):
    """Make an LLM's voice description usable as a VoiceDesign prompt: no leading "<Name> should have",
    and cut at a sentence (or clause) boundary instead of mid-word when too long."""
    text = ' '.join(str(text or '').split()).strip(' "')
    for name in sorted({n for n in name_hints if n}, key=len, reverse=True):
        m = re.match(re.escape(name) + r"(?:'s voice)?\s+(?:should\s+(?:have|sound\s+like|be)|has|is|sounds\s+like)\s+",
                     text, re.I)
        if m:
            text = text[m.end():]
            text = text[0].upper() + text[1:] if text else text
            break
    if len(text) > limit:
        cut = max(text.rfind(c, 0, limit) for c in '.;')
        text = text[:cut + 1] if cut > 80 else text[:text.rfind(' ', 0, limit)].rstrip(',;') + '.'
    return text


def describe_characters(cast, characters, store, llm, batch=4, log=print, _retry=True):
    """Write voice descriptions from the book for `characters` (cast character names), a few per
    LLM call. Returns a new Cast; characters the LLM doesn't answer for keep their description."""
    data = cast.to_json()
    book = (store.data.get('book') or {}) if store else {}
    header = ''
    if book.get('title'):
        header = f'BOOK: "{book["title"]}"' + (f' by {book["creator"]}' if book.get('creator') else '') + '\n\n'
    names = [c for c in characters if c in data['characters']]
    for b in range(0, len(names), batch):
        group = names[b:b + batch]
        blocks = []
        for name in group:
            aliases = [name] + [n for n, t in data['map'].items() if t == name]
            ev = character_evidence(store, aliases)
            parts = [f'CHARACTER: {name}' + (f' (also called: {", ".join(aliases[1:])})' if len(aliases) > 1 else '')]
            if ev['narration']:
                parts.append('Narration around and about them:\n' + '\n'.join(f'- {x}' for x in ev['narration']))
            if ev['lines']:
                parts.append('Some of their lines:\n' + '\n'.join(f'- {x}' for x in ev['lines']))
            blocks.append('\n'.join(parts))
        try:
            result = llm.chat_json(DESCRIBE_PROMPT, header + '\n\n'.join(blocks), DESCRIBE_SCHEMA,
                                  max_tokens=200 + 160 * len(group))
            result = json.loads(result) if isinstance(result, (str, bytes)) else result
        except Exception as e:
            log(f'Describing {", ".join(group)} failed ({e}); keeping their current descriptions')
            continue
        by_name = {}
        for name in group:  # the LLM may answer under any of a character's names
            for alias in [name] + [n for n, t in data['map'].items() if t == name]:
                by_name.setdefault(alias.lower(), name)
        answered = set()
        for item in result.get('characters') or []:
            name = by_name.get(str(item.get('name') or '').strip().lower())
            aliases = [name] + [n for n, t in data['map'].items() if t == name] if name else []
            voice = tidy_description(item.get('voice'), aliases)
            if not name or len(voice) < 10:
                continue
            answered.add(name)
            entry = data['characters'][name]
            entry['description'] = clean_description(voice)
            for key in ('gender', 'age'):
                if item.get(key) in ('male', 'female', 'child', 'young', 'adult', 'old'):
                    entry[key] = item[key]
            entry['described_from'] = 'book'
        missing = [n for n in group if n not in answered]
        if missing and _retry and len(group) > 1:  # ask again for the ones it skipped, one at a time
            for name in missing:
                data = describe_characters(Cast(data), [name], store, llm, batch=1, log=log, _retry=False).to_json()
    return Cast(data)


def suggest_cast(cast, speakers, llm=None, max_characters=40, log=print, store=None):
    """Decide undecided speakers (hand-made decisions stay). With an LLM engine (llm_ollama.py),
    names of one character are merged, non-characters go to the "other characters" voice, and each
    new character's voice is described from what the book says about them (store: the annotation
    sidecar). Without one, the most frequent speakers each get a voice. Speakers beyond
    max_characters stay undecided (they use the "other characters" voice)."""
    data = cast.to_json()
    todo = [(n, c, s) for n, c, s in speakers if not cast.decided(n)]
    if not todo:
        return Cast(data)
    lines = {n: c for n, c, _ in todo}
    groups = None
    if llm is not None:
        try:
            asked = todo[:150]
            listing = '\n'.join(f'- {n} ({c} lines): {s}' for n, c, s in asked)
            known = [n for n in cast.characters]
            extra = f'\nAlready cast characters (you may put names in their group): {", ".join(known)}' if known else ''
            result = llm.chat_json(CAST_PROMPT, f'SPEAKERS:\n{listing}{extra}', CAST_SCHEMA,
                                  max_tokens=300 + 40 * len(asked))
            result = json.loads(result) if isinstance(result, (str, bytes)) else result
            pool = {n.lower(): n for n in list(lines) + known}
            groups, seen = [], set()
            for ch in result.get('characters') or []:
                names = []
                for x in ch.get('names') or []:
                    key = str(x).strip().lower()
                    if key in pool and key not in seen:
                        seen.add(key)
                        names.append(pool[key])
                if names:
                    groups.append({'names': names, 'is_character': ch.get('is_character', True) is not False,
                                   'gender': ch.get('gender', 'unknown'), 'age': ch.get('age', 'unknown')})
            # names the LLM left out are cast like any other speaker
            groups += [{'names': [n], 'is_character': True, 'gender': 'unknown', 'age': 'unknown'}
                       for n in lines if n.lower() not in seen]
        except Exception as e:
            log(f'Cast suggestion: the LLM failed ({e}); giving the main speakers voices without it')
            groups = None
    if groups is None:
        groups = [{'names': [n], 'is_character': True, 'gender': 'unknown', 'age': 'unknown'} for n, _, _ in todo]
    groups.sort(key=lambda g: -sum(lines.get(n, 0) for n in g['names']))
    cast_count, new = 0, []
    for g in groups:
        names = g['names']
        existing = next((n for n in names if n in data['characters']), None)
        if not g['is_character']:
            for n in names:
                if n not in data['characters']:
                    data['map'][n] = OTHER
            continue
        if existing:
            canon = existing
        else:
            if cast_count >= max_characters:
                continue
            canon = max(names, key=lambda n: lines.get(n, 0))
            desc = ' '.join(x for x in (
                {'male': 'A man', 'female': 'A woman'}.get(g['gender'], 'An adult'),
                {'child': 'who is a child', 'young': 'in his or her twenties', 'old': 'who is elderly'}.get(g['age'], ''),
                'with a natural, distinctive voice.') if x)
            data['characters'][canon] = {'description': clean_description(desc), 'seed': name_seed(canon),
                                         'source': 'auto', 'gender': g['gender'], 'age': g['age']}
            cast_count += 1
            new.append(canon)
        for n in names:
            if n != canon and n not in data['characters']:
                data['map'][n] = canon
    result = Cast(data)
    if llm is not None and new:
        log(f'Describing {len(new)} new character voice(s) from the book…')
        result = describe_characters(result, new, store, llm, log=log)
    return result


# ---------------------------------------------------------------------------
# Emotion -> reference clip
# ---------------------------------------------------------------------------

def qwen_settings(emap):
    from vibetome.emotion import _load_file, DEFAULT_MAP_PATH
    defaults = _load_file(DEFAULT_MAP_PATH).get('qwen') or {}
    user = (emap.raw.get('qwen') or {}) if emap else {}
    merged = dict(defaults, **{k: v for k, v in user.items() if k != 'styles'})
    merged['styles'] = dict(defaults.get('styles') or {}, **(user.get('styles') or {}))
    return merged


def reference_emotion(span, emap, settings=None):
    """Which emotion's reference clip a line is cloned from: its annotated emotion when the
    (narration-scaled) intensity reaches clone_min_intensity, else neutral."""
    q = settings or qwen_settings(emap)
    narration = span['type'] == 'narration' or span.get('as_narration')
    i = float(span.get('intensity', 0)) * (emap.narration_intensity if narration and emap else 1.0)
    emo = span.get('emotion')
    if emo in REFERENCE_LINES and emo != 'neutral' and i >= float(q.get('clone_min_intensity', 0.45)):
        return emo
    return 'neutral'


def design_instruct(description, accent, emotion, settings):
    style = (settings['styles'].get(emotion) or '').strip() if emotion != 'neutral' else ''
    delivery = (style[0].upper() + style[1:] + '.') if style else 'Calm, natural, neutral delivery.'
    return f'{description.rstrip(".")}, with a {accent}. {delivery}'


# ---------------------------------------------------------------------------
# Models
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


def batch_limits(device):
    """(lines, characters) per cloning batch for a device. Measured on an RTX 3060 (12 GB) and 3070
    (8 GB) with chapter-length lines: 12/1400 peaks at ~9.5 GB and is 1.8x faster than 6/700 on the
    3060; 6/700 peaks at ~6.4 GB and is the 3070's best. VIBETOME_QWEN_BATCH="12/1400" overrides."""
    env = os.environ.get('VIBETOME_QWEN_BATCH')
    if env:
        lines, chars = env.split('/')
        return int(lines), int(chars)
    if not str(device).startswith('cuda'):
        return 4, 500
    try:
        import torch
        total = torch.cuda.get_device_properties(torch.device(device)).total_memory / 2**30
    except Exception:
        return 6, 700
    return (12, 1400) if total >= 11 else (6, 700)


def should_compile(device, batch_size):
    """torch.compile the audio decoder? It made cloning 1.5x faster at 12-line batches on an RTX 3060
    and gained nothing at 6-line batches, after a ~75 s warm-up per process. VIBETOME_QWEN_COMPILE=
    on/off overrides 'auto' (compile for batches of 12 or more)."""
    mode = (os.environ.get('VIBETOME_QWEN_COMPILE') or 'auto').lower()
    if mode in ('0', 'off', 'false', 'no'):
        return False
    if mode in ('1', 'on', 'true', 'yes'):
        return str(device).startswith('cuda')
    return str(device).startswith('cuda') and batch_size >= 12


_load_lock = threading.Lock()


class QwenModel:
    """A loaded Qwen3-TTS model (kind 'base' for cloning, 'design' for VoiceDesign)."""

    def __init__(self, device=None, kind='base', model_id=None, language='English', batch_size=None,
                 max_batch_chars=None):
        import torch
        from qwen_tts import Qwen3TTSModel
        self.torch, self.kind = torch, kind
        self.model_id = model_id or (base_model_id() if kind == 'base' else design_model_id())
        self.device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
        if self.device == 'cuda':
            self.device = 'cuda:0'
        dtype = torch.bfloat16 if self.device.startswith('cuda') else torch.float32
        # One load at a time: transformers patches global state while it builds a model (weights start
        # on the "meta" device), so two GPUs loading at once fail with "Cannot copy out of meta tensor".
        with _load_lock, (torch.cuda.device(torch.device(self.device)) if self.device.startswith('cuda')
                          else __import__('contextlib').nullcontext()):
            self.model = Qwen3TTSModel.from_pretrained(_local_path(self.model_id), device_map=self.device, dtype=dtype)
        self.language = language
        auto_lines, auto_chars = batch_limits(self.device)
        self.batch_size, self.max_batch_chars = batch_size or auto_lines, max_batch_chars or auto_chars
        self.compiled = False
        if kind == 'base' and should_compile(self.device, self.batch_size):
            try:
                tok = self.model.model.speech_tokenizer
                tok.model = torch.compile(tok.model, mode='max-autotune', dynamic=True)
                self.compiled = True  # the first batches pay the compile time
            except Exception as e:
                print(f'Could not compile the audio decoder ({e}); continuing without')
        self.sample_rate = SAMPLE_RATE
        self.lock = threading.Lock()  # generation is not thread-safe (jobs and previews share a model)

    def _on_device(self):
        """Make this model's GPU current for the calling thread. The current CUDA device is per thread
        and starts as cuda:0, so a thread driving cuda:1 without this launches work in the wrong
        context ("illegal memory access")."""
        import contextlib
        return self.torch.cuda.device(self.torch.device(self.device)) if self.device.startswith('cuda') \
            else contextlib.nullcontext()

    def design(self, text, instruct, seed):
        """One VoiceDesign clip, seeded so a description + seed always gives the same voice."""
        with self.lock, self._on_device():
            self.torch.manual_seed(seed)
            if self.device.startswith('cuda'):
                self.torch.cuda.manual_seed_all(seed)
            wavs, sr = self.model.generate_voice_design(text=text, instruct=instruct, language=self.language)
            self.sample_rate = sr
            return np.asarray(wavs[0], dtype=np.float32).reshape(-1)

    def clone_prompt(self, audio, sr, text):
        with self.lock, self._on_device():
            return self.model.create_voice_clone_prompt(ref_audio=(audio, sr), ref_text=text)[0]

    def _clone(self, texts, prompts):
        wavs, sr = self.model.generate_voice_clone(text=texts, language=[self.language] * len(texts),
                                                   voice_clone_prompt=prompts)
        self.sample_rate = sr
        return [np.asarray(w, dtype=np.float32).reshape(-1) for w in wavs]

    def _run(self, batch, items):
        try:
            return self._clone([items[k][0] for k in batch], [items[k][1] for k in batch])  # lists, not tuples
        except self.torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
        # Retry outside the except block: until it is left, the traceback keeps the failed attempt's
        # GPU tensors alive and the halves run out of memory too. Later batches stay smaller.
        _free_memory()
        h = len(batch) // 2
        self.batch_size = max(1, min(self.batch_size, h))
        self.max_batch_chars = max(200, min(self.max_batch_chars, sum(len(items[k][0]) for k in batch[:h])))
        print(f'Out of GPU memory with {len(batch)} lines; using batches of at most {self.batch_size}')
        return self._run(batch[:h], items) + self._run(batch[h:], items)

    def clone(self, items, on_batch=None, seed=1234):
        """items: [(text, clone prompt)]. Returns float32 arrays in the same order. Lines are sorted
        by length so a batch pads little; a batch that runs out of GPU memory is split in half."""
        order = sorted(range(len(items)), key=lambda k: len(items[k][0]))
        out = [None] * len(items)
        with self.lock, self._on_device():
            if seed is not None:
                self.torch.manual_seed(seed)
            pos = 0
            while pos < len(order):
                # Form each batch from the current limits: they shrink after an out-of-memory split.
                batch, chars = [order[pos]], len(items[order[pos]][0])
                pos += 1
                while pos < len(order) and len(batch) < self.batch_size and \
                        chars + len(items[order[pos]][0]) <= self.max_batch_chars:
                    chars += len(items[order[pos]][0])
                    batch.append(order[pos])
                    pos += 1
                for k, audio in zip(batch, self._run(batch, items)):
                    out[k] = audio
                if self.device.startswith('cuda'):
                    self.torch.cuda.empty_cache()
                if on_batch:
                    on_batch(sum(len(items[k][0]) for k in batch))
        return out


_shared, _shared_lock = {}, threading.Lock()
IDLE_UNLOAD_SECONDS = 15 * 60


def _norm_device(device):
    import torch
    device = device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    return 'cuda:0' if device == 'cuda' else device


def shared_model(device=None, kind='base', language='English'):
    """One loaded model per (device, kind), shared by jobs and previews in the web UI.
    Unloaded after IDLE_UNLOAD_SECONDS without use, or with release()."""
    key = (_norm_device(device), kind)
    with _shared_lock:
        entry = _shared.get(key)
    if entry is None:
        model = QwenModel(key[0], kind, language=language)  # slow: load outside the registry lock
        with _shared_lock:
            entry = _shared.setdefault(key, {'model': model})
            _start_reaper()
    with _shared_lock:
        entry['used'] = time.time()
        entry['model'].language = language
        return entry['model']


def release(device=None, kind='base'):
    """Unload a shared model now (e.g. VoiceDesign once the references are made, to make room for Base)."""
    key = (_norm_device(device), kind)
    with _shared_lock:
        entry = _shared.get(key)
        if entry is None or not entry['model'].lock.acquire(blocking=False):
            return False
        del _shared[key]
        entry['model'].lock.release()
    del entry
    _free_memory()
    return True


def _free_memory():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


_reaper = None


def _start_reaper():
    global _reaper
    if _reaper and _reaper.is_alive():
        return

    def loop():
        while True:
            time.sleep(60)
            with _shared_lock:
                stale = [k for k, e in _shared.items() if time.time() - e['used'] > IDLE_UNLOAD_SECONDS]
                if not _shared:
                    return
            for key in stale:
                release(*key)

    _reaper = threading.Thread(target=loop, name='qwen-unload', daemon=True)
    _reaper.start()


# ---------------------------------------------------------------------------
# Voice bank: reference clips on disk
# ---------------------------------------------------------------------------

class VoiceBank:
    """<folder>/<voice id>/<emotion>.wav, plus meta.json describing the voice. A voice id changes
    with its description, seed and accent, so edits get fresh clips and old ones are never reused."""

    def __init__(self, folder, cast, settings):
        self.folder, self.cast, self.settings = Path(folder), cast, settings
        self._prompts = {}

    def path(self, role, emotion):
        return self.folder / self.cast.voice_id(role) / f'{emotion}.wav'

    def missing(self, needed):
        """needed: iterable of (role, emotion). Returns the ones without a clip yet."""
        return sorted({(r, e) for r, e in needed if not self.path(r, e).exists()}, key=str)

    def make(self, designer, role, emotion):
        voice = self.cast.voice(role)
        instruct = design_instruct(voice['description'], self.cast.accent, emotion, self.settings)
        audio = designer.design(REFERENCE_LINES[emotion], instruct, voice['seed'])
        path = self.path(role, emotion)
        path.parent.mkdir(parents=True, exist_ok=True)
        import soundfile
        tmp = path.with_suffix('.tmp.wav')
        soundfile.write(tmp, audio, designer.sample_rate)
        os.replace(tmp, path)
        (path.parent / 'meta.json').write_text(json.dumps(
            {'role': role, 'description': voice['description'], 'seed': voice['seed'], 'accent': self.cast.accent,
             'model': design_model_id()}, ensure_ascii=False, indent=1), encoding='utf-8')
        return path

    def ensure(self, designer_factory, needed, log=print, on_progress=None):
        """Create the missing clips. designer_factory() loads VoiceDesign only if something is missing.
        on_progress(done, total) is called after each clip."""
        todo = self.missing(needed)
        if not todo:
            return 0
        designer = designer_factory()
        t = time.time()
        for n, (role, emotion) in enumerate(todo, start=1):
            self.make(designer, role, emotion)
            if on_progress:
                on_progress(n, len(todo))
        log(f'Designed {len(todo)} reference clip(s) in {time.time() - t:.0f}s')
        return len(todo)

    def prompt(self, cloner, role, emotion):
        key = (self.cast.voice_id(role), emotion)
        if key not in self._prompts:
            import soundfile
            audio, sr = soundfile.read(self.path(role, emotion), dtype='float32')
            self._prompts[key] = cloner.clone_prompt(audio, sr, REFERENCE_LINES[emotion])
        return self._prompts[key]


def voices_folder(output_folder, book_stem):
    return Path(output_folder) / f'{book_stem}.voices'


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
    """The chapter as a list of units, each one cloned line:
    {'text', 'role', 'voice' (voice id), 'ref' (emotion of the reference clip),
     'pause_before_ms', 'pause_after_ms', 'para' (index or None), 'base'}
    'base' is the unit's offset in the paragraph text (for read-along), None for the intro."""
    settings = qwen_settings(emap)
    units = []

    def add(text, role, ref, before, after, para, base):
        units.append({'text': text, 'role': role, 'voice': cast.voice_id(role), 'ref': ref,
                      'pause_before_ms': before, 'pause_after_ms': after, 'para': para, 'base': base})

    if intro_text and intro_text.strip():
        add(intro_text.strip(), NARRATOR, 'neutral', 0, 0, None, None)
    for k, (p, spans) in enumerate(zip(paragraphs, annotations)):
        first, cursor = True, 0
        for n, span in enumerate(spans):
            if n < len(p.spans) and p.spans[n].text == span['text'] and len(spans) == len(p.spans):
                base = p.spans[n].start
            else:
                base = p.text.find(span['text'], cursor)
                base = None if base < 0 else base
            if base is not None:
                cursor = base + len(span['text'])
            role, ref = cast.role_for(span), reference_emotion(span, emap, settings)
            pause = int(round(emap.render(span, 'af_heart').pause_ms))
            pieces = _split_long(span['text'])
            for j, (off, piece) in enumerate(pieces):
                before = 0
                if first and units:
                    before = int(emap.scene_break_ms if p.scene_break_before else emap.paragraph_pause_ms)
                add(piece, role, ref, before, pause if j == len(pieces) - 1 else 0, k,
                    None if base is None else base + off)
                first = False
        if max_units and len(units) >= max_units:
            return units[:max_units]
    return units


def references_needed(units):
    return {(u['role'], u['ref']) for u in units}


def chapter_fingerprint(units, model_id):
    """Changes whenever the chapter's audio would: text, voice (description, seed, accent),
    reference emotion, pauses or the model. A voice edit re-voices only chapters using it."""
    payload = json.dumps([model_id, sorted(REFERENCE_LINES.items()),
                          [[u['text'], u['voice'], u['ref'], u['pause_before_ms'], u['pause_after_ms']] for u in units]],
                         ensure_ascii=False)
    return 'qwen2:' + hashlib.sha1(payload.encode('utf-8')).hexdigest()


def synthesize_chapter(cloner, bank, units, paragraphs, timing=None, aligner=None, on_progress=None):
    """Clone a planned chapter (plan_chapter); its reference clips must exist (VoiceBank.ensure).
    Returns float32 arrays (audio and silences) to concatenate. timing: optional dict, filled
    with read-along timings in readalong's format (word times from the aligner)."""
    items = [(u['text'], bank.prompt(cloner, u['role'], u['ref'])) for u in units]
    audio = cloner.clone(items, on_batch=on_progress)
    sr = cloner.sample_rate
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
