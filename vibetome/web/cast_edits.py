"""The per-book Qwen3-TTS cast in the web UI: who speaks with which designed voice.

The cast lives in <job>/out/book.cast.json (see tts_qwen.Cast) and the reference clips in
<job>/out/book.voices/. The UI lists every speaker name found in the annotations; each one either
has its own voice (a description + seed), speaks with an existing character's voice (merging
duplicates such as "Lord Roquat" into "Roquat"), uses the narrator or the "other characters" voice
(for names that aren't real characters), or is undecided (the next run decides). Previews play the
same neutral reference clip the run clones from, creating it with VoiceDesign if needed.
"""
from pathlib import Path

from vibetome import emotion, tts_qwen
from vibetome.web import annotation_edits as ae


def cast_file(job_dir):
    return Path(job_dir) / 'out' / 'book.cast.json'


def voices_dir(job_dir):
    return Path(job_dir) / 'out' / 'book.voices'


def _speakers(job_dir):
    store = ae.open_store(job_dir)
    return tts_qwen.book_speakers(store) if store else []


def _bank(job_dir, cast, emotion_map=None):
    emap = emotion.EmotionMap.load(emotion_map if emotion_map and Path(emotion_map).exists() else None)
    return tts_qwen.VoiceBank(voices_dir(job_dir), cast, tts_qwen.qwen_settings(emap))


def _voice_view(cast, bank, role):
    v = cast.voice(role)
    return {'description': v['description'], 'seed': v['seed'], 'has_clip': bank.path(role, 'neutral').exists()}


def view(job_dir, emotion_map=None):
    cast = tts_qwen.load_cast(cast_file(job_dir))
    bank = _bank(job_dir, cast, emotion_map)
    speakers = _speakers(job_dir)
    listed = {n.lower() for n, _, _ in speakers}
    rows = []
    for name, lines, sample in speakers + [(n, 0, '') for n in cast.characters if n.lower() not in listed]:
        own = next((c for c in cast.characters if c.lower() == name.lower()), None)
        row = {'name': name, 'lines': lines, 'sample': sample}
        if own:
            c = cast.characters[own]
            row.update({'as': 'own', 'source': c.get('source'), 'gender': c.get('gender'), 'age': c.get('age'),
                        'described_from': c.get('described_from'),
                        **_voice_view(cast, bank, own)})
        else:
            row['as'] = cast.map.get(next((n for n in cast.map if n.lower() == name.lower()), None))
        rows.append(row)
    merged = {}
    for name, target in cast.map.items():
        if target in cast.characters:
            merged.setdefault(target, []).append(name)
    for row in rows:
        if row['as'] == 'own':
            row['merged'] = merged.get(row['name'], [])
    return {'accent': cast.accent, 'narrator': _voice_view(cast, bank, tts_qwen.NARRATOR),
            'other': _voice_view(cast, bank, tts_qwen.OTHER), 'characters': sorted(cast.characters),
            'speakers': rows, 'saved': cast_file(job_dir).exists(), 'annotated': ae.sidecar_path(job_dir).exists()}


def save(job_dir, accent=None, narrator=None, other=None, speakers=None, emotion_map=None):
    """narrator / other: {'description'?, 'reseed'?}. speakers: {name: {'as'?, 'description'?, 'reseed'?}}
    where 'as' is 'own', a character name, '@narrator', '@other' or None (undecided)."""
    path = cast_file(job_dir)
    cast = tts_qwen.load_cast(path)
    if accent is not None:
        data = cast.to_json()
        data['accent'] = ' '.join(str(accent).split())[:120] or tts_qwen.DEFAULT_ACCENT
        cast = tts_qwen.Cast(data)
    for role, op in ((tts_qwen.NARRATOR, narrator), (tts_qwen.OTHER, other)):
        if op:
            cast = cast.update_voice(role, op.get('description'), bool(op.get('reseed')))
    for name, op in (speakers or {}).items():
        name = str(name).strip()
        if not name or not isinstance(op, dict):
            continue
        if 'as' in op:
            cast = cast.set_role(name, op['as'], op.get('description'))
        own = next((c for c in cast.characters if c.lower() == name.lower()), None)
        if own and (op.get('description') is not None or op.get('reseed')):
            cast = cast.update_voice(own, op.get('description'), bool(op.get('reseed')))
        elif op.get('description') is not None or op.get('reseed'):
            raise ValueError(f'{name} has no voice of its own to change')
    tts_qwen.save_cast(path, cast)
    return view(job_dir, emotion_map)


def suggest(job_dir, llm, emotion_map=None):
    """Decide undecided speakers with the LLM: merge names of one character, send non-characters to
    the "other characters" voice, and describe each new character's voice."""
    path = cast_file(job_dir)
    llm.check()
    store = ae.open_store(job_dir)
    cast = tts_qwen.suggest_cast(tts_qwen.load_cast(path), _speakers(job_dir), llm, store=store)
    tts_qwen.save_cast(path, cast)
    return view(job_dir, emotion_map)


def describe(job_dir, name, llm, emotion_map=None):
    """Rewrite one character's voice description from what the book says about them (and their
    lines). Its voice changes, so its clips are made again and its chapters re-voiced next run."""
    path = cast_file(job_dir)
    cast = tts_qwen.load_cast(path)
    own = next((c for c in cast.characters if c.lower() == str(name).strip().lower()), None)
    if not own:
        raise ValueError(f'{name} has no voice of its own to describe')
    store = ae.open_store(job_dir)
    if store is None:
        raise ValueError('This book has no annotations to describe characters from')
    llm.check()
    before = cast.characters[own]['description']
    cast = tts_qwen.describe_characters(cast, [own], store, llm)
    if cast.characters[own]['description'] == before:
        raise ValueError('The LLM did not return a new description; try again')
    cast.characters[own]['source'] = 'auto'
    tts_qwen.save_cast(path, cast)
    return view(job_dir, emotion_map)


def preview_clip(job_dir, name, emotion_name, designer_factory, emotion_map=None):
    """The reference clip for a speaker (or '@narrator' / '@other') and emotion, creating it if
    needed. Returns its path. Undecided names preview the "other characters" voice."""
    cast = tts_qwen.load_cast(cast_file(job_dir))
    role = name if name in (tts_qwen.NARRATOR, tts_qwen.OTHER) else cast.resolve(name)
    emo = emotion_name if emotion_name in tts_qwen.REFERENCE_LINES else 'neutral'
    bank = _bank(job_dir, cast, emotion_map)
    path = bank.path(role, emo)
    if not path.exists():
        bank.make(designer_factory(), role, emo)
    return path
