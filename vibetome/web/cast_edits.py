"""The per-book Qwen3-TTS cast in the web UI: who speaks with which preset voice.

The cast lives in <job>/out/book.cast.json (see tts_qwen.Cast). A run fills in voices for any
annotated speaker it doesn't cover yet (source 'auto'); the UI lists every speaker found in the
annotations, shows the voice each one gets, and saves hand-picked voices (source 'user').
Changing a voice re-voices only the chapters where that character speaks (the chapter
fingerprint covers each line's voice).
"""
from pathlib import Path

from vibetome import tts_qwen
from vibetome.web import annotation_edits as ae


def cast_file(job_dir):
    return Path(job_dir) / 'out' / 'book.cast.json'


def _speakers(job_dir):
    store = ae.open_store(job_dir)
    return tts_qwen.book_speakers(store) if store else []


def view(job_dir):
    cast = tts_qwen.load_cast(cast_file(job_dir))
    entries = {}  # lowercased name -> (key, entry)
    for key, entry in cast.speakers.items():
        for name in key.split('|'):
            if name.strip():
                entries[name.strip().lower()] = (key, entry)
    rows, seen_keys = [], set()
    for name, lines, sample in _speakers(job_dir):
        key, entry = entries.get(name.lower(), (None, None))
        if key and key in seen_keys:
            row = next(r for r in rows if r['key'] == key)  # an alias of a character already listed
            row['names'].append(name)
            row['lines'] += lines
            continue
        seen_keys.add(key)
        rows.append({'key': key or name, 'names': [name], 'lines': lines, 'sample': sample,
                     'voice': entry['voice'] if entry else None, 'source': entry.get('source') if entry else None,
                     'gender': entry.get('gender') if entry else None, 'age': entry.get('age') if entry else None})
    return {'narrator': cast.narrator, 'dialogue': cast.dialogue, 'characters': rows,
            'saved': cast_file(job_dir).exists(), 'annotated': ae.sidecar_path(job_dir).exists()}


def save(job_dir, narrator=None, dialogue=None, voices=None):
    """voices: {character key: preset, or None to let the next run pick one}. Hand-set voices
    are kept as source 'user'."""
    path = cast_file(job_dir)
    data = tts_qwen.load_cast(path).to_json()
    if narrator is not None:
        data['narrator'] = tts_qwen.check_voice(narrator, allow_narrator=False)
    if dialogue is not None:
        data['dialogue'] = tts_qwen.check_voice(dialogue)
    for key, voice in (voices or {}).items():
        key = str(key).strip()
        if not key:
            continue
        if voice is None:
            data['speakers'].pop(key, None)
            continue
        old = data['speakers'].get(key) or {}
        data['speakers'][key] = dict(old, voice=tts_qwen.check_voice(voice), source='user')
    tts_qwen.save_cast(path, tts_qwen.Cast(data))
    return view(job_dir)


def suggest(job_dir, llm, redo_auto=False):
    """Give voices to annotated speakers without one, using the LLM for gender, age and aliases.
    redo_auto: first drop the voices earlier runs picked automatically (hand-set ones stay)."""
    path = cast_file(job_dir)
    data = tts_qwen.load_cast(path).to_json()
    if redo_auto:
        data['speakers'] = {k: v for k, v in data['speakers'].items() if v.get('source') == 'user'}
    llm.check()
    cast = tts_qwen.suggest_cast(tts_qwen.Cast(data), _speakers(job_dir), llm)
    tts_qwen.save_cast(path, cast)
    return view(job_dir)
