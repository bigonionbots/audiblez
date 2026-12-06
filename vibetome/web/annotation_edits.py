"""Viewing and editing a section's emotion annotations in the web UI.

The sidecar (<job>/out/book.annotations.json) is keyed by chapter number and segmenter paragraph
index, while the text viewer works in XHTML blocks. A section's current paragraphs (original plus
any text edits) are rebuilt in memory and matched to sidecar entries by text hash, so each block
is reported as:

    ok       annotation matches the current text
    invalid  entry exists but fails validation (e.g. a bad hand edit); neutral is used
    stale    the text was edited since annotation; the next run re-annotates it
    missing  never annotated

Hand edits keep the LLM's version in the entry ('llm_spans' / 'llm_status'), so a paragraph can
always be reverted to it. Edits change the chapter fingerprint, so the next run re-voices it.
"""
import copy
from collections import Counter
from pathlib import Path

from vibetome import annotations as ann, segmenter as seg
from vibetome.web import edits

LONG_PAUSE_MS = 300


def sidecar_path(job_dir):
    return Path(job_dir) / 'out' / 'book.annotations.json'


def chapter_number(chapter):
    return chapter['index'] + 1  # the '#' column, as used by the sidecar


def current_paragraphs(job_dir, chapter):
    overrides = edits.chapter_edits(job_dir, chapter['index'])
    xhtml = edits.chapter_xhtml(Path(job_dir) / 'book.epub', chapter['name'], overrides)
    return seg.paragraphs_from_xhtml(xhtml)


def open_store(job_dir, create=False):
    path = sidecar_path(job_dir)
    if not path.exists() and not create:
        return None
    try:
        return ann.AnnotationStore(path)
    except ann.AnnotationError as e:
        raise ValueError(str(e))


def _paragraph_for_block(paragraphs, block):
    for k, p in enumerate(paragraphs):
        if p.block_index == block:
            return k, p
    raise KeyError(f'Block {block} is not a narrated paragraph')


def _segment_spans(p):
    return [{'type': s.type, 'text': s.text, 'start': s.start, 'end': s.end} for s in p.spans]


def paragraph_view(store, number, p):
    key, entry = store.find_entry(number, p) if store else (None, None)
    if entry is None:
        old = store.entry(number, p.index) if store else None
        state = 'stale' if old else 'missing'
        return {'para': p.index, 'state': state, 'status': None, 'spans': _segment_spans(p),
                'has_llm_original': False, 'flags': ['text edited; not re-annotated yet'] if state == 'stale' else []}
    error = None
    try:
        spans = ann.validate_spans({'spans': entry.get('spans')}, p.spans)
        state = 'ok'
    except ann.AnnotationError as e:
        spans, state, error = ann.fallback_spans(p.spans), 'invalid', str(e)
    flags = []
    if state == 'invalid':
        flags.append(f'invalid annotation ({error}); neutral is used')
    if entry.get('status') == 'fallback':
        flags.append('the LLM failed on this paragraph; neutral was used')
    out = []
    for s, seg_span in zip(spans, p.spans):
        item = dict(s, start=seg_span.start, end=seg_span.end, flags=[], quoted_term=seg_span.quoted_term)
        if s['type'] == 'dialogue' and not s['speaker'] and not s.get('as_narration'):
            item['flags'].append('no speaker')
        out.append(item)
    return {'para': p.index, 'state': state, 'status': entry.get('status'), 'spans': out,
            'has_llm_original': 'llm_spans' in entry, 'flags': flags}


def book_speakers(store, limit=300):
    counts = Counter()
    if store:
        for ch in store.data.get('chapters', {}).values():
            for para in ch.get('paragraphs', {}).values():
                for s in para.get('spans') or []:
                    if isinstance(s, dict) and s.get('type') == 'dialogue' and isinstance(s.get('speaker'), str) \
                            and not s.get('as_narration'):
                        counts[s['speaker']] += 1
    return [name for name, _ in counts.most_common(limit)]


def chapter_view(job_dir, chapter):
    store = open_store(job_dir)
    number = chapter_number(chapter)
    paragraphs = current_paragraphs(job_dir, chapter)
    blocks, counts, review = {}, Counter(), 0
    for p in paragraphs:
        v = paragraph_view(store, number, p)
        blocks[str(p.block_index)] = v
        if v['state'] in ('ok', 'invalid'):
            counts.update(s['emotion'] for s in v['spans'])
        review += bool(v['flags']) + sum(bool(s.get('flags')) for s in v['spans'])
    annotated = any(v['state'] != 'missing' for v in blocks.values())
    return {'available': store is not None, 'annotated': annotated, 'chapter_number': number,
            'emotions': ann.EMOTIONS, 'speakers': book_speakers(store), 'long_pause_ms': LONG_PAUSE_MS,
            'blocks': blocks, 'counts': dict(counts), 'review_count': review}


def update_span(job_dir, chapter, block, span_index, fields):
    """Hand-edit one span. fields may hold emotion, intensity, pause_after_ms, speaker, and
    as_narration (dialogue only: the quotes mark a term inside the narration, not speech)."""
    store = open_store(job_dir)
    if store is None:
        raise ValueError('This book has no annotations yet')
    number = chapter_number(chapter)
    paragraphs = current_paragraphs(job_dir, chapter)
    _, p = _paragraph_for_block(paragraphs, block)
    _, entry = store.find_entry(number, p)
    if entry is None:
        raise ValueError('The text of this paragraph changed since it was annotated. Re-annotate it first.')
    try:
        spans = ann.validate_spans({'spans': entry.get('spans')}, p.spans)
    except ann.AnnotationError:
        spans = ann.fallback_spans(p.spans)  # repairing an invalid hand edit
    if not 0 <= span_index < len(spans):
        raise ValueError(f'Span {span_index} does not exist')
    allowed = {'emotion', 'intensity', 'pause_after_ms', 'speaker', 'as_narration'}
    unknown = set(fields) - allowed
    if unknown:
        raise ValueError(f'Unknown fields: {", ".join(sorted(unknown))}')
    if 'as_narration' in fields and p.spans[span_index].type != 'dialogue':
        raise ValueError('Only quoted text can be marked as narration')
    if fields.get('speaker') and spans[span_index].get('as_narration') and 'as_narration' not in fields:
        fields = dict(fields, as_narration=False)  # naming a speaker makes it speech again
    spans[span_index].update(fields)
    try:
        spans = ann.validate_spans({'spans': spans}, p.spans)
    except ann.AnnotationError as e:
        raise ValueError(str(e))
    llm_spans = entry.get('llm_spans', copy.deepcopy(entry.get('spans')))
    llm_status = entry.get('llm_status', entry.get('status'))
    store.put(number, chapter['name'], p, spans, 'edited')
    new = store.entry(number, p.index)
    new['llm_spans'], new['llm_status'] = llm_spans, llm_status
    store.save()
    return paragraph_view(store, number, p)


def revert_paragraph(job_dir, chapter, block):
    """Restore the LLM's annotation of a hand-edited paragraph."""
    store = open_store(job_dir)
    if store is None:
        raise ValueError('This book has no annotations yet')
    number = chapter_number(chapter)
    _, p = _paragraph_for_block(current_paragraphs(job_dir, chapter), block)
    _, entry = store.find_entry(number, p)
    if entry is None or 'llm_spans' not in entry:
        raise ValueError('There is no LLM annotation to revert to')
    store.put(number, chapter['name'], p, entry['llm_spans'], entry.get('llm_status') or 'ok')
    store.save()
    return paragraph_view(store, number, p)


def reannotate_paragraph(job_dir, chapter, block, engine):
    """Ask the LLM again for one paragraph (with its neighbours as context)."""
    store = open_store(job_dir, create=True)
    number = chapter_number(chapter)
    paragraphs = current_paragraphs(job_dir, chapter)
    k, p = _paragraph_for_block(paragraphs, block)
    if not p.spans:
        raise ValueError('Nothing to annotate in this paragraph')
    engine.check()
    prev_text = paragraphs[k - 1].text if k > 0 else None
    next_text = paragraphs[k + 1].text if k + 1 < len(paragraphs) else None
    spans, status = ann.annotate_paragraph(engine, p, prev_text, next_text, log=lambda *_: None)
    store.put(number, chapter['name'], p, spans, status)
    store.save(engine.describe())
    return paragraph_view(store, number, p)
