"""Audiobook chapters from the EPUB's table of contents.

A spine section is not always a chapter: some books put a "Chapter One" title page in a section of its
own and the text in the next (untitled) one, others put a whole Part with several chapters in one
section, with the table of contents pointing at anchors inside it. So the m4b's chapters follow the
table of contents instead of the sections:

- a TOC entry starts a chapter, at its anchor's paragraph (or at the start of its section);
- a section the TOC doesn't mention continues the chapter before it (one is titled from its first
  line only when nothing came before it, or when the book has no TOC at all);
- a chapter shorter than MIN_SECONDS (a part title page, a dedication) is joined to the next one,
  titles combined ("Part One – Chapter 1").

Where in a section's audio a paragraph starts comes from the chapter's timings (read-along timing
or the .marks.json written next to the wav); without them it is estimated from the text length.
"""
import json
import posixpath
import urllib.parse
from pathlib import Path

MIN_SECONDS = 15
MAX_TITLE = 120


def _norm(href):
    path, _, anchor = (href or '').partition('#')
    return posixpath.normpath(urllib.parse.unquote(path)) if path else '', urllib.parse.unquote(anchor) or None


def toc_entries(book):
    """The table of contents flattened in reading order: [(title, file name, anchor or None)].
    File names are relative to the OPF, like ebooklib's item.get_name()."""
    out = []

    def walk(items):
        for it in items:
            if isinstance(it, tuple):  # (Section, children)
                sec, kids = it
                if getattr(sec, 'href', None) and (sec.title or '').strip():
                    out.append((' '.join(sec.title.split()), *_norm(sec.href)))
                walk(kids)
            elif getattr(it, 'href', None) and (getattr(it, 'title', None) or '').strip():
                out.append((' '.join(it.title.split()), *_norm(it.href)))
    walk(getattr(book, 'toc', None) or [])
    return out


def section_entries(entries, file_name):
    """[(title, anchor or None)] of the TOC entries pointing into one section, in TOC order."""
    name = posixpath.normpath(file_name)
    return [(t, a) for t, f, a in entries if f == name]


def anchor_block(root, blocks, anchor):
    """Index of the read-along block an anchor id points at: the block containing the element, or
    the first block after it. None when the id isn't there; 0 for the section start."""
    if not anchor:
        return 0
    target = next((el for el in root.iter() if el.get('id') == anchor), None)
    if target is None:
        return None
    index = {id(b): i for i, b in enumerate(blocks)}
    el = target
    while el is not None:  # the anchor is (inside) a block
        if id(el) in index:
            return index[id(el)]
        el = el.getparent()
    order = {id(el): n for n, el in enumerate(root.iter())}
    pos = order[id(target)]
    after = [i for i, b in enumerate(blocks) if order.get(id(b), -1) > pos]
    return after[0] if after else None


def section_marks(xhtml_bytes, entries):
    """[(title, block index)] for a section's TOC entries (entries from section_entries); entries
    whose anchor can't be found start at the section start. Also returns the block texts."""
    from vibetome import readalong as ra
    root, blocks = ra.extract_blocks(xhtml_bytes)
    elements = [b.element for b in blocks]
    marks = []
    for title, anchor in entries:
        b = anchor_block(root, elements, anchor)
        marks.append((title, 0 if b is None else b))
    return marks, [b.text for b in blocks]


def block_times(timing=None, marks=None):
    """{block index: start second} from a read-along timing dict or a marks dict."""
    if marks:
        return {int(b): float(t) for b, t in marks.get('blocks', {}).items()}
    out = {}
    for s in (timing or {}).get('sentences') or []:
        if s['b'] not in out or s['t0'] < out[s['b']]:
            out[s['b']] = s['t0']
    return out


def estimate_time(block, texts, duration, times=None):
    """When block `block` starts, in seconds into the section's audio: from its timings when known,
    else in proportion to the text before it."""
    if block <= 0:
        return 0.0
    if times:
        known = [b for b in times if b >= block]
        if known:
            return times[min(known)]
    total = sum(len(t) for t in texts) or 1
    return duration * sum(len(t) for t in texts[:block]) / total


def save_marks(path, timing):
    """Write the block start times of a chapter (from a timing dict) next to its wav."""
    Path(path).write_text(json.dumps({'version': 1, 'blocks': {str(b): round(t, 3)
                                                                for b, t in block_times(timing).items()}}))


def load_times(wav_path):
    """Block start times recorded for a chapter wav, from its .marks.json or .timing.json."""
    wav = Path(wav_path)
    for suffix, key in (('.marks.json', 'marks'), ('.timing.json', 'timing')):
        p = wav.with_suffix(suffix)
        if p.exists():
            try:
                return block_times(**{key: json.loads(p.read_text(encoding='utf-8'))})
            except (ValueError, KeyError, TypeError):
                pass
    return {}


def chapters(sections, has_toc=True, min_seconds=MIN_SECONDS):
    """sections: in playback order, dicts {'duration': s, 'marks': [(title, seconds into the
    section)], 'fallback': title}. Returns [(start, end, title)] over the joined audio."""
    raw, offset = [], 0.0
    for n, s in enumerate(sections):
        marks = [(title, t, False) for title, t in sorted(s.get('marks') or [], key=lambda m: m[1])]
        if not marks and (not raw or not has_toc):  # a title guessed from the first line: weak
            marks = [(s.get('fallback') or f'Chapter {len(raw) + 1}', 0.0, True)]
        if marks and marks[0][1] > 0 and not raw:
            marks[0] = (marks[0][0], 0.0, marks[0][2])  # the book's first chapter starts at the beginning
        for title, t, weak in marks:
            raw.append([offset + min(max(t, 0.0), s['duration']), title, weak])
        offset += s['duration']
    total = offset
    if not raw:
        return []
    # Several entries at the same time (a Part and its first chapter): one chapter, titles joined.
    # A guessed title gives way to a real one ("Title page" + "Prologue" is "Prologue").
    merged = []
    for start, title, weak in raw:
        if merged and start - merged[-1][0] < min_seconds and start < total:
            prev = merged[-1]
            if prev[2] or weak:
                prev[1], prev[2] = (prev[1], prev[2]) if weak and not prev[2] else (title, weak)
            else:
                prev[1] = _join(prev[1], title)
        else:
            merged.append([start, title, weak])
    out = []
    for i, (start, title, _) in enumerate(merged):
        end = merged[i + 1][0] if i + 1 < len(merged) else total
        out.append([start, end, title])
    if len(out) > 1 and out[-1][1] - out[-1][0] < min_seconds:  # a short last one joins the one before
        end = out.pop()[1]
        out[-1][1] = end
    return [(round(a, 3), round(b, 3), t[:MAX_TITLE]) for a, b, t in out]


def _join(a, b):
    if b.lower() in a.lower():
        return a
    return f'{a} – {b}'

