"""User edits to a book's section text.

The uploaded book.epub is never modified. Edits are per-paragraph overrides stored in
<job>/edits.json:

    {"chapters": {"<chapter index>": {"name": "<file name>",
                                      "blocks": {"<block index>": "<new text>"}}}}

where a paragraph is a block element as found by readalong.find_block_elements (the same
units the read-along and emotion features speak). Before a run, build_edited_epub() writes a
copy with those blocks' contents replaced, and every pipeline (plain, read-along, emotion)
runs from that copy unchanged. An empty override removes the paragraph from the narration.
Edited paragraphs become plain text, losing inline formatting such as italics or links.
"""
import json
import os
import zipfile
from pathlib import Path

from audiblez import readalong as ra, segmenter as seg

MAX_PARAGRAPH_CHARS = 20000


def edits_path(job_dir):
    return Path(job_dir) / 'edits.json'


def load_edits(job_dir):
    path = edits_path(job_dir)
    if not path.exists():
        return {'chapters': {}}
    return json.loads(path.read_text(encoding='utf-8'))


def save_edits(job_dir, data):
    data['chapters'] = {k: v for k, v in data['chapters'].items() if v.get('blocks')}
    path = edits_path(job_dir)
    if not data['chapters']:
        path.unlink(missing_ok=True)
        return
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
    os.replace(tmp, path)


def chapter_edits(job_dir, chapter_index):
    return load_edits(job_dir)['chapters'].get(str(chapter_index), {}).get('blocks', {})


def original_paragraphs(epub_path, file_name):
    """The section's paragraphs in the original book, as display text (whitespace collapsed)."""
    zip_path = ra.chapter_zip_path(epub_path, file_name)
    _, blocks = ra.extract_blocks(ra.read_zip_member(epub_path, zip_path))
    return [seg.clean(b.text) for b in blocks]


def normalize_override(text):
    """What gets stored for an edited paragraph: whitespace collapsed, like the display text."""
    return seg.clean(text or '')


def build_edited_epub(src, dst, edits):
    """Write src with the overrides applied to dst. Returns dst, or src when there are no edits."""
    chapters = {k: v for k, v in (edits or {}).get('chapters', {}).items() if v.get('blocks')}
    if not chapters:
        return Path(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    replaced = {}
    for ch in chapters.values():
        zip_path = ra.chapter_zip_path(src, ch['name'])
        replaced[zip_path] = chapter_xhtml(src, ch['name'], ch['blocks'])
    tmp = dst.with_suffix('.tmp')
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(tmp, 'w') as zout:
        zout.writestr(zipfile.ZipInfo('mimetype'), b'application/epub+zip', compress_type=zipfile.ZIP_STORED)
        for info in zin.infolist():
            if info.filename == 'mimetype':
                continue
            zout.writestr(info, replaced.get(info.filename, zin.read(info.filename)), compress_type=info.compress_type)
    os.replace(tmp, dst)
    return dst


def chapter_xhtml(epub_path, file_name, overrides):
    """One section's XHTML with the overrides ({block index: text}) applied, as bytes."""
    zip_path = ra.chapter_zip_path(epub_path, file_name)
    raw = ra.read_zip_member(epub_path, zip_path)
    if not overrides:
        return raw
    root, blocks = ra.extract_blocks(raw)
    for b, text in overrides.items():
        b = int(b)
        if not 0 <= b < len(blocks):
            continue
        el = blocks[b].element
        for child in list(el):
            el.remove(child)
        el.text = text
    return ra.etree.tostring(root.getroottree(), encoding='utf-8', xml_declaration=True)


def stale_outputs(out_dir, file_name):
    """Generated per-chapter files for a section (wav, timing, fingerprint) that edits make stale."""
    safe = file_name.replace(' ', '_').replace('/', '_').replace('\\', '_')
    return [p for p in Path(out_dir).glob(f'*_chapter_*_{safe}.*') if p.is_file()]
