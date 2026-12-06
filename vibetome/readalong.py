"""Read-along EPUB generation (EPUB 3 Media Overlays).

VibeTome synthesizes the audio from the book's own text, so the timing of every sentence
(and, for English voices, every word) is known exactly. No forced alignment is needed.

Flow:
  1. extract_blocks() finds the paragraph-like elements of a chapter's XHTML. The same
     deterministic extraction runs at synthesis time and again when the EPUB is built.
  2. synthesize_chapter() speaks each block sentence by sentence and records timings as
     character ranges in the block's text, saved next to the chapter wav as JSON.
  3. build_epub() copies the original EPUB byte for byte, rewriting only the narrated XHTML
     files (sentence/word <span id>s, or ids on paragraphs) and the OPF. It adds one AAC
     audio file and one SMIL file per chapter, plus a small highlight stylesheet.
"""
import hashlib
import html.entities
import json
import posixpath
import re
import subprocess
import tempfile
import time
import zipfile
from copy import deepcopy
from pathlib import Path
from urllib.parse import unquote, quote

from lxml import etree

SAMPLE_RATE = 24000
GRANULARITIES = ('word', 'sentence', 'paragraph')

XHTML_NS = 'http://www.w3.org/1999/xhtml'
OPF_NS = 'http://www.idpf.org/2007/opf'
OPS_NS = 'http://www.idpf.org/2007/ops'
SMIL_NS = 'http://www.w3.org/ns/SMIL'
CONTAINER_NS = 'urn:oasis:names:tc:opendocument:xmlns:container'
NCX_NS = 'http://www.daisy.org/z3986/2005/ncx/'

ACTIVE_CLASS = '-epub-media-overlay-active'
ASSET_DIR = 'vibetome'  # folder (next to the OPF) for the added audio/SMIL/CSS files

BLOCK_TAGS = {'p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'li', 'blockquote', 'dd', 'dt', 'figcaption',
              'td', 'th', 'pre', 'caption', 'address', 'section', 'article', 'aside', 'header', 'footer', 'main',
              'nav', 'figure', 'table', 'ul', 'ol', 'dl'}
# Elements whose text is never spoken. They are kept as opaque "atoms" when markup is rebuilt.
SKIP_TAGS = {'script', 'style', 'rt', 'rp', 'svg', 'math', 'noscript', 'head', 'title', 'template'}
ZERO_WIDTH = {'­', '​', '‌', '‍', '⁠', '﻿'}


# ---------------------------------------------------------------------------
# XHTML parsing and block extraction
# ---------------------------------------------------------------------------

def _localname(el):
    return etree.QName(el).localname if isinstance(el.tag, str) else None


_XML_ENTITIES = {b'amp', b'lt', b'gt', b'quot', b'apos'}


def _fix_entities(data: bytes) -> bytes:
    """XHTML content documents often use HTML named entities (&nbsp;) that an XML parser
    without the DTD would silently drop. Turn them into numeric references first."""

    def repl(m):
        name = m.group(1)
        if name in _XML_ENTITIES:
            return m.group(0)
        cp = html.entities.name2codepoint.get(name.decode('ascii'))
        return b'&#%d;' % cp if cp else m.group(0)

    return re.sub(rb'&([A-Za-z][A-Za-z0-9]*);', repl, data)


def parse_xhtml(data: bytes):
    parser = etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True)
    root = etree.fromstring(_fix_entities(data), parser)
    if root is None:
        raise ValueError('Could not parse XHTML')
    return root


def _has_spoken_text(el):
    if not isinstance(el.tag, str) or _localname(el) in SKIP_TAGS:
        return False
    if el.text and el.text.strip():
        return True
    for child in el:
        if _has_spoken_text(child):
            return True
        if child.tail and child.tail.strip():
            return True
    return False


def _contains_block(el):
    for d in el.iterdescendants():
        if isinstance(d.tag, str) and _localname(d) in BLOCK_TAGS:
            return True
    return False


def find_block_elements(root):
    """Innermost block-level elements that contain spoken text, in document order."""
    body = next(root.iter('{*}body', 'body'), None)
    if body is None:
        return []
    blocks = []

    def visit(el):
        for child in el:
            ln = _localname(child)
            if ln is None or ln in SKIP_TAGS:
                continue
            if ln in BLOCK_TAGS and not _contains_block(child):
                if _has_spoken_text(child):
                    blocks.append(child)
            else:
                visit(child)

    visit(body)
    return blocks


def _flatten(block):
    """Flatten a block into ('text', str, ancestors) and ('atom', element, ancestors) items.
    `ancestors` is the tuple of inline elements between the block and the item."""
    items = []

    def walk(el, anc):
        if el.text:
            items.append(('text', el.text, anc))
        for child in el:
            if isinstance(child.tag, str) and _localname(child) not in SKIP_TAGS and _has_spoken_text(child):
                walk(child, anc + (child,))
            else:
                items.append(('atom', child, anc))
            if child.tail:
                items.append(('text', child.tail, anc))

    walk(block, ())
    return items


def block_text(block):
    return ''.join(p for kind, p, _ in _flatten(block) if kind == 'text')


class Block:
    def __init__(self, element, text):
        self.element = element
        self.text = text


def extract_blocks(xhtml_bytes):
    """Returns (root, [Block]) for a chapter document."""
    root = parse_xhtml(xhtml_bytes)
    return root, [Block(el, block_text(el)) for el in find_block_elements(root)]


def blocks_digest(blocks):
    h = hashlib.sha1()
    for b in blocks:
        h.update(b.text.encode('utf-8'))
        h.update(b'\x00')
    return h.hexdigest()


def blocks_tts_text(blocks):
    """Plain text for stats / chapter-length checks, roughly what will be spoken."""
    return '\n'.join(' '.join(b.text.split()) for b in blocks)


# ---------------------------------------------------------------------------
# Wrapping character ranges of a block in <span id> elements
# ---------------------------------------------------------------------------

def wrap_ranges(block, ranges):
    """Wrap each (start, end, id) character range of the block's text in a <span id>.

    Ranges must be sorted and non-overlapping. Inline formatting that a range cuts through
    (e.g. a sentence that ends inside <em>) is split into two copies of that element, so
    rendering is unchanged. Only the first copy keeps the element's id attribute."""
    if not ranges:
        return
    items = _flatten(block)
    cuts = sorted({b for s, e, _ in ranges for b in (s, e)})

    pieces = []  # (kind, payload, ancestors, position)
    pos = 0
    for kind, payload, anc in items:
        if kind == 'text':
            start, end = pos, pos + len(payload)
            prev = start
            for c in [c for c in cuts if start < c < end] + [end]:
                if c > prev:
                    pieces.append(('text', payload[prev - start:c - start], anc, prev))
                prev = c
            pos = end
        else:
            pieces.append((kind, payload, anc, pos))

    def range_of(piece):
        kind, payload, _, p = piece
        for i, (s, e, _) in enumerate(ranges):
            if kind == 'text' and s <= p < e:
                return i
            if kind == 'atom' and s < p < e:
                return i
        return None

    span_tag = f'{{{etree.QName(block).namespace}}}span' if etree.QName(block).namespace else 'span'
    clone_count = {}

    # Detach the original content (tails belong to their elements, so they go too).
    for child in list(block):
        block.remove(child)
    block.text = None

    def append_text(target, text):
        if len(target):
            last = target[-1]
            last.tail = (last.tail or '') + text
        else:
            target.text = (target.text or '') + text

    group_idx = object()  # sentinel so the first piece always opens a group
    group_el, stack = block, []
    for piece in pieces:
        idx = range_of(piece)
        if idx != group_idx:
            group_idx = idx
            stack = []
            if idx is None:
                group_el = block
            else:
                group_el = etree.SubElement(block, span_tag)
                group_el.set('id', ranges[idx][2])
        kind, payload, anc, _ = piece
        k = 0
        while k < len(stack) and k < len(anc) and stack[k][0] is anc[k]:
            k += 1
        del stack[k:]
        for a in anc[k:]:
            parent = stack[-1][1] if stack else group_el
            attrib = dict(a.attrib)
            n = clone_count.get(id(a), 0)
            clone_count[id(a)] = n + 1
            if n > 0:
                attrib.pop('id', None)
            clone = etree.SubElement(parent, a.tag, attrib)
            stack.append((a, clone))
        target = stack[-1][1] if stack else group_el
        if kind == 'text':
            append_text(target, payload)
        else:
            atom = deepcopy(payload)
            atom.tail = None
            target.append(atom)


# ---------------------------------------------------------------------------
# Synthesis with timings
# ---------------------------------------------------------------------------

_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load('xx_ent_wiki_sm')
        _nlp.add_pipe('sentencizer')
    return _nlp


def _normalize(raw):
    """Collapse whitespace and drop zero-width characters. Returns (text, index_map) where
    index_map[i] is the position in `raw` of normalized character i."""
    out, idx = [], []
    pending_space = False
    for i, ch in enumerate(raw):
        if ch in ZERO_WIDTH:
            continue
        if ch.isspace():
            pending_space = bool(out)
            continue
        if pending_space:
            out.append(' ')
            idx.append(i - 1)
            pending_space = False
        out.append(ch)
        idx.append(i)
    return ''.join(out), idx


def _split_spans(text, max_length):
    """Split text into (start, end) spans of at most max_length, at spaces when possible."""
    spans, start = [], 0
    while len(text) - start > max_length:
        cut = text.rfind(' ', start, start + max_length)
        if cut <= start:
            cut = start + max_length
        spans.append((start, cut))
        start = cut
        while start < len(text) and text[start] == ' ':
            start += 1
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _has_word_chars(s):
    return any(ch.isalnum() for ch in s)


def _find_token(text, token, start, limit):
    """Locate a G2P token in text[start:limit]. Returns (begin, end) or None.
    Tries an exact match first. If that fails, matches on letters/digits only, because the
    G2P sometimes merges words and drops punctuation (e.g. "deliriums’—specifically" becomes
    the single token "deliriums—specifically")."""
    found = text.find(token, start, limit)
    if found >= 0:
        return found, found + len(token)
    key = ''.join(ch for ch in token if ch.isalnum())
    if not key:
        return None
    positions = [i for i in range(start, min(limit, len(text))) if text[i].isalnum()]
    letters = ''.join(text[i] for i in positions)
    k = letters.find(key)
    if k < 0:
        return None
    return positions[k], positions[k + len(key) - 1] + 1


def synthesize_chapter(pipeline, blocks, voice, speed, intro_text=None, on_progress=None, max_sentences=None):
    """Speak the blocks sentence by sentence. Returns (audio_segments, timing)."""
    nlp = _get_nlp()
    audio, t = [], 0  # t counts samples
    if intro_text:
        for r in pipeline(intro_text, voice=voice, speed=speed, split_pattern=r'\n\n\n'):
            if r.audio is not None:
                audio.append(r.audio)
                t += len(r.audio)
    intro_end = t / SAMPLE_RATE
    sentences = []
    count = 0
    english = voice[0] in 'ab'
    for bi, block in enumerate(blocks):
        sents = list(nlp(block.text).sents)
        for si, sent in enumerate(sents):
            if max_sentences and count >= max_sentences:
                break
            raw = block.text[sent.start_char:sent.end_char]
            norm, idx_map = _normalize(raw)
            if not _has_word_chars(norm):
                continue
            count += 1
            # Kokoro truncates long non-English sentences, so split them like core does.
            spans = [(0, len(norm))] if english else _split_spans(norm, 400)
            for (a, b) in spans:
                piece = norm[a:b]
                tts_text = piece
                if si == len(sents) - 1 and b == len(norm) and piece[-1].isalnum():
                    tts_text += '.'  # pause at the end of headings and other unpunctuated blocks
                t0 = t
                words, cursor = [], a
                for r in pipeline(tts_text, voice=voice, speed=speed, split_pattern=r'\n\n\n'):
                    if r.audio is None:
                        continue
                    for tok in (r.tokens or []):
                        if tok.start_ts is None or tok.end_ts is None or not _has_word_chars(tok.text):
                            continue
                        hit = _find_token(norm, tok.text, cursor, min(b, cursor + len(tok.text) + 40))
                        if hit is None:
                            continue
                        found, cursor = hit
                        words.append([sent.start_char + idx_map[found],
                                      sent.start_char + idx_map[cursor - 1] + 1,
                                      round((t + tok.start_ts * SAMPLE_RATE) / SAMPLE_RATE, 3),
                                      round((t + tok.end_ts * SAMPLE_RATE) / SAMPLE_RATE, 3)])
                    audio.append(r.audio)
                    t += len(r.audio)
                if t > t0:
                    sentences.append({
                        'b': bi,
                        's': sent.start_char + idx_map[a],
                        'e': sent.start_char + idx_map[b - 1] + 1,
                        't0': round(t0 / SAMPLE_RATE, 3),
                        't1': round(t / SAMPLE_RATE, 3),
                        'w': words,
                    })
                if on_progress:
                    on_progress(len(piece))
        if max_sentences and count >= max_sentences:
            break
    timing = {
        'version': 1,
        'digest': blocks_digest(blocks),
        'intro_end': round(intro_end, 3),
        'duration': round(t / SAMPLE_RATE, 3),
        'sentences': sentences,
    }
    return audio, timing


# ---------------------------------------------------------------------------
# EPUB assembly
# ---------------------------------------------------------------------------

def opf_path(zf):
    container = etree.fromstring(zf.read('META-INF/container.xml'))
    rootfile = container.find(f'.//{{{CONTAINER_NS}}}rootfile')
    return rootfile.get('full-path')


def zip_path_for(opf, href):
    return posixpath.normpath(posixpath.join(posixpath.dirname(opf), unquote(href.split('#')[0])))


def chapter_zip_path(epub_path, item_file_name):
    with zipfile.ZipFile(epub_path) as zf:
        return zip_path_for(opf_path(zf), item_file_name)


def read_zip_member(epub_path, name):
    with zipfile.ZipFile(epub_path) as zf:
        return zf.read(name)


def _rel(from_file, to_file):
    return posixpath.relpath(to_file, posixpath.dirname(from_file) or '.')


def _clock(seconds):
    ms = int(round(seconds * 1000))
    h, rem = divmod(ms, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f'{h}:{m:02d}:{s:02d}.{ms:03d}'


def _units(timing, blocks, granularity):
    """Highlight units as (block_index, (start, end) or None, t0), in playback order."""
    units = []
    if granularity == 'paragraph':
        seen = {}
        for s in timing['sentences']:
            if s['b'] not in seen:
                seen[s['b']] = len(units)
                units.append((s['b'], None, s['t0']))
        return units
    for s in timing['sentences']:
        words = s['w'] if granularity == 'word' else []
        if words:
            # The first word starts where the sentence starts, so any leading silence or
            # punctuation is covered.
            for i, (ws, we, wt0, _) in enumerate(words):
                units.append((s['b'], (ws, we), s['t0'] if i == 0 else wt0))
        else:
            units.append((s['b'], (s['s'], s['e']), s['t0']))
    return units


def _clips(units, duration):
    """Contiguous clips: each unit plays until the next one begins. EPUB readers only play
    the listed clips, so gaps would be skipped. Units that end up empty are dropped."""
    clips = []
    for i, (b, rng, t0) in enumerate(units):
        end = units[i + 1][2] if i + 1 < len(units) else duration
        if clips and t0 < clips[-1][3]:
            t0 = clips[-1][3]
        if end - t0 < 0.001:
            continue
        clips.append([b, rng, t0, end])
    if clips:
        clips[-1][3] = max(clips[-1][3], duration)
    return clips


# AAC bitrates for the audio inside a read-along EPUB. The voice is 24 kHz mono speech, so 48k sounds
# close to 64k at three quarters of the size, and 32k is fine for narration at half.
AUDIO_BITRATES = ('32k', '48k', '64k')
DEFAULT_AUDIO_BITRATE = '48k'


def _encode_m4a(wav_path, out_path, bitrate=DEFAULT_AUDIO_BITRATE):
    if bitrate not in AUDIO_BITRATES:
        raise ValueError(f'audio bitrate must be one of {AUDIO_BITRATES}')
    proc = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(wav_path), '-c:a', 'aac', '-b:a', bitrate,
                           '-movflags', '+faststart', str(out_path)])
    if proc.returncode != 0:
        raise RuntimeError(f'ffmpeg failed to encode {wav_path}')


def _make_nav(opf_root, opf, zf, nav_path):
    """Minimal EPUB 3 navigation document for EPUB 2 sources, built from the NCX if present."""
    manifest = opf_root.find(f'{{{OPF_NS}}}manifest')
    ncx_item = next((i for i in manifest if i.get('media-type') == 'application/x-dtbncx+xml'), None)
    entries = []
    if ncx_item is not None:
        ncx_path = zip_path_for(opf, ncx_item.get('href'))
        try:
            ncx = etree.fromstring(zf.read(ncx_path))

            def walk(np):
                out = []
                for point in np.findall(f'{{{NCX_NS}}}navPoint'):
                    label = ''.join(point.find(f'{{{NCX_NS}}}navLabel').itertext()).strip()
                    src = point.find(f'{{{NCX_NS}}}content').get('src')
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(ncx_path), unquote(src.split('#')[0])))
                    frag = '#' + src.split('#', 1)[1] if '#' in src else ''
                    out.append((label, quote(_rel(nav_path, target)) + frag, walk(point)))
                return out

            entries = walk(ncx.find(f'{{{NCX_NS}}}navMap'))
        except Exception:
            entries = []
    if not entries:
        idmap = {i.get('id'): i for i in manifest}
        spine = opf_root.find(f'{{{OPF_NS}}}spine')
        for n, ref in enumerate(spine, 1):
            item = idmap.get(ref.get('idref'))
            if item is not None:
                entries.append((f'Section {n}', quote(_rel(nav_path, zip_path_for(opf, item.get('href')))), []))

    def ol(es):
        lis = ''.join(f'<li><a href="{html.escape(h)}">{html.escape(l or "Untitled")}</a>{ol(c) if c else ""}</li>'
                      for l, h, c in es)
        return f'<ol>{lis}</ol>'

    return ('<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
            f'<html xmlns="{XHTML_NS}" xmlns:epub="{OPS_NS}"><head><title>Contents</title></head>'
            f'<body><nav epub:type="toc" id="toc"><h1>Contents</h1>{ol(entries)}</nav></body></html>').encode('utf-8')


def build_epub(epub_path, chapters, out_path, granularity='word', log=print, on_progress=None,
               audio_bitrate=DEFAULT_AUDIO_BITRATE):
    """Write a read-along copy of epub_path. on_progress(done, total) is called per chapter.

    chapters: list of (zip_path, wav_path, timing_dict) in reading order.
    Returns the number of narrated chapters written."""
    if granularity not in GRANULARITIES:
        raise ValueError(f'granularity must be one of {GRANULARITIES}')
    out_path = Path(out_path)
    with zipfile.ZipFile(epub_path) as zf, tempfile.TemporaryDirectory() as tmp:
        opf = opf_path(zf)
        opf_dir = posixpath.dirname(opf)
        opf_root = etree.fromstring(zf.read(opf), etree.XMLParser(remove_blank_text=False))
        manifest = opf_root.find(f'{{{OPF_NS}}}manifest')
        metadata = opf_root.find(f'{{{OPF_NS}}}metadata')
        items_by_path = {zip_path_for(opf, i.get('href')): i for i in manifest.findall(f'{{{OPF_NS}}}item')}
        asset_dir = posixpath.join(opf_dir, ASSET_DIR) if opf_dir else ASSET_DIR
        css_path = f'{asset_dir}/readalong.css'

        replaced = {}  # zip path -> bytes
        added = []  # (zip path, bytes or file path, compress)
        total = 0.0
        narrated = 0
        for n, (xhtml_path, wav_path, timing) in enumerate(chapters, 1):
            if on_progress:
                on_progress(n - 1, len(chapters))
            item = items_by_path.get(xhtml_path)
            if item is None:
                log(f'Read-along: {xhtml_path} is not in the manifest, skipping')
                continue
            root, blocks = extract_blocks(zf.read(xhtml_path))
            if timing.get('digest') != blocks_digest(blocks):
                log(f'Read-along: text of {xhtml_path} changed since synthesis, skipping')
                continue
            units = _units(timing, blocks, granularity)
            clips = _clips(units, timing['duration'])
            if not clips:
                continue

            existing_ids = set(root.xpath('//@id'))
            ids = {}
            ranges_by_block = {}
            for k, (b, rng, _, _) in enumerate(clips):
                if rng is None:
                    el = blocks[b].element
                    if not el.get('id'):
                        new_id = f'abz{n}-p{k}'
                        while new_id in existing_ids:
                            new_id += 'x'
                        el.set('id', new_id)
                    ids[k] = el.get('id')
                else:
                    new_id = f'abz{n}-{k}'
                    while new_id in existing_ids:
                        new_id += 'x'
                    ids[k] = new_id
                    ranges_by_block.setdefault(b, []).append((rng[0], rng[1], new_id))
            for b, ranges in ranges_by_block.items():
                wrap_ranges(blocks[b].element, sorted(ranges))

            head = next(root.iter('{*}head', 'head'), None)
            if head is not None:
                ns = etree.QName(head).namespace
                link = etree.SubElement(head, f'{{{ns}}}link' if ns else 'link')
                link.set('rel', 'stylesheet')
                link.set('type', 'text/css')
                link.set('href', quote(_rel(xhtml_path, css_path)))
            replaced[xhtml_path] = etree.tostring(root.getroottree(), encoding='utf-8', xml_declaration=True)

            audio_path = f'{asset_dir}/chapter_{n:03d}.m4a'
            smil_path = f'{asset_dir}/chapter_{n:03d}.smil'
            m4a_tmp = Path(tmp) / f'chapter_{n:03d}.m4a'
            _encode_m4a(wav_path, m4a_tmp, audio_bitrate)
            added.append((audio_path, m4a_tmp, zipfile.ZIP_STORED))

            text_ref = quote(_rel(smil_path, xhtml_path))
            audio_ref = quote(_rel(smil_path, audio_path))
            pars = ''.join(
                f'<par id="par{k}"><text src="{text_ref}#{ids[k]}"/>'
                f'<audio src="{audio_ref}" clipBegin="{c[2]:.3f}s" clipEnd="{c[3]:.3f}s"/></par>\n'
                for k, c in enumerate(clips))
            smil = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
                    f'<smil xmlns="{SMIL_NS}" xmlns:epub="{OPS_NS}" version="3.0">\n<body>\n'
                    f'<seq id="seq1" epub:textref="{text_ref}">\n{pars}</seq>\n</body>\n</smil>\n')
            added.append((smil_path, smil.encode('utf-8'), zipfile.ZIP_DEFLATED))

            smil_id, audio_id = f'abz-smil-{n}', f'abz-audio-{n}'
            etree.SubElement(manifest, f'{{{OPF_NS}}}item', id=smil_id, href=quote(_rel(opf, smil_path)),
                             **{'media-type': 'application/smil+xml'})
            etree.SubElement(manifest, f'{{{OPF_NS}}}item', id=audio_id, href=quote(_rel(opf, audio_path)),
                             **{'media-type': 'audio/mp4'})
            item.set('media-overlay', smil_id)
            duration = clips[-1][3] - clips[0][2]
            meta = etree.SubElement(metadata, f'{{{OPF_NS}}}meta', property='media:duration', refines=f'#{smil_id}')
            meta.text = _clock(duration)
            total += duration
            narrated += 1

        if not narrated:
            raise RuntimeError('No chapters could be prepared for the read-along EPUB')

        for meta in metadata.findall(f'{{{OPF_NS}}}meta'):
            if meta.get('property') in ('media:active-class',) or (
                    meta.get('property') == 'media:duration' and not meta.get('refines')):
                metadata.remove(meta)
        etree.SubElement(metadata, f'{{{OPF_NS}}}meta', property='media:duration').text = _clock(total)
        etree.SubElement(metadata, f'{{{OPF_NS}}}meta', property='media:active-class').text = ACTIVE_CLASS
        added.append((css_path, (f'.{ACTIVE_CLASS} {{ background-color: rgba(255, 213, 79, 0.55); '
                                 f'border-radius: 2px; }}\n').encode('utf-8'), zipfile.ZIP_DEFLATED))
        etree.SubElement(manifest, f'{{{OPF_NS}}}item', id='abz-css', href=quote(_rel(opf, css_path)),
                         **{'media-type': 'text/css'})

        # Media overlays need EPUB 3. Upgrade EPUB 2 packages minimally.
        if not (opf_root.get('version') or '').startswith('3'):
            opf_root.set('version', '3.0')
            nav_path = f'{asset_dir}/nav.xhtml'
            added.append((nav_path, _make_nav(opf_root, opf, zf, nav_path), zipfile.ZIP_DEFLATED))
            etree.SubElement(manifest, f'{{{OPF_NS}}}item', id='abz-nav', href=quote(_rel(opf, nav_path)),
                             properties='nav', **{'media-type': 'application/xhtml+xml'})
        if not any(m.get('property') == 'dcterms:modified' for m in metadata.findall(f'{{{OPF_NS}}}meta')):
            etree.SubElement(metadata, f'{{{OPF_NS}}}meta', property='dcterms:modified').text = \
                time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        replaced[opf] = etree.tostring(opf_root.getroottree(), encoding='utf-8', xml_declaration=True)

        tmp_out = out_path.with_suffix('.tmp')
        with zipfile.ZipFile(tmp_out, 'w') as zout:
            zout.writestr(zipfile.ZipInfo('mimetype'), b'application/epub+zip', compress_type=zipfile.ZIP_STORED)
            added_names = {a[0] for a in added}
            for info in zf.infolist():
                if info.filename == 'mimetype' or info.filename in added_names:
                    continue
                data = replaced.get(info.filename)
                if data is None:
                    data = zf.read(info.filename)
                zout.writestr(info, data, compress_type=info.compress_type)
            for name, data, compress in added:
                if isinstance(data, Path):
                    zout.write(data, name, compress_type=compress)
                else:
                    zout.writestr(name, data, compress_type=compress)
        tmp_out.replace(out_path)
    log(f'Read-along EPUB written to {out_path} ({narrated} narrated chapters, {granularity} highlighting)')
    return narrated


def save_timing(path, timing):
    Path(path).write_text(json.dumps(timing, separators=(',', ':')), encoding='utf-8')


def load_timing(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))
