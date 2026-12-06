"""Split chapter text into paragraphs, and paragraphs into narration / dialogue spans.

Pure text processing: no TTS and no LLM. Punctuation (quotes, em-dashes, ellipses, ?!) is
kept exactly as written. Only whitespace is collapsed and zero-width characters removed.

    paragraphs_from_xhtml(bytes) / paragraphs_from_text(str) -> [Paragraph]
    split_spans(text) -> [Span]

A quoted term inside a sentence (The “treatments” were…, the number “13”, a “Z”-shaped
serpent) is not speech. Its span stays a separate 'dialogue' span, so cached annotations keep
lining up, but it is marked quoted_term=True. annotations.py then treats it as narration and
merges it into the narration around it before synthesis.

A Paragraph with scene_break_before=True follows a scene break: a line of symbols such as
"***", "* * *" or "⁂", an <hr/>, an empty <p>, an image-only block such as an ornament
(XHTML), or two or more blank lines (text).
"""
import re
from dataclasses import dataclass, field

ZERO_WIDTH = dict.fromkeys(map(ord, '­​‌‍⁠﻿'))
SCENE_BREAK_RE = re.compile(r'^[\s*#~•·⁂†‡§◆◇○●■□_=\-–—]+$')

IMAGE_TAGS = {'img', 'svg', 'image'}
# Closing quotes that can't also open a quote; one appearing before any opening quote ends a
# speech carried over from the previous paragraph.
UNAMBIGUOUS_CLOSERS = '”」』'

# opening quote -> acceptable closing quotes
DOUBLE_QUOTES = {
    '“': '”',
    '"': '"',
    '«': '»',
    '»': '«',   # Danish/German style »...«
    '„': '“”',  # German „...“ and Polish „...”
    '「': '」',
    '『': '』',
}


# A quoted run ending in one of these is speech ("Yes," / "Stop!"); a quoted term doesn't.
SPEECH_END = '.,!?…—–;:'
QUOTE_CHARS = ''.join(DOUBLE_QUOTES) + ''.join(DOUBLE_QUOTES.values()) + '‘’\''
MAX_TERM_WORDS = 8


@dataclass
class Span:
    type: str  # 'narration' | 'dialogue'
    text: str
    start: int  # offsets into Paragraph.text
    end: int
    quoted_term: bool = False  # dialogue-shaped, but a term quoted inside narration


def is_quoted_term(text, start, end):
    """Whether the quoted run text[start:end] is a term quoted inside a sentence rather than
    speech: it is closed, short, has no speech-ending punctuation inside, and sits mid-sentence
    (a word or comma right before it, or a word or hyphen right after: “Z”-shaped)."""
    quoted = text[start:end]
    if len(quoted) < 2 or quoted[-1] not in QUOTE_CHARS:
        return False  # unclosed: a multi-paragraph speech
    inner = quoted.strip(QUOTE_CHARS + ' ')
    if not inner or inner[-1] in SPEECH_END or len(inner.split()) > MAX_TERM_WORDS:
        return False
    before = text[:start].rstrip()
    after = text[end:end + 1]
    return bool(before) and (before[-1].isalnum() or before[-1] == ',') or after.isalnum() or after in '-–'


@dataclass
class Paragraph:
    index: int
    text: str
    scene_break_before: bool = False
    spans: list = field(default_factory=list)
    # XHTML only, for read-along timings: index into readalong.find_block_elements(), and
    # raw_map[i] = position in that block's raw text of character i of `text`.
    block_index: int = field(default=None, compare=False, repr=False)
    raw_map: list = field(default=None, compare=False, repr=False)


def clean(text):
    """Collapse whitespace runs to a single space and drop zero-width characters."""
    return ' '.join(text.translate(ZERO_WIDTH).split())


def is_scene_break(text):
    t = text.strip()
    return bool(t) and bool(SCENE_BREAK_RE.match(t)) and not any(ch.isalnum() for ch in t)


def _has_words(s):
    return any(ch.isalnum() for ch in s)


def split_spans(text):
    """Split one paragraph into narration and dialogue spans.

    Dialogue is text inside double quotes (“…”, "…", «…», „…“, 「…」). Single curly quotes
    (‘…’) count as dialogue only when the paragraph has no double quotes, the ‘ starts a word,
    and the closing ’ is not followed by a letter, so apostrophes ("don’t") are ignored.
    An unclosed opening quote runs to the end of the paragraph (the multi-paragraph speech
    convention), and a paragraph that starts mid-speech (a closing ” before any opening quote)
    is dialogue up to that ”. Narration pieces without any letters or digits (a lone "—" or ".") are
    merged into the neighbouring span so they are not spoken on their own."""
    pieces = []  # (type, start, end)
    use_single = not any(q in text for q in DOUBLE_QUOTES)
    i, n, last = 0, len(text), 0
    first_close = min((text.find(c) for c in UNAMBIGUOUS_CLOSERS if c in text), default=-1)
    if first_close >= 0 and not any(q in text[:first_close] for q in DOUBLE_QUOTES):
        pieces.append(('dialogue', 0, first_close + 1))  # continuation of the previous paragraph's speech
        i = last = first_close + 1
    while i < n:
        ch = text[i]
        close_at = None
        if ch in DOUBLE_QUOTES:
            closers = DOUBLE_QUOTES[ch]
            j = i + 1
            while j < n and text[j] not in closers:
                j += 1
            close_at = j  # == n when unclosed
        elif ch == '‘' and use_single and (i == 0 or not text[i - 1].isalnum()):
            j = i + 1
            while j < n and not (text[j] == '’' and (j + 1 == n or not text[j + 1].isalpha())):
                j += 1
            if j < n:
                close_at = j
        if close_at is None:
            i += 1
            continue
        if i > last:
            pieces.append(('narration', last, i))
        end = min(close_at + 1, n)
        pieces.append(('dialogue', i, end))
        i = last = end
    if last < n:
        pieces.append(('narration', last, n))

    # Trim whitespace, then fold word-less narration into a neighbour.
    spans = []
    for kind, s, e in pieces:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if s >= e:
            continue
        if kind == 'narration' and not _has_words(text[s:e]):
            if spans:
                spans[-1].end = e
                spans[-1].text = text[spans[-1].start:e]
                continue
            # leading punctuation: attach to the next span once it exists
            spans.append(Span('narration', text[s:e], s, e))
            continue
        if spans and spans[-1].type == 'narration' and not _has_words(spans[-1].text):
            prev = spans.pop()
            s = prev.start
        spans.append(Span(kind, text[s:e], s, e))
    for sp in spans:
        if sp.type == 'dialogue':
            sp.quoted_term = is_quoted_term(text, sp.start, sp.end)
    return spans


def _finish(raw_items):
    """raw_items: sequence of str (paragraph text), None (scene break), or
    (raw_text, block_index) for XHTML blocks."""
    paragraphs, pending_break = [], False
    for item in raw_items:
        block_index = raw_map = None
        if isinstance(item, tuple):
            item, block_index = item
        if item is None or is_scene_break(item):
            pending_break = bool(paragraphs)  # ignore breaks before the first paragraph
            continue
        if block_index is not None:
            from vibetome import readalong as ra
            text, raw_map = ra._normalize(item)  # same result as clean(), plus the index map
        else:
            text = clean(item)
        if not text:
            continue
        p = Paragraph(len(paragraphs), text, scene_break_before=pending_break,
                      block_index=block_index, raw_map=raw_map)
        p.spans = split_spans(text)
        paragraphs.append(p)
        pending_break = False
    return paragraphs


def paragraphs_from_text(text):
    """Plain text: paragraphs are separated by blank lines; two or more blank lines (or a
    line of symbols such as ***) mark a scene break."""
    items, buf, blanks = [], [], 0
    for line in text.replace('\r\n', '\n').replace('\r', '\n').split('\n'):
        if line.strip():
            if buf and blanks:
                items.append(' '.join(buf))
                buf = []
            if blanks >= 2 and items:
                items.append(None)
            blanks = 0
            if is_scene_break(line):
                if buf:
                    items.append(' '.join(buf))
                    buf = []
                items.append(None)
            else:
                buf.append(line.strip())
        else:
            blanks += 1
    if buf:
        items.append(' '.join(buf))
    return _finish(items)


def paragraphs_from_xhtml(xhtml_bytes):
    """XHTML chapter: paragraphs are the innermost block elements with text (the same
    extraction the read-along feature uses). <hr/> and empty <p> elements mark scene breaks."""
    from vibetome import readalong as ra
    root = ra.parse_xhtml(xhtml_bytes)
    blocks = ra.find_block_elements(root)
    block_pos = {el: k for k, el in enumerate(blocks)}
    body = next(root.iter('{*}body', 'body'), None)
    if body is None:
        return []
    items = []
    for el in body.iter():
        if el in block_pos:
            items.append((ra.block_text(el), block_pos[el]))
            continue
        name = ra._localname(el)
        if name == 'hr':
            items.append(None)
        elif name == 'p' and not ra._has_spoken_text(el) and \
                all(ra._localname(c) == 'br' for c in el if isinstance(c.tag, str)):
            items.append(None)  # blank-line marker, e.g. <p>&#160;</p>
        elif name in ('p', 'div', 'figure') and not ra._has_spoken_text(el) and \
                any(ra._localname(d) in IMAGE_TAGS for d in el.iter() if isinstance(d.tag, str)):
            items.append(None)  # image-only block: a section-break ornament or an illustration
    return _finish(items)
