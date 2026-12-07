"""Audiobook chapter marks from the EPUB table of contents (vibetome/toc.py)."""
import json
import tempfile
import unittest
from pathlib import Path

from ebooklib import epub

from vibetome import readalong as ra, toc

PAGE = b'''<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><body>
<h1>Part Two</h1>
<p>An epigraph.</p>
<div id="ch5"><h2>Chapter Five</h2><p>Text five.</p></div>
<p>More text <a id="inline"/>with an anchor inside.</p>
<p id="ch6">Chapter Six begins.</p>
</body></html>'''


class TocEntriesTest(unittest.TestCase):
    def test_nested_toc_flattened_in_order(self):
        book = epub.EpubBook()
        book.toc = [epub.Link('Text/a.xhtml', 'Prologue', 'p'),
                    (epub.Section('Part Two', 'Text/b.xhtml'),
                     [epub.Link('Text/b.xhtml#ch5', 'Chapter Five', 'c5'), epub.Link('Text/b%20x.xhtml', ' Odd  name ', 'o')])]
        entries = toc.toc_entries(book)
        self.assertEqual(entries, [('Prologue', 'Text/a.xhtml', None), ('Part Two', 'Text/b.xhtml', None),
                                   ('Chapter Five', 'Text/b.xhtml', 'ch5'), ('Odd name', 'Text/b x.xhtml', None)])
        self.assertEqual(toc.section_entries(entries, 'Text/b.xhtml'), [('Part Two', None), ('Chapter Five', 'ch5')])


class AnchorTest(unittest.TestCase):
    def test_anchors_map_to_read_along_blocks(self):
        marks, texts = toc.section_marks(PAGE, [('Part Two', None), ('Chapter Five', 'ch5'), ('In', 'inline'),
                                               ('Chapter Six', 'ch6'), ('Missing', 'nope')])
        self.assertEqual(texts[:3], ['Part Two', 'An epigraph.', 'Chapter Five'])
        # a wrapper div points at its first block; an inline anchor at its paragraph; unknown ids at the start
        self.assertEqual(marks, [('Part Two', 0), ('Chapter Five', 2), ('In', 4), ('Chapter Six', 5), ('Missing', 0)])


class ChaptersTest(unittest.TestCase):
    def test_sections_without_toc_entry_continue_the_chapter_before(self):
        # "Chapter One" is a title page of its own; its text is in the next, untitled section.
        out = toc.chapters([{'duration': 2, 'marks': [('Chapter One', 0)]},
                            {'duration': 600, 'marks': [], 'fallback': 'The Adventure Begins'},
                            {'duration': 3000, 'marks': [('Part Two', 0), ('The Archipelago', 3), ('Chapter Five', 40),
                                                         ('Chapter Six', 900)]}])
        self.assertEqual(out, [(0, 602, 'Chapter One'), (602, 642, 'Part Two – The Archipelago'),
                               (642, 1502, 'Chapter Five'), (1502, 3602, 'Chapter Six')])

    def test_short_chapters_join_the_next_and_the_last_joins_the_one_before(self):
        out = toc.chapters([{'duration': 4, 'marks': [('Part One: Out of Time', 0)]},
                            {'duration': 500, 'marks': [('Chapter 1', 0)]},
                            {'duration': 5, 'marks': [('Copyright', 0)]}])
        self.assertEqual(out, [(0, 509, 'Part One: Out of Time – Chapter 1')])

    def test_first_untitled_section_and_books_without_toc(self):
        out = toc.chapters([{'duration': 100, 'marks': [], 'fallback': 'Opening'},
                            {'duration': 100, 'marks': [('Chapter 2', 0)]}])
        self.assertEqual([t for _, _, t in out], ['Opening', 'Chapter 2'])
        out = toc.chapters([{'duration': 100, 'marks': [], 'fallback': 'A'},
                            {'duration': 100, 'marks': [], 'fallback': 'B'}], has_toc=False)
        self.assertEqual([t for _, _, t in out], ['A', 'B'])
        self.assertEqual(toc.chapters([]), [])
        out = toc.chapters([{'duration': 5, 'marks': [], 'fallback': 'Here, there be dragons. First edition'},
                            {'duration': 100, 'marks': [('Acknowledgments', 0)]}])
        self.assertEqual(out, [(0, 105, 'Acknowledgments')])  # a guessed title gives way to the TOC's

    def test_times_from_timings_or_text_length(self):
        texts = ['aaaa', 'bbbb', 'cccccccc']
        self.assertEqual(toc.estimate_time(0, texts, 160, {1: 9.0}), 0.0)
        self.assertEqual(toc.estimate_time(1, texts, 160, {1: 9.0}), 9.0)
        self.assertEqual(toc.estimate_time(2, texts, 160, {1: 9.0}), 80.0)  # no timing at or after: by length
        self.assertEqual(toc.estimate_time(2, texts, 160), 80.0)
        timing = {'sentences': [{'b': 1, 't0': 5.0}, {'b': 1, 't0': 7.0}, {'b': 3, 't0': 20.0}]}
        self.assertEqual(toc.block_times(timing), {1: 5.0, 3: 20.0})
        self.assertEqual(toc.estimate_time(2, texts + ['d'], 160, toc.block_times(timing)), 20.0)
        tmp = Path(tempfile.mkdtemp())
        toc.save_marks(tmp / 'c.marks.json', timing)
        self.assertEqual(toc.load_times(tmp / 'c.wav'), {1: 5.0, 3: 20.0})
        (tmp / 'c.marks.json').unlink()
        ra.save_timing(tmp / 'c.timing.json', timing)
        self.assertEqual(toc.load_times(tmp / 'c.wav'), {1: 5.0, 3: 20.0})


class IndexFileTest(unittest.TestCase):
    def test_titles_are_escaped(self):
        from vibetome import core
        tmp = Path(tempfile.mkdtemp())
        core.create_index_file('A=B', 'Me', [], tmp, [(0, 61.5, 'One; two #3'), (61.5, 90, 'Three')])
        text = (tmp / 'chapters.txt').read_text()
        self.assertIn('title=A\\=B\n', text)
        self.assertIn('START=0\nEND=61500\ntitle=One\; two \\#3\n', text)
        self.assertIn('START=61500\nEND=90000\ntitle=Three\n', text)


if __name__ == '__main__':
    unittest.main()
