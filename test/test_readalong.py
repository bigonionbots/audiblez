import unittest

from lxml import etree

from audiblez import readalong as ra

XHTML = b'''<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
<head><title>T</title></head>
<body>
  <h1 id="ch1">Chapter&nbsp;One</h1>
  <div class="wrapper">
    <p>Alice <em class="x" id="e1">was very <b>tired</b> of</em> sitting.<a id="pg2" epub:type="pagebreak"/> She sighed.<sup><a href="#n1">1</a></sup></p>
    <ul><li><p>Nested item.</p></li></ul>
  </div>
  <script>var x = "not spoken";</script>
</body>
</html>'''


def text_of(el):
    return ''.join(el.itertext())


class BlockExtractionTest(unittest.TestCase):
    def test_blocks_and_text(self):
        root, blocks = ra.extract_blocks(XHTML)
        self.assertEqual([etree.QName(b.element).localname for b in blocks], ['h1', 'p', 'p'])
        self.assertEqual(blocks[0].text, 'Chapter One')  # &nbsp; survives parsing
        self.assertEqual(blocks[1].text, 'Alice was very tired of sitting. She sighed.1')
        self.assertEqual(blocks[2].text, 'Nested item.')

    def test_digest_is_deterministic(self):
        _, a = ra.extract_blocks(XHTML)
        _, b = ra.extract_blocks(XHTML)
        self.assertEqual(ra.blocks_digest(a), ra.blocks_digest(b))


class WrapRangesTest(unittest.TestCase):
    def wrap(self, ranges):
        root, blocks = ra.extract_blocks(XHTML)
        p = blocks[1]
        before = p.text
        ra.wrap_ranges(p.element, ranges)
        return root, p.element, before

    def test_text_unchanged_and_spans_cover_ranges(self):
        t = 'Alice was very tired of sitting. She sighed.1'
        ranges = [(0, 32, 's1'), (33, 44, 's2')]
        root, p, before = self.wrap(ranges)
        self.assertEqual(text_of(p), before)
        for s, e, i in ranges:
            span = root.xpath(f'//*[@id="{i}"]')[0]
            self.assertEqual(text_of(span), t[s:e])

    def test_sentence_ending_inside_inline_splits_element(self):
        # range ends inside <em>: "Alice was very" — the <em> is split in two copies
        root, p, before = self.wrap([(0, 14, 'w1')])
        self.assertEqual(text_of(p), before)
        span = root.xpath('//*[@id="w1"]')[0]
        self.assertEqual(text_of(span), 'Alice was very')
        ems = root.xpath('//*[local-name()="em"]')
        self.assertEqual(len(ems), 2)
        self.assertEqual([e.get('id') for e in ems], ['e1', None])  # id kept only once
        self.assertTrue(all(e.get('class') == 'x' for e in ems))

    def test_word_ranges_and_atoms_preserved(self):
        t = 'Alice was very tired of sitting. She sighed.1'
        words = [(m, m + len(w)) for w, m in [(w, t.index(w)) for w in ['Alice', 'tired', 'sitting', 'She']]]
        ranges = [(s, e, f'w{k}') for k, (s, e) in enumerate(words)]
        root, p, before = self.wrap(ranges)
        self.assertEqual(text_of(p), before)
        self.assertEqual(text_of(root.xpath('//*[@id="w1"]')[0]), 'tired')
        # the bold element survives inside the word span
        self.assertEqual(etree.QName(root.xpath('//*[@id="w1"]')[0][0]).localname, 'em')
        # page-break anchor and footnote link are still there exactly once
        self.assertEqual(len(root.xpath('//*[@id="pg2"]')), 1)
        self.assertEqual(len(root.xpath('//*[@href="#n1"]')), 1)
        ids = root.xpath('//@id')
        self.assertEqual(len(ids), len(set(ids)))

    def test_serializes_as_wellformed_xhtml(self):
        root, p, _ = self.wrap([(0, 32, 's1')])
        data = etree.tostring(root.getroottree(), encoding='utf-8', xml_declaration=True)
        reparsed = etree.fromstring(data)
        self.assertIn(b'<!DOCTYPE html', data)
        self.assertEqual(len(reparsed.xpath('//*[@id="s1"]')), 1)
        self.assertNotIn(b'ns0:', data)


class ClipsTest(unittest.TestCase):
    def test_contiguous_and_cover_to_end(self):
        units = [(0, (0, 5), 1.0), (0, (6, 9), 1.5), (1, (0, 3), 2.5)]
        clips = ra._clips(units, 4.0)
        self.assertEqual([(c[2], c[3]) for c in clips], [(1.0, 1.5), (1.5, 2.5), (2.5, 4.0)])

    def test_units_word_fallback_to_sentence(self):
        timing = {'sentences': [
            {'b': 0, 's': 0, 'e': 10, 't0': 0.5, 't1': 1.5, 'w': [[0, 4, 0.6, 0.9], [5, 10, 0.9, 1.4]]},
            {'b': 1, 's': 0, 'e': 8, 't0': 1.5, 't1': 2.5, 'w': []},
        ]}
        self.assertEqual(ra._units(timing, None, 'word'), [(0, (0, 4), 0.5), (0, (5, 10), 0.9), (1, (0, 8), 1.5)])
        self.assertEqual(ra._units(timing, None, 'paragraph'), [(0, None, 0.5), (1, None, 1.5)])
        self.assertEqual(ra._units(timing, None, 'sentence'), [(0, (0, 10), 0.5), (1, (0, 8), 1.5)])

    def test_find_token_loose_match(self):
        text = 'not the ‘associated deliriums’—specifically, the'
        b, e = ra._find_token(text, 'deliriums—specifically', 20, len(text))
        self.assertEqual(text[b:e], 'deliriums’—specifically')
        self.assertEqual(ra._find_token(text, 'the', 0, len(text)), (4, 7))
        self.assertIsNone(ra._find_token(text, 'zebra', 0, len(text)))

    def test_normalize_maps_back(self):
        raw = '  Hello,\n   world­! '
        norm, idx = ra._normalize(raw)
        self.assertEqual(norm, 'Hello, world!')
        self.assertEqual(raw[idx[norm.index('world')]], 'w')


if __name__ == '__main__':
    unittest.main()
