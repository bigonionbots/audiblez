"""Section text viewing/editing in the web UI (vibetome/web/edits.py and JobStore).
No TTS model needed. Run from test/: python -m unittest test_text_edits"""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from ebooklib import epub

from vibetome import annotations as ann, core, readalong as ra, segmenter as seg
from vibetome.web import edits
from vibetome.web.jobs import JobStore

FIXTURES = Path(__file__).parent / 'fixtures'
sys.path.insert(0, str(FIXTURES))
from build_fixture_epub import build  # noqa: E402

CH1 = 'chapter_1.xhtml'


class EditsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.src = build(FIXTURES / 'emotion_story', self.tmp / 'book.epub')

    def test_original_paragraphs(self):
        ps = edits.original_paragraphs(self.src, CH1)
        self.assertEqual(ps[0], 'Chapter 1: The Storm')
        self.assertIn('***', ps)  # every block is listed, including the scene-break line
        self.assertEqual(ps[4], '“I’m here,” he said at last, so quietly she almost missed it. '
                                '“Come and look… but be careful.”')

    def test_no_edits_uses_the_original_file(self):
        self.assertEqual(edits.build_edited_epub(self.src, self.tmp / 'e' / 'book.epub', {'chapters': {}}), self.src)

    def test_edited_copy(self):
        data = {'chapters': {'1': {'name': CH1, 'blocks': {'1': 'The wind howled.', '3': ''}}}}
        out = edits.build_edited_epub(self.src, self.tmp / 'e' / 'book.epub', data)
        self.assertNotEqual(out, self.src)
        with zipfile.ZipFile(out) as z:
            self.assertEqual(z.infolist()[0].filename, 'mimetype')
            doc = z.read('OEBPS/' + CH1)
            self.assertEqual(z.read('OEBPS/chapter_2.xhtml'), zipfile.ZipFile(self.src).read('OEBPS/chapter_2.xhtml'))
        paras = seg.paragraphs_from_xhtml(doc)
        texts = [p.text for p in paras]
        self.assertEqual(texts[1], 'The wind howled.')
        self.assertNotIn('No answer came.', ' '.join(texts))  # emptied paragraph is not narrated
        self.assertEqual(len(paras), 8)
        # read-along and plain modes read the edited text too
        _, blocks = ra.extract_blocks(doc)
        self.assertEqual(blocks[1].text, 'The wind howled.')
        docs = core.find_document_chapters_and_extract_texts(epub.read_epub(str(out)))
        ch1 = next(d for d in docs if d.get_name() == CH1)
        self.assertIn('The wind howled.', ch1.extracted_text)
        self.assertNotIn('screaming against the lighthouse', ch1.extracted_text)
        # the original upload is untouched
        self.assertIn(b'screaming against the lighthouse', zipfile.ZipFile(self.src).read('OEBPS/' + CH1))

    def test_stale_outputs(self):
        out = self.tmp / 'out'
        out.mkdir()
        names = ['book_chapter_1_af_heart_chapter_1.xhtml.wav', 'book_chapter_1_af_heart_chapter_1.xhtml.timing.json',
                 'book_chapter_1_af_heart_chapter_1.xhtml.emo.wav', 'book_chapter_1_af_heart_chapter_1.xhtml.emo.fingerprint',
                 'book_chapter_2_af_heart_chapter_2.xhtml.wav', 'book.m4b']
        for n in names:
            (out / n).write_text('x')
        self.assertEqual(sorted(p.name for p in edits.stale_outputs(out, CH1)), sorted(names[:4]))


class JobStoreEditsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        src = build(FIXTURES / 'emotion_story', self.tmp / 'story.epub')
        self.store = JobStore(self.tmp / 'data', ['cpu'], 'cpu')
        self.job = self.store.create_from_upload('story.epub', src.read_bytes())
        self.ch = next(c for c in self.job['chapters'] if c['name'] == CH1)

    def test_view_edit_and_revert(self):
        jid, idx = self.job['id'], self.ch['index']
        text = self.store.chapter_text(jid, idx)
        self.assertFalse(any(p['edited'] for p in text['paragraphs']))
        original = text['paragraphs'][1]['original']

        out = self.store.dir(jid) / 'out'
        out.mkdir()
        stale = out / 'book_chapter_1_af_heart_chapter_1.xhtml.wav'
        stale.write_text('old audio')

        job = self.store.set_chapter_edits(jid, idx, {1: '  The wind\n howled.  ', 2: text['paragraphs'][2]['original']})
        ch = next(c for c in job['chapters'] if c['index'] == idx)
        self.assertEqual(ch['edited'], 1)  # paragraph 2 was unchanged, so it isn't stored
        self.assertFalse(stale.exists())  # audio for the old text is gone
        text = self.store.chapter_text(jid, idx)
        self.assertEqual(text['paragraphs'][1]['text'], 'The wind howled.')  # whitespace collapsed
        self.assertEqual(text['paragraphs'][1]['original'], original)
        self.assertTrue(text['paragraphs'][1]['edited'])
        self.assertIn('The wind howled.', ch['preview'])

        # revert: send the section without that paragraph
        job = self.store.set_chapter_edits(jid, idx, {})
        ch = next(c for c in job['chapters'] if c['index'] == idx)
        self.assertEqual(ch['edited'], 0)
        self.assertEqual(self.store.chapter_text(jid, idx)['paragraphs'][1]['text'], original)
        self.assertFalse(edits.edits_path(self.store.dir(jid)).exists())

    def test_rejects_bad_input_and_running_jobs(self):
        jid, idx = self.job['id'], self.ch['index']
        with self.assertRaises(ValueError):
            self.store.set_chapter_edits(jid, idx, {999: 'x'})
        with self.assertRaises(KeyError):
            self.store.chapter_text(jid, 12345)
        self.store.get(jid)['state'] = 'running'
        with self.assertRaises(ValueError):
            self.store.set_chapter_edits(jid, idx, {1: 'x'})


class FreeSpaceTest(unittest.TestCase):
    def test_free_space_keeps_final_outputs(self):
        tmp = Path(tempfile.mkdtemp())
        store = JobStore(tmp / 'data', ['cpu'], 'cpu', keep_wavs=True)
        job = store.create_from_upload('story.epub', build(FIXTURES / 'emotion_story', tmp / 's.epub').read_bytes())
        out = store.dir(job['id']) / 'out'
        out.mkdir()
        cache = ['book_chapter_1_af_heart_c1.xhtml.wav', 'book_chapter_1_af_heart_c1.xhtml.emo.wav',
                 'book_chapter_1_af_heart_c1.xhtml.timing.json', 'book_chapter_1_af_heart_c1.xhtml.emo.fingerprint']
        keep = ['book.m4b', 'book_readalong.epub', 'book.annotations.json']
        for n in cache + keep:
            (out / n).write_bytes(b'x' * 10)
        self.assertEqual(store.cache_size(job['id']), 40)
        store.get(job['id'])['state'] = 'running'
        with self.assertRaises(ValueError):
            store.free_space(job['id'])
        store.get(job['id'])['state'] = 'done'
        self.assertEqual(store.free_space(job['id']), 40)
        self.assertEqual(sorted(f.name for f in out.iterdir()), sorted(keep))
        self.assertEqual(store.cache_size(job['id']), 0)


class AnnotationRelocationTest(unittest.TestCase):
    """Removing a paragraph shifts later indices; their cached annotations are found by hash."""

    def test_shifted_paragraphs_stay_cached(self):
        from test_emotion import FakeEngine
        tmp = Path(tempfile.mkdtemp())
        doc = (FIXTURES / 'emotion_story' / 'OEBPS' / CH1).read_bytes()
        store = ann.AnnotationStore(tmp / 'a.json')
        ann.annotate_book([(2, CH1, seg.paragraphs_from_xhtml(doc))], FakeEngine(), store, progress=False, log=lambda *_: None)

        src = build(FIXTURES / 'emotion_story', tmp / 'book.epub')
        edited = edits.build_edited_epub(src, tmp / 'e' / 'book.epub',
                                         {'chapters': {'1': {'name': CH1, 'blocks': {'3': ''}}}})
        ps = seg.paragraphs_from_xhtml(zipfile.ZipFile(edited).read('OEBPS/' + CH1))
        engine = FakeEngine()
        store = ann.AnnotationStore(tmp / 'a.json')
        totals = ann.annotate_book([(2, CH1, ps)], engine, store, progress=False, log=lambda *_: None)
        self.assertEqual(engine.calls, 0)
        self.assertEqual(totals['cached'], len(ps))
        data = json.loads((tmp / 'a.json').read_text())['chapters']['2']['paragraphs']
        self.assertEqual(data['3']['text'], ps[3].text)  # re-filed under the new index


if __name__ == '__main__':
    unittest.main()
