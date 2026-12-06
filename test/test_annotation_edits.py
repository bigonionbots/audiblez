"""Annotation editor in the web UI (vibetome/web/annotation_edits.py + JobStore wrappers).
No TTS model or LLM needed. Run from test/: python -m unittest test_annotation_edits"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from vibetome import annotations as ann
from vibetome.web import annotation_edits as ae
from vibetome.web.jobs import JobStore

FIXTURES = Path(__file__).parent / 'fixtures'
sys.path.insert(0, str(FIXTURES))
from build_fixture_epub import build  # noqa: E402
from test_emotion import FakeEngine  # noqa: E402

CH1 = 'chapter_1.xhtml'


class AnnotationEditorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        src = build(FIXTURES / 'emotion_story', self.tmp / 'story.epub')
        self.store = JobStore(self.tmp / 'data', ['cpu'], 'cpu')
        self.job = self.store.create_from_upload('story.epub', src.read_bytes())
        self.jid = self.job['id']
        self.ch = next(c for c in self.job['chapters'] if c['name'] == CH1)
        self.dir = self.store.dir(self.jid)

    def annotate(self):
        """Simulate an annotation run for chapter 1, as core would (sidecar in out/)."""
        (self.dir / 'out').mkdir(exist_ok=True)
        paras = ae.current_paragraphs(self.dir, self.ch)
        side = ann.AnnotationStore(ae.sidecar_path(self.dir))
        ann.annotate_book([(ae.chapter_number(self.ch), CH1, paras)], FakeEngine(), side,
                          progress=False, log=lambda *_: None)
        return paras

    def view(self):
        return self.store.chapter_annotations(self.jid, self.ch['index'])

    def test_unavailable_without_sidecar(self):
        v = self.view()
        self.assertFalse(v['available'])
        self.assertTrue(all(b['state'] == 'missing' for b in v['blocks'].values()))

    def test_view_maps_blocks_and_counts(self):
        self.annotate()
        v = self.view()
        self.assertTrue(v['available'] and v['annotated'])
        self.assertEqual(v['chapter_number'], self.ch['index'] + 1)
        self.assertNotIn('7', v['blocks'])  # block 7 is the "***" line: not a narrated paragraph
        b2 = v['blocks']['2']  # “Father?” she called. ... “Father, are you up there?”
        self.assertEqual([s['type'] for s in b2['spans']], ['dialogue', 'narration', 'dialogue'])
        self.assertEqual(b2['spans'][0]['start'], 0)
        self.assertEqual(b2['spans'][0]['text'], '“Father?”')
        self.assertEqual(v['counts']['tense'], sum(1 for b in v['blocks'].values() for s in b['spans'] if s['type'] == 'dialogue'))
        self.assertIn('Mara', v['speakers'])
        self.assertEqual(v['review_count'], 0)

    def test_edit_span_keeps_llm_version_and_reverts(self):
        self.annotate()
        idx = self.ch['index']
        view = self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=0,
                                          fields={'emotion': 'fearful', 'intensity': 0.85, 'pause_after_ms': 500})
        self.assertEqual(view['spans'][0]['emotion'], 'fearful')
        self.assertEqual(view['status'], 'edited')
        self.assertTrue(view['has_llm_original'])
        # a second edit keeps the *LLM's* original, not the first hand edit
        self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=1, fields={'emotion': 'sad'})
        raw = json.loads(ae.sidecar_path(self.dir).read_text())
        entry = raw['chapters'][str(idx + 1)]['paragraphs']['2']
        self.assertEqual(entry['llm_spans'][0]['emotion'], 'tense')
        self.assertEqual(entry['spans'][1]['emotion'], 'sad')
        view = self.store.edit_annotation(self.jid, idx, 'revert', 2)
        self.assertEqual([s['emotion'] for s in view['spans']], ['tense', 'neutral', 'tense'])
        self.assertFalse(view['has_llm_original'])

    def test_speaker_and_validation(self):
        self.annotate()
        idx = self.ch['index']
        v = self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=0, fields={'speaker': None})
        self.assertEqual(v['spans'][0]['flags'], ['no speaker'])
        self.assertEqual(self.view()['review_count'], 1)
        v = self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=1, fields={'speaker': 'Mara'})
        self.assertIsNone(v['spans'][1]['speaker'])  # narration never has a speaker
        for bad in ({'emotion': 'grumpy'}, {'intensity': 'loud'}, {'colour': 'red'}):
            with self.assertRaises(ValueError, msg=bad):
                self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=0, fields=bad)
        with self.assertRaises(ValueError):
            self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=9, fields={'emotion': 'sad'})
        with self.assertRaises(KeyError):
            self.store.edit_annotation(self.jid, idx, 'update', 7, span_index=0, fields={'emotion': 'sad'})  # "***"

    def test_stale_after_text_edit_then_reannotate(self):
        self.annotate()
        idx = self.ch['index']
        self.store.set_chapter_edits(self.jid, idx, {2: '“Father?” she called, trembling.'})
        b2 = self.view()['blocks']['2']
        self.assertEqual(b2['state'], 'stale')
        self.assertTrue(b2['flags'])
        self.assertEqual(self.view()['blocks']['4']['state'], 'ok')  # untouched paragraphs stay current
        with self.assertRaises(ValueError):
            self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=0, fields={'emotion': 'sad'})
        view = ae.reannotate_paragraph(self.dir, self.ch, 2, FakeEngine())
        self.assertEqual(view['state'], 'ok')
        self.assertEqual([s['text'] for s in view['spans']], ['“Father?”', 'she called, trembling.'])

    def test_mark_quote_as_narration(self):
        self.annotate()
        idx = self.ch['index']
        v = self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=0, fields={'as_narration': True})
        self.assertTrue(v['spans'][0]['as_narration'])
        self.assertEqual(v['spans'][0]['flags'], [])  # no "no speaker" warning for narration
        self.assertIsNone(v['spans'][0]['speaker'])
        self.assertNotIn('Mara', [s['speaker'] for s in v['spans'] if s.get('as_narration')])
        with self.assertRaises(ValueError):  # narration spans have no quotes to reclassify
            self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=1, fields={'as_narration': True})
        v = self.store.edit_annotation(self.jid, idx, 'update', 2, span_index=0, fields={'speaker': 'Mara'})
        self.assertNotIn('as_narration', v['spans'][0])  # naming a speaker makes it speech again
        self.assertEqual(v['spans'][0]['speaker'], 'Mara')

    def test_refused_while_running(self):
        self.annotate()
        self.store.get(self.jid)['state'] = 'running'
        with self.assertRaises(ValueError):
            self.store.edit_annotation(self.jid, self.ch['index'], 'update', 2, span_index=0, fields={'emotion': 'sad'})
        self.assertEqual(self.view()['blocks']['2']['state'], 'ok')  # viewing still works


if __name__ == '__main__':
    unittest.main()
