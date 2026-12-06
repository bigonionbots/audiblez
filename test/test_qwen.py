"""Qwen3-TTS engine (vibetome/tts_qwen.py) and the word aligner (vibetome/align.py).
No model needed: Qwen and the aligner are faked. Run from test/: python -m unittest test_qwen"""
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from vibetome import align, annotations as ann, emotion, segmenter as seg, tts_qwen

FIXTURES = Path(__file__).parent / 'fixtures'
sys.path.insert(0, str(FIXTURES))
from build_fixture_epub import build  # noqa: E402
from test_emotion import FakeEngine  # noqa: E402

SR = 24000


class FakeQwen:
    """Stands in for tts_qwen.QwenTTS: 50 ms of tone per character, so durations are predictable."""
    model_id = 'fake/qwen'
    sample_rate = SR

    def __init__(self):
        self.calls = []

    def generate(self, items, on_batch=None):
        self.calls.append(items)
        if on_batch:
            on_batch(sum(len(t) for t, _, _ in items))
        return [np.full(int(SR * 0.05 * len(t)), 0.1, dtype=np.float32) for t, _, _ in items]


class FakeAligner:
    """Words evenly spread over the audio (what fill_gaps does with no alignment)."""

    def words(self, audio, sr, text):
        toks = align.tokenize(text)
        return align.fill_gaps(toks, [None] * len(toks), len(audio) / sr)


def span(type_, emotion_='neutral', intensity=0.0, speaker=None, **kw):
    return dict({'type': type_, 'speaker': speaker, 'emotion': emotion_, 'intensity': intensity,
                 'pause_after_ms': 0, 'text': 'x'}, **kw)


class AlignTextTest(unittest.TestCase):
    def test_spoken_letters(self):
        self.assertEqual(align.spoken_letters('“Why'), 'why')
        self.assertEqual(align.spoken_letters('don’t'), "don't")
        self.assertEqual(align.spoken_letters('1901,'), 'onethousandninehundredandone')
        self.assertEqual(align.spoken_letters('—'), '')
        self.assertEqual(align.spoken_letters('Café'), 'cafe')

    def test_tokenize_trims_quotes(self):
        text = '“Why Alice?” the “Z”-shaped — end.'
        self.assertEqual([text[s:e] for s, e, _ in align.tokenize(text)],
                         ['Why', 'Alice', 'the', 'Z”-shaped', '—', 'end'])

    def test_fill_gaps(self):
        words = [(0, 2, 'ab'), (3, 7, 'cdef'), (8, 9, ''), (10, 12, 'gh')]
        out = align.fill_gaps(words, [(0.0, 0.2), None, None, (1.0, 1.2)], 1.5)
        self.assertEqual([w[2:] for w in out][0], (0.0, 0.2))
        self.assertAlmostEqual(out[1][2], 0.2)
        self.assertAlmostEqual(out[2][3], 1.0)  # the gap is shared by length, ending at the next word
        self.assertLess(out[1][3], out[2][3])
        self.assertEqual(out[3][2:], (1.0, 1.2))
        tail = align.fill_gaps(words[:2], [(0.0, 0.5), None], 2.0)
        self.assertEqual(tail[1][2:], (0.5, 2.0))


class CastTest(unittest.TestCase):
    def test_voices(self):
        cast = tts_qwen.Cast({'narrator': 'Serena', 'dialogue': 'aiden',
                              'speakers': {'Roquat|Lord Roquat': {'voice': 'uncle_fu'}, 'Mara': 'narrator'}})
        self.assertEqual(cast.voice_for(span('narration')), 'serena')
        self.assertEqual(cast.voice_for(span('dialogue', speaker='lord roquat')), 'uncle_fu')
        self.assertEqual(cast.voice_for(span('dialogue', speaker='Mara')), 'serena')  # 'narrator'
        self.assertEqual(cast.voice_for(span('dialogue', speaker='Nobody')), 'aiden')
        self.assertEqual(cast.voice_for(span('dialogue', speaker='Roquat', as_narration=True)), 'serena')
        with self.assertRaises(ValueError):
            tts_qwen.Cast({'narrator': 'narrator'})
        with self.assertRaises(ValueError):
            tts_qwen.Cast({'speakers': {'X': 'af_heart'}})

    def test_save_load(self):
        path = Path(tempfile.mkdtemp()) / 'b.cast.json'
        tts_qwen.save_cast(path, tts_qwen.Cast({'speakers': {'A': 'ryan'}}))
        self.assertEqual(tts_qwen.load_cast(path).voice_for(span('dialogue', speaker='a')), 'ryan')
        self.assertEqual(tts_qwen.load_cast(path.with_name('missing.json')).narrator, tts_qwen.DEFAULT_NARRATOR)

    def test_suggest_with_llm_groups_aliases(self):
        speakers = [('Roquat', 10, '“Silence!”'), ('Evoldo', 11, '“Why Alice?”'), ('the gnome king', 2, '“Go.”'),
                    ('Mara', 5, '“Father?”'), ('Kept', 3, '“Mine.”')]
        llm = FakeEngine(script=[json.dumps({'characters': [
            {'names': ['Roquat', 'the gnome king', 'Invented'], 'gender': 'male', 'age': 'old'},
            {'names': ['Evoldo'], 'gender': 'male', 'age': 'adult'},
            {'names': ['Mara'], 'gender': 'female', 'age': 'young'}]})])
        base = tts_qwen.Cast({'speakers': {'Kept': {'voice': 'eric', 'source': 'user'}}})
        cast = tts_qwen.suggest_cast(base, speakers, llm)
        sp = cast.to_json()['speakers']
        self.assertEqual(sp['Kept']['voice'], 'eric')  # hand-set entries are kept
        self.assertEqual(sp['Roquat|the gnome king'], {'voice': 'uncle_fu', 'source': 'auto', 'gender': 'male', 'age': 'old'})
        self.assertEqual(sp['Evoldo']['voice'], 'ryan')
        self.assertIn(sp['Mara']['voice'], ('vivian', 'sohee', 'ono_anna'))  # not the narrator's voice
        self.assertEqual(len({e['voice'] for e in sp.values()}), 4)

    def test_suggest_without_llm_or_when_it_fails(self):
        speakers = [('A', 5, ''), ('B', 4, '')]
        for llm in (None, FakeEngine(script=[RuntimeError('down')])):
            cast = tts_qwen.suggest_cast(tts_qwen.Cast(), speakers, llm, log=lambda *_: None)
            voices = [e['voice'] for e in cast.to_json()['speakers'].values()]
            self.assertEqual(len(set(voices)), 2)
            self.assertNotIn(cast.narrator, voices)

    def test_book_speakers(self):
        store = ann.AnnotationStore(Path(tempfile.mkdtemp()) / 'a.json')
        store.data['chapters'] = {'1': {'paragraphs': {
            '0': {'spans': [span('dialogue', speaker='Mara', text='“Father?”'), span('narration'),
                            span('dialogue', speaker='Mara', text='“Up there?”')]},
            '1': {'spans': [span('dialogue', speaker='Tom', text='“Here.”'),
                            span('dialogue', speaker='Tom', text='“treatments”', as_narration=True)]}}}}
        self.assertEqual(tts_qwen.book_speakers(store), [('Mara', 2, '“Up there?”'), ('Tom', 1, '“Here.”')])


class InstructTest(unittest.TestCase):
    def setUp(self):
        self.emap = emotion.EmotionMap.load(None)
        self.emap.narration_intensity = 0.5

    def test_directions(self):
        i = lambda **kw: tts_qwen.instruct(span(**kw), self.emap)
        self.assertEqual(i(type_='narration'), 'Calm, even audiobook narration.')
        self.assertEqual(i(type_='dialogue', emotion_='angry', intensity=0.1), 'Natural, conversational delivery.')
        self.assertEqual(i(type_='dialogue', emotion_='angry', intensity=0.3), 'Slightly angry, sharp and forceful.')
        self.assertEqual(i(type_='dialogue', emotion_='angry', intensity=0.5), 'Angry, sharp and forceful.')
        self.assertEqual(i(type_='dialogue', emotion_='tense', intensity=0.9), 'Very tense and urgent, low and controlled.')
        # narration is scaled by narration_intensity: 0.6 * 0.5 = 0.3
        self.assertEqual(i(type_='narration', emotion_='sad', intensity=0.6),
                         'Audiobook narration, slightly sad and subdued, voice heavy.')

    def test_user_map_overrides_wording(self):
        tmp = Path(tempfile.mkdtemp()) / 'm.yaml'
        tmp.write_text('qwen:\n  narration: "Read plainly."\n  styles:\n    sad: "mournful"\n')
        emap = emotion.EmotionMap.load(tmp)
        self.assertEqual(tts_qwen.instruct(span('narration'), emap), 'Read plainly.')
        self.assertEqual(tts_qwen.instruct(span('dialogue', 'sad', 0.5), emap), 'Mournful.')
        self.assertEqual(tts_qwen.instruct(span('dialogue', 'happy', 0.5), emap),
                         'Warm and cheerful, a smile in the voice.')  # other styles keep their defaults

    def test_qwen_section_does_not_change_kokoro_fingerprint(self):
        a = emotion.EmotionMap.load(None)
        b = emotion.EmotionMap(dict(a.raw, qwen={'narration': 'Different.'}))
        self.assertEqual(a.fingerprint(), b.fingerprint())


def fixture_chapter():
    doc = (FIXTURES / 'emotion_story' / 'OEBPS' / 'chapter_1.xhtml').read_bytes()
    paras = seg.paragraphs_from_xhtml(doc)
    anns = [ann.merge_narration(p, [dict(s, speaker='Mara' if s['type'] == 'dialogue' else None, emotion='tense',
                                         intensity=0.6, pause_after_ms=200 if s['type'] == 'dialogue' else 0)
                                    for s in ann.fallback_spans(p.spans)]) for p in paras]
    return doc, paras, anns


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.emap = emotion.EmotionMap.load(None)
        self.doc, self.paras, self.anns = fixture_chapter()

    def test_plan(self):
        cast = tts_qwen.Cast({'speakers': {'Mara': 'vivian'}})
        units = tts_qwen.plan_chapter(self.emap, cast, self.paras, self.anns, intro_text='Book – Author.\n\n')
        self.assertEqual(units[0]['para'], None)
        self.assertEqual(units[0]['voice'], 'serena')
        para2 = [u for u in units if u['para'] == 2]
        self.assertEqual([u['voice'] for u in para2], ['vivian', 'serena', 'vivian'])
        self.assertEqual(para2[0]['pause_before_ms'], 450)  # paragraph pause before its first unit only
        self.assertEqual(para2[1]['pause_before_ms'], 0)
        for u in units[1:]:
            p = self.paras[u['para']]
            self.assertEqual(p.text[u['base']:u['base'] + len(u['text'])], u['text'])
        breaks = [p.index for p in self.paras if p.scene_break_before]
        first_after_break = next(u for u in units if u['para'] == breaks[0])
        self.assertEqual(first_after_break['pause_before_ms'], 1600)
        tense = next(u for u in units if u['voice'] == 'vivian')
        self.assertEqual(tense['instruct'], 'Tense and urgent, low and controlled.')
        self.assertGreater(tense['pause_after_ms'], 200)  # annotation pause + the emotion's own

    def test_long_spans_are_split_at_sentences(self):
        p = seg.paragraphs_from_text(' '.join(f'Sentence number {k} is here and it goes on a while.' for k in range(20)))[0]
        units = tts_qwen.plan_chapter(self.emap, tts_qwen.Cast(), [p], [ann.fallback_spans(p.spans)])
        self.assertGreater(len(units), 1)
        self.assertTrue(all(len(u['text']) <= tts_qwen.MAX_UNIT_CHARS for u in units))
        self.assertEqual(' '.join(u['text'] for u in units), p.text)
        self.assertEqual([u['pause_after_ms'] > 0 for u in units][:-1], [False] * (len(units) - 1))

    def test_fingerprint_only_changes_for_chapters_a_cast_edit_touches(self):
        plan = lambda cast: tts_qwen.chapter_fingerprint(tts_qwen.plan_chapter(self.emap, tts_qwen.Cast(cast),
                                                                               self.paras, self.anns), 'm')
        base = plan({'speakers': {'Mara': 'vivian'}})
        self.assertEqual(base, plan({'speakers': {'Mara': 'vivian', 'Someone Else': 'ryan'}}))
        self.assertNotEqual(base, plan({'speakers': {'Mara': 'sohee'}}))


class SynthesizeTest(unittest.TestCase):
    def test_audio_and_timing(self):
        from vibetome import readalong as ra
        emap = emotion.EmotionMap.load(None)
        doc, paras, anns = fixture_chapter()
        units = tts_qwen.plan_chapter(emap, tts_qwen.Cast(), paras, anns, intro_text='Intro.')
        timing = {}
        audio = tts_qwen.synthesize_chapter(FakeQwen(), units, paras, timing=timing, aligner=FakeAligner())
        total = sum(len(a) for a in audio) / SR
        self.assertAlmostEqual(timing['duration'], total, places=2)
        self.assertAlmostEqual(timing['intro_end'], 0.05 * len('Intro.'), places=3)
        _, blocks = ra.extract_blocks(doc)
        last = 0
        for s in timing['sentences']:
            self.assertGreaterEqual(s['t0'], last - 1e-6)  # in order
            last = s['t1']
            raw = blocks[s['b']].raw_text if hasattr(blocks[s['b']], 'raw_text') else None
            for ws, we, t0, t1 in s['w']:
                self.assertTrue(s['s'] <= ws < we <= s['e'])
                self.assertTrue(s['t0'] - 1e-6 <= t0 <= t1 <= s['t1'] + 1e-6)
        covered = {s['b'] for s in timing['sentences']}
        self.assertEqual(covered, {p.block_index for p in paras})
        # every word of the chapter text is highlighted once
        n_words = sum(len(s['w']) for s in timing['sentences'])
        self.assertEqual(n_words, sum(sum(1 for w in align.tokenize(p.text) if any(ch.isalnum() for ch in p.text[w[0]:w[1]]))
                                      for p in paras))


class BatchingTest(unittest.TestCase):
    def make(self, fail_over=None):
        tts = tts_qwen.QwenTTS.__new__(tts_qwen.QwenTTS)
        tts.torch, tts.device, tts.seed = torch, 'cpu', None
        tts.batch_size, tts.max_batch_chars, tts.sample_rate = 3, 50, SR
        import threading
        tts.lock = threading.Lock()
        tts.batches = []

        def gen(texts, voices, instructs):
            assert all(isinstance(x, list) for x in (texts, voices, instructs)), 'qwen_tts needs lists'
            if fail_over and len(texts) > fail_over:
                raise torch.OutOfMemoryError('simulated')
            tts.batches.append(list(texts))
            return [np.full(len(t), 1.0, dtype=np.float32) for t in texts]
        tts._generate = gen
        return tts

    def test_batches_by_count_and_chars_and_keeps_order(self):
        tts = self.make()
        items = [('x' * n, 'ryan', '') for n in (30, 5, 6, 7, 8, 40)]
        out = tts.generate(items)
        self.assertEqual([len(a) for a in out], [30, 5, 6, 7, 8, 40])
        self.assertTrue(all(len(b) <= 3 and sum(map(len, b)) <= 50 or len(b) == 1 for b in tts.batches))

    def test_out_of_memory_splits_the_batch(self):
        tts = self.make(fail_over=1)
        out = tts.generate([('a' * k, 'ryan', '') for k in (1, 2, 3)])
        self.assertEqual([len(a) for a in out], [1, 2, 3])
        self.assertTrue(all(len(b) == 1 for b in tts.batches))


class CastApiTest(unittest.TestCase):
    """The web UI's cast panel (vibetome/web/cast_edits.py via JobStore.cast)."""

    def setUp(self):
        from vibetome.web.jobs import JobStore
        from vibetome.web import annotation_edits as ae
        tmp = Path(tempfile.mkdtemp())
        self.store = JobStore(tmp / 'data', ['cpu'], 'cpu')
        job = self.store.create_from_upload('story.epub', build(FIXTURES / 'emotion_story', tmp / 's.epub').read_bytes())
        self.jid = job['id']
        side = ann.AnnotationStore(ae.sidecar_path(self.store.dir(self.jid)))
        side.data['chapters'] = {'2': {'paragraphs': {'0': {'spans': [
            span('dialogue', speaker='Roquat', text='“Silence!”'), span('dialogue', speaker='Roquat', text='“Go.”'),
            span('dialogue', speaker='the gnome king', text='“Mine.”'), span('dialogue', speaker='Mara', text='“Father?”')]}}}}
        side.save()

    def test_view_save_suggest(self):
        v = self.store.cast(self.jid)
        self.assertFalse(v['saved'])
        self.assertEqual([(c['names'], c['lines'], c['voice']) for c in v['characters']],
                         [(['Roquat'], 2, None), (['the gnome king'], 1, None), (['Mara'], 1, None)])
        llm = FakeEngine(script=[json.dumps({'characters': [
            {'names': ['Roquat', 'the gnome king'], 'gender': 'male', 'age': 'old'},
            {'names': ['Mara'], 'gender': 'female', 'age': 'young'}]})])
        from vibetome.web import cast_edits
        v = cast_edits.suggest(self.store.dir(self.jid), llm)
        rows = {c['key']: c for c in v['characters']}
        self.assertEqual(rows['Roquat|the gnome king']['names'], ['Roquat', 'the gnome king'])  # aliases grouped
        self.assertEqual(rows['Roquat|the gnome king']['lines'], 3)
        self.assertEqual(rows['Roquat|the gnome king']['source'], 'auto')
        v = self.store.cast(self.jid, 'save', narrator='ryan', voices={'Mara': 'sohee'})
        self.assertEqual(v['narrator'], 'ryan')
        self.assertEqual({c['key']: (c['voice'], c['source']) for c in v['characters']}['Mara'], ('sohee', 'user'))
        v = self.store.cast(self.jid, 'save', voices={'Mara': None})
        self.assertIsNone({c['key']: c['voice'] for c in v['characters']}['Mara'])
        with self.assertRaises(ValueError):
            self.store.cast(self.jid, 'save', narrator='narrator')
        self.store.get(self.jid)['state'] = 'running'
        with self.assertRaises(ValueError):
            self.store.cast(self.jid, 'save', dialogue='eric')
        self.assertEqual(self.store.cast(self.jid)['narrator'], 'ryan')  # viewing still works


class CoreQwenTest(unittest.TestCase):
    """core.main(engine='qwen') end to end on the fixture book, with the model faked."""

    def test_end_to_end_with_readalong_and_cast(self):
        from vibetome import core
        tmp = Path(tempfile.mkdtemp())
        book = build(FIXTURES / 'emotion_story', tmp / 'story.epub')
        out = tmp / 'out'
        fake = FakeQwen()
        with mock.patch.object(tts_qwen, 'shared_tts', return_value=fake), \
                mock.patch.object(core, 'load_aligner', return_value=FakeAligner()):
            run = lambda: core.main(str(book), 'af_heart', False, 1.0, str(out), annotate=True, llm_engine=FakeEngine(),
                                    readalong='word', engine='qwen', chapter_numbers=[2])
            run()
            cast = json.loads((out / 'story.cast.json').read_text())
            self.assertIn('Mara', cast['speakers'])  # annotated speakers were cast automatically
            self.assertTrue((out / 'story.m4b').exists())
            with zipfile.ZipFile(out / 'story_readalong.epub') as z:
                self.assertTrue(any(n.endswith('.smil') for n in z.namelist()))
            wavs = list(out.glob('*.qwen.wav'))
            self.assertEqual(len(wavs), 1)
            calls = len(fake.calls)
            run()  # nothing changed: reused
            self.assertEqual(len(fake.calls), calls)
            cast['speakers']['Mara']['voice'] = 'sohee' if cast['speakers']['Mara']['voice'] != 'sohee' else 'vivian'
            (out / 'story.cast.json').write_text(json.dumps(cast))
            run()  # a cast change re-voices the chapter
            self.assertEqual(len(fake.calls), calls + 1)
            self.assertIn(cast['speakers']['Mara']['voice'], {v for _, v, _ in fake.calls[-1]})


if __name__ == '__main__':
    unittest.main()
