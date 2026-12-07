"""Qwen3-TTS engine (vibetome/tts_qwen.py), its web cast panel, and the word aligner (vibetome/align.py).
No model needed: Qwen and the aligner are faked. Run from test/: python -m unittest test_qwen"""
import json
import sys
import tempfile
import threading
import time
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
N, O = tts_qwen.NARRATOR, tts_qwen.OTHER


class FakeQwen:
    """Stands in for tts_qwen.QwenModel (either kind). Designed clips are 2 s; a cloned line is
    50 ms per character. Records what was asked."""
    sample_rate = SR

    def __init__(self):
        self.designs, self.clones, self.prompts = [], [], []

    def design(self, text, instruct, seed):
        self.designs.append((text, instruct, seed))
        return np.full(2 * SR, 0.1, dtype=np.float32)

    def clone_prompt(self, audio, sr, text):
        self.prompts.append(text)
        return {'ref_text': text, 'n': len(self.prompts)}

    def clone(self, items, on_batch=None):
        self.clones.append(items)
        if on_batch:
            on_batch(sum(len(t) for t, _ in items))
        return [np.full(int(SR * 0.05 * len(t)), 0.1, dtype=np.float32) for t, _ in items]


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
        self.assertEqual(out[0][2:], (0.0, 0.2))
        self.assertAlmostEqual(out[1][2], 0.2)
        self.assertAlmostEqual(out[2][3], 1.0)  # the gap is shared by length, ending at the next word
        self.assertEqual(out[3][2:], (1.0, 1.2))
        self.assertEqual(align.fill_gaps(words[:2], [(0.0, 0.5), None], 2.0)[1][2:], (0.5, 2.0))


class CastTest(unittest.TestCase):
    def cast(self):
        return tts_qwen.Cast({'version': 2, 'characters': {
            'Roquat': {'description': 'An ancient, gravelly voice.', 'seed': 37},
            'Mara': {'description': 'A young woman.', 'seed': 5}},
            'map': {'Lord Roquat': 'roquat', 'the crowd': O, 'Ghost': 'Nobody', 'Mara': 'Roquat'}})

    def test_resolve(self):
        c = self.cast()
        self.assertEqual(c.role_for(span('narration')), N)
        self.assertEqual(c.role_for(span('dialogue', speaker='lord roquat')), 'Roquat')
        self.assertEqual(c.role_for(span('dialogue', speaker='Mara')), 'Mara')  # a character's own name wins
        self.assertEqual(c.role_for(span('dialogue', speaker='the crowd')), O)
        self.assertEqual(c.role_for(span('dialogue', speaker='Ghost')), O)  # mapped to a missing character: dropped
        self.assertFalse(c.decided('Ghost'))
        self.assertEqual(c.role_for(span('dialogue', speaker='Roquat', as_narration=True)), N)
        self.assertNotEqual(c.voice_id('Roquat'), c.voice_id('Mara'))
        self.assertEqual(c.voice_id(N), tts_qwen.Cast().voice_id(N))

    def test_voice_id_follows_description_seed_accent(self):
        c = self.cast()
        vid = c.voice_id('Roquat')
        self.assertNotEqual(vid, c.update_voice('Roquat', description='Someone else.').voice_id('Roquat'))
        reseeded = c.update_voice('Roquat', reseed=True)
        self.assertNotEqual(vid, reseeded.voice_id('Roquat'))
        self.assertEqual(reseeded.characters['Roquat']['source'], 'user')
        data = c.to_json()
        data['accent'] = 'British English accent'
        self.assertNotEqual(vid, tts_qwen.Cast(data).voice_id('Roquat'))

    def test_set_role_merges_and_unmerges(self):
        c = self.cast().set_role('the gnome king', 'Roquat')
        self.assertEqual(c.resolve('The Gnome King'), 'Roquat')
        # merging a character into another moves its names along
        c = c.set_role('Lord Roquat', 'own', 'A booming lord.')
        self.assertIn('Lord Roquat', c.characters)
        c = c.set_role('Mara', 'Lord Roquat')
        self.assertNotIn('Mara', c.characters)
        self.assertEqual(c.resolve('Mara'), 'Lord Roquat')
        c = c.set_role('Lord Roquat', 'Roquat')  # Lord Roquat goes away; Mara follows to Roquat
        self.assertEqual((c.resolve('Mara'), c.resolve('Lord Roquat')), ('Roquat', 'Roquat'))
        c = c.set_role('Mara', None)
        self.assertFalse(c.decided('Mara'))
        c = c.set_role('the crowd', N)
        self.assertEqual(c.resolve('the crowd'), N)
        with self.assertRaises(ValueError):
            c.set_role('x', 'Nobody')
        with self.assertRaises(ValueError):
            c.update_voice('Roquat', description='   ')

    def test_upgrade_from_presets(self):
        c = tts_qwen.Cast({'narrator': 'ryan', 'dialogue': 'narrator',
                           'speakers': {'Roquat|Lord Roquat': {'voice': 'uncle_fu', 'source': 'auto'}, 'Mara': 'narrator'}})
        self.assertIn('man', c.voices[N]['description'])
        self.assertEqual(c.resolve('Lord Roquat'), 'Roquat')
        self.assertEqual(c.characters['Roquat']['source'], 'auto')
        self.assertEqual(c.resolve('Mara'), N)

    def test_save_load(self):
        path = Path(tempfile.mkdtemp()) / 'b.cast.json'
        tts_qwen.save_cast(path, self.cast())
        self.assertEqual(tts_qwen.load_cast(path).resolve('lord roquat'), 'Roquat')
        self.assertEqual(tts_qwen.load_cast(path.with_name('none.json')).voices[N], tts_qwen.DEFAULT_VOICES[N])

    def test_suggest_with_llm(self):
        speakers = [('Roquat', 10, '“Silence!”'), ('Evoldo', 11, '“Why Alice?”'), ('the gnome king', 2, '“Go.”'),
                    ('everyone', 3, '“Hooray!”'), ('Kept', 3, '“Mine.”')]
        llm = FakeEngine(script=[json.dumps({'characters': [
            {'names': ['the gnome king', 'Roquat', 'Invented'], 'is_character': True, 'gender': 'male', 'age': 'old'},
            {'names': ['Evoldo'], 'is_character': True, 'gender': 'male', 'age': 'adult'},
            {'names': ['everyone'], 'is_character': False, 'gender': 'unknown', 'age': 'unknown'},
            {'names': ['Kept'], 'is_character': True, 'gender': 'female', 'age': 'young'}]}),
            json.dumps({'characters': [{'name': 'roquat', 'gender': 'male', 'age': 'old',
                                        'voice': 'An ancient, deep, gravelly voice.'}]})])  # Evoldo left out
        base = tts_qwen.Cast({'version': 2, 'characters': {'Kept': {'description': 'Mine.', 'source': 'user'}}})
        c = tts_qwen.suggest_cast(base, speakers, llm)
        self.assertEqual(c.characters['Kept']['description'], 'Mine.')  # hand-set entries stay
        self.assertEqual(c.characters['Roquat']['description'], 'An ancient, deep, gravelly voice.')  # most lines = name
        self.assertEqual(c.resolve('the gnome king'), 'Roquat')
        self.assertEqual(c.resolve('everyone'), O)
        self.assertNotIn('Invented', c.map)
        self.assertEqual(c.characters['Roquat']['described_from'], 'book')
        self.assertEqual(c.characters['Evoldo']['source'], 'auto')
        self.assertTrue(c.characters['Evoldo']['description'].startswith('A man'))  # not described: fallback
        self.assertEqual(llm.calls, 3)  # grouping, one description batch, then a retry for skipped Evoldo

    def test_suggest_without_llm_or_when_it_fails(self):
        speakers = [('A', 5, ''), ('B', 4, ''), ('C', 1, '')]
        for llm in (None, FakeEngine(script=[RuntimeError('down')])):
            c = tts_qwen.suggest_cast(tts_qwen.Cast(), speakers, llm, max_characters=2, log=lambda *_: None)
            self.assertEqual(sorted(c.characters), ['A', 'B'])
            self.assertFalse(c.decided('C'))  # beyond max_characters: the "other characters" voice
            self.assertNotEqual(c.characters['A']['seed'], c.characters['B']['seed'])

    def test_book_speakers(self):
        store = ann.AnnotationStore(Path(tempfile.mkdtemp()) / 'a.json')
        store.data['chapters'] = {'1': {'paragraphs': {
            '0': {'spans': [span('dialogue', speaker='Mara', text='“Father?”'), span('narration'),
                            span('dialogue', speaker='Mara', text='“Up there?”')]},
            '1': {'spans': [span('dialogue', speaker='Tom', text='“Here.”'),
                            span('dialogue', speaker='Tom', text='“treatments”', as_narration=True)]}}}}
        self.assertEqual(tts_qwen.book_speakers(store), [('Mara', 2, '“Up there?”'), ('Tom', 1, '“Here.”')])


class RecordingLLM:
    """Answers with scripted JSON and records the prompts it was sent."""
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def check(self):
        pass

    def chat_json(self, system, user, schema, max_tokens=None):
        self.prompts.append((system, user))
        return json.dumps(self.answers.pop(0)) if self.answers else '{}'


def story_store():
    store = ann.AnnotationStore(Path(tempfile.mkdtemp()) / 'a.json', book={'title': 'Alice of Oz', 'creator': 'T. Sullivan'})
    p = lambda text, spans: {'text': text, 'spans': spans}
    store.data['chapters'] = {
        '2': {'paragraphs': {
            '0': p('Roquat descended the steps. His voice was like grinding stone, heavy and powerful.',
                   [span('narration', text='Roquat descended the steps. His voice was like grinding stone, heavy and powerful.')]),
            '1': p('“You cannot see it, can you?” Roquat murmured, his ancient eyes narrowing.',
                   [span('dialogue', speaker='Roquat', text='“You cannot see it, can you?”'),
                    span('narration', text='Roquat murmured, his ancient eyes narrowing.')]),
            '2': p('The gardener planted roses along the wall all morning long.',
                   [span('narration', text='The gardener planted roses along the wall all morning long.')]),
            '3': p('“And reclaim Oz with her power, at long last,” said the gnome king.',
                   [span('dialogue', speaker='the gnome king', text='“And reclaim Oz with her power, at long last,”'),
                    span('narration', text='said the gnome king.')])}},
        '10': {'paragraphs': {
            '0': p('Far away, Roquat waited in the dark beneath the mountain, old as the rock itself.',
                   [span('narration', text='Far away, Roquat waited in the dark beneath the mountain, old as the rock itself.')])}}}
    return store


class DescribeTest(unittest.TestCase):
    def test_evidence(self):
        ev = tts_qwen.character_evidence(story_store(), ['Roquat', 'the gnome king'])
        self.assertEqual(ev['lines'], ['“You cannot see it, can you?”', '“And reclaim Oz with her power, at long last,”'])
        joined = ' | '.join(ev['narration'])
        self.assertIn('His voice was like grinding stone', joined)  # a mention, found by name
        self.assertIn('murmured, his ancient eyes', joined)          # attribution next to a line
        self.assertIn('old as the rock itself', joined)              # a later chapter
        self.assertNotIn('gardener', joined)

    def test_describe_uses_the_book_and_keeps_unanswered(self):
        cast = tts_qwen.Cast({'version': 2, 'characters': {'Roquat': {'description': 'Old.'}, 'Mara': {'description': 'Kept.'}},
                              'map': {'the gnome king': 'Roquat'}})
        llm = RecordingLLM({'characters': [{'name': 'Roquat', 'gender': 'male', 'age': 'old',
                                            'voice': 'An ancient voice like grinding stone, heavy and slow.'}]})
        out = tts_qwen.describe_characters(cast, ['Roquat', 'Mara', 'Nobody'], story_store(), llm)
        self.assertEqual(out.characters['Roquat']['description'], 'An ancient voice like grinding stone, heavy and slow.')
        self.assertEqual(out.characters['Mara']['description'], 'Kept.')
        system, user = llm.prompts[0]
        self.assertIn('BOOK: "Alice of Oz" by T. Sullivan', user)
        self.assertIn('CHARACTER: Roquat (also called: the gnome king)', user)
        self.assertIn('like grinding stone', user)
        self.assertIn('CHARACTER: Mara', user)
        self.assertNotIn('Nobody', user)
        self.assertIn('accent', system)

    def test_tidy_description(self):
        self.assertEqual(tts_qwen.tidy_description('Alice should have a clear, youthful voice.', ['Alice']),
                         'A clear, youthful voice.')
        self.assertEqual(tts_qwen.tidy_description("Roquat's voice sounds like grinding stone.", ['Roquat']),
                         'Grinding stone.')
        long = 'A man with a voice. ' * 30
        out = tts_qwen.tidy_description(long)
        self.assertLessEqual(len(out), 300)
        self.assertTrue(out.endswith('.'))

    def test_batches_and_failures(self):
        cast = tts_qwen.Cast({'version': 2, 'characters': {f'C{i}': {'description': 'x.'} for i in range(6)}})
        llm = RecordingLLM()  # answers '{}' (nothing usable)
        out = tts_qwen.describe_characters(cast, [f'C{i}' for i in range(6)], story_store(), llm, batch=4)
        self.assertEqual(len(llm.prompts), 2 + 6)  # two batches, then each unanswered character once more
        self.assertEqual(out.characters['C0']['description'], 'x.')

        class Broken(RecordingLLM):
            def chat_json(self, *a):
                raise RuntimeError('down')
        out = tts_qwen.describe_characters(cast, ['C0'], story_store(), Broken(), log=lambda *_: None)
        self.assertEqual(out.characters['C0']['description'], 'x.')


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.emap = emotion.EmotionMap.load(None)
        self.emap.narration_intensity = 0.5

    def test_reference_emotion(self):
        r = lambda **kw: tts_qwen.reference_emotion(span(**kw), self.emap)
        self.assertEqual(r(type_='dialogue', emotion_='angry', intensity=0.9), 'angry')
        self.assertEqual(r(type_='dialogue', emotion_='angry', intensity=0.3), 'neutral')
        self.assertEqual(r(type_='narration', emotion_='tense', intensity=0.7), 'neutral')  # 0.35 after scaling
        self.assertEqual(r(type_='narration', emotion_='sad', intensity=1.0), 'sad')
        self.assertTrue(all(len(t.split()) >= 15 for t in tts_qwen.REFERENCE_LINES.values()))

    def test_design_instruct_and_user_map(self):
        q = tts_qwen.qwen_settings(self.emap)
        self.assertEqual(tts_qwen.design_instruct('A man.', 'standard American English accent', 'neutral', q),
                         'A man, with a standard American English accent. Calm, natural, neutral delivery.')
        self.assertEqual(tts_qwen.design_instruct('A man.', 'x accent', 'angry', q),
                         'A man, with a x accent. Angry, sharp and forceful.')
        tmp = Path(tempfile.mkdtemp()) / 'm.yaml'
        tmp.write_text('qwen:\n  clone_min_intensity: 0.1\n  styles:\n    sad: "mournful"\n')
        emap = emotion.EmotionMap.load(tmp)
        q = tts_qwen.qwen_settings(emap)
        self.assertEqual(tts_qwen.reference_emotion(span('dialogue', 'sad', 0.2), emap, q), 'sad')
        self.assertTrue(tts_qwen.design_instruct('A.', 'b', 'sad', q).endswith('Mournful.'))
        self.assertIn('Warm and cheerful', tts_qwen.design_instruct('A.', 'b', 'happy', q))  # others keep defaults

    def test_qwen_section_does_not_change_kokoro_fingerprint(self):
        a = emotion.EmotionMap.load(None)
        b = emotion.EmotionMap(dict(a.raw, qwen={'clone_min_intensity': 0.9}))
        self.assertEqual(a.fingerprint(), b.fingerprint())


def fixture_chapter(emotion_='tense', intensity=0.6):
    doc = (FIXTURES / 'emotion_story' / 'OEBPS' / 'chapter_1.xhtml').read_bytes()
    paras = seg.paragraphs_from_xhtml(doc)
    anns = [ann.merge_narration(p, [dict(s, speaker='Mara' if s['type'] == 'dialogue' else None, emotion=emotion_,
                                         intensity=intensity, pause_after_ms=200 if s['type'] == 'dialogue' else 0)
                                    for s in ann.fallback_spans(p.spans)]) for p in paras]
    return doc, paras, anns


MARA = {'version': 2, 'characters': {'Mara': {'description': 'A young woman.', 'seed': 5}}}


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.emap = emotion.EmotionMap.load(None)
        self.emap.narration_intensity = 0.5  # narration tense 0.6 -> 0.3: below clone_min_intensity
        self.doc, self.paras, self.anns = fixture_chapter()

    def test_plan(self):
        cast = tts_qwen.Cast(MARA)
        units = tts_qwen.plan_chapter(self.emap, cast, self.paras, self.anns, intro_text='Book – Author.\n\n')
        self.assertEqual((units[0]['role'], units[0]['para'], units[0]['ref']), (N, None, 'neutral'))
        para2 = [u for u in units if u['para'] == 2]
        self.assertEqual([u['role'] for u in para2], ['Mara', N, 'Mara'])
        self.assertEqual([u['ref'] for u in para2], ['tense', 'neutral', 'tense'])
        self.assertEqual(para2[0]['voice'], cast.voice_id('Mara'))
        self.assertEqual(para2[0]['pause_before_ms'], 450)
        self.assertEqual(para2[1]['pause_before_ms'], 0)
        for u in units[1:]:
            p = self.paras[u['para']]
            self.assertEqual(p.text[u['base']:u['base'] + len(u['text'])], u['text'])
        brk = next(p.index for p in self.paras if p.scene_break_before)
        self.assertEqual(next(u for u in units if u['para'] == brk)['pause_before_ms'], 1600)
        self.assertEqual(tts_qwen.references_needed(units), {(N, 'neutral'), ('Mara', 'tense')})

    def test_long_spans_are_split_at_sentences(self):
        p = seg.paragraphs_from_text(' '.join(f'Sentence number {k} is here and it goes on a while.' for k in range(20)))[0]
        units = tts_qwen.plan_chapter(self.emap, tts_qwen.Cast(), [p], [ann.fallback_spans(p.spans)])
        self.assertGreater(len(units), 1)
        self.assertTrue(all(len(u['text']) <= tts_qwen.MAX_UNIT_CHARS for u in units))
        self.assertEqual(' '.join(u['text'] for u in units), p.text)

    def test_fingerprint_only_changes_for_chapters_a_cast_edit_touches(self):
        fp = lambda cast: tts_qwen.chapter_fingerprint(tts_qwen.plan_chapter(self.emap, cast, self.paras, self.anns), 'm')
        base = tts_qwen.Cast(MARA)
        self.assertEqual(fp(base), fp(base.set_role('Someone Else', 'own')))
        self.assertNotEqual(fp(base), fp(base.update_voice('Mara', reseed=True)))
        self.assertNotEqual(fp(base), fp(base.set_role('Mara', O)))


class BankAndSynthesisTest(unittest.TestCase):
    def test_bank_makes_missing_clips_once_and_synthesis_clones_them(self):
        emap = emotion.EmotionMap.load(None)
        emap.narration_intensity = 0.5
        doc, paras, anns = fixture_chapter()
        cast = tts_qwen.Cast(MARA)
        units = tts_qwen.plan_chapter(emap, cast, paras, anns, intro_text='Intro.')
        bank = tts_qwen.VoiceBank(Path(tempfile.mkdtemp()) / 'v', cast, tts_qwen.qwen_settings(emap))
        fake = FakeQwen()
        loads = []
        factory = lambda: loads.append(1) or fake
        self.assertEqual(bank.ensure(factory, tts_qwen.references_needed(units), log=lambda *_: None), 2)
        self.assertEqual(bank.ensure(factory, tts_qwen.references_needed(units), log=lambda *_: None), 0)
        self.assertEqual(len(loads), 1)  # the designer only loads when something is missing
        text, instruct, seed = next(d for d in fake.designs if 'Tense' in d[1])
        self.assertEqual((text, seed), (tts_qwen.REFERENCE_LINES['tense'], 5))
        self.assertTrue(instruct.startswith('A young woman, with a standard American English accent.'))
        meta = json.loads((bank.path('Mara', 'tense').parent / 'meta.json').read_text())
        self.assertEqual(meta['description'], 'A young woman.')

        timing = {}
        audio = tts_qwen.synthesize_chapter(fake, bank, units, paras, timing=timing, aligner=FakeAligner())
        self.assertEqual(len(fake.prompts), 2)  # one clone prompt per reference clip, reused
        prompts = {u['ref']: p for (t, p), u in zip(fake.clones[0], units)}
        self.assertEqual(prompts['tense']['ref_text'], tts_qwen.REFERENCE_LINES['tense'])
        total = sum(len(a) for a in audio) / SR
        self.assertAlmostEqual(timing['duration'], total, places=2)
        self.assertAlmostEqual(timing['intro_end'], 0.05 * len('Intro.'), places=3)
        last = 0
        for s in timing['sentences']:
            self.assertGreaterEqual(s['t0'], last - 1e-6)
            last = s['t1']
            for ws, we, t0, t1 in s['w']:
                self.assertTrue(s['s'] <= ws < we <= s['e'])
        self.assertEqual({s['b'] for s in timing['sentences']}, {p.block_index for p in paras})


class CloneBatchingTest(unittest.TestCase):
    def make(self, fail_over=None):
        m = tts_qwen.QwenModel.__new__(tts_qwen.QwenModel)
        m.torch, m.device, m.batch_size, m.max_batch_chars, m.sample_rate = torch, 'cpu', 3, 50, SR
        m.lock, m.batches = threading.Lock(), []

        def clone(texts, prompts):
            assert isinstance(texts, list) and isinstance(prompts, list), 'qwen_tts needs lists'
            if fail_over and len(texts) > fail_over:
                raise torch.OutOfMemoryError('simulated')
            m.batches.append(list(texts))
            return [np.full(len(t), 1.0, dtype=np.float32) for t in texts]
        m._clone = clone
        return m

    def test_batches_by_count_and_chars_and_keeps_order(self):
        m = self.make()
        out = m.clone([('x' * n, 'p') for n in (30, 5, 6, 7, 8, 40)], seed=None)
        self.assertEqual([len(a) for a in out], [30, 5, 6, 7, 8, 40])
        self.assertTrue(all(len(b) <= 3 and sum(map(len, b)) <= 50 or len(b) == 1 for b in m.batches))

    def test_out_of_memory_splits_the_batch(self):
        m = self.make(fail_over=1)
        with mock.patch('builtins.print'):
            self.assertEqual([len(a) for a in m.clone([('a' * k, 'p') for k in (1, 2, 3)], seed=None)], [1, 2, 3])
        self.assertTrue(all(len(b) == 1 for b in m.batches))

    def test_later_batches_stay_smaller_after_out_of_memory(self):
        m = self.make(fail_over=2)
        attempts = []
        real = m._clone
        m._clone = lambda texts, prompts: attempts.append(len(texts)) or real(texts, prompts)
        with mock.patch('builtins.print'):
            out = m.clone([('x' * 5, 'p') for _ in range(9)], seed=None)
        self.assertEqual(len(out), 9)
        self.assertEqual(m.batch_size, 1)  # 3 failed, halves of 1 and 2 -> limit 1 from then on
        self.assertEqual(attempts.count(3), 1)  # only the first batch was tried at full size


class TuningTest(unittest.TestCase):
    def test_batch_limits_and_compile(self):
        props = lambda gb: type('P', (), {'total_memory': gb * 2**30})()
        with mock.patch('torch.cuda.get_device_properties', return_value=props(12)):
            self.assertEqual(tts_qwen.batch_limits('cuda:1'), (12, 1400))
        with mock.patch('torch.cuda.get_device_properties', return_value=props(8)):
            self.assertEqual(tts_qwen.batch_limits('cuda:0'), (6, 700))
        self.assertEqual(tts_qwen.batch_limits('cpu'), (4, 500))
        with mock.patch.dict('os.environ', {'VIBETOME_QWEN_BATCH': '8/900'}):
            self.assertEqual(tts_qwen.batch_limits('cuda:0'), (8, 900))
        self.assertTrue(tts_qwen.should_compile('cuda:1', 12))
        self.assertFalse(tts_qwen.should_compile('cuda:0', 6))
        self.assertFalse(tts_qwen.should_compile('cpu', 12))
        with mock.patch.dict('os.environ', {'VIBETOME_QWEN_COMPILE': 'off'}):
            self.assertFalse(tts_qwen.should_compile('cuda:1', 12))
        with mock.patch.dict('os.environ', {'VIBETOME_QWEN_COMPILE': 'on'}):
            self.assertTrue(tts_qwen.should_compile('cuda:0', 6))


class CastApiTest(unittest.TestCase):
    """The web UI's Voices panel (vibetome/web/cast_edits.py via JobStore.cast)."""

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
            span('dialogue', speaker='the gnome king', text='“Mine.”'), span('dialogue', speaker='Mara', text='“Father?”'),
            span('dialogue', speaker='everyone', text='“Hooray!”')]}}}}
        side.save()

    def rows(self, v):
        return {r['name']: r for r in v['speakers']}

    def test_describe_action(self):
        self.store.cast(self.jid, 'save', speakers={'Roquat': {'as': 'own'}})
        with mock.patch('vibetome.llm_ollama.OllamaEngine', return_value=RecordingLLM(
                {'characters': [{'name': 'Roquat', 'gender': 'male', 'age': 'old', 'voice': 'A booming voice.'}]})):
            v = self.store.cast(self.jid, 'describe', name='Roquat')
        row = self.rows(v)['Roquat']
        self.assertEqual((row['description'], row['source'], row['described_from']), ('A booming voice.', 'auto', 'book'))
        with self.assertRaises(ValueError):
            self.store.cast(self.jid, 'describe', name='Mara')  # no voice of its own

    def test_view_suggest_merge_and_edit(self):
        from vibetome.web import cast_edits
        v = self.store.cast(self.jid)
        self.assertFalse(v['saved'])
        self.assertEqual([(r['name'], r['lines'], r['as']) for r in v['speakers']],
                         [('Roquat', 2, None), ('the gnome king', 1, None), ('Mara', 1, None), ('everyone', 1, None)])
        llm = FakeEngine(script=[json.dumps({'characters': [
            {'names': ['Roquat', 'the gnome king'], 'is_character': True, 'gender': 'male', 'age': 'old'},
            {'names': ['Mara'], 'is_character': True, 'gender': 'female', 'age': 'young'},
            {'names': ['everyone'], 'is_character': False, 'gender': 'unknown', 'age': 'unknown'}]}),
            json.dumps({'characters': [{'name': 'Roquat', 'gender': 'male', 'age': 'old', 'voice': 'An old man, all gravel.'},
                                       {'name': 'Mara', 'gender': 'female', 'age': 'young', 'voice': 'A bright young woman.'}]})])
        rows = self.rows(cast_edits.suggest(self.store.dir(self.jid), llm))
        self.assertEqual((rows['Roquat']['as'], rows['Roquat']['merged'], rows['Roquat']['description']),
                         ('own', ['the gnome king'], 'An old man, all gravel.'))
        self.assertEqual((rows['the gnome king']['as'], rows['everyone']['as']), ('Roquat', O))
        # merge Mara into Roquat, then make her her own character again, with a new description
        rows = self.rows(self.store.cast(self.jid, 'save', speakers={'Mara': {'as': 'Roquat'}}))
        self.assertEqual(rows['Mara']['as'], 'Roquat')
        v = self.store.cast(self.jid, 'save', speakers={'Mara': {'as': 'own', 'description': 'A girl of ten.'}})
        self.assertEqual(self.rows(v)['Mara']['description'], 'A girl of ten.')
        seed = self.rows(v)['Mara']['seed']
        v = self.store.cast(self.jid, 'save', accent='British English accent', narrator={'description': 'An old storyteller.'},
                            speakers={'Mara': {'reseed': True}})
        self.assertEqual((v['accent'], v['narrator']['description']), ('British English accent', 'An old storyteller.'))
        self.assertNotEqual(self.rows(v)['Mara']['seed'], seed)
        self.assertIn('Mara', v['characters'])
        with self.assertRaises(ValueError):
            self.store.cast(self.jid, 'save', speakers={'everyone': {'description': 'x'}})  # no own voice
        self.store.get(self.jid)['state'] = 'running'
        with self.assertRaises(ValueError):
            self.store.cast(self.jid, 'save', accent='x')
        self.assertEqual(self.store.cast(self.jid)['accent'], 'British English accent')  # viewing still works

    def test_preview_makes_the_clip_once(self):
        from vibetome.web import cast_edits
        fake = FakeQwen()
        self.store.cast(self.jid, 'save', speakers={'Roquat': {'as': 'own'}, 'the gnome king': {'as': 'Roquat'}})
        with mock.patch.object(tts_qwen, 'shared_model', return_value=fake):
            p1 = self.store.cast(self.jid, 'preview', name='the gnome king', emotion='angry')
            p2 = self.store.cast(self.jid, 'preview', name='Roquat', emotion='angry')
            self.store.cast(self.jid, 'preview', name='@narrator')
        self.assertEqual(p1, p2)  # a merged name previews its character's voice
        self.assertTrue(p1.exists() and p1.name == 'angry.wav')
        self.assertEqual(len(fake.designs), 2)
        self.assertTrue(self.rows(self.store.cast(self.jid))['Roquat']['has_clip'] is False)  # neutral not made yet
        self.store.get(self.jid)['state'] = 'running'
        with self.assertRaises(ValueError):  # no new clips while the GPU is busy...
            self.store.cast(self.jid, 'preview', name='Mara')
        self.assertEqual(self.store.cast(self.jid, 'preview', name='Roquat', emotion='angry'), p1)  # ...existing ones play


class MultiGpuTest(unittest.TestCase):
    """core.synthesize_qwen_chapters: chapters cloned on several devices at once."""

    def chapters(self, n=5):
        from vibetome import core
        tmp = Path(tempfile.mkdtemp())
        emap = emotion.EmotionMap.load(None)
        _, paras, anns = fixture_chapter()
        cast = tts_qwen.Cast(MARA)
        bank = tts_qwen.VoiceBank(tmp / 'v', cast, tts_qwen.qwen_settings(emap))
        out = []
        for i in range(1, n + 1):
            c = type('Ch', (), {})()
            c.chapter_index, c.emo_paragraphs, c.ra_blocks = i, paras, None
            c.qwen_units = tts_qwen.plan_chapter(emap, cast, paras[:i + 1], anns[:i + 1])
            c.qwen_wav, c.qwen_fingerprint = tmp / f'ch{i}.qwen.wav', f'fp{i}'
            out.append((i, c))
        bank.ensure(lambda: FakeQwen(), set().union(*(tts_qwen.references_needed(c.qwen_units) for _, c in out)),
                    log=lambda *_: None)
        stats = type('S', (), {'processed_chars': 0, 'total_chars': 10**6, 'chars_per_sec': 13, 'progress': 0, 'eta': ''})()
        return core, out, bank, stats

    def run_with(self, models, n=5, events=None):
        core, chs, bank, stats = self.chapters(n)

        def shared(dev, kind, lang):
            m = models[dev]
            if isinstance(m, Exception):
                raise m
            return m
        with mock.patch.object(tts_qwen, 'shared_model', side_effect=shared), \
                mock.patch('builtins.print'):
            core.synthesize_qwen_chapters(chs, list(models), bank, 'English', False, stats,
                                          (lambda n, **kw: events.append((n, kw))) if events is not None else None)
        return chs

    def test_two_devices_share_the_chapters(self):
        a, b, events = FakeQwen(), FakeQwen(), []
        chs = self.run_with({'cuda:0': a, 'cuda:1': b}, events=events)
        self.assertTrue(all(c.qwen_wav.exists() and c.qwen_done for _, c in chs))
        self.assertEqual(len(a.clones) + len(b.clones), 5)
        self.assertEqual(sorted(c.qwen_wav.with_suffix('.fingerprint').read_text() for _, c in chs),
                         [f'fp{i}' for i in range(1, 6)])
        started = [kw['chapter_index'] for n, kw in events if n == 'CORE_CHAPTER_STARTED']
        self.assertEqual(started[0], 5)  # longest first
        self.assertEqual(sorted(started), [1, 2, 3, 4, 5])

    def test_a_device_that_cannot_load_sits_out(self):
        a = FakeQwen()
        chs = self.run_with({'cuda:0': RuntimeError('CUDA out of memory'), 'cuda:1': a})
        self.assertEqual(len(a.clones), 5)
        self.assertTrue(all(c.qwen_wav.exists() for _, c in chs))

    def test_out_of_memory_hands_the_chapter_on(self):
        class OOM(FakeQwen):
            def clone(self, items, on_batch=None):
                raise torch.OutOfMemoryError('simulated')
        a = FakeQwen()
        chs = self.run_with({'cuda:0': OOM(), 'cuda:1': a})
        self.assertTrue(all(c.qwen_wav.exists() for _, c in chs))
        self.assertEqual(len(a.clones), 5)

    def test_errors_stop_everything(self):
        class Boom(FakeQwen):
            def clone(self, items, on_batch=None):
                raise ValueError('cancelled')
        with self.assertRaises(ValueError):
            self.run_with({'cuda:0': Boom(), 'cuda:1': Boom()})
        with self.assertRaises(RuntimeError):  # no device can load at all
            self.run_with({'cuda:0': RuntimeError('x'), 'cuda:1': RuntimeError('y')})

    def test_log_inheritance(self):
        from vibetome.web.jobs import _ThreadTee
        import io as _io
        tee, log = _ThreadTee(_io.StringIO()), _io.StringIO()
        tee.attach(log)
        parent = threading.get_ident()

        def child():
            tee.inherit(parent)
            tee.write('from the GPU thread\n')
            tee.detach()
        t = threading.Thread(target=child)
        t.start()
        t.join()
        self.assertIn('from the GPU thread', log.getvalue())


class ReleaseLLMTest(unittest.TestCase):
    def test_unload_only_when_loaded(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from vibetome.llm_ollama import OllamaEngine
        calls = []

        class H(BaseHTTPRequestHandler):
            loaded = True
            log_message = lambda *a: None

            def reply(self, obj):
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                calls.append(self.path)
                self.reply({'models': [{'name': 'm:14b'}] if H.loaded else []})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                calls.append((self.path, body))
                self.reply({})
        server = ThreadingHTTPServer(('127.0.0.1', 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            eng = OllamaEngine(url=f'http://127.0.0.1:{server.server_address[1]}', model='m:14b')
            self.assertTrue(eng.unload())
            self.assertEqual(calls[-1], ('/api/generate', {'model': 'm:14b', 'keep_alive': 0}))
            H.loaded = False
            calls.clear()
            self.assertFalse(eng.unload())
            self.assertEqual(calls, ['/api/ps'])  # no request that would load it
        finally:
            server.shutdown()
        self.assertFalse(OllamaEngine(url='http://127.0.0.1:9', model='x').unload())  # unreachable: no error

    def test_answers_are_capped(self):
        from vibetome.llm_ollama import OllamaEngine, LLMError
        eng, sent = OllamaEngine(url='http://x', model='m'), []

        def fake(path, payload=None, timeout=None):
            sent.append((payload['options']['num_predict'], timeout))
            return {'message': {'content': '{}'}, 'done_reason': reply}
        eng._request = fake
        reply = 'stop'
        self.assertEqual(eng.chat_json('s', 'u', {}, max_tokens=300), '{}')
        self.assertEqual(sent[-1], (300, eng.LOAD_SECONDS + 30))  # the timeout scales with the cap
        eng.chat_json('s', 'u', {})
        self.assertEqual(sent[-1][0], eng.DEFAULT_MAX_TOKENS)
        reply = 'length'  # a rambling answer fails at once (and is retried) instead of timing out
        with self.assertRaisesRegex(LLMError, 'ran past 300 tokens'):
            eng.chat_json('s', 'u', {}, max_tokens=300)
        self.assertEqual(OllamaEngine(url='http://x', timeout=42).timeout_for(5000), 42)

    def test_annotation_budget_follows_span_count(self):
        caps = []

        class Capped(FakeEngine):
            def chat_json(self, system, user, schema, max_tokens=None):
                caps.append(max_tokens)
                return super().chat_json(system, user, schema)
        text = 'He said, “Go.” She left.'
        para = seg.Paragraph(0, text, spans=seg.split_spans(text))
        ann.annotate_paragraph(Capped(), para, log=lambda *_: None)
        self.assertEqual(caps, [150 + ann.SPAN_TOKENS * len(para.spans)])

    def test_casting_model_replaces_the_annotation_model(self):
        from vibetome import core
        with mock.patch.object(core, 'release_llm') as rel:
            core.switch_llm(None, 'u', 'small', 'big')
            rel.assert_called_once_with(None, 'u', 'small')
            rel.reset_mock()
            for same in ('small', None, ''):
                core.switch_llm(None, 'u', 'small', same)
            core.switch_llm(object(), 'u', 'small', 'big')  # an engine object does both jobs
            rel.assert_not_called()


class AllGpusSchedulingTest(unittest.TestCase):
    def test_all_gpus_book_and_single_gpu_books_never_share_a_card(self):
        from vibetome.web import jobs as jobsmod
        tmp = Path(tempfile.mkdtemp())
        store = jobsmod.JobStore(tmp / 'data', ['cuda:0', 'cuda:1', 'cpu'], 'cuda:0')
        self.assertIn('gpus', store.devices)
        self.assertEqual(store.reserved('gpus'), ['cuda:0', 'cuda:1'])
        self.assertNotIn('gpus', jobsmod.JobStore(tmp / 'd2', ['cuda:0', 'cpu'], 'cuda:0').devices)
        src = build(FIXTURES / 'emotion_story', tmp / 's.epub').read_bytes()
        running, overlaps, lock = {}, [], threading.Lock()

        def fake_run(job):
            with lock:
                for d in store.reserved(job['device']):
                    if d in running:
                        overlaps.append((d, running[d], job['id']))
                    running[d] = job['id']
            time.sleep(0.15)
            with lock:
                for d in store.reserved(job['device']):
                    running.pop(d, None)
                job['state'] = 'done'
        store._run = fake_run
        store.start_workers = lambda: None
        for dev in ('gpus', 'cuda:0', 'cuda:1', 'gpus'):
            job = store.create_from_upload('story.epub', src)
            store.start(job['id'], 'af_heart', 1.0, [c['index'] for c in job['chapters']][:1], device=dev)
        threads = [threading.Thread(target=store._worker_loop, args=(d,), daemon=True) for d in store.queues]
        for t in threads:
            t.start()
        deadline = time.time() + 10
        while time.time() < deadline and any(j['state'] != 'done' for j in store.jobs.values()):
            time.sleep(0.05)
        self.assertTrue(all(j['state'] == 'done' for j in store.jobs.values()))
        self.assertEqual(overlaps, [])


class CoreQwenTest(unittest.TestCase):
    """core.main(engine='qwen') end to end on the fixture book, with the models faked."""

    def test_prepare_only_annotates_casts_and_designs_voices(self):
        from vibetome import core
        tmp = Path(tempfile.mkdtemp())
        book = build(FIXTURES / 'emotion_story', tmp / 'story.epub')
        out = tmp / 'out'
        fake, kinds, events = FakeQwen(), [], []

        def shared(device, kind, language):
            kinds.append(kind)
            return fake
        with mock.patch.object(tts_qwen, 'shared_model', side_effect=shared), mock.patch.object(tts_qwen, 'release'):
            run = lambda: core.main(str(book), 'af_heart', False, 1.0, str(out), annotate_only=True, llm_engine=FakeEngine(),
                                    engine='qwen', chapter_numbers=[2], post_event=lambda n, **kw: events.append((n, kw)))
            run()
            self.assertTrue((out / 'story.annotations.json').exists())
            cast = tts_qwen.load_cast(out / 'story.cast.json')
            self.assertIn('Mara', cast.characters)
            clips = sorted((out / 'story.voices').glob('*/*.wav'))
            self.assertEqual([c.name for c in clips], ['neutral.wav'] * (2 + len(cast.characters)))
            self.assertEqual(len(fake.designs), len(clips))
            self.assertEqual((kinds, fake.clones), (['design'], []))  # no cloning, no audio
            self.assertFalse(list(out.glob('*.wav')) or (out / 'story.m4b').exists())
            steps = [kw.get('step') for n, kw in events if n == 'CORE_BUILDING']
            self.assertEqual(steps[0], 'cast')
            self.assertIn(('CORE_BUILDING', {'step': 'voices', 'done': len(clips), 'total': len(clips)}), events)
            from vibetome.web.jobs import building_message  # the web UI turns every one into a status line
            for n, kw in events:
                if n == 'CORE_BUILDING':
                    self.assertTrue(building_message(kw['step'], kw.get('done'), kw.get('total')))
            kinds.clear()
            run()  # everything is ready: nothing is designed again, no model loads
            self.assertEqual((kinds, len(fake.designs)), ([], len(clips)))

    def test_end_to_end_with_readalong_and_cast(self):
        from vibetome import core
        tmp = Path(tempfile.mkdtemp())
        book = build(FIXTURES / 'emotion_story', tmp / 'story.epub')
        out = tmp / 'out'
        fake = FakeQwen()
        kinds = []

        def shared(device, kind, language):
            kinds.append(kind)
            return fake
        with mock.patch.object(tts_qwen, 'shared_model', side_effect=shared), \
                mock.patch.object(tts_qwen, 'release'), \
                mock.patch.object(core, 'load_aligner', return_value=FakeAligner()):
            run = lambda: core.main(str(book), 'af_heart', False, 1.0, str(out), annotate=True, llm_engine=FakeEngine(),
                                    readalong='word', engine='qwen', chapter_numbers=[2])
            run()
            self.assertEqual(kinds, ['design', 'base'])  # references first, then cloning
            cast = json.loads((out / 'story.cast.json').read_text())
            self.assertIn('Mara', cast['characters'])  # annotated speakers were cast automatically
            self.assertTrue((out / 'story.m4b').exists())
            self.assertTrue(list((out / 'story.voices').glob('*/neutral.wav')))
            with zipfile.ZipFile(out / 'story_readalong.epub') as z:
                self.assertTrue(any(n.endswith('.smil') for n in z.namelist()))
            self.assertEqual(len(list(out.glob('*.qwen.wav'))), 1)
            self.assertEqual(len(list(out.glob('*.marks.json'))), 1)
            self.assertIn('title=Chapter 1\n', (out / 'chapters.txt').read_text())  # #2 is chapter_1.xhtml
            designs, clones = len(fake.designs), len(fake.clones)
            kinds.clear()
            run()  # nothing changed: no model is even loaded
            self.assertEqual((len(fake.designs), len(fake.clones), kinds), (designs, clones, []))
            cast['characters']['Mara']['description'] = 'An older woman with a low voice.'
            (out / 'story.cast.json').write_text(json.dumps(cast))
            run()  # a voice edit makes new clips and re-voices the chapter
            self.assertGreater(len(fake.designs), designs)
            self.assertEqual(len(fake.clones), clones + 1)


if __name__ == '__main__':
    unittest.main()
