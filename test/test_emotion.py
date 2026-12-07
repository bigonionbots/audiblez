"""Emotion annotation pass: segmenting, validation/fallback, blend math, emotion map, cache.
No TTS model or LLM needed. Run from test/: python -m unittest test_emotion"""
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch

from vibetome import annotations as ann
from vibetome import emotion
from vibetome import segmenter as seg
from vibetome.llm_ollama import LLMUnavailable

FIXTURE = Path(__file__).parent / 'fixtures' / 'emotion_story'


def chapter(n):
    return seg.paragraphs_from_xhtml((FIXTURE / 'OEBPS' / f'chapter_{n}.xhtml').read_bytes())


class FakeEngine:
    """Stands in for Ollama. `script` is a list of responses (str, or an exception to raise);
    once exhausted it answers validly, labelling dialogue 'tense' and narration 'neutral'."""
    name = 'fake'
    model = 'fake-model'

    def __init__(self, script=None, fail_after=None):
        self.script = list(script or [])
        self.calls = 0
        self.fail_after = fail_after

    def describe(self):
        return {'name': self.name, 'model': self.model}

    def check(self):
        pass

    def chat_json(self, system, user, schema, max_tokens=None):
        self.calls += 1
        if self.fail_after is not None and self.calls > self.fail_after:
            raise KeyboardInterrupt('simulated interruption')
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        types = re.findall(r'^\[(\d+)\] \((narration|dialogue)\)', user, re.M)
        return json.dumps({'spans': [
            {'index': int(i), 'type': t, 'speaker': 'Mara' if t == 'dialogue' else None,
             'emotion': 'tense' if t == 'dialogue' else 'neutral', 'intensity': 0.6,
             'pause_after_ms': 200 if t == 'dialogue' else 0} for i, t in types]})


# ---------------------------------------------------------------------------
# Segmenting
# ---------------------------------------------------------------------------

class SegmenterTest(unittest.TestCase):
    def test_paragraphs_and_scene_breaks_xhtml(self):
        ch1 = chapter(1)
        self.assertEqual(len(ch1), 9)
        self.assertEqual(ch1[0].text, 'Chapter 1: The Storm')
        self.assertEqual([p.index for p in ch1 if p.scene_break_before], [7])  # after "***"
        self.assertTrue(ch1[7].text.startswith('By dawn'))
        ch2 = chapter(2)
        # <hr/> and an empty <p>&#160;</p> both mark scene breaks
        self.assertEqual([p.text[:12] for p in ch2 if p.scene_break_before], ['That night M', 'The lamp was'])

    def test_dialogue_and_narration_spans(self):
        p = chapter(1)[2]
        self.assertEqual([(s.type, s.text) for s in p.spans], [
            ('dialogue', '“Father?”'),
            ('narration', 'she called. Her voice cracked—she hadn’t spoken since morning.'),
            ('dialogue', '“Father, are you up there?”'),
        ])

    def test_punctuation_preserved(self):
        for n in (1, 2):
            for p in chapter(n):
                joined = ''.join(s.text for s in p.spans)
                self.assertEqual(joined.replace(' ', ''), p.text.replace(' ', ''), p.text)
        p = chapter(1)[4]
        self.assertIn('“Come and look… but be careful.”', [s.text for s in p.spans])
        self.assertIn('“I’m here,”', [s.text for s in p.spans])  # inline <em> flattened, quotes kept

    def test_single_quote_dialogue_and_apostrophes(self):
        p = chapter(1)[8]
        self.assertEqual([s.type for s in p.spans], ['narration', 'dialogue', 'narration', 'dialogue'])
        self.assertEqual(p.spans[1].text, '‘We did everything we could,’')
        spans = seg.split_spans('It’s the captain’s log, isn’t it? The ’90s were hard.')
        self.assertEqual([s.type for s in spans], ['narration'])

    def test_unclosed_quote_runs_to_end(self):
        p = chapter(2)[1]
        self.assertEqual(p.spans[-1].type, 'dialogue')
        self.assertTrue(p.spans[-1].text.startswith('“Seven!'))
        self.assertTrue(p.spans[-1].text.endswith('and then—'))

    def test_wordless_narration_merged(self):
        spans = seg.split_spans('“Stop!” — “Now!”')
        self.assertEqual([s.text for s in spans], ['“Stop!” —', '“Now!”'])
        self.assertEqual([s.type for s in seg.split_spans('“Hello.” She smiled.')], ['dialogue', 'narration'])

    def test_image_only_blocks_are_scene_breaks(self):
        doc = b"""<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml"><head><title>t</title></head><body>
<h1>CHAPTER 1</h1>
<div class="chapter-art"><img src="art1.jpg" alt=""/></div>
<p>First paragraph.</p>
<p>Second paragraph.</p>
<div class="orn"><div><img src="ornament.jpg" alt=""/></div></div>
<p class="noindent">After the ornament.</p>
<p>Text with an <img src="inline.png" alt=""/> inline image is still text.</p>
<div class="end"><img src="end.jpg" alt=""/></div>
</body></html>"""
        ps = seg.paragraphs_from_xhtml(doc)
        self.assertEqual([p.text for p in ps], ['CHAPTER 1', 'First paragraph.', 'Second paragraph.',
                                                'After the ornament.', 'Text with an inline image is still text.'])
        self.assertEqual([p.scene_break_before for p in ps], [False, True, False, True, False])

    def test_paragraph_starting_mid_speech(self):
        spans = seg.split_spans('Tink, go wind up Tick-Tock! Gonna need his arms!” Nimmie said. “Hurry.”')
        self.assertEqual([(s.type, s.text) for s in spans], [
            ('dialogue', 'Tink, go wind up Tick-Tock! Gonna need his arms!”'),
            ('narration', 'Nimmie said.'),
            ('dialogue', '“Hurry.”')])
        # an ordinary paragraph is unaffected
        self.assertEqual([s.type for s in seg.split_spans('“Hi,” she said. “Bye.”')],
                         ['dialogue', 'narration', 'dialogue'])

    def test_plain_text(self):
        text = 'First para\nstill first.\n\nSecond “hi!” she said.\n\n\nAfter a gap.\n\n* * *\n\nAfter stars.'
        ps = seg.paragraphs_from_text(text)
        self.assertEqual([p.text for p in ps], ['First para still first.', 'Second “hi!” she said.',
                                                'After a gap.', 'After stars.'])
        self.assertEqual([p.scene_break_before for p in ps], [False, False, True, True])


# ---------------------------------------------------------------------------
# JSON validation and fallback
# ---------------------------------------------------------------------------

class ValidationTest(unittest.TestCase):
    def setUp(self):
        self.p = chapter(1)[2]  # dialogue, narration, dialogue

    def spans(self, over=None):
        over = over or {}
        items = [{'index': i, 'type': s.type, 'speaker': None, 'emotion': 'neutral', 'intensity': 0.3,
                  'pause_after_ms': 100} for i, s in enumerate(self.p.spans)]
        for i, item in enumerate(items):
            item.update(over.get(i, {}))
        return items

    def test_valid_and_normalized(self):
        items = self.spans({0: {'emotion': 'Fear', 'intensity': 1.7, 'speaker': 'Mara'},
                              1: {'speaker': 'Mara', 'pause_after_ms': '350'},
                              2: {'speaker': 'He', 'intensity': -2}})
        out = ann.validate_spans(json.dumps({'spans': list(reversed(items))}), self.p.spans)  # out of order
        self.assertEqual([o['emotion'] for o in out], ['fearful', 'neutral', 'neutral'])
        self.assertEqual(out[0]['intensity'], 1.0)
        self.assertEqual(out[2]['intensity'], 0.0)
        self.assertEqual(out[1]['pause_after_ms'], 350)
        self.assertEqual([o['speaker'] for o in out], ['Mara', None, None])  # narration never has a speaker
        self.assertEqual([o['text'] for o in out], [s.text for s in self.p.spans])

    def test_invalid(self):
        for bad in ['not json', '{"spans": "x"}', json.dumps({'spans': self.spans()[:2]}),
                    json.dumps({'spans': self.spans({1: {'emotion': 'grumpy'}})}),
                    json.dumps({'spans': self.spans({1: {'intensity': 'very'}})}),
                    json.dumps({'spans': self.spans({1: {'intensity': None}})})]:
            with self.assertRaises(ann.AnnotationError, msg=bad):
                ann.validate_spans(bad, self.p.spans)

    def test_retry_once_then_succeed(self):
        engine = FakeEngine(script=['{broken'])
        spans, status = ann.annotate_paragraph(engine, self.p, log=lambda *_: None)
        self.assertEqual((status, engine.calls), ('retried', 2))
        self.assertEqual(spans[0]['emotion'], 'tense')

    def test_fallback_to_neutral_after_two_failures(self):
        engine = FakeEngine(script=['{broken', json.dumps({'spans': []})])
        spans, status = ann.annotate_paragraph(engine, self.p, log=lambda *_: None)
        self.assertEqual((status, engine.calls), ('fallback', 2))
        self.assertEqual({s['emotion'] for s in spans}, {'neutral'})
        self.assertEqual([s['type'] for s in spans], ['dialogue', 'narration', 'dialogue'])

    def test_unavailable_engine_aborts(self):
        engine = FakeEngine(script=[LLMUnavailable('down')])
        with self.assertRaises(LLMUnavailable):
            ann.annotate_paragraph(engine, self.p, log=lambda *_: None)

    def test_prompt_contains_context_and_numbered_spans(self):
        ch = chapter(1)
        user = ann.build_user_prompt(ch[2], ch[1].text, ch[3].text)
        self.assertIn('PREVIOUS PARAGRAPH (context only):\nThe wind had been', user)
        self.assertIn('[1] (narration) she called.', user)
        self.assertIn('NEXT PARAGRAPH (context only):\nNo answer came.', user)


# ---------------------------------------------------------------------------
# Voice blending and the emotion map
# ---------------------------------------------------------------------------

class QuotedTermTest(unittest.TestCase):
    """Quotes around a term inside narration are not speech."""

    def kinds(self, text):
        return [(s.type, s.quoted_term, s.text) for s in seg.split_spans(text)]

    def test_detected(self):
        for text, term in [
            ('The “treatments” were designed to convince her.', '“treatments”'),
            ('This one had the number “13” painted in gold on it.', '“13”'),
            ('He pounded on the head of the “Z”-shaped serpent.', '“Z”'),
            ('Certainly not the ‘associated deliriums’—specifically, the dreams.', '‘associated deliriums’'),
        ]:
            terms = [t for kind, q, t in self.kinds(text) if q]
            self.assertEqual(terms, [term], text)

    def test_speech_is_not_a_term(self):
        for text in ['“Stop!” she cried.', '“Yes,” he said, “of course.”', 'She called out. “Father?”',
                     '“Treatments” sounded better than it was.',  # paragraph start: left as dialogue
                     '“I will go on, and on, and on', '”and then she left,” he finished.']:
            self.assertFalse(any(q for _, q, _ in self.kinds(text)), text)

    def para(self, text):
        return seg.paragraphs_from_text(text)[0]

    def test_validate_and_merge(self):
        p = self.para('The “treatments” were cruel. “Enough,” said Mara.')
        self.assertEqual([s.type for s in p.spans], ['narration', 'dialogue', 'narration', 'dialogue', 'narration'])
        llm = [{'index': k, 'type': s.type, 'speaker': 'Mara' if s.type == 'dialogue' else None,
                'emotion': 'sad' if k == 0 else 'angry', 'intensity': 0.5, 'pause_after_ms': 100 * k}
               for k, s in enumerate(p.spans)]
        spans = ann.validate_spans({'spans': llm}, p.spans)
        self.assertTrue(spans[1]['as_narration'])
        self.assertIsNone(spans[1]['speaker'])
        self.assertNotIn('as_narration', spans[3])  # real speech: the key is left out entirely
        merged = ann.merge_narration(p, spans)
        self.assertEqual([(m['type'], m['text']) for m in merged],
                         [('narration', 'The “treatments” were cruel.'), ('dialogue', '“Enough,”'),
                          ('narration', 'said Mara.')])
        self.assertEqual((merged[0]['emotion'], merged[0]['pause_after_ms']), ('sad', 200))

    def test_override_both_ways(self):
        p = self.para('The “treatments” were cruel.')
        base = [{'type': s.type, 'speaker': None, 'emotion': 'neutral', 'intensity': 0, 'pause_after_ms': 0}
                for s in p.spans]
        base[1]['as_narration'] = False  # the user says it is speech after all
        spans = ann.validate_spans({'spans': base}, p.spans)
        self.assertIs(spans[1]['as_narration'], False)
        self.assertEqual(len(ann.merge_narration(p, spans)), 3)
        q = self.para('She called it “home” in her letters, “Mother!” she cried.')
        base = [{'type': s.type, 'speaker': None, 'emotion': 'neutral', 'intensity': 0, 'pause_after_ms': 0}
                for s in q.spans]
        base[3]['as_narration'] = True
        spans = ann.validate_spans({'spans': base}, q.spans)
        self.assertEqual([m['text'] for m in ann.merge_narration(q, spans)],
                         ['She called it “home” in her letters, “Mother!” she cried.'])
        with self.assertRaises(ann.AnnotationError):
            ann.validate_spans({'spans': [dict(b, as_narration='yes') for b in base]}, q.spans)

    def test_annotations_without_terms_are_unchanged(self):
        p = self.para('“Stop!” she cried. The wind howled.')
        self.assertTrue(all('as_narration' not in s for s in ann.fallback_spans(p.spans)))


class FakePipeline:
    def __init__(self):
        self.loads = 0
        g = torch.Generator().manual_seed(0)
        self.packs = {v: torch.randn(510, 1, 256, generator=g) for v in ('af_heart', 'af_bella', 'am_adam')}

    def load_voice(self, name):
        self.loads += 1
        return self.packs[name]


class BlendTest(unittest.TestCase):
    def test_weighted_sum(self):
        fp = FakePipeline()
        out = emotion.blend_packs(fp.packs, {'af_heart': 0.7, 'af_bella': 0.3})
        expected = 0.7 * fp.packs['af_heart'] + 0.3 * fp.packs['af_bella']
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))
        self.assertEqual(tuple(out.shape), (510, 1, 256))  # rows still indexed by phoneme count
        self.assertIsInstance(out, torch.FloatTensor)  # what KPipeline.load_voice passes through

    def test_weights_normalized(self):
        fp = FakePipeline()
        out = emotion.blend_packs(fp.packs, {'af_heart': 2, 'af_bella': 1})
        self.assertTrue(torch.allclose(out, (2 * fp.packs['af_heart'] + fp.packs['af_bella']) / 3, atol=1e-6))

    def test_blender_caches(self):
        fp = FakePipeline()
        b = emotion.VoiceBlender(fp)
        first = b.get({'af_heart': 0.7, 'af_bella': 0.3})
        again = b.get({'af_bella': 0.30001, 'af_heart': 0.69999})  # same after rounding
        self.assertIs(first, again)
        self.assertEqual(fp.loads, 2)
        self.assertEqual(b.get({'am_adam': 1.0}), 'am_adam')  # single voice: name, Kokoro caches it

    def test_voice_specs_and_mixing(self):
        self.assertEqual(emotion.parse_voice_spec('af_heart'), {'af_heart': 1.0})
        self.assertEqual(emotion.parse_voice_spec('af_heart,af_bella'), {'af_heart': 0.5, 'af_bella': 0.5})
        self.assertEqual(emotion.parse_voice_spec({'a': 3, 'b': 1}), {'a': 0.75, 'b': 0.25})
        with self.assertRaises(ValueError):
            emotion.parse_voice_spec({'a': -1})
        m = emotion.mix_weights({'af_heart': 1.0}, {'af_bella': 1.0}, 0.25)
        self.assertAlmostEqual(m['af_heart'], 0.75)
        self.assertAlmostEqual(m['af_bella'], 0.25)


class EmotionMapTest(unittest.TestCase):
    def emap(self, extra=None):
        data = {
            'paragraph_pause_ms': 400, 'scene_break_ms': 1500,
            'dialogue_voice': 'af_bella',
            'speakers': {'Mara': {'af_heart': 0.5, 'af_bella': 0.5}, 'Dr. Lewis|the doctor': 'am_adam'},
            'emotions': {
                'neutral': {'speed': 1.0, 'pause_ms': 50, 'gain': 1.0},
                'sad': {'speed': 0.8, 'pause_ms': 450, 'gain': 0.9, 'voices': {'am_adam': 1.0}, 'mix': 0.4},
            },
        }
        data.update(extra or {})
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
            json.dump(data, f)
        return emotion.EmotionMap.load(f.name)

    def span(self, **kw):
        s = {'type': 'narration', 'speaker': None, 'emotion': 'sad', 'intensity': 0.5, 'pause_after_ms': 100}
        s.update(kw)
        return s

    def test_intensity_scales_around_neutral(self):
        m = self.emap()
        r0 = m.render(self.span(intensity=0.0), 'af_heart', speed=1.0)
        r5 = m.render(self.span(intensity=0.5), 'af_heart', speed=1.0)
        r1 = m.render(self.span(intensity=1.0), 'af_heart', speed=1.2)
        self.assertEqual((r0.speed, r0.pause_ms, r0.gain), (1.0, 150, 1.0))        # = neutral
        self.assertEqual((r5.speed, r5.pause_ms, r5.gain), (0.9, 350, 0.95))       # halfway
        self.assertEqual((r1.speed, r1.pause_ms), (round(1.2 * 0.8, 3), 550))       # full, times UI speed
        self.assertEqual(r0.voices, {'af_heart': 1.0})
        self.assertAlmostEqual(r5.voices['am_adam'], 0.2)  # mix 0.4 × intensity 0.5
        self.assertAlmostEqual(r1.voices['am_adam'], 0.4)

    def test_base_voices_and_speakers(self):
        m = self.emap()
        neutral = dict(emotion='neutral', intensity=0.0)
        self.assertEqual(m.render(self.span(**neutral), 'af_heart').voices, {'af_heart': 1.0})
        self.assertEqual(m.render(self.span(type='dialogue', **neutral), 'af_heart').voices, {'af_bella': 1.0})
        self.assertEqual(m.render(self.span(type='dialogue', speaker='mara', **neutral), 'af_heart').voices,
                         {'af_heart': 0.5, 'af_bella': 0.5})
        self.assertEqual(m.render(self.span(type='dialogue', speaker='The Doctor', **neutral), 'af_heart').voices,
                         {'am_adam': 1.0})  # alias

    def test_narration_intensity_scales_only_narration(self):
        m = self.emap({'narration_intensity': 0.5})
        narr = m.render(self.span(type='narration', intensity=1.0, pause_after_ms=0), 'af_heart')
        dial = m.render(self.span(type='dialogue', intensity=1.0, pause_after_ms=0), 'af_heart')
        self.assertEqual((narr.speed, narr.pause_ms), (0.9, 250))  # like intensity 0.5
        self.assertEqual((dial.speed, dial.pause_ms), (0.8, 450))  # full strength
        self.assertAlmostEqual(narr.voices['am_adam'], 0.2)

    def test_fingerprint_tracks_scene_breaks(self):
        m = self.emap()
        ps = chapter(1)
        anns = [ann.fallback_spans(p.spans) for p in ps]
        before = emotion.chapter_fingerprint(m, anns, 'af_heart', 1.0, ps)
        ps[3].scene_break_before = True
        self.assertNotEqual(before, emotion.chapter_fingerprint(m, anns, 'af_heart', 1.0, ps))

    def test_defaults_merge_and_validation(self):
        m = self.emap()
        self.assertEqual(m.emotions['whisper'].gain, 0.6)   # from the packaged defaults
        self.assertEqual(m.emotions['sad'].speed, 0.8)      # overridden
        with self.assertRaises(ValueError):
            self.emap({'emotions': {'grumpy': {'speed': 1}}})

    def test_packaged_default_map_loads(self):
        m = emotion.EmotionMap.load()
        self.assertEqual(set(m.emotions), set(ann.EMOTIONS))


# ---------------------------------------------------------------------------
# Sidecar cache
# ---------------------------------------------------------------------------

class CacheTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path = self.tmp / 'book.annotations.json'
        self.chapters = [(1, 'chapter_1.xhtml', chapter(1)), (2, 'chapter_2.xhtml', chapter(2))]
        self.n = sum(len(ps) for _, _, ps in self.chapters)

    def run_pass(self, engine, chapters=None):
        store = ann.AnnotationStore(self.path, book={'title': 'T'})
        totals = ann.annotate_book(chapters or self.chapters, engine, store, log=lambda *_: None, progress=False)
        return store, totals

    def test_second_run_hits_cache(self):
        e1 = FakeEngine()
        _, t1 = self.run_pass(e1)
        self.assertEqual(e1.calls, self.n)
        data = json.loads(self.path.read_text())
        entry = data['chapters']['1']['paragraphs']['2']
        self.assertEqual(entry['hash'], ann.text_hash(entry['text']))
        self.assertEqual(entry['spans'][0]['emotion'], 'tense')
        e2 = FakeEngine()
        _, t2 = self.run_pass(e2)
        self.assertEqual(e2.calls, 0)
        self.assertEqual(t2.get('cached'), self.n)

    def test_interrupted_run_resumes(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_pass(FakeEngine(fail_after=4))
        self.assertTrue(self.path.exists())  # flushed on the way out
        e = FakeEngine()
        self.run_pass(e)
        self.assertEqual(e.calls, self.n - 4)

    def test_changed_paragraph_is_reannotated(self):
        self.run_pass(FakeEngine())
        ch1 = chapter(1)
        ch1[3].text = ch1[3].text.replace('iron', 'brass')
        e = FakeEngine()
        self.run_pass(e, [(1, 'chapter_1.xhtml', ch1), self.chapters[1]])
        self.assertEqual(e.calls, 1)

    def test_hand_edits_survive_and_bad_edits_fall_back(self):
        self.run_pass(FakeEngine())
        data = json.loads(self.path.read_text())
        data['chapters']['1']['paragraphs']['2']['spans'][0]['emotion'] = 'sad'
        data['chapters']['1']['paragraphs']['5']['spans'][0]['emotion'] = 'angy'  # typo
        self.path.write_text(json.dumps(data))
        warnings = []
        store = ann.AnnotationStore(self.path)
        e = FakeEngine()
        ann.annotate_book(self.chapters, e, store, log=warnings.append, progress=False)
        self.assertEqual(e.calls, 0)  # neither edit triggers the LLM
        spans = ann.chapter_spans(store, 1, chapter(1), log=warnings.append)
        self.assertEqual(spans[2][0]['emotion'], 'sad')
        self.assertEqual({s['emotion'] for s in spans[5]}, {'neutral'})
        self.assertTrue(any('invalid' in w for w in warnings))
        self.assertEqual(json.loads(self.path.read_text())['chapters']['1']['paragraphs']['5']['spans'][0]['emotion'],
                         'angy')  # the user's edit is left for them to fix

    def test_corrupt_sidecar_is_not_overwritten(self):
        self.path.write_text('{ not json')
        with self.assertRaises(ann.AnnotationError):
            ann.AnnotationStore(self.path)
        self.assertEqual(self.path.read_text(), '{ not json')


class FakeToken:
    def __init__(self, text, start, end):
        self.text, self.start_ts, self.end_ts, self.whitespace = text, start, end, ' '


class FakeResult:
    def __init__(self, audio, tokens):
        self.audio, self.tokens = audio, tokens


class FakeTTS:
    """Mimics KPipeline: one result per call, 0.1 s per token, misaki-like tokens
    (words and punctuation separately)."""
    def __call__(self, text, voice=None, speed=1.0, split_pattern=None):
        toks = re.findall(r"\w[\w’']*|[^\w\s]", text)
        tokens = [FakeToken(t, 0.1 * i, 0.1 * (i + 1)) for i, t in enumerate(toks)]
        yield FakeResult(torch.ones(int(0.1 * len(toks) * emotion.SAMPLE_RATE)) * 0.1, tokens)

    def load_voice(self, name):
        return torch.zeros(510, 1, 256)


class EmotionReadalongTest(unittest.TestCase):
    """Emotion-annotated audio with read-along timings, end to end through build_epub."""

    def test_raw_map_points_back_into_block_text(self):
        from vibetome import readalong as ra
        raw_doc = (FIXTURE / 'OEBPS' / 'chapter_1.xhtml').read_bytes()
        _, blocks = ra.extract_blocks(raw_doc)
        ps = seg.paragraphs_from_xhtml(raw_doc)
        self.assertEqual(len(blocks), len(ps) + 1)  # the "***" block is a scene break, not a paragraph
        self.assertEqual([p.block_index for p in ps], [0, 1, 2, 3, 4, 5, 6, 8, 9])
        for p in ps:
            raw = blocks[p.block_index].text
            self.assertEqual(p.text, seg.clean(raw))
            for i, ch in enumerate(p.text):
                if ch != ' ':
                    self.assertEqual(raw[p.raw_map[i]], ch)

    def test_timings_and_epub(self):
        import soundfile
        import sys
        from vibetome import readalong as ra
        sys.path.insert(0, str(Path(__file__).parent / 'fixtures'))
        from build_fixture_epub import build
        tmp = Path(tempfile.mkdtemp())
        epub_path = build(FIXTURE, tmp / 'story.epub')
        raw_doc = (FIXTURE / 'OEBPS' / 'chapter_1.xhtml').read_bytes()
        _, blocks = ra.extract_blocks(raw_doc)
        ps = seg.paragraphs_from_xhtml(raw_doc)
        anns = [[dict(sp, emotion='sad', intensity=1.0, pause_after_ms=300) for sp in ann.fallback_spans(p.spans)]
                for p in ps]
        emap = emotion.EmotionMap.load()
        timing = {'version': 1, 'digest': ra.blocks_digest(blocks)}
        audio = emotion.synthesize_chapter(FakeTTS(), emotion.VoiceBlender(FakeTTS()), emap, ps, anns, 'af_heart',
                                           intro_text='Title – Author.', timing=timing)
        total = sum(len(a) for a in audio)
        self.assertAlmostEqual(timing['duration'], total / emotion.SAMPLE_RATE, places=2)
        self.assertGreater(timing['intro_end'], 0)
        sents = timing['sentences']
        self.assertTrue(all(s['t0'] < s['t1'] for s in sents))
        self.assertTrue(all(a['t1'] <= b['t0'] for a, b in zip(sents, sents[1:])))
        # Silences sit between sentences: after each span 300 (annotation) + 250 (default "sad" pause
        # at intensity 1) = 550 ms; +450 between paragraphs; +1600 at the "***" scene break.
        gaps = [round(b['t0'] - a['t1'], 2) for a, b in zip(sents, sents[1:])]
        self.assertEqual(sorted(set(gaps)), [0.0, 0.55, 1.0, 2.15])  # 0.0: sentences inside one span
        for s in sents:  # every word maps to the identical text in the raw block
            raw = blocks[s['b']].text
            for ws, we, *_ in s['w']:
                self.assertTrue(raw[ws:we].strip() and raw[ws:we] == raw[ws:we].strip(), raw[ws:we])
        first_words = [blocks[s['b']].text[w[0]:w[1]] for s in sents if s['b'] == 2 for w in s['w']]
        self.assertEqual(first_words[:4], ['Father', 'she', 'called', 'Her'])

        wav = tmp / 'ch1.wav'
        soundfile.write(wav, np_concat(audio), emotion.SAMPLE_RATE)
        out = tmp / 'story_readalong.epub'
        ra.build_epub(epub_path, [('OEBPS/chapter_1.xhtml', wav, timing)], out, granularity='word', log=lambda *_: None)
        with zipfile.ZipFile(out) as z:
            smil = z.read('OEBPS/vibetome/chapter_001.smil').decode()
            doc = z.read('OEBPS/chapter_1.xhtml').decode()
        ids = re.findall(r'chapter_1\.xhtml#([\w-]+)', smil)
        clips = [(float(a), float(b)) for a, b in re.findall(r'clipBegin="([\d.]+)s" clipEnd="([\d.]+)s"', smil)]
        self.assertEqual(len(ids), sum(len(s['w']) for s in sents))
        self.assertTrue(all(f'id="{i}"' in doc for i in ids))
        self.assertTrue(all(abs(a[1] - b[0]) < 1e-6 for a, b in zip(clips, clips[1:])))  # contiguous
        self.assertAlmostEqual(clips[0][0], sents[0]['t0'], places=3)  # the intro is not covered
        self.assertIn(f'<span id="{ids[0]}">Chapter</span>', doc)


def np_concat(parts):
    import numpy as np
    return np.concatenate(parts)


class FixtureEpubTest(unittest.TestCase):
    def test_fixture_builds_a_valid_zip(self):
        import sys
        sys.path.insert(0, str(Path(__file__).parent / 'fixtures'))
        from build_fixture_epub import build
        out = build(FIXTURE, Path(tempfile.mkdtemp()) / 'story.epub')
        with zipfile.ZipFile(out) as z:
            self.assertEqual(z.infolist()[0].filename, 'mimetype')
            self.assertIn('OEBPS/chapter_1.xhtml', z.namelist())


if __name__ == '__main__':
    unittest.main()
