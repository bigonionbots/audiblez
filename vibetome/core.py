#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# VibeTome - e-books into audiobooks with Kokoro-82M or Qwen3-TTS.
# Based on audiblez by Claudio Santini 2025 - https://claudio.uk - https://github.com/santinic/audiblez
import os
import sys
import traceback
from glob import glob

import torch.cuda
import spacy
import ebooklib
import soundfile
import numpy as np
import time
import shutil
import subprocess
import platform
import re
from io import StringIO
from types import SimpleNamespace
from tabulate import tabulate
from pathlib import Path
from string import Formatter
from bs4 import BeautifulSoup
from kokoro import KPipeline
from ebooklib import epub
from pick import pick

from vibetome import toc

sample_rate = 24000


def load_spacy():
    if not spacy.util.is_package("xx_ent_wiki_sm"):
        print("Downloading Spacy model xx_ent_wiki_sm...")
        spacy.cli.download("xx_ent_wiki_sm")


def set_espeak_library():
    """Find the espeak library path"""
    try:

        if os.environ.get('ESPEAK_LIBRARY'):
            library = os.environ['ESPEAK_LIBRARY']
        elif platform.system() == 'Darwin':
            from subprocess import check_output
            try:
                cellar = Path(check_output(["brew", "--cellar"], text=True).strip())
                pattern = cellar / "espeak-ng" / "*" / "lib" / "*.dylib"
                if not (library := next(iter(glob(str(pattern))), None)):
                    raise RuntimeError("No espeak-ng library found; please set the path manually")
            except (subprocess.CalledProcessError, FileNotFoundError) as e:
                raise RuntimeError("Cannot locate Homebrew Cellar. Is 'brew' installed and in PATH?") from e
        elif platform.system() == 'Linux':
            library = glob('/usr/lib/*/libespeak-ng*')[0]
        elif platform.system() == 'Windows':
            library = 'C:\\Program Files*\\eSpeak NG\\libespeak-ng.dll'
        else:
            print('Unsupported OS, please set the espeak library path manually')
            return
        print('Using espeak library:', library)
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(library)
    except Exception:
        traceback.print_exc()
        print("Error finding espeak-ng library:")
        print("Probably you haven't installed espeak-ng.")
        print("On Mac: brew install espeak-ng")
        print("On Linux: sudo apt install espeak-ng")


def main(file_path, voice, pick_manually, speed, output_folder='.',
         max_chapters=None, max_sentences=None, selected_chapters=None, post_event=None, device=None, readalong=None,
         annotate=False, annotate_only=False, ollama_url=None, ollama_model=None, emotion_map=None,
         annotations_path=None, llm_engine=None, chapter_numbers=None, engine='kokoro', cast_path=None,
         readalong_bitrate=None, devices=None, cast_model=None):
    """readalong: None, or 'word' / 'sentence' / 'paragraph' to also write <book>_readalong.epub
    (EPUB 3 Media Overlays) with that highlighting granularity. Word timings exist only for
    English voices; other languages fall back to sentence highlighting. readalong_bitrate: AAC
    bitrate of the audio inside it ('32k', '48k' (default) or '64k').

    annotate: run the emotion annotation pass (a local LLM via Ollama labels each paragraph's
    narration/dialogue spans) and render each span with its own voice blend, speed, gain and
    pauses (see emotion.py). Annotations are cached in <book>.annotations.json in the output
    folder (or annotations_path). annotate_only: write that file and stop, without audio; with
    engine='qwen' it also casts the characters and creates every voice's neutral reference clip
    (a "prepare" run), so the cast can be reviewed and previewed before any audio is made.
    emotion_map: path to a YAML/JSON emotion map (defaults: emotion_map.default.yaml).
    llm_engine: an engine object to use instead of Ollama (see llm_ollama.py).
    cast_model: the Ollama model for casting (grouping speakers, describing voices); defaults to
    ollama_model. Casting is a few calls that benefit most from a bigger model, while annotation is
    thousands of calls, so e.g. qwen2.5:7b-instruct annotates and qwen2.5:14b-instruct casts.
    chapter_numbers: 1-based numbers from the chapter table, to select chapters directly.

    engine: 'kokoro' (fast; `voice` and `speed` apply) or 'qwen' (Qwen3-TTS: natural voices at
    about 1x real time; see tts_qwen.py). With 'qwen' each line is cloned from a designed voice of
    its character (cast in <book>.cast.json, or cast_path), using the reference clip of its
    annotated emotion; without annotations the narrator reads everything. Undecided speakers are
    cast automatically (by the LLM, when annotating). Reference clips live in <book>.voices/.
    devices: with 'qwen', several devices (e.g. ['cuda:0', 'cuda:1']) clone chapters in parallel,
    each taking the next pending chapter when it is free; `device` is used for everything else.

    After the LLM work (annotation, casting) the Ollama model is unloaded, so its GPU memory is
    free for the voices."""
    if engine not in ('kokoro', 'qwen'):
        raise ValueError(f"engine must be 'kokoro' or 'qwen', not {engine!r}")
    qwen = engine == 'qwen'
    if post_event: post_event('CORE_STARTED')
    load_spacy()
    if output_folder != '.':
        Path(output_folder).mkdir(parents=True, exist_ok=True)

    filename = Path(file_path).name

    extension = '.epub'
    book = epub.read_epub(file_path)
    meta_title = book.get_metadata('DC', 'title')
    title = meta_title[0][0] if meta_title else ''
    meta_creator = book.get_metadata('DC', 'creator')
    creator = meta_creator[0][0] if meta_creator else ''
    meta_language = book.get_metadata('DC', 'language')
    language = meta_language[0][0] if meta_language else 'en'

    cover_maybe = find_cover(book)
    cover_image = cover_maybe.get_content() if cover_maybe else b""
    if cover_maybe:
        print(f'Found cover image {cover_maybe.file_name} in {cover_maybe.media_type} format')

    document_chapters = find_document_chapters_and_extract_texts(book)

    if chapter_numbers:
        bad = [n for n in chapter_numbers if not 1 <= n <= len(document_chapters)]
        if bad:
            raise ValueError(f'Chapter numbers out of range (1-{len(document_chapters)}): {bad}')
        selected_chapters = [document_chapters[n - 1] for n in sorted(set(chapter_numbers))]
    if not selected_chapters:
        if pick_manually is True:
            selected_chapters = pick_chapters(document_chapters)
        else:
            selected_chapters = find_good_chapters(document_chapters)
    print_selected_chapters(document_chapters, selected_chapters)

    if readalong:
        from vibetome import readalong as ra
        if readalong not in ra.GRANULARITIES:
            raise ValueError(f'readalong must be one of {ra.GRANULARITIES}')
        # Speak the text exactly as the read-along extractor sees it, so timings map back to the XHTML.
        for c in selected_chapters:
            c.ra_zip_path = ra.chapter_zip_path(file_path, c.file_name)
            _, c.ra_blocks = ra.extract_blocks(ra.read_zip_member(file_path, c.ra_zip_path))
            c.extracted_text = ra.blocks_tts_text(c.ra_blocks)

    annotate = annotate or annotate_only
    if annotate:
        from vibetome import annotations as ann, emotion
        emap = emotion.EmotionMap.load(emotion_map)  # validate the config before the long LLM pass
        store = run_annotation_pass(file_path, title, creator, selected_chapters, output_folder, annotations_path,
                                    llm_engine, ollama_url, ollama_model, post_event)
        if annotate_only:
            print(f'Annotations written to {store.path} (annotate-only: no audio generated)')
            if qwen:
                switch_llm(llm_engine, ollama_url, ollama_model, cast_model)
                prepare_voices(file_path, output_folder, cast_path, store, emap, llm_engine, ollama_url,
                               cast_model or ollama_model, device, language, post_event)
            else:
                release_llm(llm_engine, ollama_url, ollama_model)
            if post_event: post_event('CORE_FINISHED')
            return
        if not qwen:
            release_llm(llm_engine, ollama_url, ollama_model)
    if qwen:
        from vibetome import annotations as ann, emotion, tts_qwen
        emap = emotion.EmotionMap.load(emotion_map)
        if not annotate:
            store = None
            segment_chapters(file_path, selected_chapters)
        cast_file = Path(cast_path) if cast_path else tts_qwen.cast_path(output_folder, Path(file_path).stem)
        if annotate:
            switch_llm(llm_engine, ollama_url, ollama_model, cast_model)
        cast = prepare_cast(cast_file, store, llm_engine if annotate else None, ollama_url,
                            cast_model or ollama_model, annotate)
        if annotate:
            release_llm(llm_engine, ollama_url, cast_model or ollama_model)
        bank = tts_qwen.VoiceBank(cast_file.with_name(cast_file.name.replace('.cast.json', '.voices')), cast,
                                  tts_qwen.qwen_settings(emap))
    texts = [c.extracted_text for c in selected_chapters]

    has_ffmpeg = shutil.which('ffmpeg') is not None
    if not has_ffmpeg:
        print('\033[91m' + 'ffmpeg not found. Please install ffmpeg to create mp3 and m4b audiobook files.' + '\033[0m')

    stats = SimpleNamespace(
        total_chars=sum(map(len, texts)),
        processed_chars=0,
        chars_per_sec=(tts_qwen.CHARS_PER_SEC * max(1, len(devices or [])) if qwen else 500)
        if torch.cuda.is_available() else (2 if qwen else 50))
    print('Started at:', time.strftime('%H:%M:%S'))
    print(f'Total characters: {stats.total_chars:,}')
    print('Total words:', len(' '.join(texts).split()))
    eta = strfdelta((stats.total_chars - stats.processed_chars) / stats.chars_per_sec)
    print(f'Estimated time remaining (assuming {stats.chars_per_sec} chars/sec): {eta}')
    set_espeak_library()
    aligner = None
    if qwen:
        lang = tts_qwen.language_for(language)
        plan_qwen_chapters(selected_chapters, max_chapters, max_sentences, title, creator, filename, extension,
                           output_folder, emap, cast, store, readalong)
        needed = set()
        for c in selected_chapters:
            if getattr(c, 'qwen_needs_audio', False):
                needed |= tts_qwen.references_needed(c.qwen_units)

        def designer():
            print(f'Loading Qwen3-TTS VoiceDesign on {device or "the default device"} to create reference clips...')
            return tts_qwen.shared_model(device, 'design', lang)
        if bank.ensure(designer, needed):
            tts_qwen.release(device, 'design')  # make room for the cloning model
        todo = [(i, c) for i, c in enumerate(selected_chapters, start=1)
                if getattr(c, 'qwen_needs_audio', False) and not (max_chapters and i > max_chapters)]
        if todo:
            synthesize_qwen_chapters(todo, devices or [device], bank, lang, readalong, stats, post_event)
    else:
        # device: None = auto (CUDA if available), or e.g. 'cpu', 'cuda', 'cuda:1'
        pipeline = KPipeline(lang_code=voice[0], repo_id='hexgrad/Kokoro-82M', device=device)  # a for american or b for british etc.
    if annotate and not qwen:
        blender = emotion.VoiceBlender(pipeline)

    chapter_wav_files = []
    wav_chapters = {}  # wav path -> chapter, for the m4b chapter titles
    readalong_chapters = []  # (zip path, wav path, timing path)
    for i, chapter in enumerate(selected_chapters, start=1):
        if max_chapters and i > max_chapters: break
        text = chapter.extracted_text
        xhtml_file_name = chapter.get_name().replace(' ', '_').replace('/', '_').replace('\\', '_')
        chapter_wav_path = Path(output_folder) / filename.replace(extension, f'_chapter_{i}_{voice}_{xhtml_file_name}.wav')
        intro = f'{title} – {creator}.\n\n' if i == 1 else ''
        if qwen:  # planned (and stale audio removed) by plan_qwen_chapters
            chapter_wav_path, fingerprint_path = chapter.qwen_wav, chapter.qwen_wav.with_suffix('.fingerprint')
            units, fingerprint = chapter.qwen_units, chapter.qwen_fingerprint
        elif annotate:
            # Separate name so plain and annotated runs never reuse each other's audio, plus a
            # fingerprint of the annotations, map, voice and speed so edits trigger regeneration.
            chapter_wav_path = chapter_wav_path.with_name(chapter_wav_path.stem + '.emo.wav')
            fingerprint_path = chapter_wav_path.with_suffix('.fingerprint')
            chapter_ann = ann.chapter_spans(store, chapter.chapter_index + 1, chapter.emo_paragraphs)
            fingerprint = emotion.chapter_fingerprint(emap, chapter_ann, voice, speed, chapter.emo_paragraphs)
            if chapter_wav_path.exists() and not (fingerprint_path.exists()
                                                  and fingerprint_path.read_text() == fingerprint):
                print(f'Annotations or emotion map changed for chapter {i}, regenerating')
                chapter_wav_path.unlink()
        chapter_wav_files.append(chapter_wav_path)
        wav_chapters[chapter_wav_path] = chapter
        timing_path = chapter_wav_path.with_suffix('.timing.json')
        if readalong:
            readalong_chapters.append((chapter.ra_zip_path, chapter_wav_path, timing_path))
        if Path(chapter_wav_path).exists() and (not readalong or timing_path.exists()):
            if not getattr(chapter, 'qwen_done', False):  # made just now by synthesize_qwen_chapters
                print(f'File for chapter {i} already exists. Skipping')
                stats.processed_chars += len(text)
            if post_event:
                post_event('CORE_CHAPTER_FINISHED', chapter_index=chapter.chapter_index)
            continue
        if len(text.strip()) < 10:
            print(f'Skipping empty chapter {i}')
            chapter_wav_files.remove(chapter_wav_path)
            if readalong:
                readalong_chapters.pop()
            continue
        start_time = time.time()
        if post_event: post_event('CORE_CHAPTER_STARTED', chapter_index=chapter.chapter_index)
        if qwen:  # synthesize_qwen_chapters made every chapter that needed audio
            raise RuntimeError(f'Chapter {i} has no audio after synthesis')
        elif annotate:
            used = {}
            # Timings in the format readalong.synthesize_chapter uses: saved for read-along, and
            # always as paragraph start times (.marks.json) for the m4b's chapter marks.
            timing = {'version': 1, 'digest': ra.blocks_digest(chapter.ra_blocks)} if readalong else {'version': 1}
            audio_segments = emotion.synthesize_chapter(
                pipeline, blender, emap, chapter.emo_paragraphs, chapter_ann, voice, speed, intro_text=intro or None,
                on_progress=lambda n: advance_progress(stats, n, post_event), max_sentences=max_sentences, stats=used,
                timing=timing)
            print(f'Chapter {i} spans by emotion: ' + ', '.join(f'{e} {c}' for e, c in sorted(used.items(), key=lambda x: -x[1])))
        elif readalong:
            audio_segments, timing = ra.synthesize_chapter(
                pipeline, chapter.ra_blocks, voice, speed, intro_text=intro or None, max_sentences=max_sentences,
                on_progress=lambda n: advance_progress(stats, n, post_event))
        else:
            text = intro + text
            audio_segments = gen_audio_segments(
                pipeline, text, voice, speed, stats, post_event=post_event, max_sentences=max_sentences)
        if audio_segments:
            final_audio = np.concatenate(audio_segments)
            soundfile.write(chapter_wav_path, final_audio, sample_rate)
            if readalong:
                ra.save_timing(timing_path, timing)
            if annotate and timing:
                toc.save_marks(chapter_wav_path.with_suffix('.marks.json'), timing)
            if annotate or qwen:
                fingerprint_path.write_text(fingerprint)
            end_time = time.time()
            delta_seconds = end_time - start_time
            chars_per_sec = len(text) / delta_seconds
            print('Chapter written to', chapter_wav_path)
            if post_event: post_event('CORE_CHAPTER_FINISHED', chapter_index=chapter.chapter_index)
            print(f'Chapter {i} read in {delta_seconds:.2f} seconds ({chars_per_sec:.0f} characters per second)')
        else:
            print(f'Warning: No audio generated for chapter {i}')
            chapter_wav_files.remove(chapter_wav_path)
            if readalong:
                readalong_chapters.pop()

    if has_ffmpeg:
        if post_event: post_event('CORE_BUILDING', step='m4b')
        marks = m4b_chapters(book, file_path, chapter_wav_files, wav_chapters)
        create_index_file(title, creator, chapter_wav_files, output_folder, marks)
        create_m4b(chapter_wav_files, filename, cover_image, output_folder)
        if readalong and readalong_chapters:
            print('Creating read-along EPUB...')
            try:
                ra.build_epub(file_path,
                              [(zp, wav, ra.load_timing(tp)) for zp, wav, tp in readalong_chapters],
                              Path(output_folder) / filename.replace(extension, '_readalong.epub'),
                              granularity=readalong, audio_bitrate=readalong_bitrate or ra.DEFAULT_AUDIO_BITRATE,
                              on_progress=(lambda done, total: post_event('CORE_BUILDING', step='epub', done=done,
                                                                          total=total)) if post_event else None)
            except Exception:
                # The .m4b is already done, so don't lose it because the EPUB step failed.
                traceback.print_exc(file=sys.stdout)
                print('Read-along EPUB could not be created (the .m4b is fine).')
        if post_event: post_event('CORE_FINISHED')


def segment_chapters(file_path, selected_chapters):
    """Split each selected chapter into paragraphs and spans (segmenter). Sets
    chapter.emo_paragraphs and extracted_text (for stats). Returns
    [(chapter number, name, paragraphs)], numbered by the 1-based '#' of the chapter table."""
    from vibetome import segmenter, readalong as ra
    chapters = []
    for c in selected_chapters:
        zip_path = ra.chapter_zip_path(file_path, c.file_name)
        c.emo_paragraphs = segmenter.paragraphs_from_xhtml(ra.read_zip_member(file_path, zip_path))
        c.extracted_text = '\n'.join(p.text for p in c.emo_paragraphs)
        chapters.append((c.chapter_index + 1, c.get_name(), c.emo_paragraphs))
    return chapters


def release_llm(llm_engine=None, ollama_url=None, ollama_model=None):
    """Unload the Ollama model once the LLM work is done, so its GPU memory is free for voices."""
    engine = llm_engine
    if engine is None:
        from vibetome.llm_ollama import OllamaEngine
        engine = OllamaEngine(url=ollama_url, model=ollama_model)
    unload = getattr(engine, 'unload', None)
    if unload and unload():
        print(f'Unloaded the LLM ({engine.model}) to free its GPU memory')


def switch_llm(llm_engine, ollama_url, ollama_model, cast_model):
    """Unload the annotation model before casting with a different one (both may not fit on one GPU)."""
    if llm_engine is None and cast_model and cast_model != (ollama_model or None):
        release_llm(None, ollama_url, ollama_model)


def synthesize_qwen_chapters(chapters, devices, bank, lang, readalong, stats, post_event=None):
    """Clone planned chapters (from plan_qwen_chapters) on one or more devices at once. Each device
    loads its own Base model (and word aligner) and takes the next pending chapter, longest first, so
    the devices finish together. A device that can't load sits the book out; a chapter that runs a
    device out of memory goes back to the queue for another. Writes each chapter's wav, timing and
    fingerprint, and sets chapter.qwen_done."""
    import queue as queue_mod
    import threading
    from vibetome import readalong as ra, tts_qwen
    todo = queue_mod.Queue()
    for item in sorted(chapters, key=lambda ic: -sum(len(u['text']) for u in ic[1].qwen_units)):
        todo.put(item)
    lock, stop = threading.Lock(), threading.Event()
    errors, active = [], []
    parent = threading.get_ident()
    devices = list(dict.fromkeys(devices))  # unique, in order

    def event(name, **kw):
        if post_event:
            with lock:
                post_event(name, **kw)

    def progress(n):
        with lock:
            advance_progress(stats, n, post_event)

    def worker(dev):
        tee = sys.stdout if hasattr(sys.stdout, 'inherit') else None  # the web UI's per-job log
        if tee:
            tee.inherit(parent)
        if dev and str(dev).startswith('cuda') and torch.cuda.is_available():
            torch.cuda.set_device(torch.device(dev))  # per thread: otherwise this thread's work lands on cuda:0
        try:
            try:
                print(f'Loading Qwen3-TTS Base on {dev or "the default device"}...')
                cloner = tts_qwen.shared_model(dev, 'base', lang)
                aligner = load_aligner(dev) if readalong else None
            except Exception as e:
                print(f'{dev}: could not load Qwen3-TTS ({type(e).__name__}: {e}); it sits this book out')
                return
            with lock:
                active.append(dev)
            while not stop.is_set():
                try:
                    i, chapter = todo.get_nowait()
                except queue_mod.Empty:
                    return
                try:
                    start = time.time()
                    event('CORE_CHAPTER_STARTED', chapter_index=chapter.chapter_index)
                    timing = {'version': 1, 'digest': ra.blocks_digest(chapter.ra_blocks)} if readalong else {'version': 1}
                    audio = tts_qwen.synthesize_chapter(cloner, bank, chapter.qwen_units, chapter.emo_paragraphs,
                                                        timing=timing, aligner=aligner, on_progress=progress)
                    wav = chapter.qwen_wav
                    soundfile.write(wav, np.concatenate(audio), sample_rate)
                    if readalong:
                        ra.save_timing(wav.with_suffix('.timing.json'), timing)
                    toc.save_marks(wav.with_suffix('.marks.json'), timing)  # for the m4b's chapter marks
                    wav.with_suffix('.fingerprint').write_text(chapter.qwen_fingerprint)
                    chapter.qwen_done = True
                    roles = sorted({u['role'].lstrip('@') for u in chapter.qwen_units})
                    print(f'Chapter {i} done on {dev} in {time.time() - start:.0f}s: {len(chapter.qwen_units)} lines, '
                          f'voices: {", ".join(roles)}')
                    event('CORE_CHAPTER_FINISHED', chapter_index=chapter.chapter_index)
                except torch.OutOfMemoryError:
                    todo.put((i, chapter))
                    print(f'{dev} ran out of GPU memory on chapter {i}; handing it to another device')
                    return
                except BaseException as e:  # including the web UI's cancel
                    errors.append(e)
                    stop.set()
                    return
        finally:
            if tee:
                tee.detach()

    print(f'Cloning {len(chapters)} chapter(s) on {", ".join(d or "the default device" for d in devices)}')
    threads = [threading.Thread(target=worker, args=(d,), name=f'qwen-{d}', daemon=True) for d in devices]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    if not todo.empty():
        raise RuntimeError('No device could finish the remaining chapters (see the log: GPU memory?)'
                           if active else 'No device could load Qwen3-TTS (see the log)')


def prepare_cast(cast_file, store, llm_engine=None, ollama_url=None, ollama_model=None, use_llm=False):
    """Load the book's cast, decide annotated speakers it doesn't cover yet, save it."""
    from vibetome import tts_qwen
    cast = tts_qwen.load_cast(cast_file)
    speakers = tts_qwen.book_speakers(store) if store else []
    if any(not cast.decided(n) for n, _, _ in speakers):
        llm = llm_engine
        if llm is None and use_llm:
            from vibetome.llm_ollama import OllamaEngine
            llm = OllamaEngine(url=ollama_url, model=ollama_model)
        cast = tts_qwen.suggest_cast(cast, speakers, llm, store=store)
    tts_qwen.save_cast(cast_file, cast)
    print(f'Cast ({cast_file.name}, {cast.accent}): {len(cast.characters)} characters with their own voice, '
          f'{len(cast.map)} other names mapped')
    for name, c in cast.characters.items():
        print(f'  {name} ({c.get("source", "user")}): {c["description"]}')
    return cast


def prepare_voices(file_path, output_folder, cast_path, store, emap, llm_engine, ollama_url, ollama_model, device,
                   language, post_event=None):
    """The Qwen part of a prepare run: cast the annotated speakers, then make the neutral reference
    clip of every voice (narrator, other characters, each character), so previews play at once and
    the audio run starts cloning right away."""
    from vibetome import tts_qwen
    if post_event: post_event('CORE_BUILDING', step='cast')
    cast_file = Path(cast_path) if cast_path else tts_qwen.cast_path(output_folder, Path(file_path).stem)
    cast = prepare_cast(cast_file, store, llm_engine, ollama_url, ollama_model, use_llm=True)
    release_llm(llm_engine, ollama_url, ollama_model)  # free its GPU memory before designing voices
    bank = tts_qwen.VoiceBank(cast_file.with_name(cast_file.name.replace('.cast.json', '.voices')), cast,
                              tts_qwen.qwen_settings(emap))
    roles = [tts_qwen.NARRATOR, tts_qwen.OTHER] + list(cast.characters)
    needed = {(r, 'neutral') for r in roles}
    total = len(bank.missing(needed))
    if post_event: post_event('CORE_BUILDING', step='voices', done=0, total=total)

    def designer():
        print(f'Loading Qwen3-TTS VoiceDesign on {device or "the default device"} to create {total} voice(s)...')
        return tts_qwen.shared_model(device, 'design', tts_qwen.language_for(language))
    progress = (lambda done, n: post_event('CORE_BUILDING', step='voices', done=done, total=n)) if post_event else None
    if bank.ensure(designer, needed, on_progress=progress):
        tts_qwen.release(device, 'design')
    print(f'Voices ready: {len(roles)} ({len(cast.characters)} characters, the narrator and other characters)')


def plan_qwen_chapters(chapters, max_chapters, max_sentences, title, creator, filename, extension, output_folder,
                       emap, cast, store, readalong):
    """Plan every selected chapter for Qwen before any model loads, so the reference clips they
    need can all be made first. Sets chapter.qwen_wav / qwen_units / qwen_fingerprint /
    qwen_needs_audio, and deletes audio whose fingerprint no longer matches."""
    from vibetome import annotations as ann, tts_qwen
    for i, chapter in enumerate(chapters, start=1):
        if max_chapters and i > max_chapters:
            break
        xhtml_file_name = chapter.get_name().replace(' ', '_').replace('/', '_').replace('\\', '_')
        wav = Path(output_folder) / filename.replace(extension, f'_chapter_{i}_qwen_{xhtml_file_name}.qwen.wav')
        intro = f'{title} – {creator}.\n\n' if i == 1 else ''
        spans = ann.chapter_spans(store, chapter.chapter_index + 1, chapter.emo_paragraphs) if store else \
            [ann.merge_narration(p, ann.fallback_spans(p.spans)) for p in chapter.emo_paragraphs]
        units = tts_qwen.plan_chapter(emap, cast, chapter.emo_paragraphs, spans, intro_text=intro or None,
                                      max_units=max_sentences)
        fingerprint = tts_qwen.chapter_fingerprint(units, tts_qwen.base_model_id())
        fp_path = wav.with_suffix('.fingerprint')
        if wav.exists() and not (fp_path.exists() and fp_path.read_text() == fingerprint):
            print(f'Text, annotations or cast changed for chapter {i}, regenerating')
            wav.unlink()
        chapter.qwen_wav, chapter.qwen_units, chapter.qwen_fingerprint = wav, units, fingerprint
        chapter.qwen_needs_audio = bool(units) and len(chapter.extracted_text.strip()) >= 10 and not (
            wav.exists() and (not readalong or wav.with_suffix('.timing.json').exists()))


# Free memory needed (after Qwen3-TTS has loaded) to put the ~1.2 GB aligner on the same GPU:
# cloning itself peaks ~2-5 GB above the loaded model (6/700 batches on 8 GB cards, 12/1400 on 12 GB).
ALIGNER_MIN_FREE_GB = 4.5


def load_aligner(device):
    """The word aligner for Qwen read-along timings. It needs ~1.2 GB; when the GPU (already
    holding Qwen3-TTS) has less than ALIGNER_MIN_FREE_GB free, it runs on the CPU instead, which
    is slower (about a minute per chapter) but leaves generation the memory it needs."""
    from vibetome.align import Aligner
    from vibetome.tts_qwen import _load_lock  # loading models in parallel threads breaks (meta tensors)
    if device != 'cpu' and torch.cuda.is_available():
        try:
            free = torch.cuda.mem_get_info(torch.device(device or 'cuda'))[0] / 2**30
            if free < ALIGNER_MIN_FREE_GB:
                print(f'Word aligner on the CPU: {free:.1f} GB free on {device or "the GPU"} is needed for cloning')
                with _load_lock:
                    return Aligner('cpu')
        except Exception:
            pass
    try:
        with _load_lock:
            return Aligner(device)
    except Exception as e:
        print(f'Word aligner could not load on {device} ({e}); using the CPU')
        with _load_lock:
            return Aligner('cpu')


def run_annotation_pass(file_path, title, creator, selected_chapters, output_folder, annotations_path=None,
                        llm_engine=None, ollama_url=None, ollama_model=None, post_event=None):
    """Segment the selected chapters and annotate any paragraph not already in the sidecar.
    Sets chapter.emo_paragraphs (and extracted_text, for stats) and returns the store."""
    from vibetome import annotations as ann
    chapters = segment_chapters(file_path, selected_chapters)
    path = Path(annotations_path) if annotations_path else \
        Path(output_folder) / (Path(file_path).stem + '.annotations.json')
    store = ann.AnnotationStore(path, book={'title': title, 'creator': creator, 'file': Path(file_path).name})
    if llm_engine is None:
        from vibetome.llm_ollama import OllamaEngine
        llm_engine = OllamaEngine(url=ollama_url, model=ollama_model)
    n_par = sum(len(ps) for _, _, ps in chapters)
    print(f'Emotion annotation: {len(chapters)} chapters, {n_par} paragraphs, sidecar {path}')
    totals = ann.annotate_book(chapters, llm_engine, store, post_event=post_event)
    print('Annotation totals: ' + ', '.join(f'{k} {v}' for k, v in sorted(totals.items())))
    return store


def find_cover(book):
    def is_image(item):
        return item is not None and item.media_type.startswith('image/')

    for item in book.get_items_of_type(ebooklib.ITEM_COVER):
        if is_image(item):
            return item

    # https://idpf.org/forum/topic-715
    for meta in book.get_metadata('OPF', 'cover'):
        if is_image(item := book.get_item_with_id(meta[1]['content'])):
            return item

    if is_image(item := book.get_item_with_id('cover')):
        return item

    for item in book.get_items_of_type(ebooklib.ITEM_IMAGE):
        if 'cover' in item.get_name().lower() and is_image(item):
            return item

    return None


def print_selected_chapters(document_chapters, chapters):
    ok = 'X' if platform.system() == 'Windows' else '✅'
    print(tabulate([
        [i, c.get_name(), len(c.extracted_text), ok if c in chapters else '', chapter_beginning_one_liner(c)]
        for i, c in enumerate(document_chapters, start=1)
    ], headers=['#', 'Chapter', 'Text Length', 'Selected', 'First words']))

def split_long_sentence(text, max_length=400):
    """Split a long sentence around the 500 chars, picking the first whitespace after the 500th character. """
    if len(text) <= max_length:
        return [text]
    parts = []
    while len(text) > max_length:
        split_index = text.rfind(' ', 0, max_length)
        if split_index == -1:
            split_index = max_length
        parts.append(text[:split_index].strip())
        text = text[split_index:].strip()
    if text:
        parts.append(text)
    return parts


def gen_audio_segments(pipeline, text, voice, speed, stats=None, max_sentences=None, post_event=None):
    nlp = spacy.load('xx_ent_wiki_sm')
    nlp.add_pipe('sentencizer')
    audio_segments = []
    doc = nlp(text)
    lang_code = voice[0]

    if lang_code in 'ab':
        sentences = [s.text for s in doc.sents]
    else:
        # For non-english languages, Kokoro truncates long sentences, so we split them manually
        sentences = []
        for sent in list(doc.sents):
            if len(sent.text) > 400:
                print(f'Warning: Sentence too long ({len(sent.text)} chars), splitting into smaller sentences.')
                sents = split_long_sentence(sent.text, 400)
                sentences.extend(sents)
            else:
                sentences.append(sent.text)

    for i, sent_text in enumerate(sentences):
        if max_sentences and i > max_sentences: break
        for gs, ps, audio in pipeline(sent_text, voice=voice, speed=speed, split_pattern=r'\n\n\n'):
            audio_segments.append(audio)
        advance_progress(stats, len(sent_text), post_event)
    return audio_segments


def advance_progress(stats, n_chars, post_event=None):
    if not stats:
        return
    stats.processed_chars += n_chars
    stats.progress = min(100, stats.processed_chars * 100 // max(1, stats.total_chars))
    stats.eta = strfdelta(max(0, stats.total_chars - stats.processed_chars) / stats.chars_per_sec)
    if post_event: post_event('CORE_PROGRESS', stats=stats)
    print(f'Estimated time remaining: {stats.eta}')
    print('Progress:', f'{stats.progress}%\n')


def gen_text(text, voice='af_heart', output_file='text.wav', speed=1, play=False):
    lang_code = voice[:1]
    pipeline = KPipeline(lang_code=lang_code, repo_id='hexgrad/Kokoro-82M')
    load_spacy()
    audio_segments = gen_audio_segments(pipeline, text, voice=voice, speed=speed);
    final_audio = np.concatenate(audio_segments)
    soundfile.write(output_file, final_audio, sample_rate)
    if play:
        subprocess.run(['ffplay', '-autoexit', '-nodisp', output_file])


def find_document_chapters_and_extract_texts(book):
    """Returns every chapter that is an ITEM_DOCUMENT and enriches each chapter with extracted_text."""
    document_chapters = []
    for chapter in book.get_items():
        if chapter.get_type() != ebooklib.ITEM_DOCUMENT:
            continue
        xml = chapter.get_body_content()
        soup = BeautifulSoup(xml, features='lxml')
        chapter.extracted_text = ''
        html_content_tags = ['title', 'p', 'h1', 'h2', 'h3', 'h4', 'li']
        for text in [c.text.strip() for c in soup.find_all(html_content_tags) if c.text]:
            if not text.endswith('.'):
                text += '.'
            chapter.extracted_text += text + '\n'
        document_chapters.append(chapter)
    for i, c in enumerate(document_chapters):
        c.chapter_index = i  # this is used in the UI to identify chapters
    return document_chapters


def is_chapter(c):
    name = c.get_name().lower()
    has_min_len = len(c.extracted_text) > 100
    title_looks_like_chapter = bool(
        'chapter' in name.lower()
        or re.search(r'part_?\d{1,3}', name)
        or re.search(r'split_?\d{1,3}', name)
        or re.search(r'ch_?\d{1,3}', name)
        or re.search(r'chap_?\d{1,3}', name)
    )
    return has_min_len and title_looks_like_chapter


def chapter_beginning_one_liner(c, chars=20):
    s = c.extracted_text[:chars].strip().replace('\n', ' ').replace('\r', ' ')
    return s + '…' if len(s) > 0 else ''


def find_good_chapters(document_chapters):
    chapters = [c for c in document_chapters if c.get_type() == ebooklib.ITEM_DOCUMENT and is_chapter(c)]
    if len(chapters) == 0:
        print('Not easy to recognize the chapters, defaulting to all non-empty documents.')
        chapters = [c for c in document_chapters if c.get_type() == ebooklib.ITEM_DOCUMENT and len(c.extracted_text) > 10]
    return chapters


def pick_chapters(chapters):
    # Display the document name, the length and first 50 characters of the text
    chapters_by_names = {
        f'{c.get_name()}\t({len(c.extracted_text)} chars)\t[{chapter_beginning_one_liner(c, 50)}]': c
        for c in chapters}
    title = 'Select which chapters to read in the audiobook'
    ret = pick(list(chapters_by_names.keys()), title, multiselect=True, min_selection_count=1)
    selected_chapters_out_of_order = [chapters_by_names[r[0]] for r in ret]
    selected_chapters = [c for c in chapters if c in selected_chapters_out_of_order]
    return selected_chapters


def strfdelta(tdelta, fmt='{D:02}d {H:02}h {M:02}m {S:02}s'):
    remainder = int(tdelta)
    f = Formatter()
    desired_fields = [field_tuple[1] for field_tuple in f.parse(fmt)]
    possible_fields = ('W', 'D', 'H', 'M', 'S')
    constants = {'W': 604800, 'D': 86400, 'H': 3600, 'M': 60, 'S': 1}
    values = {}
    for field in possible_fields:
        if field in desired_fields and field in constants:
            values[field], remainder = divmod(remainder, constants[field])
    return f.format(fmt, **values)


def write_concat_list(chapter_files, list_path):
    """Write an ffmpeg concat-demuxer list. Paths are absolute (ffmpeg resolves relative
    entries against the list file's folder, not the cwd) and single quotes are escaped."""
    with open(list_path, 'w', encoding='utf-8') as f:
        for wav_file in chapter_files:
            escaped = str(Path(wav_file).resolve()).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")


def create_m4b(chapter_files, filename, cover_image, output_folder):
    output_folder = Path(output_folder)
    wav_list_txt = output_folder / filename.replace('.epub', '_wav_list.txt')
    write_concat_list(chapter_files, wav_list_txt)
    final_filename = output_folder / filename.replace('.epub', '.m4b')
    chapters_txt_path = output_folder / "chapters.txt"
    print('Creating M4B file...')

    if cover_image:
        cover_file_path = output_folder / 'cover'
        with open(cover_file_path, 'wb') as f:
            f.write(cover_image)
        cover_image_args = [
            '-i', f'{cover_file_path}',
            '-map', '2:v',  # Map cover image
            '-disposition:v', 'attached_pic',  # Ensure cover is embedded
            '-c:v', 'copy',  # Keep cover unchanged
        ]
    else:
        cover_image_args = []

    # Single pass: concat the chapter wavs and encode once with ffmpeg's built-in AAC encoder
    # (libfdk_aac is non-free and missing from most distro ffmpeg builds).
    proc = subprocess.run([
        'ffmpeg',
        '-y',  # Overwrite output
        '-f', 'concat', '-safe', '0', '-i', f'{wav_list_txt}',  # Input audio (all chapters)
        '-i', f'{chapters_txt_path}',  # Input chapters
        *cover_image_args,  # Cover image (if provided)

        '-map', '0:a',  # Map audio
        '-c:a', 'aac',  # Convert to AAC
        '-b:a', '64k',  # Reduce bitrate for smaller size

        '-map_metadata', '1',  # Map metadata

        '-f', 'mp4',  # Output as M4B
        f'{final_filename}'  # Output file
    ])

    wav_list_txt.unlink(missing_ok=True)
    if proc.returncode == 0:
        print(f'{final_filename} created. Enjoy your audiobook.')
        print('Feel free to delete the intermediary .wav chapter files, the .m4b is all you need.')
    else:
        print(f'ffmpeg failed with exit code {proc.returncode}; {final_filename} was not created.')
    return proc.returncode == 0


def probe_duration(file_name):
    args = ['ffprobe', '-i', file_name, '-show_entries', 'format=duration', '-v', 'quiet', '-of', 'default=noprint_wrappers=1:nokey=1']
    proc = subprocess.run(args, capture_output=True, text=True, check=True)
    return float(proc.stdout.strip())


def m4b_chapters(book, file_path, wavs, wav_chapters):
    """[(start, end, title)] for the m4b, from the book's table of contents (see toc.py), or None
    to number the sections as before (no TOC, or anything going wrong: the audiobook matters more)."""
    from vibetome import readalong as ra, toc
    try:
        entries = toc.toc_entries(book)
        sections = []
        for wav in wavs:
            c = wav_chapters[wav]
            duration = probe_duration(wav)
            mine = toc.section_entries(entries, c.get_name())
            first = next((ln.strip().rstrip('.') for ln in c.extracted_text.splitlines() if ln.strip()), '')
            marks = []
            if mine:
                found, texts = toc.section_marks(ra.read_zip_member(file_path, ra.chapter_zip_path(file_path, c.file_name)),
                                                 mine)
                times = toc.load_times(wav)
                marks = [(t, toc.estimate_time(b, texts, duration, times)) for t, b in found]
            sections.append({'duration': duration, 'marks': marks, 'fallback': first[:80] or c.get_name()})
        result = toc.chapters(sections, has_toc=bool(entries))
        print('Audiobook chapters: ' + ', '.join(f"{t} ({strfdelta(b - a, '{H}:{M:02}:{S:02}')})" for a, b, t in result))
        return result
    except Exception as e:
        print(f'Could not take chapter titles from the table of contents ({type(e).__name__}: {e}); numbering them')
        return None


def create_index_file(title, creator, chapter_mp3_files, output_folder, chapters=None):
    """chapters: [(start, end, title)] in seconds (m4b_chapters), or None for one numbered chapter per file."""
    def esc(v):  # FFMETADATA escaping
        return ''.join('\\' + ch if ch in '=;#\\\n' else ch for ch in str(v))
    with open(Path(output_folder) / "chapters.txt", "w", encoding="utf-8") as f:
        f.write(f";FFMETADATA1\ntitle={esc(title)}\nartist={esc(creator)}\n\n")
        if chapters:
            for a, b, t in chapters:
                f.write(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a * 1000)}\nEND={int(b * 1000)}\ntitle={esc(t)}\n\n")
            return
        start = 0
        i = 0
        for c in chapter_mp3_files:
            duration = probe_duration(c)
            end = start + (int)(duration * 1000)
            f.write(f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={start}\nEND={end}\ntitle=Chapter {i}\n\n")
            i += 1
            start = end


def unmark_element(element, stream=None):
    """auxiliarry function to unmark markdown text"""
    if stream is None:
        stream = StringIO()
    if element.text:
        stream.write(element.text)
    for sub in element:
        unmark_element(sub, stream)
    if element.tail:
        stream.write(element.tail)
    return stream.getvalue()


def unmark(text):
    """Unmark markdown text"""
    Markdown.output_formats["plain"] = unmark_element  # patching Markdown
    __md = Markdown(output_format="plain")
    __md.stripTopLevelTags = False
    return __md.convert(text)
