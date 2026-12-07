"""Job persistence and the single background worker that runs vibetome.core.main.

Each job lives in DATA_DIR/jobs/<id>/:
    job.json      state (rewritten atomically)
    book.epub     the uploaded e-book
    cover         cover image, if the epub has one
    log.txt       stdout captured while the job ran
    out/          chapter wavs, chapters.txt, the final book.m4b, book_readalong.epub and
                  book.annotations.json (emotion annotation sidecar)

Each device (every visible GPU, plus the CPU) has its own queue and worker thread.
Jobs on the same device run one at a time, and jobs on different GPUs run in parallel.
Jobs that were queued or running when the process stopped are re-queued on startup. core.main skips chapter
wavs that already exist, so an interrupted job picks up where it left off.
"""
import json
import os
import queue
import re
import secrets
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

ACTIVE_STATES = ('queued', 'running')
ALL_GPUS = 'gpus'
# Per-chapter intermediates in out/. Kept, they let a re-run regenerate only changed chapters.
CHAPTER_CACHE_GLOBS = ('*.wav', '*.timing.json', '*.fingerprint')
JOB_ID_RE = re.compile(r'^[0-9a-f]{12}$')


class JobCancelled(Exception):
    pass


class _ThreadTee:
    """Replaces sys.stdout once. Every write goes to the real stdout and, if the writing
    thread is running a job, to that job's log file. Several workers can run at once,
    so log capture has to be routed per thread."""

    def __init__(self, original):
        self.original = original
        self.files = {}  # thread ident -> open log file

    def attach(self, log_file):
        self.files[threading.get_ident()] = log_file

    def detach(self):
        self.files.pop(threading.get_ident(), None)

    def inherit(self, parent_ident):
        """Route this thread's output to the same log as `parent_ident` (core's per-GPU threads)."""
        f = self.files.get(parent_ident)
        if f is not None:
            self.files[threading.get_ident()] = f

    def write(self, s):
        self.original.write(s)
        f = self.files.get(threading.get_ident())
        if f is not None:
            try:
                f.write(s)
                f.flush()
            except ValueError:
                pass
        return len(s)

    def flush(self):
        self.original.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.original, name)


_tee = None


def freest_gpu(devices):
    """The device with the most free memory right now (for the one-device parts of an all-GPU book)."""
    try:
        import torch
        return max(devices, key=lambda d: torch.cuda.mem_get_info(torch.device(d))[0])
    except Exception:
        return devices[0]


def building_message(step, done=None, total=None):
    """The status line for a CORE_BUILDING event. done/total only come with the counted steps."""
    counted = done is not None and total
    if step == 'm4b':
        return 'Building the audiobook (.m4b)…'
    if step == 'cast':
        return 'Casting characters and describing their voices…'
    if step == 'voices':
        return f'Designing reference voices: {done} of {total}' if counted else 'Designing reference voices…'
    if step == 'epub':
        return f'Building the read-along EPUB: chapter {done + 1} of {total}' if counted else 'Building the read-along EPUB…'
    return f'Building ({step})…'


def add_toc_titles(job, epub_path):
    """Set chapters[].toc (the table-of-contents titles pointing into each section) and has_toc."""
    try:
        import ebooklib
        from ebooklib import epub
        from vibetome import toc
        book = epub.read_epub(str(epub_path))
        entries = toc.toc_entries(book)
        # chapter indexes count documents in this order (core.find_document_chapters_and_extract_texts)
        names = [item.get_name() for item in book.get_items() if item.get_type() == ebooklib.ITEM_DOCUMENT]
    except Exception:
        job['has_toc'] = False
        return
    for c in job['chapters']:
        name = names[c['index']] if c['index'] < len(names) else None
        c['toc'] = [t for t, _ in toc.section_entries(entries, name)] if name else []
    job['has_toc'] = bool(entries)


def book_series(epub_path):
    """The series name from an EPUB's metadata (calibre:series, or EPUB 3 belongs-to-collection), or None."""
    import zipfile
    from lxml import etree
    try:
        with zipfile.ZipFile(epub_path) as z:
            container = etree.fromstring(z.read('META-INF/container.xml'))
            opf_path = container.xpath('//*[local-name()="rootfile"]/@full-path')[0]
            opf = etree.fromstring(z.read(opf_path))
        found = opf.xpath('//*[local-name()="meta"][@name="calibre:series"]/@content') or \
            opf.xpath('//*[local-name()="meta"][@property="belongs-to-collection"]/text()')
        return found[0].strip() or None if found else None
    except Exception:
        return None


def _install_tee():
    global _tee
    if _tee is None:
        _tee = _ThreadTee(sys.stdout)
        sys.stdout = _tee
    return _tee


class JobStore:
    def __init__(self, data_dir, devices, default_device, keep_wavs=False, emotion_map=None):
        """devices: list of device ids such as ['cuda:0', 'cuda:1', 'cpu']."""
        self.data_dir = Path(data_dir)
        self.root = self.data_dir / 'jobs'
        self.root.mkdir(parents=True, exist_ok=True)
        self.keep_wavs = keep_wavs
        self.emotion_map = emotion_map  # path to the user's emotion_map.yaml, or None for defaults
        self.lock = threading.RLock()
        self.jobs = {}
        self.cancel_flags = set()
        self.devices = list(devices)
        self.gpus = [d for d in self.devices if d.startswith('cuda')]
        # 'gpus' is a pseudo-device: a Qwen book on it clones chapters on every GPU at once.
        if len(self.gpus) > 1:
            self.devices.append(ALL_GPUS)
        self.default_device = default_device
        self.queues = {d: queue.Queue() for d in self.devices}
        self.running = {d: None for d in self.devices}  # device -> job id
        # A worker holds its device's lock while running a book; an all-GPU book holds every GPU's,
        # so single-GPU books wait for it (and it for them) instead of sharing a card.
        self.device_locks = {d: threading.Lock() for d in self.devices if d != ALL_GPUS}
        self._load()

    def reserved(self, device):
        """The real devices a book on `device` occupies."""
        return list(self.gpus) if device == ALL_GPUS else [device]

    def _enqueue(self, job):
        if job.get('device') not in self.queues:
            job['device'] = self.default_device  # e.g. a GPU that's no longer present
        self.queues[job['device']].put(job['id'])

    def queue_position(self, job):
        """1-based position among the jobs waiting for the same device."""
        with self.lock:
            waiting = sorted((j for j in self.jobs.values()
                              if j['state'] == 'queued' and j.get('device') == job.get('device')),
                             key=lambda j: j.get('queued_at') or 0)
            return next((i for i, j in enumerate(waiting, 1) if j['id'] == job['id']), None)

    # ---------- persistence ----------

    def _load(self):
        loaded = []
        for job_json in self.root.glob('*/job.json'):
            try:
                job = json.loads(job_json.read_text(encoding='utf-8'))
            except Exception:
                print(f'Skipping unreadable job file {job_json}', file=sys.stderr)
                continue
            self.jobs[job['id']] = job
            loaded.append(job)
            if 'has_toc' not in job:  # made before chapter titles came from the table of contents
                add_toc_titles(job, job_json.parent / 'book.epub')
                self.save(job)
            if (job.get('abs') or {}).get('state') == 'uploading':  # the process stopped mid-upload
                job['abs'].update(state='failed', message='Interrupted by a restart; send it again')
                self.save(job)
        # Re-queue interrupted work in its original order.
        for job in sorted(loaded, key=lambda j: j.get('queued_at') or 0):
            if job['state'] in ACTIVE_STATES:
                job['state'] = 'queued'
                job['message'] = 'Resumed after restart'
                for c in job['chapters']:
                    if c['status'] == 'running':
                        c['status'] = 'planned'
                self._enqueue(job)
                self.save(job)

    def save(self, job):
        with self.lock:
            path = self.dir(job['id']) / 'job.json'
            tmp = path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding='utf-8')
            os.replace(tmp, path)

    def dir(self, job_id):
        if not JOB_ID_RE.match(job_id):
            raise KeyError(job_id)
        return self.root / job_id

    # ---------- CRUD ----------

    def get(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return job

    def list(self):
        with self.lock:
            return sorted(self.jobs.values(), key=lambda j: j['created_at'], reverse=True)

    def create_from_upload(self, original_filename, epub_bytes):
        """Parse the epub and create a 'draft' job the user can configure before starting."""
        from ebooklib import epub
        from vibetome.core import find_document_chapters_and_extract_texts, find_good_chapters, find_cover, \
            chapter_beginning_one_liner

        job_id = secrets.token_hex(6)
        job_dir = self.root / job_id
        job_dir.mkdir(parents=True)
        epub_path = job_dir / 'book.epub'
        epub_path.write_bytes(epub_bytes)
        try:
            book = epub.read_epub(str(epub_path))
            document_chapters = find_document_chapters_and_extract_texts(book)
            good = set(id(c) for c in find_good_chapters(document_chapters))
            meta_title = book.get_metadata('DC', 'title')
            meta_creator = book.get_metadata('DC', 'creator')
            cover = find_cover(book)
            if cover:
                (job_dir / 'cover').write_bytes(cover.get_content())
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        from vibetome import toc
        entries = toc.toc_entries(book)
        title = meta_title[0][0] if meta_title else Path(original_filename).stem
        job = {
            'id': job_id,
            'created_at': time.time(),
            'original_filename': original_filename,
            'title': title,
            'author': meta_creator[0][0] if meta_creator else '',
            'cover_type': cover.media_type if cover else None,
            'state': 'draft',
            'message': '',
            'voice': None,
            'speed': 1.0,
            'device': self.default_device,
            'readalong': 'word',
            'epub_size': None,
            'annotate': False,
            'annotate_only': False,
            'ollama_url': None,
            'ollama_model': None,
            'cast_model': None,         # Ollama model for casting (Qwen); None = ollama_model
            'annotation': None,         # {'done': n, 'total': m} while the LLM pass runs
            'annotations_size': None,
            'chapters': [
                {
                    'index': c.chapter_index,
                    'name': c.get_name(),
                    'chars': len(c.extracted_text),
                    'preview': chapter_beginning_one_liner(c, 160),
                    'toc': [t for t, _ in toc.section_entries(entries, c.get_name())],
                    'auto': id(c) in good,
                    'selected': id(c) in good,
                    'status': '',
                }
                for c in document_chapters
            ],
            'progress': 0,
            'eta': None,
            'total_chars': 0,
            'processed_chars': 0,
            'queued_at': None,
            'started_at': None,
            'finished_at': None,
            'output_size': None,
            'has_toc': bool(entries),   # chapters[].toc: table-of-contents titles in each section
        }
        with self.lock:
            self.jobs[job_id] = job
            self.save(job)
        return job

    def start(self, job_id, voice, speed, chapter_indexes, device=None, readalong='word', annotation=None,
              engine='kokoro', readalong_bitrate='48k'):
        """annotation: None, or {'annotate': bool, 'annotate_only': bool, 'ollama_url': str, 'ollama_model': str,
        'cast_model': str (casting, Qwen only; defaults to ollama_model)}.
        engine: 'kokoro' or 'qwen' (Qwen3-TTS; voices come from the book's cast)."""
        if engine not in ('kokoro', 'qwen'):
            raise ValueError(f'Unknown engine {engine}')
        annotation = annotation or {}
        annotate = bool(annotation.get('annotate') or annotation.get('annotate_only'))
        with self.lock:
            job = self.get(job_id)
            if job['state'] in ACTIVE_STATES:
                raise ValueError('Job is already queued or running')
            wanted = set(chapter_indexes)
            known = {c['index'] for c in job['chapters']}
            if not wanted or not wanted <= known:
                raise ValueError('Select at least one valid chapter')
            device = device or self.default_device
            if device not in self.queues:
                raise ValueError(f'Unknown device {device}')
            for c in job['chapters']:
                c['selected'] = c['index'] in wanted
                c['status'] = 'planned' if c['selected'] else ''
            job.update(annotate=annotate, annotate_only=bool(annotation.get('annotate_only')),
                       ollama_url=annotation.get('ollama_url') or None, ollama_model=annotation.get('ollama_model') or None,
                       cast_model=annotation.get('cast_model') or None, annotation=None, building=None)
            job.update(voice=voice, speed=speed, device=device, readalong=readalong or None, epub_size=None, engine=engine,
                       readalong_bitrate=readalong_bitrate,
                       state='queued', message='', progress=0, eta=None,
                       processed_chars=0, queued_at=time.time(), started_at=None, finished_at=None,
                       output_size=None,
                       total_chars=sum(c['chars'] for c in job['chapters'] if c['selected']))
            self.cancel_flags.discard(job_id)
            self._enqueue(job)
            self.save(job)
        return job

    def cancel(self, job_id):
        with self.lock:
            job = self.get(job_id)
            if job['state'] == 'queued':
                job['state'] = 'cancelled'
                job['message'] = 'Cancelled before it started'
                self.save(job)
            elif job['state'] == 'running':
                self.cancel_flags.add(job_id)
                job['message'] = 'Cancelling…'
            return job

    # ---------- section text and edits ----------

    def chapter_text(self, job_id, chapter_index):
        """Paragraphs of a section: original text, current (possibly edited) text, edited flag."""
        from vibetome.web import edits
        job = self.get(job_id)
        ch = next((c for c in job['chapters'] if c['index'] == chapter_index), None)
        if ch is None:
            raise KeyError(chapter_index)
        job_dir = self.dir(job_id)
        originals = edits.original_paragraphs(job_dir / 'book.epub', ch['name'])
        overrides = edits.chapter_edits(job_dir, chapter_index)
        return {
            'index': chapter_index, 'name': ch['name'],
            'paragraphs': [{'block': b, 'original': text, 'text': overrides.get(str(b), text),
                            'edited': str(b) in overrides} for b, text in enumerate(originals)],
        }

    def set_chapter_edits(self, job_id, chapter_index, texts):
        """Replace a section's edits. texts: {block index: text}; paragraphs left out, or equal to
        the original, are reverted. Updates the section's char count and preview, and deletes its
        generated audio so the next run can't reuse audio for the old text."""
        from vibetome.web import edits
        with self.lock:
            job = self.get(job_id)
            if job['state'] in ACTIVE_STATES:
                raise ValueError('Wait for the job to finish (or cancel it) before editing text')
            ch = next((c for c in job['chapters'] if c['index'] == chapter_index), None)
            if ch is None:
                raise KeyError(chapter_index)
            job_dir = self.dir(job_id)
            originals = edits.original_paragraphs(job_dir / 'book.epub', ch['name'])
            overrides = {}
            for b, text in texts.items():
                b = int(b)
                if not 0 <= b < len(originals):
                    raise ValueError(f'Paragraph {b} does not exist in this section')
                if len(text or '') > edits.MAX_PARAGRAPH_CHARS:
                    raise ValueError(f'Paragraph {b} is too long')
                text = edits.normalize_override(text)
                if text != originals[b]:
                    overrides[str(b)] = text
            data = edits.load_edits(job_dir)
            data['chapters'][str(chapter_index)] = {'name': ch['name'], 'blocks': overrides}
            edits.save_edits(job_dir, data)
            current = [overrides.get(str(b), t) for b, t in enumerate(originals)]
            spoken = [t for t in current if t]
            ch['edited'] = len(overrides)
            ch['chars'] = len('\n'.join(spoken))
            ch['preview'] = ' '.join(spoken)[:160] + ('…' if len(' '.join(spoken)) > 160 else '')
            for f in edits.stale_outputs(job_dir / 'out', ch['name']):
                f.unlink()
            self.save(job)
            return job

    # ---------- emotion annotations of a section ----------

    def _chapter(self, job, chapter_index):
        ch = next((c for c in job['chapters'] if c['index'] == chapter_index), None)
        if ch is None:
            raise KeyError(chapter_index)
        return ch

    def chapter_annotations(self, job_id, chapter_index):
        from vibetome.web import annotation_edits
        job = self.get(job_id)
        return annotation_edits.chapter_view(self.dir(job_id), self._chapter(job, chapter_index))

    def edit_annotation(self, job_id, chapter_index, action, block, **kw):
        """action: 'update' (span_index, fields), 'revert' or 'reannotate'. Refused while the job runs,
        because the running job owns the sidecar."""
        from vibetome.web import annotation_edits as ae
        with self.lock:
            job = self.get(job_id)
            if job['state'] in ACTIVE_STATES:
                raise ValueError('Wait for the job to finish (or cancel it) before editing annotations')
            ch = self._chapter(job, chapter_index)
        job_dir = self.dir(job_id)
        if action == 'update':
            view = ae.update_span(job_dir, ch, block, kw['span_index'], kw['fields'])
        elif action == 'revert':
            view = ae.revert_paragraph(job_dir, ch, block)
        elif action == 'reannotate':
            from vibetome.llm_ollama import OllamaEngine
            engine = OllamaEngine(url=job.get('ollama_url'), model=job.get('ollama_model'))
            view = ae.reannotate_paragraph(job_dir, ch, block, engine)
        else:
            raise ValueError(f'Unknown action {action}')
        sidecar = ae.sidecar_path(job_dir)
        with self.lock:
            if sidecar.exists():
                job['annotations_size'] = sidecar.stat().st_size
                self.save(job)
        return view

    # ---------- Qwen3-TTS cast ----------

    def cast(self, job_id, action='view', **kw):
        """action: 'view', 'save' (accent, narrator, other, speakers), 'suggest', 'describe' (name) or 'preview' (name,
        emotion, device; returns a clip path). Changes are refused while the job runs; they apply to
        the next run. Previews of clips that don't exist yet are refused too (the GPU is busy)."""
        from vibetome.web import cast_edits
        with self.lock:
            job = self.get(job_id)
            active = job['state'] in ACTIVE_STATES
        if action not in ('view', 'preview') and active:
            raise ValueError('Wait for the job to finish (or cancel it) before changing the cast')
        job_dir, emap = self.dir(job_id), self.emotion_map
        if action == 'view':
            return cast_edits.view(job_dir, emap)
        if action == 'save':
            return cast_edits.save(job_dir, kw.get('accent'), kw.get('narrator'), kw.get('other'),
                                   kw.get('speakers'), emap)
        if action in ('suggest', 'describe'):
            from vibetome.llm_ollama import OllamaEngine
            llm = OllamaEngine(url=kw.get('ollama_url') or job.get('ollama_url'),
                               model=kw.get('ollama_model') or job.get('cast_model') or job.get('ollama_model'))
            if action == 'describe':
                return cast_edits.describe(job_dir, kw['name'], llm, emap)
            return cast_edits.suggest(job_dir, llm, emap)
        if action == 'preview':
            from vibetome import tts_qwen

            def designer():
                if active:
                    raise ValueError('This voice has no clip yet; preview it once the run is over')
                device = kw.get('device') or self.default_device
                if device == ALL_GPUS:
                    device = freest_gpu(self.gpus)
                return tts_qwen.shared_model(device, 'design')
            return cast_edits.preview_clip(job_dir, kw['name'], kw.get('emotion'), designer, emap)
        raise ValueError(f'Unknown action {action}')

    # ---------- per-chapter audio cache ----------

    def cache_files(self, job_id):
        out = self.dir(job_id) / 'out'
        return [f for g in CHAPTER_CACHE_GLOBS for f in out.glob(g) if f.is_file()]

    def cache_size(self, job_id):
        return sum(f.stat().st_size for f in self.cache_files(job_id))

    # ---------- Audiobookshelf ----------

    def send_to_abs(self, job_id, overwrite=False, include_epub=None):
        """Upload a finished book's .m4b (and optionally its read-along EPUB) to the Audiobookshelf
        library chosen in Connections, in a background thread. Progress and the outcome are in
        job['abs']: {'state': 'uploading'|'done'|'conflict'|'failed', 'progress', 'message', ...}."""
        from vibetome.web import settings as cfg
        conf = cfg.load(self.data_dir)['abs']
        if not (conf.get('url') and conf.get('api_key') and conf.get('library_id') and conf.get('folder_id')):
            raise ValueError('Set up Audiobookshelf (URL, API key and library) in Connections first')
        include_epub = conf.get('include_epub', False) if include_epub is None else include_epub
        with self.lock:
            job = self.get(job_id)
            out = self.dir(job_id) / 'out'
            if job['state'] != 'done' or not (out / 'book.m4b').exists():
                raise ValueError('Only a finished audiobook can be sent')
            if (job.get('abs') or {}).get('state') == 'uploading':
                raise ValueError('It is already being sent')
            job['abs'] = {'state': 'uploading', 'progress': 0, 'message': 'Connecting…', 'started_at': time.time()}
        threading.Thread(target=self._abs_upload, args=(job, conf, overwrite, include_epub),
                         name=f'abs-upload-{job_id}', daemon=True).start()
        return job

    def _abs_upload(self, job, conf, overwrite, include_epub):
        from vibetome.integrations import audiobookshelf as absmod
        out = self.dir(job['id']) / 'out'
        state = job['abs']
        try:
            client = absmod.Audiobookshelf(conf['url'], conf['api_key'])
            title = absmod.safe_name(job.get('title'), 'Untitled')
            files = [(f'{title}.m4b', out / 'book.m4b')]
            epub = out / 'book_readalong.epub'
            if include_epub and epub.exists():
                files.append((f'{title}.epub', epub))
            series = book_series(self.dir(job['id']) / 'book.epub')

            def progress(sent, total):
                state['progress'] = int(sent * 100 / max(total, 1))
                state['message'] = f'Uploading… {sent / 2**20:.0f} of {total / 2**20:.0f} MB'
            client.upload(conf['library_id'], conf['folder_id'], job.get('title') or title, files,
                          author=job.get('author') or None, series=series, overwrite=overwrite, on_progress=progress)
            scanned = client.scan(conf['library_id'])
            state.update(state='done', progress=100, finished_at=time.time(), replaced=overwrite,
                         files=[name for name, _ in files],
                         message='Sent to Audiobookshelf' + ('' if scanned else
                                 '; it appears once Audiobookshelf scans the library (the key may not start scans)'))
        except absmod.ABSConflict as e:
            state.update(state='conflict', message=str(e))
        except Exception as e:
            state.update(state='failed', message=str(e))
        finally:
            with self.lock:
                if job['id'] in self.jobs:
                    self.save(job)

    def free_space(self, job_id):
        """Delete the per-chapter audio of a book. The .m4b and read-along EPUB stay; the next
        run regenerates every chapter."""
        with self.lock:
            job = self.get(job_id)
            if job['state'] in ACTIVE_STATES:
                raise ValueError('Wait for the job to finish (or cancel it) before freeing space')
            files = self.cache_files(job_id)
            freed = sum(f.stat().st_size for f in files)
            for f in files:
                f.unlink(missing_ok=True)
            return freed

    def delete(self, job_id):
        with self.lock:
            job = self.get(job_id)
            if job['state'] == 'running':
                raise ValueError('Cancel the job before deleting it')
            del self.jobs[job_id]
            self.cancel_flags.discard(job_id)
        shutil.rmtree(self.dir(job_id), ignore_errors=True)

    # ---------- worker ----------

    def start_workers(self):
        _install_tee()
        for device in self.devices:
            threading.Thread(target=self._worker_loop, args=(device,), name=f'vibetome-worker-{device}',
                             daemon=True).start()

    def _worker_loop(self, device):
        q = self.queues[device]
        while True:
            job_id = q.get()
            held = []
            try:
                with self.lock:
                    job = self.jobs.get(job_id)
                    if job is None or job['state'] != 'queued' or job.get('device') != device:
                        continue
                # Wait for the device(s) to be free (in a fixed order, so all-GPU and single-GPU books
                # never deadlock), then check again: the book may have been cancelled meanwhile.
                for d in self.reserved(device):
                    self.device_locks[d].acquire()
                    held.append(d)
                with self.lock:
                    job = self.jobs.get(job_id)
                    # Skip if deleted, cancelled while waiting, or re-started on another device.
                    if job is None or job['state'] != 'queued' or job.get('device') != device:
                        continue
                    job['state'] = 'running'
                    job['started_at'] = time.time()
                    job['message'] = 'Loading model…'
                    for d in [device] + held:
                        self.running[d] = job_id
                    self.save(job)
                self._run(job)
            except Exception:
                traceback.print_exc()
            finally:
                with self.lock:
                    for d in [device] + held:
                        if self.running.get(d) == job_id:
                            self.running[d] = None
                for d in reversed(held):
                    self.device_locks[d].release()

    def _run(self, job):
        import vibetome.core as core
        from ebooklib import epub

        job_id = job['id']
        job_dir = self.dir(job_id)
        out_dir = job_dir / 'out'
        out_dir.mkdir(exist_ok=True)
        epub_path = job_dir / 'book.epub'
        chapter_by_index = {c['index']: c for c in job['chapters']}
        from vibetome.web import edits as text_edits
        user_edits = text_edits.load_edits(job_dir)
        # Every mode runs from this copy; same file name, so outputs stay out/book.*
        run_epub = text_edits.build_edited_epub(epub_path, job_dir / 'edited' / 'book.epub', user_edits)
        rate = {'t0': None, 'c0': 0}
        last_save = [0.0]

        def post_event(name, **kw):
            if job_id in self.cancel_flags:
                raise JobCancelled()
            with self.lock:
                if name == 'CORE_CHAPTER_STARTED':
                    chapter_by_index[kw['chapter_index']]['status'] = 'running'
                    job['message'] = f"Reading {chapter_by_index[kw['chapter_index']]['name']}"
                elif name == 'CORE_CHAPTER_FINISHED':
                    chapter_by_index[kw['chapter_index']]['status'] = 'done'
                elif name == 'CORE_PROGRESS':
                    stats = kw['stats']
                    job['processed_chars'] = stats.processed_chars
                    job['progress'] = stats.progress
                    # Measure the real throughput instead of core's fixed 500/50 chars/s guess.
                    now = time.time()
                    if rate['t0'] is None:
                        rate['t0'], rate['c0'] = now, stats.processed_chars
                    elapsed = now - rate['t0']
                    done = stats.processed_chars - rate['c0']
                    if elapsed > 20 and done > 0:
                        job['chars_per_sec'] = round(done / elapsed)
                        job['eta'] = (stats.total_chars - stats.processed_chars) / (done / elapsed)
                    else:
                        job['eta'] = None
                elif name == 'CORE_ANNOTATION_PROGRESS':
                    job['annotation'] = {'done': kw['done'], 'total': kw['total']}
                    job['message'] = f"Annotating emotions: paragraph {kw['done']} of {kw['total']}"
                elif name == 'CORE_BUILDING':
                    job['building'] = {'step': kw['step'], 'done': kw.get('done'), 'total': kw.get('total')}
                    job['message'] = building_message(kw['step'], kw.get('done'), kw.get('total'))
                elif name == 'CORE_FINISHED':
                    job['building'] = None
                    job['message'] = 'Finishing…'
                if name not in ('CORE_PROGRESS', 'CORE_ANNOTATION_PROGRESS') or time.time() - last_save[0] > 5:
                    last_save[0] = time.time()
                    self.save(job)

        log_file = open(job_dir / 'log.txt', 'a', encoding='utf-8')
        tee = _install_tee()
        tee.attach(log_file)
        try:
            print(f"\n=== Job started {time.strftime('%Y-%m-%d %H:%M:%S')} voice={job['voice']} "
                  f"speed={job['speed']} device={job['device']} ===")
            n_edited = sum(len(c['blocks']) for c in user_edits['chapters'].values())
            if n_edited:
                print(f'Using {n_edited} edited paragraph(s) in {len(user_edits["chapters"])} section(s)')
            book = epub.read_epub(str(run_epub))
            document_chapters = core.find_document_chapters_and_extract_texts(book)
            selected = [c for c in document_chapters if chapter_by_index[c.chapter_index]['selected']]
            if job.get('annotate'):
                print(f"Emotion annotation: model={job.get('ollama_model') or '(default)'} "
                      f"url={job.get('ollama_url') or '(default)'} only={job.get('annotate_only')}")
            sidecar = out_dir / 'book.annotations.json'
            device, devices = job['device'], None
            if device == ALL_GPUS:  # clone on every GPU; anything single-device uses the freest one
                devices = list(self.gpus)
                device = freest_gpu(devices)
            core.main(str(run_epub), job['voice'], False, job['speed'], output_folder=str(out_dir),
                      selected_chapters=selected, post_event=post_event, device=device, devices=devices,
                      readalong=job.get('readalong'), annotate=job.get('annotate', False),
                      annotate_only=job.get('annotate_only', False), ollama_url=job.get('ollama_url'),
                      ollama_model=job.get('ollama_model'), emotion_map=self.emotion_map, annotations_path=sidecar,
                      engine=job.get('engine') or 'kokoro', cast_path=out_dir / 'book.cast.json',
                      readalong_bitrate=job.get('readalong_bitrate') or '48k', cast_model=job.get('cast_model'))
            m4b = out_dir / 'book.m4b'
            readalong_epub = out_dir / 'book_readalong.epub'
            with self.lock:
                if sidecar.exists():
                    job['annotations_size'] = sidecar.stat().st_size
                if job.get('annotate_only'):
                    for c in job['chapters']:
                        if c['status'] in ('planned', 'running'):
                            c['status'] = 'annotated'
                    if sidecar.exists() and sidecar.stat().st_mtime >= job['started_at']:
                        job.update(state='done', progress=100, eta=None, message='', output_size=None)
                    else:
                        job.update(state='failed', message='No annotations were written. See the log.')
                    return
                for c in job['chapters']:
                    if c['status'] in ('planned', 'running'):
                        c['status'] = 'skipped'  # core skips near-empty chapters without an event
                if m4b.exists() and m4b.stat().st_mtime >= job['started_at']:
                    job.update(state='done', progress=100, eta=None, message='',
                               output_size=m4b.stat().st_size)
                    if job.get('readalong'):
                        if readalong_epub.exists() and readalong_epub.stat().st_mtime >= job['started_at']:
                            job['epub_size'] = readalong_epub.stat().st_size
                        else:
                            job['message'] = 'The read-along EPUB could not be created. See the log for details.'
                    if not self.keep_wavs:
                        for f in self.cache_files(job['id']):
                            f.unlink()
                else:
                    job.update(state='failed', message='No .m4b was produced. See the log for ffmpeg errors.')
        except JobCancelled:
            print('=== Job cancelled ===')
            with self.lock:
                for c in job['chapters']:
                    if c['status'] == 'running':
                        c['status'] = 'planned'
                job.update(state='cancelled', eta=None,
                           message='Cancelled. Start again to resume from the last finished chapter.')
        except Exception as e:
            traceback.print_exc(file=sys.stdout)
            with self.lock:
                job.update(state='failed', eta=None, message=f'{type(e).__name__}: {e}')
        finally:
            tee.detach()
            log_file.close()
            with self.lock:
                self.cancel_flags.discard(job_id)
                job['finished_at'] = time.time()
                self.save(job)
