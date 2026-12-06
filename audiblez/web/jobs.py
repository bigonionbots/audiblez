"""Job persistence and the single background worker that runs audiblez.core.main.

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


def _install_tee():
    global _tee
    if _tee is None:
        _tee = _ThreadTee(sys.stdout)
        sys.stdout = _tee
    return _tee


class JobStore:
    def __init__(self, data_dir, devices, default_device, keep_wavs=False, emotion_map=None):
        """devices: list of device ids such as ['cuda:0', 'cuda:1', 'cpu']."""
        self.root = Path(data_dir) / 'jobs'
        self.root.mkdir(parents=True, exist_ok=True)
        self.keep_wavs = keep_wavs
        self.emotion_map = emotion_map  # path to the user's emotion_map.yaml, or None for defaults
        self.lock = threading.RLock()
        self.jobs = {}
        self.cancel_flags = set()
        self.devices = list(devices)
        self.default_device = default_device
        self.queues = {d: queue.Queue() for d in self.devices}
        self.running = {d: None for d in self.devices}  # device -> job id
        self._load()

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
        from audiblez.core import find_document_chapters_and_extract_texts, find_good_chapters, find_cover, \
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
            'annotation': None,         # {'done': n, 'total': m} while the LLM pass runs
            'annotations_size': None,
            'chapters': [
                {
                    'index': c.chapter_index,
                    'name': c.get_name(),
                    'chars': len(c.extracted_text),
                    'preview': chapter_beginning_one_liner(c, 160),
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
        }
        with self.lock:
            self.jobs[job_id] = job
            self.save(job)
        return job

    def start(self, job_id, voice, speed, chapter_indexes, device=None, readalong='word', annotation=None):
        """annotation: None, or {'annotate': bool, 'annotate_only': bool, 'ollama_url': str, 'ollama_model': str}."""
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
                       annotation=None)
            job.update(voice=voice, speed=speed, device=device, readalong=readalong or None, epub_size=None,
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
            threading.Thread(target=self._worker_loop, args=(device,), name=f'audiblez-worker-{device}',
                             daemon=True).start()

    def _worker_loop(self, device):
        q = self.queues[device]
        while True:
            job_id = q.get()
            try:
                with self.lock:
                    job = self.jobs.get(job_id)
                    # Skip if deleted, cancelled while waiting, or re-started on another device.
                    if job is None or job['state'] != 'queued' or job.get('device') != device:
                        continue
                    job['state'] = 'running'
                    job['started_at'] = time.time()
                    job['message'] = 'Loading model…'
                    self.running[device] = job_id
                    self.save(job)
                self._run(job)
            except Exception:
                traceback.print_exc()
            finally:
                with self.lock:
                    if self.running.get(device) == job_id:
                        self.running[device] = None

    def _run(self, job):
        import audiblez.core as core
        from ebooklib import epub

        job_id = job['id']
        job_dir = self.dir(job_id)
        out_dir = job_dir / 'out'
        out_dir.mkdir(exist_ok=True)
        epub_path = job_dir / 'book.epub'
        chapter_by_index = {c['index']: c for c in job['chapters']}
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
                elif name == 'CORE_FINISHED':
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
            book = epub.read_epub(str(epub_path))
            document_chapters = core.find_document_chapters_and_extract_texts(book)
            selected = [c for c in document_chapters if chapter_by_index[c.chapter_index]['selected']]
            if job.get('annotate'):
                print(f"Emotion annotation: model={job.get('ollama_model') or '(default)'} "
                      f"url={job.get('ollama_url') or '(default)'} only={job.get('annotate_only')}")
            sidecar = out_dir / 'book.annotations.json'
            core.main(str(epub_path), job['voice'], False, job['speed'], output_folder=str(out_dir),
                      selected_chapters=selected, post_event=post_event, device=job['device'],
                      readalong=job.get('readalong'), annotate=job.get('annotate', False),
                      annotate_only=job.get('annotate_only', False), ollama_url=job.get('ollama_url'),
                      ollama_model=job.get('ollama_model'), emotion_map=self.emotion_map, annotations_path=sidecar)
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
                        for f in [*out_dir.glob('*.wav'), *out_dir.glob('*.timing.json'), *out_dir.glob('*.fingerprint')]:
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
