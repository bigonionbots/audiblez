'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const ACTIVE = ['queued', 'running'];
const STATE_LABEL = { draft: 'Ready to start', queued: 'Queued', running: 'Generating', done: 'Done', failed: 'Failed', cancelled: 'Cancelled' };

let info = null;
let jobs = [];
let current = null;      // full job object currently shown
let view = null;         // root element of the job view
let edit = null;         // unsaved settings for the current job: {voice, speed, selected:Set}
let settingsOpen = false;
let lastRowsKey = '';

// ---------- helpers ----------
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = res.statusText;
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  const ct = res.headers.get('content-type') || '';
  if (ct.includes('application/json')) return res.json();
  if (ct.startsWith('text/')) return res.text();
  return res.blob();
}
const fmtInt = n => (n || 0).toLocaleString();
function fmtDuration(sec) {
  if (sec == null || !isFinite(sec)) return '—';
  sec = Math.max(0, Math.round(sec));
  const h = Math.floor(sec / 3600), m = Math.floor(sec % 3600 / 60), s = sec % 60;
  if (h) return `${h}h ${String(m).padStart(2, '0')}m`;
  if (m) return `${m}m ${String(s).padStart(2, '0')}s`;
  return `${s}s`;
}
function fmtBytes(b) {
  if (!b) return '';
  const u = ['B', 'KB', 'MB', 'GB']; let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return `${b.toFixed(i ? 1 : 0)} ${u[i]}`;
}
const gpus = () => (info ? info.devices.filter(d => d.kind === 'cuda') : []);
const deviceById = id => info && info.devices.find(d => d.id === id);
const isGpuDevice = id => ['cuda', 'multi'].includes((deviceById(id) || {}).kind);
const gpuCount = id => (deviceById(id) || {}).kind === 'multi' ? info.devices.filter(d => d.kind === 'cuda').length : 1;
function deviceLabel(d) {
  if (d.kind === 'cpu') return 'CPU (slow)';
  if (d.kind === 'multi') return `${d.name} together (Qwen3-TTS only)`;
  return `GPU ${d.id.split(':')[1]} · ${d.name}${d.memory_gb ? ` (${d.memory_gb} GB)` : ''}`;
}
// Rough throughput figures from the README: ~600 chars/s on a T4 GPU, ~60 chars/s on CPU.
const guessRate = (id, engine) => engine === 'qwen' ? (isGpuDevice(id) ? 13 * gpuCount(id) : 1) : (isGpuDevice(id) ? 600 : 60);
const qwenInfo = () => (info && info.engines && info.engines.qwen) || { available: false, presets: [] };

// ---------- sidebar ----------
function renderJobList() {
  const ul = $('#job-list');
  $('#job-list-empty').hidden = jobs.length > 0;
  ul.replaceChildren(...jobs.map(j => {
    const li = document.createElement('li');
    li.className = 'job-item' + (current && current.id === j.id ? ' active' : '');
    li.onclick = () => selectJob(j.id);
    const thumb = j.cover_type ? Object.assign(document.createElement('img'), { src: `/api/jobs/${j.id}/cover`, alt: '' })
      : Object.assign(document.createElement('div'), { textContent: '📖' });
    thumb.className = 'thumb';
    const body = document.createElement('div');
    const title = document.createElement('div'); title.className = 'jt'; title.textContent = j.title;
    const st = document.createElement('div'); st.className = 'js';
    const pill = document.createElement('span'); pill.className = `pill ${j.state}`; pill.textContent = j.state;
    st.append(pill);
    if (j.state === 'running') st.append(`${j.progress || 0}%` + (j.eta ? ` · ${fmtDuration(j.eta)} left` : ''));
    else if (j.state === 'done' && j.output_size) st.append(fmtBytes(j.output_size));
    else if (j.author) st.append(j.author);
    body.append(title, st);
    if (j.state === 'running') {
      const bar = document.createElement('div'); bar.className = 'bar';
      bar.innerHTML = `<div class="fill" style="width:${j.progress || 0}%"></div>`;
      body.append(bar);
    }
    li.append(thumb, body);
    return li;
  }));
}

async function refreshJobs() {
  jobs = await api('/api/jobs');
  renderJobList();
}

// ---------- upload ----------
async function uploadFile(file) {
  const status = $('#upload-status');
  status.hidden = false; status.className = 'upload-status';
  status.innerHTML = `<span class="spinner"></span> Reading ${file.name}…`;
  const fd = new FormData(); fd.append('file', file);
  try {
    const job = await api('/api/jobs', { method: 'POST', body: fd });
    status.hidden = true;
    await refreshJobs();
    selectJob(job.id);
  } catch (e) {
    status.className = 'upload-status error';
    status.textContent = e.message;
  }
}

function setupUpload() {
  const dz = $('#dropzone'), input = $('#file-input');
  input.onchange = () => { if (input.files[0]) uploadFile(input.files[0]); input.value = ''; };
  ['dragenter', 'dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('over'); }));
  ['dragleave', 'drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('over'); }));
  dz.addEventListener('drop', e => { const f = e.dataTransfer.files[0]; if (f) uploadFile(f); });
  // Also accept drops anywhere on the page.
  document.addEventListener('dragover', e => e.preventDefault());
  document.addEventListener('drop', e => { e.preventDefault(); const f = e.dataTransfer && e.dataTransfer.files[0]; if (f) uploadFile(f); });
}

// ---------- job view ----------
async function selectJob(id) {
  let job;
  try { job = await api(`/api/jobs/${id}`); } catch (e) { showEmpty(); return; }
  if (location.hash !== `#${id}`) history.replaceState(null, '', `#${id}`);
  current = job;
  edit = {
    voice: job.voice || localStorageGet('voice') || info.default_voice,
    speed: job.speed || Number(localStorageGet('speed')) || 1,
    device: pickDevice(job),
    readalong: job.state === 'draft' ? (localStorageGet('readalong') || 'word') : (job.readalong || 'off'),
    annotate: job.state === 'draft' ? localStorageGet('annotate') === '1' : !!job.annotate,
    annotateOnly: job.state === 'draft' ? false : !!job.annotate_only,
    ollamaUrl: job.ollama_url || localStorageGet('ollama_url') || info.ollama.url,
    ollamaModel: job.ollama_model || localStorageGet('ollama_model') || info.ollama.model,
    castModel: job.state === 'draft' ? (localStorageGet('cast_model') ?? info.ollama.cast_model ?? '') : (job.cast_model || ''),
    selected: new Set(job.chapters.filter(c => c.selected).map(c => c.index)),
    engine: job.state === 'draft' ? (localStorageGet('engine') || 'kokoro') : (job.engine || 'kokoro'),
    readalongBitrate: job.state === 'draft' ? (localStorageGet('readalong_bitrate') || '48k') : (job.readalong_bitrate || '64k'),
  };
  if (!qwenInfo().available) edit.engine = 'kokoro';
  cast = null;
  settingsOpen = job.state !== 'done';
  lastRowsKey = '';
  buildView();
  updateView();
  renderJobList();
}

function pickDevice(job) {
  // Draft jobs default to the device used last; started jobs keep their own.
  const ids = info.devices.map(d => d.id);
  const remembered = localStorageGet('device');
  if (job.state === 'draft' && ids.includes(remembered)) return remembered;
  return ids.includes(job.device) ? job.device : info.default_device;
}

function showEmpty() {
  current = null; view = null;
  $('#job-view').hidden = true; $('#empty-state').hidden = false;
  history.replaceState(null, '', location.pathname);
  renderJobList();
}

function buildView() {
  const root = $('#job-view');
  root.replaceChildren($('#tpl-job').content.cloneNode(true));
  root.hidden = false; $('#empty-state').hidden = true;
  view = root;
  const j = current;

  $('.title', root).textContent = j.title;
  $('.author', root).textContent = j.author;
  $('.filename', root).textContent = j.original_filename;
  const img = $('img.cover', root);
  if (j.cover_type) { img.src = `/api/jobs/${j.id}/cover`; $('.cover.placeholder', root).remove(); }
  else img.remove();

  // voices
  const sel = $('[data-field=voice]', root);
  for (const lang of info.languages) {
    const og = document.createElement('optgroup');
    og.label = `${lang.flag} ${lang.name}`;
    for (const v of lang.voices) {
      const gender = v[1] === 'f' ? '♀' : v[1] === 'm' ? '♂' : '';
      og.append(new Option(`${v}  ${gender}`, v));
    }
    sel.append(og);
  }
  sel.value = edit.voice;
  sel.onchange = () => { edit.voice = sel.value; localStorageSet('voice', sel.value); updateReadalongHint(); };

  const engSel = $('[data-field=engine]', root);
  engSel.querySelector('option[value=qwen]').disabled = !qwenInfo().available;
  engSel.value = edit.engine;
  engSel.onchange = () => { edit.engine = engSel.value; localStorageSet('engine', engSel.value); applyEngine(); };
  setupCastBox(root);

  const raSel = $('[data-field=readalong]', root);
  raSel.value = edit.readalong === 'sentence' ? 'word' : edit.readalong;
  raSel.onchange = () => { edit.readalong = raSel.value; localStorageSet('readalong', raSel.value); updateReadalongHint(); updateSummary(); };
  updateReadalongHint();
  const brSel = $('[data-field=readalong-bitrate]', root);
  brSel.value = edit.readalongBitrate;
  brSel.onchange = () => { edit.readalongBitrate = brSel.value; localStorageSet('readalong_bitrate', brSel.value); };
  setupEmotionBox(root);

  const speed = $('[data-field=speed]', root), out = $('[data-field=speed-out]', root);
  speed.value = edit.speed; out.textContent = `${Number(edit.speed).toFixed(2)}×`;
  speed.oninput = () => { edit.speed = Number(speed.value); out.textContent = `${edit.speed.toFixed(2)}×`; localStorageSet('speed', speed.value); updateSummary(); };

  const devSel = $('[data-field=device]', root);
  $('[data-part=device-field]', root).hidden = info.devices.length < 2;
  for (const d of info.devices) devSel.append(new Option(deviceLabel(d), d.id));
  devSel.value = edit.device;
  devSel.onchange = () => { edit.device = devSel.value; localStorageSet('device', devSel.value); updateDeviceHint(); updateSummary(); };
  updateDeviceHint();

  const firstSel = j.chapters.find(c => c.selected && c.preview) || j.chapters.find(c => c.preview);
  $('[data-field=preview-text]', root).value = firstSel ? firstSel.preview.replace(/…$/, '') : 'Hello! This is a short preview of the selected voice.';

  applyEngine();
  root.addEventListener('click', onViewClick);
  $('details.log-card', root).addEventListener('toggle', e => { if (e.target.open) refreshLog(); });
}

function setupEmotionBox(root) {
  const box = $('.emotion-box', root);
  const annotate = $('[data-field=annotate]', root), only = $('[data-field=annotate-only]', root);
  const url = $('[data-field=ollama-url]', root), model = $('[data-field=ollama-model]', root);
  $('.emotion-map-path', root).textContent = info.emotion_map;
  annotate.checked = edit.annotate; only.checked = edit.annotateOnly;
  const castModel = $('[data-field=cast-model]', root);
  url.value = edit.ollamaUrl; model.value = edit.ollamaModel; castModel.value = edit.castModel;
  const sync = () => {
    box.classList.toggle('off', !edit.annotate);
    updateReadalongHint(); updateSummary();
  };
  annotate.onchange = () => {
    edit.annotate = annotate.checked; localStorageSet('annotate', annotate.checked ? '1' : '0');
    if (edit.annotate && !$('#ollama-models option', root)) refreshModels();
    sync();
  };
  only.onchange = () => { edit.annotateOnly = only.checked; updateSummary(); };
  url.onchange = () => { edit.ollamaUrl = url.value.trim(); localStorageSet('ollama_url', edit.ollamaUrl); refreshModels(); };
  model.onchange = () => { edit.ollamaModel = model.value.trim(); localStorageSet('ollama_model', edit.ollamaModel); };
  castModel.onchange = () => { edit.castModel = castModel.value.trim(); localStorageSet('cast_model', edit.castModel); };
  $('[data-field=annotations-upload]', root).onchange = e => { const f = e.target.files[0]; if (f) uploadAnnotations(f); e.target.value = ''; };
  sync();
  if (edit.annotate) refreshModels();
}

async function refreshModels() {
  if (!view) return;
  const hint = $('.models-hint', view), list = $('#ollama-models', view);
  hint.textContent = 'Checking Ollama…';
  try {
    const res = await api(`/api/ollama/models?url=${encodeURIComponent(edit.ollamaUrl)}`);
    list.replaceChildren(...res.models.map(m => new Option(m, m)));
    const has = res.models.includes(edit.ollamaModel) || res.models.includes(`${edit.ollamaModel}:latest`);
    hint.textContent = res.models.length === 0 ? 'Ollama is running but has no models. Pull one with: ollama pull qwen2.5:7b-instruct'
      : has ? `✓ Ollama is up · ${res.models.length} model${res.models.length > 1 ? 's' : ''} installed`
      : `⚠ "${edit.ollamaModel}" is not installed. Available: ${res.models.join(', ')}`;
  } catch (e) {
    hint.textContent = `⚠ ${e.message}`;
  }
}

async function uploadAnnotations(file) {
  const fd = new FormData(); fd.append('file', file);
  try {
    current = await api(`/api/jobs/${current.id}/annotations`, { method: 'PUT', body: fd });
    updateView();
    alert('Annotations uploaded. Start the book again to synthesize with your edits (no LLM calls for unchanged paragraphs).');
  } catch (e) { alert(`Upload failed: ${e.message}`); }
}

function updateDeviceHint() {
  if (!view) return;
  const sel = $('[data-field=device]', view);
  for (const opt of sel.options) {
    const d = deviceById(opt.value);
    if (d) opt.textContent = deviceLabel(d) + (d.busy_with ? ' · busy' : '');
  }
  const d = deviceById(edit.device);
  const hint = $('.device-hint', view);
  if (!d) { hint.textContent = ''; return; }
  if (d.busy_with) hint.textContent = `Busy with "${d.busy_with}". This book will wait in that device's queue.`;
  else if (d.kind === 'cpu') hint.textContent = 'Roughly 10× slower than a GPU.';
  else if (d.kind === 'multi') hint.textContent = 'Qwen3-TTS chapters are cloned on every GPU at once, each card taking the next chapter when it is free; the book waits until all GPUs are free. Kokoro books use one GPU.';
  else hint.textContent = gpus().length > 1 ? 'Books on different GPUs are generated at the same time.' : 'Idle.';
}

function updateReadalongHint() {
  if (!view) return;
  const hint = $('.readalong-hint', view);
  const english = edit.engine === 'qwen' || 'ab'.includes(edit.voice[0]);
  hint.textContent = {
    word: english
      ? 'Also creates an EPUB 3 with the audio built in. Reading apps that support it (Thorium, Apple Books, BookFusion) highlight each word as it is spoken.'
      : 'Word timings are only available for English voices, so this voice will highlight each sentence instead.',
    paragraph: 'Also creates an EPUB 3 with the audio built in, highlighting each paragraph as it is read.',
    off: 'Only the .m4b audiobook is created.',
  }[edit.readalong] || '';
}

function onViewClick(e) {
  const btn = e.target.closest('[data-act]');
  if (!btn) return;
  const act = btn.dataset.act;
  const actions = {
    delete: deleteJob, cancel: cancelJob, start: startJob, preview: () => previewVoice(btn),
    'toggle-settings': () => { settingsOpen = !settingsOpen; updateView(); },
    'sel-all': () => setSelection(current.chapters.map(c => c.index)),
    'sel-none': () => setSelection([]),
    'sel-auto': () => setSelection(current.chapters.filter(c => c.auto).map(c => c.index)),
    'refresh-models': refreshModels,
    'cast-preview': () => castPreview(btn),
    'cast-reseed': () => castReseed(btn),
    'cast-describe': () => castDescribe(btn),
    'cast-suggest': () => castSuggest(btn),
    'free-space': freeSpace,
    'abs-send': () => absSend(false),
    'abs-replace': () => absSend(true),
  };
  if (actions[act]) { if (act !== 'download') e.preventDefault(); actions[act](); }
}

function setSelection(indexes) {
  edit.selected = new Set(indexes);
  lastRowsKey = '';
  renderChapters();
  updateSummary();
}

function editable() { return current && !ACTIVE.includes(current.state); }

function updateView() {
  if (!view || !current) return;
  const j = current, root = view;
  const active = ACTIVE.includes(j.state);
  if (edit.engine === 'qwen' && cast && cast.state !== j.state) {  // a run may have picked voices: reload
    cast.state = j.state;
    loadCast();
  }

  const pill = $('.pill.state', root);
  pill.className = `pill state ${j.state}`; pill.textContent = j.state;
  $('[data-act=delete]', root).disabled = j.state === 'running';

  // status (queued / running)
  const status = $('[data-part=status]', root);
  status.hidden = !active;
  if (active) {
    const dev = j.device_name || j.device || '';
    $('.status-title', root).innerHTML = j.state === 'running'
      ? `<span class="spinner"></span> Generating on ${escapeHtml(dev)}`
      : `Waiting for ${escapeHtml(dev)}` + (j.queue_position ? ` · #${j.queue_position} in queue` : '');
    $('.status-msg', root).textContent = j.message || '';
    $('.bar .fill', status).style.width = `${j.progress || 0}%`;
    $('[data-stat=progress]', root).textContent = `${j.progress || 0}%`;
    $('[data-stat=chars]', root).textContent = `${fmtInt(j.processed_chars)} / ${fmtInt(j.total_chars)} chars`;
    $('[data-stat=rate]', root).textContent = j.chars_per_sec ? `${fmtInt(j.chars_per_sec)} chars/s` : '';
    $('[data-stat=eta]', root).textContent = j.state === 'running' ? `ETA ${j.eta ? fmtDuration(j.eta) : 'measuring…'}` : '';
    if (j.state === 'running' && j.building) {
      const b = j.building;
      const counted = ['epub', 'voices'].includes(b.step) && b.total;
      const pct = counted ? Math.floor(100 * b.done / b.total) : b.step === 'cast' ? 0 : 100;
      const title = { epub: 'Building the read-along EPUB', m4b: 'Building the audiobook',
        cast: 'Casting the characters (the LLM reads the book’s descriptions of them)',
        voices: 'Designing the voices' }[b.step] || 'Working';
      $('.status-title', root).innerHTML = `<span class="spinner"></span> ${title}`;
      $('.bar .fill', status).style.width = `${pct}%`;
      $('[data-stat=progress]', root).textContent = counted ? `${b.done} / ${b.total} ${b.step === 'voices' ? 'voices' : 'chapters'}`
        : b.step === 'm4b' ? 'audio done' : '';
      $('[data-stat=chars]', root).textContent = '';
      $('[data-stat=rate]', root).textContent = '';
      $('[data-stat=eta]', root).textContent = b.step === 'm4b' ? 'joining chapters and adding the cover…' : '';
    }
    const annotating = j.state === 'running' && j.annotation && !j.processed_chars && j.annotation.done < j.annotation.total;
    if (annotating) {
      const pct = Math.floor(100 * j.annotation.done / Math.max(1, j.annotation.total));
      $('.status-title', root).innerHTML = `<span class="spinner"></span> Annotating emotions with ${escapeHtml(j.ollama_model || info.ollama.model)}`;
      $('.bar .fill', status).style.width = `${pct}%`;
      $('[data-stat=progress]', root).textContent = `${pct}%`;
      $('[data-stat=chars]', root).textContent = `${j.annotation.done} / ${j.annotation.total} paragraphs`;
      $('[data-stat=rate]', root).textContent = '';
      $('[data-stat=eta]', root).textContent = j.annotate_only ? '' : 'audio starts after this';
    }
    $('[data-act=cancel]', root).textContent = j.state === 'queued' ? 'Remove from queue' : 'Cancel';
  }

  // result
  const result = $('[data-part=result]', root);
  result.hidden = j.state !== 'done';
  const annBtn = $('[data-act=download-annotations]', root);
  annBtn.hidden = !j.annotations_size;
  annBtn.href = `/api/jobs/${j.id}/annotations`;
  $('.annotation-file', root).hidden = !j.annotations_size;
  $('[data-act=download-annotations-2]', root).href = `/api/jobs/${j.id}/annotations`;
  $('.annotation-file-info', root).textContent = j.annotations_size ? `Annotation file: ${fmtBytes(j.annotations_size)}` : '';
  const audioReady = j.state === 'done' && !!j.output_size;
  $('[data-act=download]', root).hidden = !audioReady;
  $('.player', root).hidden = !audioReady;
  const prepared = j.engine === 'qwen';
  $('.result-title', root).textContent = audioReady ? 'Your audiobook is ready' : prepared ? 'Annotations, cast and voices ready' : 'Annotations ready';
  if (j.state === 'done' && !audioReady) {
    const took = j.finished_at && j.started_at ? ` · took ${fmtDuration(j.finished_at - j.started_at)}` : '';
    $('.result-info', root).textContent = `${fmtBytes(j.annotations_size)} annotation file · ${j.ollama_model || info.ollama.model}${took}. ` +
      (prepared ? 'Review the characters and their voices in the Voices panel (▶ plays each one), then untick "Prepare only" and start again to generate the audio.'
        : 'Edit it if you like, then untick "Annotate only" and start again to generate the audio.');
  }
  if (audioReady) {
    const player = $('.player', root);
    const src = `/api/jobs/${j.id}/audio?v=${Math.round(j.finished_at || 0)}`;
    if (!player.src.endsWith(src)) player.src = src;
    $('[data-act=download]', root).href = `/api/jobs/${j.id}/audio?download=true`;
    const epubBtn = $('[data-act=download-epub]', root);
    epubBtn.hidden = !j.epub_size;
    epubBtn.href = `/api/jobs/${j.id}/epub`;
    epubBtn.title = j.epub_size ? `${fmtBytes(j.epub_size)} · ${j.readalong} highlighting` : '';
    const took = j.finished_at && j.started_at ? ` · generated in ${fmtDuration(j.finished_at - j.started_at)}` : '';
    $('.result-info', root).textContent = `${fmtBytes(j.output_size)}` + (j.epub_size ? ` + ${fmtBytes(j.epub_size)} read-along EPUB` : '') + (j.annotate ? ' · emotion-annotated' : '') + ` · voice ${j.voice} · ${Number(j.speed).toFixed(2)}×${took}` + (j.device_name ? ` on ${j.device_name}` : '');
  }

  const cacheRow = $('.cache-row', root);
  cacheRow.hidden = !(j.state === 'done' && j.cache_bytes > 0);
  $('.cache-info', root).textContent = `Chapter audio kept: ${fmtBytes(j.cache_bytes || 0)}. ` +
    'Re-runs then only regenerate the chapters you change.';

  renderAbsRow(j, root, audioReady);

  // error / cancelled
  const err = $('[data-part=error]', root);
  const doneWarning = j.state === 'done' && j.message;
  err.hidden = !(j.state === 'failed' || (j.state === 'cancelled' && j.message) || doneWarning);
  $('.err-title', root).textContent = j.state === 'failed' ? 'Generation failed' : doneWarning ? 'Partly done' : 'Cancelled';
  $('.err-msg', root).textContent = j.message || '';
  err.style.borderColor = j.state === 'cancelled' ? 'var(--border)' : '';
  err.style.background = j.state === 'cancelled' ? 'var(--surface)' : '';

  // settings
  const settings = $('[data-part=settings]', root);
  settings.hidden = active;
  const toggle = $('[data-act=toggle-settings]', root);
  toggle.hidden = j.state !== 'done';
  toggle.textContent = settingsOpen ? 'Hide' : 'Change & re-run';
  settings.classList.toggle('collapsed', j.state === 'done' && !settingsOpen);

  $('.chapter-tools', root).hidden = !editable() || (j.state === 'done' && !settingsOpen);
  const start = $('[data-part=start]', root);
  start.hidden = !editable() || (j.state === 'done' && !settingsOpen);
  $('[data-act=start]', root).textContent =
    { draft: 'Start', failed: 'Retry', cancelled: 'Resume', done: 'Re-run' }[j.state] || 'Start';

  renderChapters();
  updateSummary();
}

function renderChapters() {
  const j = current;
  const canEdit = editable() && !(j.state === 'done' && !settingsOpen);
  const key = JSON.stringify([canEdit, [...edit.selected], j.chapters.map(c => [c.status, c.chars, c.edited || 0])]);
  if (key === lastRowsKey) return;
  lastRowsKey = key;

  const tbody = $('table.chapters tbody', view);
  const rows = j.chapters.map((c, i) => {
    const on = canEdit ? edit.selected.has(c.index) : c.selected;
    const tr = document.createElement('tr');
    tr.className = (on ? '' : 'off') + (canEdit ? ' clickable' : '');
    const cb = document.createElement('input');
    cb.type = 'checkbox'; cb.checked = on; cb.disabled = !canEdit;
    const td0 = document.createElement('td'); td0.className = 'c-check'; td0.append(cb);
    const td1 = document.createElement('td'); td1.className = 'c-num muted'; td1.textContent = i + 1;
    const td2 = document.createElement('td');
    const name = document.createElement('div'); name.className = 'ch-name'; name.textContent = c.name;
    if (c.auto) { const a = document.createElement('span'); a.className = 'ch-auto'; a.textContent = 'AUTO'; a.title = 'Detected as a chapter'; name.append(a); }
    if (c.edited) { const e = document.createElement('span'); e.className = 'ch-edited'; e.textContent = `✎ ${c.edited} edited`; e.title = 'Paragraphs with edited text'; name.append(e); }
    if (c.chars || c.edited) {
      const tb = document.createElement('button');
      tb.type = 'button'; tb.className = 'link-btn ch-text-btn'; tb.textContent = '📖 Text';
      tb.title = 'View (and edit) the text of this section';
      tb.onclick = (e) => { e.stopPropagation(); openTextViewer(c.index); };
      name.append(tb);
    }
    const prev = document.createElement('div'); prev.className = 'ch-preview'; prev.textContent = c.preview;
    td2.append(name);
    if (j.has_toc) {  // the m4b's chapters follow the table of contents (toc.py)
      const toc = document.createElement('div'); toc.className = 'ch-toc';
      if (c.toc && c.toc.length) {
        toc.textContent = `📑 ${c.toc.join(' · ')}`;
        toc.title = c.toc.length > 1 ? 'Audiobook chapters starting in this section (from the table of contents)'
          : 'Audiobook chapter title (from the table of contents)';
      } else {
        toc.textContent = '↳ continues the chapter before'; toc.classList.add('muted');
        toc.title = 'Not in the table of contents: in the audiobook it is part of the chapter before it';
      }
      td2.append(toc);
    }
    td2.append(prev);
    const td3 = document.createElement('td'); td3.className = 'c-num'; td3.textContent = fmtInt(c.chars);
    const td4 = document.createElement('td');
    const statusText = { done: '✓ done', running: '● reading', planned: 'planned', skipped: 'skipped (empty)', annotated: '✎ annotated' }[c.status] || '';
    td4.innerHTML = `<span class="st ${c.status}">${statusText}</span>`;
    tr.append(td0, td1, td2, td3, td4);
    if (canEdit) {
      tr.onclick = (e) => {
        if (edit.selected.has(c.index)) edit.selected.delete(c.index); else edit.selected.add(c.index);
        lastRowsKey = '';
        renderChapters(); updateSummary();
      };
    }
    return tr;
  });
  tbody.replaceChildren(...rows);
}

// ---------- section text viewer ----------
const tv = { jobId: null, index: null, data: null, unlocked: false, draft: {},  // draft: block -> text
             view: 'text', ann: null, filter: null, reviewPos: -1 };

function tvActive() { return current && ACTIVE.includes(current.state); }

async function openTextViewer(index) {
  const dlg = $('#text-dialog');
  tv.jobId = current.id; tv.index = index; tv.unlocked = false; tv.draft = {};
  tv.view = 'text'; tv.ann = null; tv.filter = null; tv.reviewPos = -1;
  closePop();
  $('.td-body', dlg).innerHTML = '<p class="muted td-empty"><span class="spinner"></span> Loading…</p>';
  $('.td-name', dlg).textContent = (current.chapters.find(c => c.index === index) || {}).name || '';
  $('.td-meta', dlg).textContent = '';
  if (!dlg.open) dlg.showModal();
  try {
    tv.data = await api(`/api/jobs/${tv.jobId}/chapters/${index}/text`);
  } catch (e) {
    $('.td-body', dlg).innerHTML = `<p class="td-empty">Could not load the text: ${escapeHtml(e.message)}</p>`;
    return;
  }
  await tvLoadAnnotations();
  renderTextViewer();
}

async function tvLoadAnnotations() {
  try { tv.ann = await api(`/api/jobs/${tv.jobId}/chapters/${tv.index}/annotations`); }
  catch (e) { tv.ann = null; console.warn('annotations', e); }
  if (!tv.ann || !tv.ann.available) tv.view = 'text';
}

function tvCurrent(p) { return p.block in tv.draft ? tv.draft[p.block] : p.text; }
function tvDirtyCount() { return tv.data ? tv.data.paragraphs.filter(p => p.block in tv.draft && tv.draft[p.block] !== p.text).length : 0; }

function renderTextViewer() {
  const dlg = $('#text-dialog'), d = tv.data;
  const active = tvActive();
  if (active) tv.unlocked = false;
  const edited = d.paragraphs.filter(p => p.edited).length;
  const chars = d.paragraphs.reduce((n, p) => n + tvCurrent(p).length, 0);
  $('.td-name', dlg).textContent = d.name;
  $('.td-meta', dlg).textContent = `${d.paragraphs.length} paragraphs · ${fmtInt(chars)} chars` + (edited ? ` · ${edited} edited` : '');
  const lock = $('[data-td=lock]', dlg);
  lock.textContent = tv.unlocked ? '🔓 Editing' : '🔒 Locked';
  lock.setAttribute('aria-pressed', String(tv.unlocked));
  lock.disabled = active;
  lock.title = active ? 'The book is being generated; text can be edited once it finishes or is cancelled'
    : tv.unlocked ? 'Lock the text again' : 'Unlock to edit this section’s text';
  $('[data-td=revert-all]', dlg).disabled = active || (!edited && !tvDirtyCount());
  const emotions = tv.view === 'emotions';
  const views = $('.td-views', dlg);
  views.hidden = !(tv.ann && tv.ann.available);
  $('[data-td=view-text]', dlg).setAttribute('aria-selected', String(!emotions));
  $('[data-td=view-emotions]', dlg).setAttribute('aria-selected', String(emotions));
  $('[data-td=view-emotions]', dlg).disabled = tvDirtyCount() > 0;
  $('[data-td=view-emotions]', dlg).title = tvDirtyCount() ? 'Save or discard your text changes first' : 'Review and edit the emotion annotations';
  $('[data-td=revert-all]', dlg).hidden = emotions;
  if (emotions) lock.title = active ? 'The book is being generated; annotations can be edited once it finishes'
    : tv.unlocked ? 'Lock the annotations again' : 'Unlock to edit annotations';
  const notice = $('.td-notice', dlg);
  if (emotions) {
    notice.hidden = !(active || !tv.ann.annotated);
    notice.textContent = active ? 'This book is being generated, so annotations can’t be changed right now.'
      : 'This section hasn’t been annotated yet. Run the book with emotion annotation, or annotate paragraphs here one by one.';
  } else {
    notice.hidden = !(active || (edited && current.state === 'done'));
    notice.textContent = active ? 'This book is being generated, so its text can’t be changed right now.'
      : 'Edited text is used the next time you start this book (Change & re-run).';
  }

  const body = $('.td-body', dlg);
  closePop();
  $('.td-legend', dlg).hidden = !emotions;
  if (!d.paragraphs.length) { body.innerHTML = '<p class="muted td-empty">This section has no text.</p>'; }
  else if (emotions) { renderLegend(); body.replaceChildren(...d.paragraphs.map(p => renderEmoParagraph(p, active))); applyEmoFilter(); }
  else body.replaceChildren(...d.paragraphs.map(p => renderTvParagraph(p, active)));
  const dirty = tvDirtyCount();
  $('.td-foot', dlg).hidden = !tv.unlocked || emotions;
  $('.td-dirty', dlg).textContent = dirty ? `${dirty} unsaved change${dirty > 1 ? 's' : ''}` : 'No unsaved changes';
  $('[data-td=save]', dlg).disabled = !dirty;
  $('[data-td=discard]', dlg).disabled = !dirty;
  if (tv.unlocked) body.querySelectorAll('textarea').forEach(autosize);
}

function autosize(t) { t.style.height = 'auto'; t.style.height = `${t.scrollHeight + 2}px`; }

function renderTvParagraph(p, active) {
  const wrap = document.createElement('div');
  const text = tvCurrent(p);
  const dirty = p.block in tv.draft && tv.draft[p.block] !== p.text;
  wrap.className = 'td-para' + (dirty ? ' dirty' : p.edited ? ' edited' : '') + (!text ? ' removed' : '');
  if (tv.unlocked) {
    const ta = document.createElement('textarea');
    ta.value = text; ta.spellcheck = true; ta.rows = 1;
    ta.oninput = () => {
      tv.draft[p.block] = ta.value;
      autosize(ta);
      const isDirty = ta.value !== p.text;
      wrap.classList.toggle('dirty', isDirty);
      wrap.classList.toggle('edited', !isDirty && p.edited);
      const n = tvDirtyCount(), dlg = $('#text-dialog');
      $('.td-dirty', dlg).textContent = n ? `${n} unsaved change${n > 1 ? 's' : ''}` : 'No unsaved changes';
      $('[data-td=save]', dlg).disabled = !n;
      $('[data-td=discard]', dlg).disabled = !n;
      $('[data-td=revert-all]', dlg).disabled = false;
    };
    wrap.append(ta);
  } else {
    const para = document.createElement('p');
    para.textContent = text || '(removed: this paragraph won’t be read)';
    wrap.append(para);
  }
  const differs = text !== p.original;
  if (differs || dirty) {
    const tools = document.createElement('div'); tools.className = 'td-tools';
    tools.append(dirty ? 'unsaved' : 'edited');
    if (differs) {
      const rv = document.createElement('button');
      rv.type = 'button'; rv.className = 'link-btn'; rv.textContent = '↺ Revert to original';
      rv.disabled = active;
      rv.onclick = () => tvRevertParagraph(p);
      const det = document.createElement('details');
      det.innerHTML = '<summary>Show original</summary>';
      const orig = document.createElement('div'); orig.className = 'td-original'; orig.textContent = p.original;
      det.append(orig);
      tools.append(rv, det);
    }
    wrap.append(tools);
  }
  return wrap;
}

async function tvSave(paragraphTexts) {
  // paragraphTexts: block -> text for every paragraph that should differ from the original
  const res = await api(`/api/jobs/${tv.jobId}/chapters/${tv.index}/text`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ paragraphs: paragraphTexts }),
  });
  tv.data = res.text;
  if (current && current.id === tv.jobId) { current = res.job; lastRowsKey = ''; updateView(); }
  await tvLoadAnnotations();  // edited paragraphs now show as needing re-annotation
}

// ---------- Emotions view ----------
const EMO_LABEL = e => e[0].toUpperCase() + e.slice(1);

function emoTooltip(s, v) {
  if (v.state === 'stale' || v.state === 'missing') return 'Not annotated for the current text';
  const who = s.as_narration ? 'quoted term, read as narration' : s.type === 'dialogue' ? (s.speaker || 'unknown speaker') : 'narration';
  const parts = [`${who} · ${s.emotion} ${Number(s.intensity).toFixed(1)}`];
  if (s.pause_after_ms) parts.push(`pause ${s.pause_after_ms} ms`);
  if (s.flags && s.flags.length) parts.push(`⚑ ${s.flags.join(', ')}`);
  return parts.join(' · ');
}

function renderEmoParagraph(p, active) {
  const wrap = document.createElement('div');
  wrap.className = 'td-para';
  wrap.dataset.block = p.block;
  const v = tv.ann.blocks[p.block];
  const para = document.createElement('p');
  wrap.append(para);
  if (!v) {  // not narrated: a scene-break line, or a removed paragraph
    para.textContent = p.text || '(removed: this paragraph won’t be read)';
    para.className = 'muted';
    return wrap;
  }
  wrap.classList.add(v.state);
  const text = p.text;
  const consistent = v.spans.every(sp => text.slice(sp.start, sp.end) === sp.text);
  let pos = 0;
  v.spans.forEach((sp, k) => {
    if (consistent && sp.start > pos) para.append(text.slice(pos, sp.start));
    else if (!consistent && k) para.append(' ');
    const el = document.createElement('span');
    const annotated = v.state === 'ok' || v.state === 'invalid';
    const emo = annotated ? sp.emotion : 'neutral';
    el.className = `emo ${emo === 'neutral' ? 'neutral' : ''}` + (sp.flags && sp.flags.length ? ' flagged' : '') + (sp.as_narration ? ' as-narration' : '');
    el.style.setProperty('--emo', `var(--emo-${emo})`);
    // Light tints, so long passages stay readable; narration fainter than dialogue.
    const strength = (0.07 + 0.30 * (annotated ? sp.intensity : 0)) * (sp.type === 'narration' || sp.as_narration ? 0.65 : 1);
    el.style.setProperty('--a', strength.toFixed(3));
    el.dataset.block = p.block; el.dataset.k = k; el.dataset.emotion = emo;
    el.textContent = sp.text;
    el.title = emoTooltip(sp, v);
    para.append(el);
    if (annotated && sp.pause_after_ms >= tv.ann.long_pause_ms) {
      const tick = document.createElement('span');
      tick.className = 'pause-tick'; tick.title = `${sp.pause_after_ms} ms pause`;
      para.append(tick);
    }
    pos = sp.end;
  });
  if (consistent && pos < text.length) para.append(text.slice(pos));

  const notes = [];
  const btn = (label, td, disabled) => {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'link-btn'; b.textContent = label; b.dataset.td = td; b.dataset.block = p.block;
    b.disabled = !!disabled; return b;
  };
  const canEdit = tv.unlocked && !active;
  if (v.state === 'stale') notes.push('Text edited since it was annotated; it will be re-annotated on the next run.', btn('↻ Re-annotate now', 'reannotate', !canEdit));
  if (v.state === 'missing') notes.push('Not annotated yet.', btn('↻ Annotate now', 'reannotate', !canEdit));
  for (const f of v.flags || []) { const w = document.createElement('span'); w.className = 'warn'; w.textContent = `⚑ ${f}`; notes.push(w); }
  if (v.has_llm_original) notes.push('hand-edited', btn('↺ Revert to LLM annotation', 'revert-llm', active));
  if (v.flags && v.flags.length) wrap.classList.add('para-flagged');
  if (notes.length) {
    const n = document.createElement('div'); n.className = 'ann-note';
    n.append(...notes.map(x => typeof x === 'string' ? Object.assign(document.createElement('span'), { textContent: x }) : x));
    wrap.append(n);
  }
  return wrap;
}

function renderLegend() {
  const leg = $('.td-legend', $('#text-dialog'));
  const counts = tv.ann.counts || {};
  const chips = tv.ann.emotions.filter(e => counts[e]).map(e => {
    const c = document.createElement('button');
    c.type = 'button'; c.className = `emo-chip ${e === 'neutral' ? 'neutral' : ''}` + (tv.filter === e ? ' active' : '');
    c.style.setProperty('--emo', `var(--emo-${e})`);
    c.dataset.td = 'filter'; c.dataset.emo = e;
    c.title = tv.filter === e ? 'Show all emotions' : `Show only ${e}`;
    c.innerHTML = `<span class="dot"></span>${EMO_LABEL(e)} <span class="n">${counts[e]}</span>`;
    return c;
  });
  const parts = [...chips];
  if (!chips.length) parts.push(Object.assign(document.createElement('span'), { className: 'muted small', textContent: 'No annotations in this section yet.' }));
  parts.push(Object.assign(document.createElement('span'), { className: 'spacer' }));
  if (tv.ann.review_count) {
    const r = document.createElement('button');
    r.type = 'button'; r.className = 'emo-chip review' + (tv.filter === 'review' ? ' active' : '');
    r.dataset.td = 'filter'; r.dataset.emo = 'review';
    r.title = 'Dialogue without a speaker, paragraphs where the LLM failed, invalid or outdated annotations';
    r.innerHTML = `⚑ Needs review <span class="n">${tv.ann.review_count}</span>`;
    const next = document.createElement('button');
    next.type = 'button'; next.className = 'btn ghost small'; next.dataset.td = 'next-review'; next.textContent = 'Next ›';
    parts.push(r, next);
  }
  leg.replaceChildren(...parts);
}

function applyEmoFilter() {
  const body = $('.td-body', $('#text-dialog'));
  body.querySelectorAll('.emo').forEach(el => {
    const dim = tv.filter === 'review' ? !el.classList.contains('flagged') && !el.closest('.para-flagged, .stale, .missing')
      : tv.filter ? el.dataset.emotion !== tv.filter : false;
    el.classList.toggle('dim', dim);
  });
}

function nextReview() {
  const body = $('.td-body', $('#text-dialog'));
  const items = [...body.querySelectorAll('.emo.flagged, .td-para.para-flagged, .td-para.stale')];
  if (!items.length) return;
  tv.reviewPos = (tv.reviewPos + 1) % items.length;
  const el = items[tv.reviewPos];
  el.scrollIntoView({ block: 'center', behavior: 'smooth' });
  const target = el.classList.contains('emo') ? el : el.querySelector('.emo') || el;
  target.classList.remove('flash'); void target.offsetWidth; target.classList.add('flash');
}

// ---------- annotation popover ----------
let popTarget = null;

function closePop() {
  const pop = $('.emo-pop', $('#text-dialog'));
  if (pop) pop.hidden = true;
  if (popTarget) popTarget.classList.remove('selected');
  popTarget = null;
}

function openPop(el) {
  const dlg = $('#text-dialog'), pop = $('.emo-pop', dlg);
  closePop();
  popTarget = el; el.classList.add('selected');
  const block = Number(el.dataset.block), k = Number(el.dataset.k);
  const v = tv.ann.blocks[block], sp = v.spans[k];
  const canEdit = tv.unlocked && !tvActive();
  const kind = sp.as_narration ? 'Quoted term · read as narration' : sp.type === 'dialogue' ? 'Dialogue' : 'Narration';
  const head = `<div class="pop-head"><strong>${kind}</strong>
    <button type="button" class="btn ghost small" data-td="pop-close" aria-label="Close">✕</button></div>
    <div class="pop-quote">${escapeHtml(sp.text)}</div>`;
  if (v.state === 'stale' || v.state === 'missing') {
    pop.innerHTML = head + `<p class="hint">${v.state === 'stale' ? 'The text of this paragraph changed since it was annotated.' : 'This paragraph has not been annotated.'}</p>
      <div class="pop-foot"><button type="button" class="btn small" data-td="reannotate" data-block="${block}" ${canEdit ? '' : 'disabled'}>↻ Annotate now</button></div>
      ${canEdit ? '' : '<p class="hint">🔒 Unlock to edit.</p>'}`;
  } else {
    const dis = canEdit ? '' : 'disabled';
    const chips = tv.ann.emotions.map(e => `<button type="button" class="emo-chip ${e === 'neutral' ? 'neutral' : ''}" style="--emo: var(--emo-${e})"
      data-pop-emo="${e}" aria-pressed="${e === sp.emotion}" ${dis}><span class="dot"></span>${EMO_LABEL(e)}</button>`).join('');
    const speakers = tv.ann.speakers.map(n => `<option value="${escapeHtml(n)}"></option>`).join('');
    pop.innerHTML = head +
      (sp.flags && sp.flags.length ? `<div class="pop-flags">⚑ ${escapeHtml(sp.flags.join(', '))}</div>` : '') +
      (v.flags && v.flags.length ? `<div class="pop-flags">⚑ ${escapeHtml(v.flags.join(', '))}</div>` : '') +
      `<div class="chips">${chips}</div>
      <label>Intensity <input type="range" min="0" max="1" step="0.05" value="${sp.intensity}" data-pop="intensity" ${dis}>
        <output>${Number(sp.intensity).toFixed(2)}</output></label>
      <label>Pause after <input type="number" min="0" max="5000" step="50" value="${sp.pause_after_ms}" data-pop="pause" ${dis}><span class="hint">ms</span></label>
      ${sp.type === 'dialogue' ? `<label class="pop-check" title="Quotes around a word or title inside the narration, not speech. It is read as part of the narrator's sentence.">
          <input type="checkbox" data-pop="as-narration" ${sp.as_narration ? 'checked' : ''} ${dis}> Not speech: part of the narration${sp.quoted_term ? ' <span class="hint">(detected)</span>' : ''}</label>
        <label data-pop-row="speaker" ${sp.as_narration ? 'hidden' : ''}>Speaker <input type="text" list="pop-speakers" value="${escapeHtml(sp.speaker || '')}" placeholder="unknown" data-pop="speaker" ${dis}><span></span></label>
        <datalist id="pop-speakers">${speakers}</datalist>` : ''}
      <div class="pop-foot">
        <button type="button" class="btn ghost small" data-td="reannotate" data-block="${block}" ${dis} title="Ask the LLM again for this paragraph">↻ Re-annotate</button>
        ${v.has_llm_original ? `<button type="button" class="btn ghost small" data-td="revert-llm" data-block="${block}" ${tvActive() ? 'disabled' : ''}>↺ LLM version</button>` : ''}
        <button type="button" class="btn primary small" data-td="pop-save" ${dis}>Save</button>
      </div>
      ${canEdit ? '' : '<p class="hint">🔒 Unlock to edit.</p>'}`;
    pop.dataset.emotion = sp.emotion;
    const range = $('[data-pop=intensity]', pop);
    range.oninput = () => { range.nextElementSibling.textContent = Number(range.value).toFixed(2); };
    const asNarr = $('[data-pop=as-narration]', pop);
    if (asNarr) asNarr.onchange = () => { $('[data-pop-row=speaker]', pop).hidden = asNarr.checked; };
  }
  pop.dataset.block = block; pop.dataset.k = k;
  pop.hidden = false;
  // Position under the clicked passage, inside the dialog.
  const d = dlg.getBoundingClientRect(), r = el.getClientRects()[0] || el.getBoundingClientRect();
  const left = Math.max(12, Math.min(r.left - d.left, d.width - pop.offsetWidth - 12));
  let top = r.bottom - d.top + 6;
  if (top + pop.offsetHeight > d.height - 8) top = Math.max(8, r.top - d.top - pop.offsetHeight - 6);
  pop.style.left = `${left}px`; pop.style.top = `${top}px`;
}

async function popSave() {
  const pop = $('.emo-pop', $('#text-dialog'));
  const block = Number(pop.dataset.block), k = Number(pop.dataset.k);
  const sp = tv.ann.blocks[block].spans[k];
  const body = { span: k };
  if (pop.dataset.emotion !== sp.emotion) body.emotion = pop.dataset.emotion;
  const inten = Number($('[data-pop=intensity]', pop).value);
  if (Math.abs(inten - sp.intensity) > 1e-9) body.intensity = inten;
  const pause = Math.round(Number($('[data-pop=pause]', pop).value) || 0);
  if (pause !== sp.pause_after_ms) body.pause_after_ms = pause;
  const asNarr = $('[data-pop=as-narration]', pop);
  if (asNarr && asNarr.checked !== !!sp.as_narration) body.as_narration = asNarr.checked;
  const spk = $('[data-pop=speaker]', pop);
  if (spk && !(asNarr && asNarr.checked)) {
    const name = spk.value.trim();
    if (name && name !== sp.speaker) body.speaker = name;
    if (!name && sp.speaker) body.clear_speaker = true;
  }
  if (Object.keys(body).length === 1) { closePop(); return; }
  await api(`/api/jobs/${tv.jobId}/chapters/${tv.index}/annotations/${block}`, {
    method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  await tvLoadAnnotations();
  renderTextViewer();
}

async function annotationAction(kind, block, button) {
  const label = button ? button.textContent : '';
  if (button) { button.disabled = true; button.innerHTML = '<span class="spinner"></span> Working…'; }
  try {
    await api(`/api/jobs/${tv.jobId}/chapters/${tv.index}/annotations/${block}/${kind}`, { method: 'POST' });
    await tvLoadAnnotations();
    renderTextViewer();
  } catch (e) {
    alert(`${kind === 'reannotate' ? 'Re-annotating' : 'Reverting'} failed: ${e.message}`);
    if (button) { button.disabled = false; button.textContent = label; }
  }
}

function tvEditsWith(overrides) {
  // Saved edits, then unsaved drafts, then `overrides`; keep only paragraphs that differ from the original.
  const out = {};
  for (const p of tv.data.paragraphs) {
    let t = p.text;
    if (p.block in tv.draft) t = tv.draft[p.block];
    if (p.block in overrides) t = overrides[p.block];
    if (t !== p.original) out[p.block] = t;
  }
  return out;
}

async function tvRevertParagraph(p) {
  try {
    if (tv.unlocked) {
      // While editing, revert into the draft; Save makes it permanent.
      tv.draft[p.block] = p.original;
      renderTextViewer();
      return;
    }
    const saved = {};
    for (const q of tv.data.paragraphs) if (q.edited && q.block !== p.block) saved[q.block] = q.text;
    await tvSave(saved);
    renderTextViewer();
  } catch (e) { alert(`Could not revert: ${e.message}`); }
}

function setupTextViewer() {
  const dlg = $('#text-dialog');
  dlg.addEventListener('click', async (e) => {
    if (e.target === dlg) { tvClose(); return; }  // click on the backdrop
    const chip = e.target.closest('[data-pop-emo]');
    if (chip && !chip.disabled) {
      const pop = chip.closest('.emo-pop');
      pop.dataset.emotion = chip.dataset.popEmo;
      pop.querySelectorAll('[data-pop-emo]').forEach(c => c.setAttribute('aria-pressed', String(c === chip)));
      return;
    }
    const b = e.target.closest('[data-td]');
    if (!b) {
      const span = e.target.closest('.emo');
      if (span && tv.view === 'emotions') openPop(span);
      else if (!e.target.closest('.emo-pop')) closePop();
      return;
    }
    if (b.disabled) return;
    const act = b.dataset.td;
    try {
      if (act === 'close') tvClose();
      else if (act === 'view-text' || act === 'view-emotions') { tv.view = act === 'view-text' ? 'text' : 'emotions'; renderTextViewer(); }
      else if (act === 'filter') { tv.filter = tv.filter === b.dataset.emo ? null : b.dataset.emo; tv.reviewPos = -1; renderLegend(); applyEmoFilter(); }
      else if (act === 'next-review') nextReview();
      else if (act === 'pop-close') closePop();
      else if (act === 'pop-save') await popSave();
      else if (act === 'reannotate') await annotationAction('reannotate', b.dataset.block, b);
      else if (act === 'revert-llm') {
        if (!confirm('Replace your edits to this paragraph’s annotation with the LLM’s version?')) return;
        await annotationAction('revert', b.dataset.block, b);
      }
      else if (act === 'lock') {
        if (tv.unlocked && tvDirtyCount() && !confirm('Lock again and discard your unsaved changes?')) return;
        tv.unlocked = !tv.unlocked;
        if (!tv.unlocked) tv.draft = {};
        renderTextViewer();
      } else if (act === 'discard') { tv.draft = {}; renderTextViewer(); }
      else if (act === 'save') { await tvSave(tvEditsWith({})); tv.draft = {}; renderTextViewer(); }
      else if (act === 'revert-all') {
        if (!confirm('Revert this whole section to the original text?')) return;
        tv.draft = {};
        await tvSave({});
        renderTextViewer();
      }
    } catch (err) { alert(err.message); }
  });
  dlg.addEventListener('cancel', (e) => {  // Esc key: close the popover first, then the dialog
    e.preventDefault();
    if (popTarget) closePop(); else tvClose();
  });
  $('.td-body', dlg).addEventListener('scroll', closePop, { passive: true });
}

function tvClose() {
  const dlg = $('#text-dialog');
  if (tvDirtyCount() && !confirm('Close and discard your unsaved changes?')) return;
  tv.draft = {}; tv.unlocked = false;
  dlg.close();
}

function updateSummary() {
  if (!view) return;
  const chosen = current.chapters.filter(c => edit.selected.has(c.index));
  const chars = chosen.reduce((s, c) => s + c.chars, 0);
  const qwen = edit.engine === 'qwen';
  const secs = chars / guessRate(edit.device, edit.engine);
  // Audio length: roughly 15 chars per second of speech at 1x.
  const audio = chars / 15 / (qwen ? 1 : edit.speed || 1);
  $('.selection-summary', view).textContent = chosen.length
    ? `${chosen.length} of ${current.chapters.length} sections · ${fmtInt(chars)} chars · ≈${fmtDuration(audio)} of audio · roughly ${fmtDuration(secs)} to generate on ${isGpuDevice(edit.device) ? 'GPU' : 'CPU'}` +
      (edit.annotate && edit.annotateOnly ? (qwen ? ' · prepare only: annotate, cast and design the voices, no audio' : ' · annotation only, no audio')
        : (qwen ? ' · Qwen3-TTS' : '') + (edit.annotate ? ' · + emotion annotation pass first' : '') + (edit.readalong !== 'off' ? ' · + read-along EPUB' : ''))
    : 'Select at least one section.';
  $('[data-act=start]', view).disabled = chosen.length === 0;
}

async function startJob() {
  const btn = $('[data-act=start]', view);
  btn.disabled = true;
  try {
    current = await api(`/api/jobs/${current.id}/start`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        voice: edit.voice, speed: edit.speed, chapters: [...edit.selected], device: edit.device,
        readalong: edit.annotate && edit.annotateOnly ? 'off' : edit.readalong,
        annotate: edit.annotate, annotate_only: edit.annotate && edit.annotateOnly,
        ollama_url: edit.ollamaUrl, ollama_model: edit.ollamaModel, cast_model: edit.castModel || null, engine: edit.engine,
        readalong_bitrate: edit.readalongBitrate,
      }),
    });
    lastRowsKey = '';
    updateView();
    refreshJobs();
  } catch (e) {
    alert(e.message);
    btn.disabled = false;
  }
}

// ---------- Audiobookshelf and OPDS ----------
let conn = null;  // GET /api/settings (no secrets)
const absReady = () => conn && conn.abs.url && conn.abs.api_key_set && conn.abs.library_id && conn.abs.folder_id;

async function loadConnections() {
  try { conn = await api('/api/settings'); } catch (_) { conn = null; }
}

function renderAbsRow(j, root, audioReady) {
  const row = $('.abs-row', root);
  row.hidden = !(audioReady && absReady());
  if (row.hidden) return;
  const st = j.abs || {};
  const send = $('[data-act=abs-send]', row), replace = $('[data-act=abs-replace]', row);
  send.disabled = st.state === 'uploading';
  send.innerHTML = st.state === 'uploading' ? `<span class="spinner"></span> Sending… ${st.progress || 0}%`
    : st.state === 'done' ? '⇪ Send again' : '⇪ Send to Audiobookshelf';
  replace.hidden = st.state !== 'conflict';
  const when = st.finished_at ? ` · ${new Date(st.finished_at * 1000).toLocaleString()}` : '';
  $('.abs-status', row).textContent = st.state === 'uploading' ? (st.message || '')
    : st.state === 'conflict' ? `${st.message}. Replace it with this version?`
      : st.state ? `${st.state === 'done' ? '✓ ' : '⚠ '}${st.message || ''}${when}` : '';
}

async function absSend(overwrite) {
  if (overwrite && !confirm('Replace the copy in Audiobookshelf with this version? (Needs the update and delete permissions.)')) return;
  try {
    current = await api(`/api/jobs/${current.id}/abs`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ overwrite }),
    });
    updateView();
  } catch (e) { alert(e.message); }
}

function setupConnections() {
  const dlg = $('#connections-dialog');
  const f = name => $(`[data-cn=${name}]`, dlg);
  let libraries = [];
  const fillTargets = (selected) => {
    const sel = f('abs-target');
    const opts = [new Option(libraries.length ? 'Choose a library…' : '(connect first)', '')];
    for (const lib of libraries) for (const fo of lib.folders) opts.push(new Option(`${lib.name} — ${fo.path}`, `${lib.id}|${fo.id}`));
    if (selected && !opts.some(o => o.value === selected)) opts.push(new Option('(saved library)', selected));
    sel.replaceChildren(...opts);
    sel.value = selected || '';
  };
  $('#open-connections').onclick = async () => {
    await loadConnections();
    const c = conn || { abs: {}, opds: {} };
    f('abs-url').value = c.abs.url || ''; f('abs-key').value = '';
    f('abs-key-state').textContent = c.abs.api_key_set ? '(saved)' : '(not set)';
    f('abs-epub').checked = !!c.abs.include_epub;
    fillTargets(c.abs.library_id ? `${c.abs.library_id}|${c.abs.folder_id}` : '');
    f('abs-status').textContent = '';
    f('opds-url').value = c.opds.url || ''; f('opds-user').value = c.opds.username || ''; f('opds-pass').value = '';
    f('opds-pass-state').textContent = c.opds.password_set ? '(saved)' : '';
    f('saved').textContent = '';
    dlg.showModal();
  };
  dlg.addEventListener('click', async (e) => {
    if (e.target === dlg) { dlg.close(); return; }
    const b = e.target.closest('[data-cn]');
    if (!b || b.tagName !== 'BUTTON') return;
    if (b.dataset.cn === 'close') dlg.close();
    else if (b.dataset.cn === 'abs-test') {
      f('abs-status').innerHTML = '<span class="spinner"></span> Connecting…';
      try {
        const res = await api('/api/integrations/abs/test', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ url: f('abs-url').value.trim() || null, api_key: f('abs-key').value.trim() || null }),
        });
        libraries = res.libraries;
        const keep = f('abs-target').value;
        fillTargets(keep);
        f('abs-status').textContent = `✓ Signed in as ${res.user.username}` +
          (res.user.can_upload ? '' : ' — but this user cannot upload!') +
          (libraries.length ? '' : ' — no book libraries found');
      } catch (err) { f('abs-status').textContent = `⚠ ${err.message}`; }
    } else if (b.dataset.cn === 'save') {
      const [libraryId, folderId] = (f('abs-target').value || '|').split('|');
      const key = f('abs-key').value.trim(), pass = f('opds-pass').value;
      try {
        conn = await api('/api/settings', {
          method: 'PUT', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            abs: { url: f('abs-url').value.trim(), api_key: key || null, library_id: libraryId || null,
                   folder_id: folderId || null, include_epub: f('abs-epub').checked },
            opds: { url: f('opds-url').value.trim(), username: f('opds-user').value.trim(), password: pass ? pass : null },
          }),
        });
        f('saved').textContent = '✓ Saved';
        f('abs-key').value = ''; f('opds-pass').value = '';
        f('abs-key-state').textContent = conn.abs.api_key_set ? '(saved)' : '(not set)';
        f('opds-pass-state').textContent = conn.opds.password_set ? '(saved)' : '';
        if (current) updateView();
      } catch (err) { alert(err.message); }
    }
  });
}

const lib = { stack: [], feed: null, root: null };

function setupLibrary() {
  const dlg = $('#library-dialog');
  const el = name => $(`[data-lib=${name}]`, dlg);
  $('#open-library').onclick = async () => {
    await loadConnections();
    if (!conn || !conn.opds.url) { alert('Add your OPDS catalog URL in ⚙ Connections first.'); $('#open-connections').click(); return; }
    dlg.showModal();
    if (!lib.feed) libraryOpen(null, true);
  };
  dlg.addEventListener('click', (e) => {
    if (e.target === dlg) { dlg.close(); return; }
    const b = e.target.closest('[data-lib], [data-nav], [data-import]');
    if (!b) return;
    if (b.dataset.import) { libraryImport(b); return; }
    if (b.dataset.nav) { libraryOpen(b.dataset.nav); return; }
    const act = b.dataset.lib;
    if (act === 'close') dlg.close();
    else if (act === 'home') { lib.stack = []; libraryOpen(null, true); }
    else if (act === 'back' && lib.stack.length > 1) { lib.stack.pop(); libraryOpen(lib.stack.pop()); }
    else if (act === 'next' && lib.feed && lib.feed.next) libraryOpen(lib.feed.next);
    else if (act === 'prev' && lib.feed && lib.feed.previous) libraryOpen(lib.feed.previous);
  });
  el('search-form').onsubmit = (e) => {
    e.preventDefault();
    const q = el('q').value.trim();
    if (q) libraryOpen(`search:${q}`);
  };
}

async function libraryOpen(url, reset) {
  const dlg = $('#library-dialog');
  const el = name => $(`[data-lib=${name}]`, dlg);
  el('status').innerHTML = '<span class="spinner"></span> Loading…';
  try {
    const feed = url && url.startsWith('search:')
      ? await api(`/api/opds/search?q=${encodeURIComponent(url.slice(7))}`)
      : await api(`/api/opds/feed${url ? `?url=${encodeURIComponent(url)}` : ''}`);
    if (reset) lib.stack = [];
    lib.stack.push(url);
    lib.feed = feed;
    el('title').textContent = feed.title || 'Library';
    el('crumbs').textContent = url && url.startsWith('search:') ? `Search: ${url.slice(7)}` : '';
    el('prev').disabled = !feed.previous; el('next').disabled = !feed.next;
    el('back').disabled = lib.stack.length < 2;
    el('q').disabled = false;
    const rows = feed.entries.map(entry => {
      const row = document.createElement('div');
      row.className = 'lib-item' + (entry.nav && !entry.epub ? ' nav' : '');
      if (entry.nav && !entry.epub) row.dataset.nav = entry.nav;
      const img = entry.image ? Object.assign(document.createElement('img'), { loading: 'lazy', alt: '', src: `/api/opds/image?url=${encodeURIComponent(entry.image)}` })
        : Object.assign(document.createElement('div'), { className: 'ph', textContent: entry.nav && !entry.epub ? '📁' : '📕' });
      img.onerror = () => img.replaceWith(Object.assign(document.createElement('div'), { className: 'ph', textContent: '📕' }));
      const text = document.createElement('div');
      text.innerHTML = '<div class="t"></div><div class="a"></div><div class="s"></div>';
      $('.t', text).textContent = entry.title;
      $('.a', text).textContent = entry.authors.join(', ');
      $('.s', text).textContent = entry.summary;
      const act = document.createElement('div');
      if (entry.epub) {
        const b = Object.assign(document.createElement('button'), { type: 'button', className: 'btn small primary', textContent: 'Import' });
        b.dataset.import = entry.epub; b.dataset.title = entry.title;
        act.append(b);
      } else if (!entry.nav) {
        act.className = 'small muted';
        act.textContent = entry.formats.length ? `no EPUB (${entry.formats.map(x => x.split('/').pop()).join(', ')})` : '';
      } else act.textContent = '›';
      row.append(img, text, act);
      return row;
    });
    el('body').replaceChildren(...(rows.length ? rows : [Object.assign(document.createElement('p'), { className: 'muted', textContent: 'Nothing here.' })]));
    el('body').scrollTop = 0;
    el('status').textContent = `${feed.entries.length} item${feed.entries.length === 1 ? '' : 's'}`;
  } catch (e) {
    el('status').textContent = `⚠ ${e.message}`;
  }
}

async function libraryImport(btn) {
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>';
  try {
    const job = await api('/api/opds/import', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ url: btn.dataset.import }),
    });
    $('#library-dialog').close();
    await refreshJobs();
    selectJob(job.id);
  } catch (e) {
    alert(`Import failed: ${e.message}`);
    btn.disabled = false; btn.textContent = 'Import';
  }
}

// ---------- Qwen3-TTS engine and cast ----------
let cast = null;  // GET /api/jobs/<id>/cast for the current job

function applyEngine() {
  if (!view) return;
  const qwen = edit.engine === 'qwen';
  view.querySelectorAll('[data-kokoro]').forEach(el => { el.hidden = qwen; });
  view.querySelectorAll('[data-qwen]').forEach(el => { el.hidden = !qwen; });
  $('.annotate-only-text', view).textContent = qwen
    ? 'Prepare only: annotate, cast the characters and design their voices, no audio'
    : 'Annotate only: write the annotation file, no audio';
  $('[data-part=cast]', view).hidden = !qwen;
  const q = qwenInfo();
  $('.engine-hint', view).textContent = !q.available ? 'Qwen3-TTS is not installed in this image.'
    : qwen ? 'Much more natural, with a voice per character, but slow: about as long to make as to listen to. Turn on emotion annotation to give each character their own voice and delivery.'
      : 'Fast: a whole book in well under an hour on a GPU.';
  updateReadalongHint(); updateSummary();
  if (qwen && !cast) loadCast();
}

const CAST_TOP = 40;

function setupCastBox(root) {
  if (!qwenInfo().available) return;
  const emo = $('[data-cast=preview-emotion]', root);
  emo.replaceChildren(...qwenInfo().emotions.map(e => new Option(e, e)));
  $('[data-cast=accent]', root).onchange = e => saveCast({ accent: e.target.value });
  root.querySelectorAll('[data-cast-desc]').forEach(t => {
    const role = t.dataset.castDesc.slice(1);
    t.onchange = () => saveCast({ [role]: { description: t.value } });
  });
  $('[data-cast=filter]', root).oninput = () => renderCast();
  $('[data-cast=show-all]', root).onchange = () => renderCast();
}

async function loadCast() {
  if (!current) return;
  try { cast = Object.assign(await api(`/api/jobs/${current.id}/cast`), { state: current.state }); renderCast(); }
  catch (e) { $('.cast-hint', view).textContent = `Could not load the cast: ${e.message}`; }
}

async function saveCast(body) {
  try {
    cast = Object.assign(await api(`/api/jobs/${current.id}/cast`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    }), { state: current.state });
  } catch (e) { alert(e.message); }
  renderCast();
}

function speaksAsOptions(sel, row) {
  const opts = [new Option('Own voice', 'own')];
  const others = cast.characters.filter(c => c !== row.name);
  if (others.length) {
    const og = document.createElement('optgroup');
    og.label = 'Same voice as';
    og.append(...others.map(c => new Option(c, c)));
    opts.push(og);
  }
  opts.push(new Option('Other characters’ voice', '@other'), new Option('Narrator', '@narrator'),
    new Option('Undecided (next run decides)', ''));
  sel.replaceChildren(...opts);
  sel.value = row.as || '';
}

function renderCast() {
  if (!view || !cast) return;
  const active = ['queued', 'running'].includes(current.state);
  const accent = $('[data-cast=accent]', view);
  if (document.activeElement !== accent) accent.value = cast.accent;
  for (const role of ['narrator', 'other']) {
    const t = $(`[data-cast-desc="@${role}"]`, view);
    if (document.activeElement !== t) t.value = cast[role].description;
  }
  const filter = $('[data-cast=filter]', view).value.trim().toLowerCase();
  const all = $('[data-cast=show-all]', view).checked;
  let rows = cast.speakers;
  if (filter) rows = rows.filter(r => r.name.toLowerCase().includes(filter) || (r.merged || []).some(m => m.toLowerCase().includes(filter)));
  else if (!all) rows = rows.filter((r, k) => k < CAST_TOP || r.as === 'own');
  const box = $('.cast-speakers', view);
  const out = [];
  if (rows.length) out.push(...['Speaker', 'Lines', 'Speaks as', ''].map(t => Object.assign(document.createElement('div'), { className: 'head', textContent: t })));
  for (const r of rows) {
    const own = r.as === 'own';
    const who = document.createElement('div');
    who.className = 'who';
    const badge = own && r.source ? `<span class="src" title="${r.source === 'user' ? 'Set by you' : 'Cast automatically'}">${r.source === 'user' ? 'you' : 'auto'}</span>` : '';
    who.innerHTML = `<div><strong></strong>${badge}</div><div class="aka"></div>`;
    $('strong', who).textContent = r.name;
    $('.aka', who).textContent = own && r.merged && r.merged.length ? `also ${r.merged.join(', ')}` : (r.sample || '');
    $('.aka', who).title = r.sample || '';
    const lines = Object.assign(document.createElement('div'), { className: 'lines', textContent: r.lines || '' });
    const sel = document.createElement('select');
    speaksAsOptions(sel, r);
    sel.disabled = active;
    sel.onchange = () => saveCast({ speakers: { [r.name]: { as: sel.value || null } } });
    const acts = document.createElement('div');
    acts.className = 'acts';
    const btn = (label, act, title) => Object.assign(document.createElement('button'), { type: 'button', className: 'btn ghost small', textContent: label, title });
    const play = btn('▶', 'cast-preview', 'Preview the voice this speaker uses');
    play.dataset.act = 'cast-preview'; play.dataset.name = r.name;
    acts.append(play);
    if (own) {
      const dice = btn('🎲', 'cast-reseed', 'A new take on this description');
      dice.dataset.act = 'cast-reseed'; dice.dataset.name = r.name; dice.disabled = active;
      const book = btn('✨', 'cast-describe', 'Describe this voice from the book: the LLM reads what the narration says about this character and their lines');
      book.dataset.act = 'cast-describe'; book.dataset.name = r.name; book.disabled = active || !cast.annotated;
      acts.append(dice, book);
    }
    const row = [who, lines, sel, acts];
    if (!own && r.as && r.as !== 'own') row.forEach(el => el.classList.add('mapped'));
    out.push(...row);
    if (own) {
      const desc = document.createElement('textarea');
      desc.className = 'desc'; desc.rows = 2; desc.maxLength = 400; desc.value = r.description; desc.disabled = active;
      desc.title = (r.described_from === 'book' ? 'Described from the book. ' : '') +
        'How this character sounds: gender, age, pitch, texture, pace, temperament (the accent is added from above)';
      desc.onchange = () => saveCast({ speakers: { [r.name]: { description: desc.value } } });
      out.push(desc);
    }
  }
  box.replaceChildren(...out);
  view.querySelectorAll('.cast-box textarea, [data-cast=accent], .voice-card button[data-act=cast-reseed]').forEach(el => { el.disabled = active; });
  const undecided = cast.speakers.filter(r => !r.as).length;
  $('[data-act=cast-suggest]', view).disabled = active || !undecided;
  const ownCount = cast.speakers.filter(r => r.as === 'own').length;
  $('.cast-hint', view).textContent = active ? 'The cast can be changed once this run is over.'
    : !cast.annotated ? 'Speakers show up here after emotion annotation. Turn it on and they are cast automatically; you can change everything afterwards.'
      : `${cast.speakers.length} speaker names · ${ownCount} with their own voice · ${undecided} undecided` +
        (!filter && !all && cast.speakers.length > CAST_TOP ? ` · showing the ${CAST_TOP} who speak most` : '');
}

async function castSuggest(btn) {
  const label = btn.textContent;
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Asking the LLM…';
  try {
    cast = Object.assign(await api(`/api/jobs/${current.id}/cast/suggest`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ollama_url: edit.ollamaUrl, ollama_model: edit.castModel || edit.ollamaModel }),
    }), { state: current.state });
  } catch (e) { alert(`Could not cast: ${e.message}`); }
  btn.textContent = label;
  renderCast();
}

async function castDescribe(btn) {
  const label = btn.textContent;
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>';
  try {
    cast = Object.assign(await api(`/api/jobs/${current.id}/cast/describe`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: btn.dataset.name, ollama_url: edit.ollamaUrl, ollama_model: edit.castModel || edit.ollamaModel }),
    }), { state: current.state });
    renderCast();
  } catch (e) { alert(`Could not describe: ${e.message}`); btn.disabled = false; btn.textContent = label; }
}

async function castReseed(btn) {
  const name = btn.dataset.name;
  const body = name.startsWith('@') ? { [name.slice(1)]: { reseed: true } } : { speakers: { [name]: { reseed: true } } };
  await saveCast(body);
  const play = view.querySelector(`[data-act=cast-preview][data-name="${CSS.escape(name)}"]`);
  if (play) castPreview(play);  // let them hear the new take right away
}

async function castPreview(btn) {
  if (!cast) return;
  const label = btn.textContent;
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>';
  btn.title = 'Creating the clip (the first one also loads the voice designer, which can take up to a minute)';
  try {
    const blob = await api(`/api/jobs/${current.id}/cast/preview`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: btn.dataset.name, emotion: $('[data-cast=preview-emotion]', view).value, device: edit.device }),
    });
    const audio = $('.cast-audio', view);
    if (audio.src) URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(blob);
    audio.play().catch(() => {});
    cast.speakers.forEach(r => { if (r.name === btn.dataset.name) r.has_clip = true; });
  } catch (e) { alert(`Preview failed: ${e.message}`); }
  btn.disabled = false; btn.textContent = label; btn.title = 'Preview';
}

async function cancelJob() {
  try { current = await api(`/api/jobs/${current.id}/cancel`, { method: 'POST' }); updateView(); refreshJobs(); }
  catch (e) { alert(e.message); }
}

async function freeSpace() {
  if (!confirm(`Delete the kept chapter audio of "${current.title}" (${fmtBytes(current.cache_bytes || 0)})?\n\n` +
    'The audiobook and read-along EPUB stay. The next run regenerates every chapter instead of only the changed ones.')) return;
  try { current = await api(`/api/jobs/${current.id}/free-space`, { method: 'POST' }); updateView(); }
  catch (e) { alert(e.message); }
}

async function deleteJob() {
  if (!confirm(`Delete "${current.title}" and all of its generated audio?`)) return;
  try { await api(`/api/jobs/${current.id}`, { method: 'DELETE' }); showEmpty(); refreshJobs(); }
  catch (e) { alert(e.message); }
}

async function previewVoice(btn) {
  const text = $('[data-field=preview-text]', view).value.trim();
  if (!text) return;
  const label = btn.textContent;
  btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Synthesizing';
  try {
    const blob = await api('/api/preview', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ voice: edit.voice, speed: edit.speed, text: text.slice(0, 600), device: edit.device }),
    });
    const audio = $('.preview-audio', view);
    if (audio.src) URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(blob);
    audio.hidden = false;
    audio.play().catch(() => {});
  } catch (e) {
    alert(`Preview failed: ${e.message}`);
  } finally {
    btn.disabled = false; btn.textContent = label;
  }
}

async function refreshLog() {
  if (!view || !current) return;
  const details = $('details.log-card', view);
  if (!details.open) return;
  const pre = $('.log', view);
  const atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 30;
  pre.textContent = await api(`/api/jobs/${current.id}/log?tail=400`) || '(no log yet)';
  if (atBottom) pre.scrollTop = pre.scrollHeight;
}

// ---------- polling ----------
function renderDeviceBadge() {
  const badge = $('#device');
  const g = gpus();
  const busy = g.filter(d => d.busy_with).length;
  if (g.length === 0) badge.textContent = '🐢 CPU only';
  else if (g.length === 1) badge.textContent = `⚡ ${g[0].name}`;
  else badge.textContent = `⚡ ${g.length} GPUs` + (busy ? ` · ${busy} busy` : '');
  badge.title = info.devices.map(d => deviceLabel(d) + (d.busy_with ? ` — busy: ${d.busy_with}` : ' — idle')).join('\n');
  badge.classList.toggle('gpu', g.length > 0);
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

async function tick() {
  try {
    info = await api('/api/info');
    renderDeviceBadge();
    updateDeviceHint();
    await refreshJobs();
    if (current) {
      const summary = jobs.find(j => j.id === current.id);
      if (!summary) { showEmpty(); return; }
      const changed = summary.state !== current.state || summary.progress !== current.progress || summary.message !== current.message;
      const uploading = current.abs && current.abs.state === 'uploading';
      if (ACTIVE.includes(summary.state) || changed || uploading) {
        current = await api(`/api/jobs/${current.id}`);
        updateView();
        if (ACTIVE.includes(current.state) || changed) refreshLog();
      }
    }
  } catch (e) {
    console.warn('refresh failed', e);
  }
}

// Settings saved before the rename ("audiblez.*") are still read.
function localStorageGet(k) { try { return localStorage.getItem(`vibetome.${k}`) ?? localStorage.getItem(`audiblez.${k}`); } catch (_) { return null; } }
function localStorageSet(k, v) { try { localStorage.setItem(`vibetome.${k}`, v); } catch (_) {} }

async function init() {
  info = await api('/api/info');
  renderDeviceBadge();
  setupUpload();
  setupTextViewer();
  setupConnections();
  setupLibrary();
  await loadConnections();
  await refreshJobs();
  const id = location.hash.slice(1);
  if (id && jobs.some(j => j.id === id)) selectJob(id);
  setInterval(tick, 2000);
}

init();
