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
const isGpuDevice = id => (deviceById(id) || {}).kind === 'cuda';
function deviceLabel(d) {
  if (d.kind === 'cpu') return 'CPU (slow)';
  return `GPU ${d.id.split(':')[1]} · ${d.name}${d.memory_gb ? ` (${d.memory_gb} GB)` : ''}`;
}
// Rough throughput figures from the README: ~600 chars/s on a T4 GPU, ~60 chars/s on CPU.
const guessRate = id => isGpuDevice(id) ? 600 : 60;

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
    selected: new Set(job.chapters.filter(c => c.selected).map(c => c.index)),
  };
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

  const raSel = $('[data-field=readalong]', root);
  raSel.value = edit.readalong === 'sentence' ? 'word' : edit.readalong;
  raSel.onchange = () => { edit.readalong = raSel.value; localStorageSet('readalong', raSel.value); updateReadalongHint(); updateSummary(); };
  updateReadalongHint();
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

  root.addEventListener('click', onViewClick);
  $('details.log-card', root).addEventListener('toggle', e => { if (e.target.open) refreshLog(); });
}

function setupEmotionBox(root) {
  const box = $('.emotion-box', root);
  const annotate = $('[data-field=annotate]', root), only = $('[data-field=annotate-only]', root);
  const url = $('[data-field=ollama-url]', root), model = $('[data-field=ollama-model]', root);
  $('.emotion-map-path', root).textContent = info.emotion_map;
  annotate.checked = edit.annotate; only.checked = edit.annotateOnly;
  url.value = edit.ollamaUrl; model.value = edit.ollamaModel;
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
  else hint.textContent = gpus().length > 1 ? 'Books on different GPUs are generated at the same time.' : 'Idle.';
}

function updateReadalongHint() {
  if (!view) return;
  const hint = $('.readalong-hint', view);
  const english = 'ab'.includes(edit.voice[0]);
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
      const pct = b.step === 'epub' && b.total ? Math.floor(100 * b.done / b.total) : 100;
      $('.status-title', root).innerHTML = `<span class="spinner"></span> ${b.step === 'epub' ? 'Building the read-along EPUB' : 'Building the audiobook'}`;
      $('.bar .fill', status).style.width = `${pct}%`;
      $('[data-stat=progress]', root).textContent = b.step === 'epub' && b.total ? `${b.done} / ${b.total} chapters` : 'audio done';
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
  $('.result-title', root).textContent = audioReady ? 'Your audiobook is ready' : 'Annotations ready';
  if (j.state === 'done' && !audioReady) {
    const took = j.finished_at && j.started_at ? ` · took ${fmtDuration(j.finished_at - j.started_at)}` : '';
    $('.result-info', root).textContent = `${fmtBytes(j.annotations_size)} annotation file · ${j.ollama_model || info.ollama.model}${took}. ` +
      'Edit it if you like, then untick "Annotate only" and start again to generate the audio.';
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
    td2.append(name, prev);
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
const tv = { jobId: null, index: null, data: null, unlocked: false, draft: {} };  // draft: block -> text

function tvActive() { return current && ACTIVE.includes(current.state); }

async function openTextViewer(index) {
  const dlg = $('#text-dialog');
  tv.jobId = current.id; tv.index = index; tv.unlocked = false; tv.draft = {};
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
  renderTextViewer();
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
  const notice = $('.td-notice', dlg);
  notice.hidden = !(active || (edited && current.state === 'done'));
  notice.textContent = active ? 'This book is being generated, so its text can’t be changed right now.'
    : 'Edited text is used the next time you start this book (Change & re-run).';

  const body = $('.td-body', dlg);
  if (!d.paragraphs.length) { body.innerHTML = '<p class="muted td-empty">This section has no text.</p>'; }
  else body.replaceChildren(...d.paragraphs.map(p => renderTvParagraph(p, active)));
  const dirty = tvDirtyCount();
  $('.td-foot', dlg).hidden = !tv.unlocked;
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
    const b = e.target.closest('[data-td]');
    if (!b || b.disabled) return;
    const act = b.dataset.td;
    try {
      if (act === 'close') tvClose();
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
  dlg.addEventListener('cancel', (e) => { e.preventDefault(); tvClose(); });  // Esc key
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
  const secs = chars / guessRate(edit.device);
  // Audio length: roughly 15 chars per second of speech at 1x.
  const audio = chars / 15 / (edit.speed || 1);
  $('.selection-summary', view).textContent = chosen.length
    ? `${chosen.length} of ${current.chapters.length} sections · ${fmtInt(chars)} chars · ≈${fmtDuration(audio)} of audio · roughly ${fmtDuration(secs)} to generate on ${isGpuDevice(edit.device) ? 'GPU' : 'CPU'}` +
      (edit.annotate && edit.annotateOnly ? ' · annotation only, no audio'
        : (edit.annotate ? ' · + emotion annotation pass first' : '') + (edit.readalong !== 'off' ? ' · + read-along EPUB' : ''))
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
        ollama_url: edit.ollamaUrl, ollama_model: edit.ollamaModel,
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

async function cancelJob() {
  try { current = await api(`/api/jobs/${current.id}/cancel`, { method: 'POST' }); updateView(); refreshJobs(); }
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
      if (ACTIVE.includes(summary.state) || changed) {
        current = await api(`/api/jobs/${current.id}`);
        updateView();
        if (ACTIVE.includes(current.state) || changed) refreshLog();
      }
    }
  } catch (e) {
    console.warn('refresh failed', e);
  }
}

function localStorageGet(k) { try { return localStorage.getItem(`audiblez.${k}`); } catch (_) { return null; } }
function localStorageSet(k, v) { try { localStorage.setItem(`audiblez.${k}`, v); } catch (_) {} }

async function init() {
  info = await api('/api/info');
  renderDeviceBadge();
  setupUpload();
  setupTextViewer();
  await refreshJobs();
  const id = location.hash.slice(1);
  if (id && jobs.some(j => j.id === id)) selectJob(id);
  setInterval(tick, 2000);
}

init();
