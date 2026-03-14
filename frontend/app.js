/* app.js — Satellite Intelligence Platform frontend logic */
'use strict';

const API = '';  // same-origin

// ─────────────── Helpers ───────────────
const $ = id => document.getElementById(id);
const show = el => el && el.classList.remove('hidden');
const hide = el => el && el.classList.add('hidden');
const b64Src = b64 => `data:image/png;base64,${b64}`;

function setDlLink(aEl, b64, filename) {
  if (!aEl) return;
  aEl.href = b64Src(b64);
  aEl.download = filename;
}

function showSpinner(id) { show($(id)); }
function hideSpinner(id) { hide($(id)); }

// Range input live display
function bindRange(inputId, displayId) {
  const inp = $(inputId), disp = $(displayId);
  if (!inp || !disp) return;
  inp.addEventListener('input', () => { disp.textContent = parseFloat(inp.value).toFixed(2); });
}

// ─────────────── Drop Zone ───────────────
function initDrop(dropId, fileInputId, previewId, onFile) {
  const drop = $(dropId), inp = $(fileInputId), prev = $(previewId);
  if (!drop) return;

  drop.addEventListener('click', () => inp && inp.click());
  drop.addEventListener('dragover', e => { e.preventDefault(); drop.classList.add('drag-over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('drag-over'));
  drop.addEventListener('drop', e => {
    e.preventDefault(); drop.classList.remove('drag-over');
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f, prev, onFile);
  });
  if (inp) inp.addEventListener('change', () => {
    if (inp.files[0]) handleFile(inp.files[0], prev, onFile);
  });
}

function handleFile(file, previewEl, cb) {
  if (!file.type.startsWith('image/')) return;
  const reader = new FileReader();
  reader.onload = e => {
    if (previewEl) { previewEl.src = e.target.result; show(previewEl); }
    cb && cb(file);
  };
  reader.readAsDataURL(file);
}

// ─────────────── Model Status ───────────────
async function loadModelStatus() {
  try {
    const res = await fetch('/api/models/status');
    const data = await res.json();
    const container = $('model-status');
    container.innerHTML = '';
    const labels = { unet: 'U-Net', samcd: 'SAM_CD', fastsam: 'FastSAM', gemini: 'Gemini AI' };
    Object.entries(labels).forEach(([k, label]) => {
      const val = data[k] || 'unknown';
      const ok  = val === 'loaded' || val === 'configured';
      const chip = document.createElement('span');
      chip.className = `chip ${ok ? 'ok' : 'fail'}`;
      chip.textContent = `${label}: ${val}`;
      container.appendChild(chip);
    });
  } catch (e) {
    $('model-status').innerHTML = '<span class="chip fail">Server offline</span>';
  }
}

// ─────────────── Tab Navigation ───────────────
function initTabs() {
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      const panel = $(`tab-${btn.dataset.tab}`);
      if (panel) panel.classList.add('active');
    });
  });
}

// ─────────────── Land Cover ───────────────
let lcFile = null;
function initLandCover() {
  bindRange('lc-thresh', 'lc-thresh-val');
  bindRange('lc-alpha',  'lc-alpha-val');
  initDrop('lc-drop', 'lc-file', 'lc-preview', f => { lcFile = f; });

  $('lc-run').addEventListener('click', async () => {
    if (!lcFile) return alert('Please upload an image first.');
    showSpinner('lc-spinner'); hide($('lc-results')); hide($('lc-coverage'));
    const fd = new FormData();
    fd.append('image', lcFile);
    fd.append('threshold', $('lc-thresh').value);
    fd.append('alpha', $('lc-alpha').value);
    try {
      const res  = await fetch(`${API}/api/segment/land-cover`, { method: 'POST', body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      $('lc-overlay').src  = b64Src(data.overlay_b64);
      $('lc-heatmap').src  = b64Src(data.heatmap_b64);
      $('lc-binary').src   = b64Src(data.binary_b64);
      setDlLink($('lc-overlay-dl'), data.overlay_b64, 'land_cover_overlay.png');
      setDlLink($('lc-heatmap-dl'), data.heatmap_b64, 'land_cover_heatmap.png');
      show($('lc-results'));
      // Coverage bars
      if (data.coverage) {
        const colors = { 'Roads':'#f0f0ff','Buildings':'#dc3c3c','Dense Vegetation':'#228b22','Sparse Vegetation':'#90ee50','Bare Soil / Water':'#1e64c8' };
        const bars = $('lc-bars');
        bars.innerHTML = '';
        Object.entries(data.coverage).forEach(([cls, pct]) => {
          bars.innerHTML += `<div class="bar-item">
            <span class="bar-label">${cls}</span>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${colors[cls]||'var(--accent)'}"></div></div>
            <span class="bar-pct">${pct}%</span>
          </div>`;
        });
        show($('lc-coverage'));
      }
    } catch(e) { alert('Error: ' + e.message); }
    finally { hideSpinner('lc-spinner'); }
  });
}

// ─────────────── Change Detection ───────────────
let cdBeforeFile = null, cdAfterFile = null;
function initChangeDetection() {
  bindRange('cd-thresh', 'cd-thresh-val');
  initDrop('cd-before-drop', 'cd-before-file', 'cd-before-preview', f => { cdBeforeFile = f; });
  initDrop('cd-after-drop',  'cd-after-file',  'cd-after-preview',  f => { cdAfterFile  = f; });

  $('cd-run').addEventListener('click', async () => {
    if (!cdBeforeFile || !cdAfterFile) return alert('Please upload both images.');
    showSpinner('cd-spinner'); hide($('cd-results'));
    const fd = new FormData();
    fd.append('image_before', cdBeforeFile);
    fd.append('image_after',  cdAfterFile);
    fd.append('threshold', $('cd-thresh').value);
    try {
      const res  = await fetch(`${API}/api/change/detect`, { method: 'POST', body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      // Before/after comparison slider
      $('cd-img-before').src = URL.createObjectURL(cdBeforeFile);
      $('cd-img-after').src  = URL.createObjectURL(cdAfterFile);
      $('cd-heatmap').src  = b64Src(data.change_heatmap_b64);
      $('cd-overlay').src  = b64Src(data.change_overlay_b64);
      setDlLink($('cd-overlay-dl'), data.change_overlay_b64, 'change_detection.png');
      // Stats
      const s = data.stats;
      $('cd-stats').innerHTML = `
        <div class="stat-item"><span class="stat-val">${s.change_percent}%</span><span class="stat-lbl">Area Changed</span></div>
        <div class="stat-item"><span class="stat-val">${s.changed_pixels.toLocaleString()}</span><span class="stat-lbl">Changed Pixels</span></div>
        <div class="stat-item"><span class="stat-val">${s.total_pixels.toLocaleString()}</span><span class="stat-lbl">Total Pixels</span></div>
        ${s.change_percent > 15 ? '<div class="stat-item"><span class="stat-val" style="color:var(--danger)">⚠️ HIGH</span><span class="stat-lbl">Change Alert</span></div>' : ''}
      `;
      show($('cd-results'));
      initCompareSlider();
    } catch(e) { alert('Error: ' + e.message); }
    finally { hideSpinner('cd-spinner'); }
  });
}

function initCompareSlider() {
  const handle = $('cd-handle');
  const overlay = document.querySelector('.compare-overlay');
  if (!handle || !overlay) return;
  let dragging = false;
  handle.addEventListener('mousedown', () => dragging = true);
  document.addEventListener('mousemove', e => {
    if (!dragging) return;
    const container = document.querySelector('.compare-container');
    const rect = container.getBoundingClientRect();
    let x = (e.clientX - rect.left) / rect.width;
    x = Math.max(0.02, Math.min(0.98, x));
    handle.style.left = `${x * 100}%`;
    overlay.style.left = `${x * 100}%`;
  });
  document.addEventListener('mouseup', () => dragging = false);
}

// ─────────────── Edge Detection ───────────────
let edFile = null;
function initEdges() {
  initDrop('ed-drop', 'ed-file', 'ed-preview', f => { edFile = f; });
  $('ed-run').addEventListener('click', async () => {
    if (!edFile) return alert('Please upload an image.');
    showSpinner('ed-spinner'); hide($('ed-results'));
    const fd = new FormData();
    fd.append('image', edFile);
    try {
      const res  = await fetch(`${API}/api/segment/edges`, { method: 'POST', body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      $('ed-edges').src   = b64Src(data.edges_b64);
      $('ed-overlay').src = b64Src(data.overlay_b64);
      setDlLink($('ed-edges-dl'), data.edges_b64, 'edges.png');
      show($('ed-results'));
    } catch(e) { alert('Error: ' + e.message); }
    finally { hideSpinner('ed-spinner'); }
  });
}

// ─────────────── Object Proposals ───────────────
let opFile = null;
function initProposals() {
  bindRange('op-conf', 'op-conf-val');
  initDrop('op-drop', 'op-file', 'op-preview', f => { opFile = f; });
  $('op-run').addEventListener('click', async () => {
    if (!opFile) return alert('Please upload an image.');
    showSpinner('op-spinner'); hide($('op-results'));
    const fd = new FormData();
    fd.append('image', opFile);
    fd.append('conf', $('op-conf').value);
    try {
      const res  = await fetch(`${API}/api/detect/proposals`, { method: 'POST', body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      $('op-annotated').src = b64Src(data.annotated_b64);
      $('op-count').textContent = data.proposals;
      setDlLink($('op-dl'), data.annotated_b64, 'proposals.png');
      show($('op-results'));
    } catch(e) { alert('Error: ' + e.message); }
    finally { hideSpinner('op-spinner'); }
  });
}

// ─────────────── Interactive Edit ───────────────
let ieFile = null, ieImageData = null;
function initInteractive() {
  const canvas = $('ie-canvas');
  const drop   = $('ie-drop');
  const ctx    = canvas ? canvas.getContext('2d') : null;

  function loadToCanvas(file) {
    ieFile = file;
    const img = new Image();
    img.onload = () => {
      canvas.width  = img.naturalWidth;
      canvas.height = img.naturalHeight;
      ctx.drawImage(img, 0, 0);
      ieImageData = img;
      hide(drop); show(canvas);
    };
    img.src = URL.createObjectURL(file);
  }

  drop.addEventListener('click', () => $('ie-file').click());
  $('ie-file').addEventListener('change', e => { if (e.target.files[0]) loadToCanvas(e.target.files[0]); });
  drop.addEventListener('dragover', e => e.preventDefault());
  drop.addEventListener('drop', e => { e.preventDefault(); if (e.dataTransfer.files[0]) loadToCanvas(e.dataTransfer.files[0]); });

  canvas && canvas.addEventListener('click', async e => {
    if (!ieFile) return;
    const rect = canvas.getBoundingClientRect();
    const cx = (e.clientX - rect.left) / rect.width;
    const cy = (e.clientY - rect.top)  / rect.height;
    // Draw click dot on canvas
    ctx.beginPath(); ctx.arc(cx * canvas.width, cy * canvas.height, 6, 0, 2*Math.PI);
    ctx.fillStyle = '#ffff00'; ctx.fill();

    showSpinner('ie-spinner'); hide($('ie-results'));
    const fd = new FormData();
    fd.append('image', ieFile);
    fd.append('click_x', cx);
    fd.append('click_y', cy);
    try {
      const res  = await fetch(`${API}/api/edit/interactive`, { method: 'POST', body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      $('ie-overlay').src  = b64Src(data.overlay_b64);
      $('ie-isolated').src = b64Src(data.isolated_b64);
      setDlLink($('ie-overlay-dl'), data.overlay_b64, 'segmented.png');
      show($('ie-results'));
    } catch(e) { alert('Error: ' + e.message); }
    finally { hideSpinner('ie-spinner'); }
  });

  $('ie-reset').addEventListener('click', () => {
    ieFile = null; ieImageData = null;
    hide(canvas); show(drop); hide($('ie-results'));
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  });
}

// ─────────────── Medical Imaging ───────────────
let medFile = null;
function initMedical() {
  initDrop('med-drop', 'med-file', 'med-preview', f => { medFile = f; });
  $('med-run').addEventListener('click', async () => {
    if (!medFile) return alert('Please upload a medical image.');
    showSpinner('med-spinner'); hide($('med-results'));
    const fd = new FormData();
    fd.append('image', medFile);
    try {
      const res  = await fetch(`${API}/api/segment/medical`, { method: 'POST', body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      $('med-enhanced').src = b64Src(data.enhanced_b64);
      $('med-overlay').src  = b64Src(data.overlay_b64);
      setDlLink($('med-dl'), data.overlay_b64, 'medical_seg.png');
      $('med-stats').innerHTML = `
        <div class="stat-item"><span class="stat-val" style="color:var(--danger)">${data.lesion_pct}%</span><span class="stat-lbl">Lesion Area</span></div>
        <div class="stat-item"><span class="stat-val" style="color:var(--success)">${data.organ_pct}%</span><span class="stat-lbl">Organ Area</span></div>
        <div class="stat-item"><span class="stat-val">${(data.prob_mean*100).toFixed(1)}%</span><span class="stat-lbl">Mean Activation</span></div>
      `;
      show($('med-results'));
    } catch(e) { alert('Error: ' + e.message); }
    finally { hideSpinner('med-spinner'); }
  });
}

// ─────────────── AI Analysis ───────────────
let aiFile = null;
function initAI() {
  initDrop('ai-drop', 'ai-file', 'ai-preview', f => { aiFile = f; });
  $('ai-run').addEventListener('click', async () => {
    if (!aiFile) return alert('Please upload an image.');
    showSpinner('ai-spinner'); hide($('ai-results'));
    const fd = new FormData();
    fd.append('image', aiFile);
    fd.append('analysis_type', $('ai-type').value);
    fd.append('custom_prompt', $('ai-prompt').value);
    try {
      const res  = await fetch(`${API}/api/ai/analyze`, { method: 'POST', body: fd });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      $('ai-text').textContent = data.analysis;
      show($('ai-results'));
    } catch(e) { alert('Error: ' + e.message); }
    finally { hideSpinner('ai-spinner'); }
  });
}

// ─────────────── Batch Processing ───────────────
let batchFiles = [];
function initBatch() {
  bindRange('batch-thresh', 'batch-thresh-val');
  const drop = $('batch-drop');
  const inp  = $('batch-files');
  if (drop) {
    drop.addEventListener('click', () => inp.click());
    drop.addEventListener('dragover', e => e.preventDefault());
    drop.addEventListener('drop', e => { e.preventDefault(); updateBatchFiles(Array.from(e.dataTransfer.files)); });
  }
  inp && inp.addEventListener('change', () => updateBatchFiles(Array.from(inp.files)));

  function updateBatchFiles(files) {
    batchFiles = files.filter(f => f.type.startsWith('image/'));
    const list = $('batch-file-list');
    list.innerHTML = batchFiles.map(f => `<span class="file-tag">📷 ${f.name}</span>`).join('');
  }

  $('batch-run').addEventListener('click', async () => {
    if (batchFiles.length === 0) return alert('Please add images first.');
    show($('batch-progress')); hide($('batch-spinner'));
    $('batch-status-text').textContent = `Processing ${batchFiles.length} images…`;
    $('batch-bar').style.width = '10%';
    const fd = new FormData();
    batchFiles.forEach(f => fd.append('images', f));
    fd.append('mode', $('batch-mode').value);
    fd.append('threshold', $('batch-thresh').value);
    $('batch-bar').style.width = '40%';
    try {
      const res = await fetch(`${API}/api/batch/process`, { method: 'POST', body: fd });
      $('batch-bar').style.width = '90%';
      if (!res.ok) throw new Error('Batch processing failed');
      const blob = await res.blob();
      const url  = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = 'batch_results.zip'; a.click();
      $('batch-bar').style.width = '100%';
      $('batch-status-text').textContent = `✅ Done! ${batchFiles.length} images processed. ZIP downloading…`;
    } catch(e) {
      $('batch-status-text').textContent = '❌ Error: ' + e.message;
    }
  });
}

// ─────────────── Boot ───────────────
document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  loadModelStatus();
  initLandCover();
  initChangeDetection();
  initEdges();
  initProposals();
  initInteractive();
  initMedical();
  initAI();
  initBatch();
});
