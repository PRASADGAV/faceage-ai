'use strict';

// Auto-detect API URL: same origin in production, localhost in dev
const API = window.location.port === '3000' || window.location.port === '8080'
  ? 'http://localhost:8000'
  : window.location.origin;
const MAX_SIZE = 10 * 1024 * 1024;
const TIMEOUT = 35000;

// ── State ──────────────────────────────────────────────────────────────────
let selectedAgeGroup = '21-30';
let selectedFile = null;
let history = [];
let compareMode = false;

// ── DOM ────────────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const imageInput    = $('imageInput');
const dropZone      = $('dropZone');
const dropContent   = $('dropContent');
const previewContent= $('previewContent');
const previewImg    = $('previewImg');
const browseBtn     = $('browseBtn');
const changeBtn     = $('changeBtn');
const submitBtn     = $('submitBtn');
const errorMsg      = $('errorMsg');
const errorText     = $('errorText');
const progressWrap  = $('progressWrap');
const progressFill  = $('progressFill');
const progressLabel = $('progressLabel');
const resultsSection= $('resultsSection');
const normalView    = $('normalView');
const compareView   = $('compareView');
const originalImg   = $('originalImg');
const resultImg     = $('resultImg');
const resultAgeLabel= $('resultAgeLabel');
const downloadBtn   = $('downloadBtn');
const compareBtn    = $('compareBtn');
const newTransformBtn=$('newTransformBtn');
const historySection= $('historySection');
const historyGrid   = $('historyGrid');
const themeToggle   = $('themeToggle');
const statusBadge   = $('statusBadge');
const statusDot     = statusBadge.querySelector('.status-dot');
const statusText    = $('statusText');
const compareBefore = $('compareBefore');
const compareAfter  = $('compareAfter');
const compareSlider = $('compareSlider');
const compareContainer = $('compareContainer');

// ── Background Particles ───────────────────────────────────────────────────
function initParticles() {
  const container = $('bgParticles');
  for (let i = 0; i < 18; i++) {
    const p = document.createElement('div');
    p.className = 'particle';
    const size = Math.random() * 80 + 20;
    p.style.cssText = `
      width:${size}px; height:${size}px;
      left:${Math.random()*100}%;
      animation-duration:${Math.random()*20+15}s;
      animation-delay:${Math.random()*15}s;
    `;
    container.appendChild(p);
  }
}

// ── Theme Toggle ───────────────────────────────────────────────────────────
themeToggle.addEventListener('click', () => {
  const html = document.documentElement;
  const isDark = html.getAttribute('data-theme') === 'dark';
  html.setAttribute('data-theme', isDark ? 'light' : 'dark');
  themeToggle.textContent = isDark ? '☀️' : '🌙';
});

// ── Health Check ───────────────────────────────────────────────────────────
async function checkHealth() {
  try {
    const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(4000) });
    const data = await r.json();
    if (data.status === 'ok') {
      statusDot.className = 'status-dot online';
      statusText.textContent = 'Model Ready';
    } else {
      statusDot.className = 'status-dot offline';
      statusText.textContent = 'Model Offline';
    }
  } catch {
    statusDot.className = 'status-dot offline';
    statusText.textContent = 'API Offline';
  }
}
checkHealth();
setInterval(checkHealth, 30000);

// ── Age Selection ──────────────────────────────────────────────────────────
document.querySelectorAll('.age-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.age-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedAgeGroup = btn.dataset.value;
  });
});

// ── File Handling ──────────────────────────────────────────────────────────
browseBtn.addEventListener('click', () => imageInput.click());
changeBtn.addEventListener('click', () => imageInput.click());

imageInput.addEventListener('change', () => {
  if (imageInput.files[0]) handleFile(imageInput.files[0]);
});

// Drag & Drop
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

function handleFile(file) {
  clearError();
  if (!['image/jpeg','image/png','image/webp'].includes(file.type)) {
    showError('Please upload a JPEG, PNG, or WebP image.');
    return;
  }
  if (file.size > MAX_SIZE) {
    showError('File is too large. Maximum size is 10 MB.');
    return;
  }
  selectedFile = file;
  const reader = new FileReader();
  reader.onload = e => {
    previewImg.src = e.target.result;
    dropContent.style.display = 'none';
    previewContent.style.display = 'block';
    submitBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

// ── Error / Clear ──────────────────────────────────────────────────────────
function showError(msg) {
  errorText.textContent = msg;
  errorMsg.style.display = 'flex';
}
function clearError() {
  errorMsg.style.display = 'none';
}

// ── Progress Steps ─────────────────────────────────────────────────────────
function setProgress(step, pct, label) {
  // step: 1, 2, or 3
  ['ps1','ps2','ps3'].forEach((id, i) => {
    const el = $(id);
    el.className = 'prog-step';
    if (i + 1 < step) el.classList.add('done');
    else if (i + 1 === step) el.classList.add('active');
  });
  progressFill.style.width = pct + '%';
  progressLabel.textContent = label;
}

// ── Transform ──────────────────────────────────────────────────────────────
submitBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  clearError();

  // Show progress
  submitBtn.disabled = true;
  resultsSection.style.display = 'none';
  progressWrap.style.display = 'block';
  setProgress(1, 15, 'Preprocessing image...');

  const formData = new FormData();
  formData.append('image', selectedFile);
  formData.append('age_group', selectedAgeGroup);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT);

  try {
    await delay(400);
    setProgress(1, 30, 'Sending to AI model...');
    await delay(300);
    setProgress(2, 50, 'Running GAN inference...');

    const response = await fetch(`${API}/api/age-transform`, {
      method: 'POST',
      body: formData,
      signal: controller.signal,
    });
    clearTimeout(timer);

    setProgress(2, 75, 'Processing output...');
    await delay(300);

    if (!response.ok) {
      let detail = `Server error (${response.status})`;
      try { const j = await response.json(); if (j.detail) detail = j.detail; } catch {}
      throw new Error(detail);
    }

    setProgress(3, 95, 'Finalizing result...');
    await delay(300);

    const blob = await response.blob();
    const url = URL.createObjectURL(blob);

    setProgress(3, 100, 'Done!');
    await delay(400);

    // Show results
    progressWrap.style.display = 'none';
    originalImg.src = previewImg.src;
    resultImg.src = url;
    compareBefore.src = previewImg.src;
    compareAfter.src = url;
    resultAgeLabel.textContent = selectedAgeGroup;
    resultsSection.style.display = 'block';
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Add to history
    addToHistory(url, selectedAgeGroup);

    // Store for download
    downloadBtn.onclick = () => {
      const a = document.createElement('a');
      a.href = url;
      a.download = `faceage_${selectedAgeGroup}_${Date.now()}.jpg`;
      a.click();
    };

  } catch (err) {
    clearTimeout(timer);
    progressWrap.style.display = 'none';
    showError(err.name === 'AbortError' ? 'Request timed out after 35 seconds.' : err.message);
  } finally {
    submitBtn.disabled = false;
  }
});

function delay(ms) { return new Promise(r => setTimeout(r, ms)); }

// ── Compare Slider ─────────────────────────────────────────────────────────
compareBtn.addEventListener('click', () => {
  compareMode = !compareMode;
  if (compareMode) {
    normalView.style.display = 'none';
    compareView.style.display = 'block';
    compareBtn.textContent = '⊞ Grid View';
    initCompareSlider();
  } else {
    normalView.style.display = 'grid';
    compareView.style.display = 'none';
    compareBtn.textContent = '⇄ Compare';
  }
});

function initCompareSlider() {
  let dragging = false;
  const move = x => {
    const rect = compareContainer.getBoundingClientRect();
    let pct = ((x - rect.left) / rect.width) * 100;
    pct = Math.max(5, Math.min(95, pct));
    compareSlider.style.left = pct + '%';
    compareAfter.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  };
  compareContainer.addEventListener('mousedown', e => { dragging = true; move(e.clientX); });
  compareContainer.addEventListener('touchstart', e => { dragging = true; move(e.touches[0].clientX); });
  window.addEventListener('mousemove', e => { if (dragging) move(e.clientX); });
  window.addEventListener('touchmove', e => { if (dragging) move(e.touches[0].clientX); });
  window.addEventListener('mouseup', () => dragging = false);
  window.addEventListener('touchend', () => dragging = false);
}

// ── New Transform ──────────────────────────────────────────────────────────
newTransformBtn.addEventListener('click', () => {
  resultsSection.style.display = 'none';
  compareMode = false;
  normalView.style.display = 'grid';
  compareView.style.display = 'none';
  compareBtn.textContent = '⇄ Compare';
  window.scrollTo({ top: 0, behavior: 'smooth' });
});

// ── History ────────────────────────────────────────────────────────────────
function addToHistory(url, age) {
  history.unshift({ url, age });
  if (history.length > 3) history.pop();
  renderHistory();
}

function renderHistory() {
  if (history.length === 0) return;
  historySection.style.display = 'block';
  historyGrid.innerHTML = '';
  history.forEach(item => {
    const div = document.createElement('div');
    div.className = 'history-item';
    div.innerHTML = `
      <img src="${item.url}" alt="History"/>
      <div class="history-badge">${item.age}</div>
    `;
    div.addEventListener('click', () => {
      resultImg.src = item.url;
      compareAfter.src = item.url;
      resultAgeLabel.textContent = item.age;
      resultsSection.scrollIntoView({ behavior: 'smooth' });
    });
    historyGrid.appendChild(div);
  });
}

// ── Init ───────────────────────────────────────────────────────────────────
initParticles();
