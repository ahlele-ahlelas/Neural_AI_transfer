/* ============================================================
   Atelier — Neural Style Studio
   Two engines:
     - browser : TensorFlow.js arbitrary stylization (instant, on-device)
     - colab   : POST to a FastAPI tunnel running the PyTorch HQ engine
   ============================================================ */
(() => {
  'use strict';

  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  // ---- Model endpoints (CORS-enabled) ----
  const STYLE_MODEL_URL = 'https://raw.githubusercontent.com/reiinakano/arbitrary-image-stylization-tfjs/master/saved_model_style_js/model.json';
  const TRANSFORM_MODEL_URL = 'https://raw.githubusercontent.com/reiinakano/arbitrary-image-stylization-tfjs/master/saved_model_transformer_separable_js/model.json';

  // ---- Preset styles (bundled locally -> no CORS, works offline) ----
  const PRESETS = [
    { name: 'Rain Princess', url: 'styles/rain-princess.jpg' },
    { name: 'The Scream', url: 'styles/the-scream.jpg' },
    { name: 'Great Wave', url: 'styles/great-wave.jpg' },
    { name: 'Udnie', url: 'styles/udnie.jpg' },
    { name: 'La Muse', url: 'styles/la-muse.jpg' },
    { name: 'Kandinsky', url: 'styles/kandinsky.jpg' },
  ];

  // ---- State ----
  const state = {
    engine: 'browser',
    colabUrl: localStorage.getItem('atelier.colabUrl') || '',
    content: null, // { el, blob, url, isObjectUrl }
    style: null,
    styleB: null,
    blendOpen: false,
    resultBlob: null,
    resultUrl: null,
    busy: false,
    cam: { stream: null },
    live: { running: false, raf: 0, bottleneck: null, frames: 0, t0: 0 },
  };

  let styleNet = null;
  let transformNet = null;

  // ---- Elements ----
  const el = {
    runBtn: $('#runBtn'),
    swapBtn: $('#swapBtn'),
    downloadBtn: $('#downloadBtn'),
    resetViewBtn: $('#resetViewBtn'),
    presets: $('#presets'),
    strength: $('#strength'),
    strengthOut: $('#strengthOut'),
    resolution: $('#resolution'),
    preserveColor: $('#preserveColor'),
    steps: $('#steps'),
    stepsOut: $('#stepsOut'),
    colabOnly: $('.colab-only'),
    engineBrowser: $('#engineBrowser'),
    engineColab: $('#engineColab'),
    engineBadge: $('#engineBadge'),
    settingsBtn: $('#settingsBtn'),
    dialog: $('#colabDialog'),
    colabUrl: $('#colabUrl'),
    colabStatus: $('#colabStatus'),
    colabTestBtn: $('#colabTestBtn'),
    webcamBtn: $('#webcamBtn'),
    blendToggle: $('#blendToggle'),
    blendPanel: $('#blendPanel'),
    blend: $('#blend'),
    blendOut: $('#blendOut'),
    stopLiveBtn: $('#stopLiveBtn'),
    liveCanvas: $('#liveCanvas'),
    fpsBadge: $('#fpsBadge'),
    camDialog: $('#camDialog'),
    camVideo: $('#camVideo'),
    camStatus: $('#camStatus'),
    camCloseBtn: $('#camCloseBtn'),
    camSnapBtn: $('#camSnapBtn'),
    camLiveBtn: $('#camLiveBtn'),
    frame: $('#resultFrame'),
    emptyState: $('#emptyState'),
    compare: $('#compare'),
    compareBefore: $('#compareBefore'),
    compareAfter: $('#compareAfter'),
    compareTop: $('#compareTop'),
    compareHandle: $('#compareHandle'),
    progress: $('#progressOverlay'),
    progressText: $('#progressText'),
    progressFill: $('#progressFill'),
    toasts: $('#toasts'),
  };

  // ===================== Toasts =====================
  function toast(msg, kind = '') {
    const t = document.createElement('div');
    t.className = 'toast' + (kind ? ' ' + kind : '');
    t.innerHTML = '<span class="toast-dot"></span><span class="toast-msg"></span>';
    t.querySelector('.toast-msg').textContent = msg;
    el.toasts.appendChild(t);
    setTimeout(() => {
      t.style.transition = 'opacity .3s, transform .3s';
      t.style.opacity = '0';
      t.style.transform = 'translateX(16px)';
      setTimeout(() => t.remove(), 320);
    }, kind === 'err' ? 5200 : 3200);
  }

  // ===================== Image loading =====================
  function loadImageEl(src, cross = false) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      if (cross) img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Could not load image'));
      img.src = src;
    });
  }

  function clearSlot(slot) {
    const s = state[slot];
    if (s && s.isObjectUrl && s.url) URL.revokeObjectURL(s.url);
    state[slot] = null;
  }

  async function setFromFile(slot, file) {
    if (!file || !file.type.startsWith('image/')) { toast('That file is not an image.', 'err'); return; }
    clearSlot(slot);
    const url = URL.createObjectURL(file);
    try {
      const elImg = await loadImageEl(url);
      state[slot] = { el: elImg, blob: file, url, isObjectUrl: true };
      paintSlot(slot);
    } catch {
      URL.revokeObjectURL(url);
      toast('Could not read that image.', 'err');
    }
  }

  async function setFromUrl(slot, url, name) {
    clearSlot(slot);
    try {
      const elImg = await loadImageEl(url, true);
      state[slot] = { el: elImg, blob: null, url, isObjectUrl: false, name };
      paintSlot(slot);
    } catch {
      toast(`Could not load "${name || 'image'}". Try another.`, 'err');
    }
  }

  const SLOT_DOM = {
    content: { dz: '#dzContent', img: '#imgContent' },
    style: { dz: '#dzStyle', img: '#imgStyle' },
    styleB: { dz: '#dzStyleB', img: '#imgStyleB' },
  };

  function paintSlot(slot) {
    const dom = SLOT_DOM[slot];
    const dz = $(dom.dz), img = $(dom.img);
    const clear = dz.querySelector('.dz-clear');
    const s = state[slot];
    if (s) {
      img.src = s.url;
      img.hidden = false;
      dz.classList.add('has-img');
      clear.hidden = false;
    } else {
      img.hidden = true;
      img.removeAttribute('src');
      dz.classList.remove('has-img');
      clear.hidden = true;
    }
    if (slot === 'style' || slot === 'styleB') {
      const aUrl = state.style && state.style.url;
      const bUrl = state.styleB && state.styleB.url;
      $$('.preset').forEach(p => p.classList.toggle('is-active', p.dataset.url === aUrl || p.dataset.url === bUrl));
      el.blendOut.textContent = `A ${el.blend.value}% · B ${100 - el.blend.value}%`;
    }
    refreshRunBtn();
  }

  function refreshRunBtn() {
    el.runBtn.disabled = state.busy || !state.content || !state.style;
  }

  // ===================== Dropzones =====================
  function wireDropzone(dzId, inputId, slot) {
    const dz = $(dzId), input = $(inputId);
    const open = () => input.click();
    dz.addEventListener('click', (e) => { if (!e.target.closest('.dz-clear')) open(); });
    dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); open(); } });
    input.addEventListener('change', () => { if (input.files[0]) setFromFile(slot, input.files[0]); input.value = ''; });
    ['dragenter', 'dragover'].forEach(ev => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('is-drag'); }));
    ['dragleave', 'dragend', 'drop'].forEach(ev => dz.addEventListener(ev, () => dz.classList.remove('is-drag')));
    dz.addEventListener('drop', (e) => {
      e.preventDefault();
      const f = e.dataTransfer.files[0];
      if (f) setFromFile(slot, f);
    });
  }

  $$('.dz-clear').forEach(btn => btn.addEventListener('click', (e) => {
    e.stopPropagation();
    clearSlot(btn.dataset.target);
    paintSlot(btn.dataset.target);
  }));

  // paste anywhere -> fill content first, then style
  document.addEventListener('paste', (e) => {
    const item = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith('image/'));
    if (!item) return;
    const file = item.getAsFile();
    setFromFile(state.content ? 'style' : 'content', file);
    toast('Image pasted.', 'ok');
  });

  // ===================== Presets =====================
  function renderPresets() {
    PRESETS.forEach(p => {
      const b = document.createElement('button');
      b.className = 'preset';
      b.dataset.url = p.url;
      b.dataset.name = p.name;
      b.title = p.name;
      b.setAttribute('aria-label', `Use style: ${p.name}`);
      const im = document.createElement('img');
      im.loading = 'lazy';
      im.alt = p.name;
      im.crossOrigin = 'anonymous';
      im.src = p.url;
      im.onerror = () => { b.style.display = 'none'; };
      b.appendChild(im);
      b.addEventListener('click', () => {
        const slot = (state.blendOpen && state.style && !state.styleB) ? 'styleB' : 'style';
        setFromUrl(slot, p.url, p.name);
      });
      el.presets.appendChild(b);
    });
  }

  // ===================== Canvas helpers =====================
  function fitCanvas(imgEl, maxSize) {
    const w0 = imgEl.naturalWidth || imgEl.width;
    const h0 = imgEl.naturalHeight || imgEl.height;
    const scale = Math.min(1, maxSize / Math.max(w0, h0));
    const w = Math.max(4, Math.round((w0 * scale) / 2) * 2);
    const h = Math.max(4, Math.round((h0 * scale) / 2) * 2);
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    c.getContext('2d').drawImage(imgEl, 0, 0, w, h);
    return c;
  }

  // ===================== Progress =====================
  function showProgress(text, pct) {
    el.progress.hidden = false;
    el.progressText.textContent = text;
    el.progressFill.style.width = (pct ?? 8) + '%';
  }
  function setProgress(text, pct) {
    if (text) el.progressText.textContent = text;
    if (pct != null) el.progressFill.style.width = pct + '%';
  }
  function hideProgress() { el.progress.hidden = true; }

  // ===================== Browser engine (TF.js) =====================
  async function ensureModels() {
    if (styleNet && transformNet) return;
    showProgress('Loading style model (~9 MB, first run only)…', 18);
    styleNet = await tf.loadGraphModel(STYLE_MODEL_URL);
    setProgress('Loading transform model…', 42);
    transformNet = await tf.loadGraphModel(TRANSFORM_MODEL_URL);
  }

  // style bottleneck for A (+ optional blended B), at full style strength
  function styleBottleneck() {
    return tf.tidy(() => {
      const a = fitCanvas(state.style.el, 256);
      const sbA = styleNet.predict(tf.browser.fromPixels(a).toFloat().div(255).expandDims());
      if (state.styleB && state.blendOpen) {
        const aw = parseInt(el.blend.value, 10) / 100;
        const b = fitCanvas(state.styleB.el, 256);
        const sbB = styleNet.predict(tf.browser.fromPixels(b).toFloat().div(255).expandDims());
        return sbA.mul(tf.scalar(aw)).add(sbB.mul(tf.scalar(1 - aw)));
      }
      return sbA;
    });
  }

  async function stylizeBrowser() {
    await ensureModels();
    setProgress('Analyzing style…', 60);
    await tf.nextFrame();

    const maxSize = parseInt(el.resolution.value, 10);
    const strength = parseInt(el.strength.value, 10) / 100;
    const contentCanvas = fitCanvas(state.content.el, maxSize);

    let stylized;
    try {
      const styleBn = styleBottleneck();
      const bottleneck = tf.tidy(() => {
        // blend toward content's own bottleneck to control strength
        const contentT = tf.browser.fromPixels(contentCanvas).toFloat().div(255).expandDims();
        const ib = styleNet.predict(contentT);
        return styleBn.mul(tf.scalar(strength)).add(ib.mul(tf.scalar(1 - strength)));
      });
      styleBn.dispose();
      setProgress('Painting…', 82);
      await tf.nextFrame();
      stylized = tf.tidy(() => {
        const contentT = tf.browser.fromPixels(contentCanvas).toFloat().div(255).expandDims();
        return transformNet.predict([contentT, bottleneck]).squeeze();
      });
      bottleneck.dispose();
    } catch (err) {
      throw new Error('Browser stylization failed (possibly out of memory). Try a smaller output size.');
    }

    const out = document.createElement('canvas');
    out.width = contentCanvas.width; out.height = contentCanvas.height;
    await tf.browser.toPixels(stylized, out);
    stylized.dispose();

    let finalCanvas = out;
    if (el.preserveColor.checked) finalCanvas = recolor(contentCanvas, out);

    setProgress('Done', 100);
    return await canvasToBlob(finalCanvas);
  }

  // keep content colors, use stylized luminance
  function recolor(contentCanvas, styledCanvas) {
    const w = contentCanvas.width, h = contentCanvas.height;
    const cc = contentCanvas.getContext('2d').getImageData(0, 0, w, h);
    const sc = styledCanvas.getContext('2d').getImageData(0, 0, w, h);
    const cd = cc.data, sd = sc.data;
    for (let i = 0; i < cd.length; i += 4) {
      const yStyle = 0.299 * sd[i] + 0.587 * sd[i + 1] + 0.114 * sd[i + 2];
      const yCont = 0.299 * cd[i] + 0.587 * cd[i + 1] + 0.114 * cd[i + 2];
      const d = yStyle - yCont;
      cd[i] = clamp8(cd[i] + d);
      cd[i + 1] = clamp8(cd[i + 1] + d);
      cd[i + 2] = clamp8(cd[i + 2] + d);
    }
    const out = document.createElement('canvas');
    out.width = w; out.height = h;
    out.getContext('2d').putImageData(cc, 0, 0);
    return out;
  }
  const clamp8 = (v) => v < 0 ? 0 : v > 255 ? 255 : v;

  function canvasToBlob(canvas) {
    return new Promise(res => canvas.toBlob(b => res(b), 'image/png'));
  }

  // ===================== Colab engine =====================
  async function ensureBlob(slot) {
    const s = state[slot];
    if (s.blob) return s.blob;
    const r = await fetch(s.url, { mode: 'cors' });
    s.blob = await r.blob();
    return s.blob;
  }

  async function stylizeColab() {
    if (!state.colabUrl) { openDialog(); throw new Error('Connect a Colab backend first.'); }
    setProgress('Uploading to Colab GPU…', 25);
    const fd = new FormData();
    fd.append('content', await ensureBlob('content'), 'content.png');
    fd.append('style', await ensureBlob('style'), 'style.png');
    fd.append('max_size', el.resolution.value);
    fd.append('steps', el.steps.value);
    fd.append('style_weight', '1000000');
    fd.append('preserve_color', el.preserveColor.checked ? 'true' : 'false');

    setProgress('GPU is optimizing the image… (this can take 20–60s)', 55);
    const base = state.colabUrl.replace(/\/+$/, '');
    let resp;
    try {
      resp = await fetch(base + '/stylize', {
        method: 'POST', body: fd,
        headers: { 'ngrok-skip-browser-warning': 'true' },
      });
    } catch {
      throw new Error('Could not reach the Colab backend. Is the notebook cell still running?');
    }
    if (!resp.ok) throw new Error(`Colab backend error (${resp.status}).`);
    setProgress('Receiving result…', 92);
    return await resp.blob();
  }

  // ===================== Run =====================
  async function run() {
    if (state.busy || !state.content || !state.style) return;
    state.busy = true;
    el.runBtn.classList.add('is-busy');
    refreshRunBtn();
    el.frame.dataset.state = 'busy';
    showProgress('Starting…', 6);

    try {
      const blob = state.engine === 'colab' ? await stylizeColab() : await stylizeBrowser();
      showResult(blob);
      toast('Stylized.', 'ok');
    } catch (err) {
      toast(err.message || 'Something went wrong.', 'err');
    } finally {
      hideProgress();
      state.busy = false;
      el.runBtn.classList.remove('is-busy');
      refreshRunBtn();
    }
  }

  function showResult(blob) {
    if (state.resultUrl) URL.revokeObjectURL(state.resultUrl);
    state.resultBlob = blob;
    state.resultUrl = URL.createObjectURL(blob);

    el.emptyState.hidden = true;
    el.liveCanvas.hidden = true;
    el.compare.hidden = false;
    el.compareBefore.src = state.content.url;
    el.compareAfter.src = state.resultUrl;
    el.frame.dataset.state = 'result';

    el.compare.classList.remove('is-fresh');
    void el.compare.offsetWidth;
    el.compare.classList.add('is-fresh');

    el.downloadBtn.hidden = false;
    el.resetViewBtn.hidden = false;
    el.engineBadge.hidden = false;
    el.engineBadge.textContent = state.engine === 'colab' ? 'Colab GPU · optimization NST' : 'Browser · TF.js';

    syncCompareWidth();
    splitTo(50);
  }

  // ===================== Compare slider =====================
  function syncCompareWidth() {
    el.compareAfter.style.width = el.frame.clientWidth + 'px';
  }
  function splitTo(pct) {
    pct = Math.max(2, Math.min(98, pct));
    el.compareTop.style.width = pct + '%';
    el.compareHandle.style.left = pct + '%';
    el.compareHandle.setAttribute('aria-valuenow', Math.round(pct));
  }
  function pointerToPct(clientX) {
    const r = el.frame.getBoundingClientRect();
    return ((clientX - r.left) / r.width) * 100;
  }
  (function wireCompare() {
    let dragging = false;
    const start = (e) => { dragging = true; el.compareHandle.setPointerCapture?.(e.pointerId); move(e); };
    const move = (e) => { if (dragging) splitTo(pointerToPct(e.clientX)); };
    const end = () => { dragging = false; };
    el.compareHandle.addEventListener('pointerdown', start);
    el.frame.addEventListener('pointerdown', (e) => { if (el.frame.dataset.state === 'result' && !e.target.closest('.compare-handle')) { dragging = true; move(e); } });
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', end);
    el.compareHandle.addEventListener('keydown', (e) => {
      const cur = parseFloat(el.compareHandle.getAttribute('aria-valuenow')) || 50;
      if (e.key === 'ArrowLeft') { splitTo(cur - 3); e.preventDefault(); }
      if (e.key === 'ArrowRight') { splitTo(cur + 3); e.preventDefault(); }
    });
  })();
  window.addEventListener('resize', () => { if (el.frame.dataset.state === 'result') syncCompareWidth(); });

  // ===================== Download =====================
  el.downloadBtn.addEventListener('click', () => {
    if (state.live.running) {
      el.liveCanvas.toBlob(b => {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(b);
        a.download = `atelier-live-${Date.now()}.png`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      }, 'image/png');
      return;
    }
    if (!state.resultBlob) return;
    const a = document.createElement('a');
    a.href = state.resultUrl;
    a.download = `atelier-${Date.now()}.png`;
    a.click();
  });
  el.resetViewBtn.addEventListener('click', () => splitTo(50));

  // ===================== Engine toggle =====================
  function setEngine(engine) {
    state.engine = engine;
    el.engineBrowser.classList.toggle('is-active', engine === 'browser');
    el.engineColab.classList.toggle('is-active', engine === 'colab');
    el.engineBrowser.setAttribute('aria-checked', engine === 'browser');
    el.engineColab.setAttribute('aria-checked', engine === 'colab');
    el.colabOnly.hidden = engine !== 'colab';
    if (engine === 'colab' && !state.colabUrl) {
      toast('Connect your Colab backend to use HQ mode.', '');
    }
  }
  el.engineBrowser.addEventListener('click', () => setEngine('browser'));
  el.engineColab.addEventListener('click', () => setEngine('colab'));

  // ===================== Colab dialog =====================
  function openDialog() {
    el.colabUrl.value = state.colabUrl;
    el.colabStatus.hidden = true;
    el.colabStatus.className = 'dialog-status';
    if (typeof el.dialog.showModal === 'function') el.dialog.showModal();
  }
  el.settingsBtn.addEventListener('click', openDialog);
  el.dialog.addEventListener('close', () => {
    if (el.dialog.returnValue === 'save') {
      const v = el.colabUrl.value.trim().replace(/\/+$/, '');
      state.colabUrl = v;
      localStorage.setItem('atelier.colabUrl', v);
      if (v) { setEngine('colab'); toast('Colab backend saved.', 'ok'); }
    }
  });
  el.colabTestBtn.addEventListener('click', async () => {
    const v = el.colabUrl.value.trim().replace(/\/+$/, '');
    if (!v) { setColabStatus('Enter a URL first.', 'err'); return; }
    setColabStatus('Testing…', '');
    try {
      const r = await fetch(v + '/health', { method: 'GET', headers: { 'ngrok-skip-browser-warning': 'true' } });
      if (r.ok) setColabStatus('Connected. Backend is alive.', 'ok');
      else setColabStatus(`Reached it but got status ${r.status}.`, 'err');
    } catch {
      setColabStatus('No response. Check the URL and that the cell is running.', 'err');
    }
  });
  function setColabStatus(msg, kind) {
    el.colabStatus.hidden = false;
    el.colabStatus.textContent = msg;
    el.colabStatus.className = 'dialog-status' + (kind ? ' ' + kind : '');
  }

  // ===================== Blend ====================
  function setBlendOpen(open) {
    state.blendOpen = open;
    el.blendPanel.hidden = !open;
    el.blendToggle.setAttribute('aria-expanded', open);
    el.blendToggle.querySelector('.link-plus').textContent = open ? '−' : '+';
  }
  el.blendToggle.addEventListener('click', () => setBlendOpen(!state.blendOpen));
  el.blend.addEventListener('input', () => {
    el.blendOut.textContent = `A ${el.blend.value}% · B ${100 - el.blend.value}%`;
  });

  // ===================== Webcam + live =====================
  function setCamStatus(msg, kind) {
    el.camStatus.hidden = false;
    el.camStatus.textContent = msg;
    el.camStatus.className = 'dialog-status' + (kind ? ' ' + kind : '');
  }
  async function openCam() {
    el.camStatus.hidden = true;
    if (!navigator.mediaDevices?.getUserMedia) { toast('Camera not supported on this browser.', 'err'); return; }
    if (typeof el.camDialog.showModal === 'function') el.camDialog.showModal();
    try {
      state.cam.stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: { ideal: 640 } }, audio: false });
      el.camVideo.srcObject = state.cam.stream;
    } catch {
      setCamStatus('Could not access the camera. Check browser permissions.', 'err');
    }
  }
  function stopStream() {
    if (state.cam.stream) { state.cam.stream.getTracks().forEach(t => t.stop()); state.cam.stream = null; }
  }
  function closeCamDialog() { if (el.camDialog.open) el.camDialog.close(); }

  el.webcamBtn.addEventListener('click', openCam);
  el.camCloseBtn.addEventListener('click', () => { closeCamDialog(); stopStream(); });
  el.camDialog.addEventListener('cancel', () => stopStream());

  el.camSnapBtn.addEventListener('click', () => {
    const v = el.camVideo;
    if (!v.videoWidth) { setCamStatus('Camera still warming up…', 'err'); return; }
    const c = document.createElement('canvas');
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext('2d').drawImage(v, 0, 0);
    c.toBlob(b => {
      setFromFile('content', new File([b], 'webcam.png', { type: 'image/png' }));
      closeCamDialog(); stopStream();
      toast('Captured from webcam.', 'ok');
    }, 'image/png');
  });

  el.camLiveBtn.addEventListener('click', () => startLive());

  async function startLive() {
    if (!state.style) { setCamStatus('Pick a style first (preset or upload).', 'err'); return; }
    if (!el.camVideo.videoWidth && !state.cam.stream) { setCamStatus('Camera not ready.', 'err'); return; }
    closeCamDialog();
    state.busy = true; refreshRunBtn();
    showProgress('Loading model…', 20);
    try { await ensureModels(); } catch { hideProgress(); state.busy = false; refreshRunBtn(); toast('Model failed to load.', 'err'); return; }
    hideProgress();

    state.live.bottleneck = styleBottleneck();
    state.live.running = true;
    state.live.frames = 0;
    state.live.t0 = performance.now();

    el.emptyState.hidden = true;
    el.compare.hidden = true;
    el.liveCanvas.hidden = false;
    el.fpsBadge.hidden = false;
    el.frame.dataset.state = 'live';
    el.stopLiveBtn.hidden = false;
    el.downloadBtn.hidden = false;
    el.resetViewBtn.hidden = true;
    el.engineBadge.hidden = false;
    el.engineBadge.textContent = 'Live · Browser TF.js';

    const liveSize = Math.min(parseInt(el.resolution.value, 10), 360);
    const work = document.createElement('canvas');

    const loop = async () => {
      if (!state.live.running) return;
      const v = el.camVideo;
      if (v.videoWidth) {
        const s = Math.min(1, liveSize / Math.max(v.videoWidth, v.videoHeight));
        const w = Math.max(4, Math.round(v.videoWidth * s / 2) * 2);
        const h = Math.max(4, Math.round(v.videoHeight * s / 2) * 2);
        if (work.width !== w) { work.width = w; work.height = h; }
        work.getContext('2d').drawImage(v, 0, 0, w, h);
        try {
          const out = tf.tidy(() => {
            const ct = tf.browser.fromPixels(work).toFloat().div(255).expandDims();
            return transformNet.predict([ct, state.live.bottleneck]).squeeze();
          });
          if (el.liveCanvas.width !== w) { el.liveCanvas.width = w; el.liveCanvas.height = h; }
          await tf.browser.toPixels(out, el.liveCanvas);
          out.dispose();
        } catch { /* skip frame */ }
        state.live.frames++;
        const dt = (performance.now() - state.live.t0) / 1000;
        if (dt >= 0.5) {
          el.fpsBadge.textContent = (state.live.frames / dt).toFixed(1) + ' fps';
          state.live.frames = 0; state.live.t0 = performance.now();
        }
      }
      state.live.raf = requestAnimationFrame(loop);
    };
    loop();
  }

  function stopLive() {
    if (!state.live.running) return;
    state.live.running = false;
    cancelAnimationFrame(state.live.raf);
    if (state.live.bottleneck) { state.live.bottleneck.dispose(); state.live.bottleneck = null; }
    stopStream();
    el.liveCanvas.hidden = true;
    el.fpsBadge.hidden = true;
    el.stopLiveBtn.hidden = true;
    state.busy = false; refreshRunBtn();
    if (state.resultUrl) {
      el.compare.hidden = false;
      el.frame.dataset.state = 'result';
      el.resetViewBtn.hidden = false;
      syncCompareWidth();
    } else {
      el.emptyState.hidden = false;
      el.downloadBtn.hidden = true;
      el.engineBadge.hidden = true;
      el.frame.dataset.state = 'empty';
    }
  }
  el.stopLiveBtn.addEventListener('click', stopLive);

  // ===================== Misc controls =====================
  el.strength.addEventListener('input', () => { el.strengthOut.textContent = el.strength.value + '%'; });
  el.steps.addEventListener('input', () => { el.stepsOut.textContent = el.steps.value; });
  el.runBtn.addEventListener('click', run);
  el.swapBtn.addEventListener('click', () => {
    const c = state.content, s = state.style;
    state.content = s; state.style = c;
    paintSlot('content'); paintSlot('style');
  });

  // Cmd/Ctrl+Enter to run
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey) && !el.runBtn.disabled) run();
  });

  // ===================== PWA =====================
  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('service-worker.js').catch(() => {});
    });
  }

  // ===================== Init =====================
  wireDropzone('#dzContent', '#fileContent', 'content');
  wireDropzone('#dzStyle', '#fileStyle', 'style');
  wireDropzone('#dzStyleB', '#fileStyleB', 'styleB');
  renderPresets();
  if (state.colabUrl) el.colabUrl.value = state.colabUrl;
  setEngine('browser');
})();
