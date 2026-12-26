// Demo page controller: sources (recordings, file, mic), real-time pump, playback (original / filtered), timeline.
{
const $ = id => document.getElementById(id);
const { Engine, EventLogic, Silero, SR, HOP } = window.Nearfield;
const SPAN = 8;                       // seconds of timeline on screen
const AHEAD = 0.35;                   // file mode: process this far ahead of what you hear
const CHUNK = 512;                    // 32 ms, as LiveKit feeds Silero

let engine = null, ctx = null, gRaw = null, gClean = null;
let run = null;                       // the current source run
let hearClean = false, primary = 'near', thr = 0.5, current = null, check = true, silero = null;
const CHECK = 0.5;                                           // speech check: near x min(1, silero / 0.5), as nearfield.livekit

// ---------- growing float buffer ----------
class Grow {
  constructor(n = SR * 30) { this.a = new Float32Array(n); this.n = 0; }
  push(x) {
    if (this.n + x.length > this.a.length) { const b = new Float32Array(Math.max(this.a.length * 2, this.n + x.length)); b.set(this.a.subarray(0, this.n)); this.a = b; }
    this.a.set(x, this.n); this.n += x.length;
  }
}

// ---------- status / slab ----------
const status = t => { $('status').textContent = t; };
function fmt(s) { s = Math.max(0, s); const m = Math.floor(s / 60); return m + ':' + (s % 60).toFixed(1).padStart(4, '0'); }

// ---------- colours resolved from CSS (canvas cannot read light-dark()) ----------
const probe = {};
function colours() {
  for (const k of ['near', 'far', 'none', 'ink', 'slate', 'line', 'panel']) {
    let el = probe[k];
    if (!el) { el = probe[k] = document.createElement('span'); el.style.display = 'none'; el.style.color = `var(--${k})`; document.body.appendChild(el); }
  }
  const c = {}; for (const k in probe) c[k] = getComputedStyle(probe[k]).color; return c;
}

// ---------- model loading ----------
async function fetchBytes(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ': HTTP ' + r.status);
  const total = +r.headers.get('content-length') || 0, rd = r.body.getReader(), parts = []; let got = 0;
  for (;;) {
    const { done, value } = await rd.read(); if (done) break;
    parts.push(value); got += value.length;
    status(`Loading ${label}… ${(got / 1e6).toFixed(1)}${total ? ' of ' + (total / 1e6).toFixed(1) : ''} MB`);
  }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; } return out;
}
function loadScript(src, label) {                          // models ship as base64 in .js files (serve.py makes them locally)
  status('Loading ' + label + '…');
  return new Promise((ok, bad) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = () => bad(new Error(src)); document.head.appendChild(s); });
}
const unb64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
async function modelBytes(name, key, label) {
  await loadScript('models/' + name + '.js', label);
  return unb64(window.NF_MODELS[key]);
}
async function loadModels() {
  const ort = window.ort;
  if (!ort) throw new Error('onnxruntime-web did not load');
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
  const opt = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const nf = await ort.InferenceSession.create(await modelBytes('nearfield-v2.3.1', 'nearfield', 'Nearfield (2.5 MB)'), opt);
  status('Loading the VAD head…');
  const hd = await ort.InferenceSession.create(await modelBytes('primary-vad-v2', 'head', 'the VAD head (1.1 MB)'), opt);
  status('Loading the speech check (Silero, 2.3 MB)…');
  const sv = await ort.InferenceSession.create(await modelBytes('silero_vad', 'silero', 'the speech check (Silero, 2.3 MB)'), opt);
  engine = new Engine(ort, nf, hd); silero = new Silero(ort, sv);
}

// ---------- audio ----------
function ensureCtx() {
  if (!ctx) {
    try { ctx = new AudioContext({ sampleRate: SR, latencyHint: 'interactive' }); } catch (e) { ctx = new AudioContext(); }
    gRaw = ctx.createGain(); gClean = ctx.createGain(); gRaw.connect(ctx.destination); gClean.connect(ctx.destination);
  }
  setHear(hearClean);
  if (ctx.state === 'suspended') ctx.resume();
}
function setHear(c) {
  hearClean = c;
  $('hearRaw').setAttribute('aria-pressed', !c); $('hearClean').setAttribute('aria-pressed', c);
  if (ctx) { const t = ctx.currentTime; gRaw.gain.setTargetAtTime(c ? 0 : 1, t, 0.01); gClean.gain.setTargetAtTime(c ? 1 : 0, t, 0.01); }
  save();
}
function schedule(data, from, k, when) {                     // play data[from..from+k) at `when` (seconds, ctx clock)
  for (const [buf, g] of [[run.src.a, gRaw], [run.clean.a, gClean]]) {
    const b = ctx.createBuffer(1, k, SR); b.copyToChannel(buf.subarray(from, from + k), 0);
    const s = ctx.createBufferSource(); s.buffer = b; s.connect(g);
    const late = ctx.currentTime - when;
    if (late > 0) { if (late < k / SR) s.start(ctx.currentTime, late); } else s.start(when);
    run.nodes.push(s); if (run.nodes.length > 64) run.nodes.shift();
  }
}
async function decode(bytes) {
  const tmp = new OfflineAudioContext(1, 1, SR);
  const ab = await tmp.decodeAudioData(bytes.buffer.slice(0));
  const x = new Float32Array(ab.length);
  for (let c = 0; c < ab.numberOfChannels; c++) { const d = ab.getChannelData(c); for (let i = 0; i < x.length; i++) x[i] += d[i] / ab.numberOfChannels; }
  return x;
}

// ---------- a run: what has been processed so far ----------
function newRun(kind, name) {
  return { kind, name, src: new Grow(), clean: new Grow(), pos: 0, near: [], far: [], wNear: [], wAny: [], sil: [], speak: [], events: [],
    logic: new EventLogic({ act: thr }), nodes: [], t0: 0, busy: false, done: false, flushed: false, cpu: 0, audio: 0, timer: 0 };
}
function ingest(r) {
  const R = run;
  for (let i = 0; i < r.near.length; i++) {
    R.near.push(r.near[i]); R.far.push(r.far[i]);
    if (R.near.length % 4 === 0) {                           // one 32 ms window = 4 frames, Silero-style mean
      let a = 0, b = 0; for (let j = R.near.length - 4; j < R.near.length; j++) { a += R.near[j]; b += Math.max(R.near[j], R.far[j]); }
      R.wNear.push(a / 4); R.wAny.push(b / 4); stepLogic(R, R.wNear.length - 1);
    }
  }
  R.clean.push(r.clean);
}
// the window a content window is ready in (one later): its Silero probability scales the near probability
function checked(R, w, p) {
  if (!check) return p;
  const s = R.sil[w + 1] ?? R.sil[w] ?? 1;
  return p * Math.min(1, s / CHECK);
}
const nearC = (R, f) => checked(R, Math.floor(f / 4), R.near[f]);   // per 8 ms frame, for the label strip
function stepLogic(R, w) {
  const ev = R.logic.step(checked(R, w, primary === 'near' ? R.wNear[w] : R.wAny[w]));
  R.speak.push(R.logic.speaking);
  if (ev) R.events.push({ t: (w + 1) * 0.032, ev });
}
function relabel() {                                         // threshold or mode changed: replay the event logic
  if (!run) return;
  run.logic = new EventLogic({ act: thr }); run.speak = []; run.events = [];
  for (let w = 0; w < run.wNear.length; w++) stepLogic(run, w);
}

async function step(chunk) {
  const t = performance.now();
  const r = await engine.process(chunk), s = await silero.process(chunk);
  run.sil.push(...s);
  run.cpu += performance.now() - t; run.audio += chunk.length / SR * 1000;
  ingest(r); return r;
}

// ---------- file / recording playback ----------
async function playFile(x, name) {
  stop(); ensureCtx(); engine.reset(); silero.reset();
  run = newRun('file', name); run.src.push(x); run.len = x.length;
  run.t0 = ctx.currentTime + 0.25; run.timer = setInterval(pumpFile, 25);
  $('play').disabled = true; $('stop').disabled = false;
}
async function pumpFile() {
  const R = run; if (!R || R.busy || R.kind !== 'file') return;
  R.busy = true;
  try {
    const target = Math.min(R.len, Math.ceil((ctx.currentTime - R.t0 + AHEAD) * SR));
    while (R.pos < target && run === R) {
      const before = R.clean.n, chunk = R.src.a.subarray(R.pos, Math.min(R.len, R.pos + CHUNK));
      R.pos += chunk.length; await step(chunk);
      const k = Math.min(R.clean.n, R.len) - before;
      if (k > 0) schedule(null, before, k, R.t0 + before / SR);
    }
    if (R.pos >= R.len && !R.flushed && run === R) {          // push silence through so the last 48 ms come out
      R.flushed = true; const before = R.clean.n;
      const r = await engine.process(new Float32Array(1280)); r.clean = r.clean.subarray(0, Math.max(0, R.len - before));
      ingest(r); if (R.clean.n > before) schedule(null, before, R.clean.n - before, R.t0 + before / SR);
    }
    if (R.flushed && ctx.currentTime > R.t0 + R.len / SR + 0.2) { R.done = true; clearInterval(R.timer); $('play').disabled = false; $('stop').disabled = true; }
  } finally { R.busy = false; }
}
function stop() {
  if (!run) return;
  clearInterval(run.timer); run.timer = 0;
  for (const n of run.nodes) { try { n.stop(); } catch (e) {} }
  if (run.stream) { run.stream.getTracks().forEach(t => t.stop()); run.proc.disconnect(); run.node.disconnect(); }
  if (run.kind === 'file' && !run.done) { run.done = true; run.stopAt = ctx.currentTime; }
  run.stopped = true;
  $('play').disabled = !current; $('stop').disabled = true; $('mic').textContent = 'Use the microphone';
}

// ---------- microphone ----------
function resampler(from) {                                   // simple anti-aliased linear resampler for the mic
  if (from === SR) return x => x;
  const ratio = from / SR, taps = Math.max(1, Math.round(ratio)); let hist = new Float32Array(0), t = 0;
  return x => {
    const b = new Float32Array(hist.length + x.length); b.set(hist); b.set(x, hist.length);
    const sm = new Float32Array(b.length);                    // moving average ~ low-pass at the new Nyquist
    let acc = 0; for (let i = 0; i < b.length; i++) { acc += b[i]; if (i >= taps) acc -= b[i - taps]; sm[i] = acc / Math.min(i + 1, taps); }
    const out = []; while (t + 1 < b.length) { const i = Math.floor(t), f = t - i; out.push(sm[i] * (1 - f) + sm[i + 1] * f); t += ratio; }
    const keep = Math.max(0, Math.floor(t) - taps); hist = b.slice(keep); t -= keep;
    return Float32Array.from(out);
  };
}
async function startMic() {
  if (run && run.kind === 'mic' && !run.stopped) { stop(); return; }
  stop(); ensureCtx(); engine.reset(); silero.reset();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 } });
  } catch (e) {
    const n = $('micNote'); n.hidden = false; n.className = 'note warn';
    n.textContent = 'The microphone is blocked here (' + (e.name || 'refused') + '). Inside claude.ai pages cannot use the mic. To speak to the model, open this page from the repository: python web/serve.py, then http://localhost:8000.';
    return;
  }
  $('micNote').hidden = true;
  run = newRun('mic', 'Microphone'); run.stream = stream; run.q = []; run.next = 0;
  const rs = resampler(ctx.sampleRate);
  run.node = ctx.createMediaStreamSource(stream);
  run.proc = ctx.createScriptProcessor(1024, 1, 1);
  const mute = ctx.createGain(); mute.gain.value = 0;
  const R = run;
  run.proc.onaudioprocess = e => { if (run === R && !R.stopped) R.q.push(rs(new Float32Array(e.inputBuffer.getChannelData(0)))); };
  run.node.connect(run.proc); run.proc.connect(mute); mute.connect(ctx.destination);
  run.timer = setInterval(pumpMic, 20);
  $('mic').textContent = 'Stop the microphone'; $('stop').disabled = false; $('play').disabled = true;
  setCurrent(null); showStage();
}
async function pumpMic() {
  const R = run; if (!R || R.busy || R.kind !== 'mic') return;
  R.busy = true;
  try {
    while (R.q.length && run === R) {
      const x = R.q.shift(); const before = R.clean.n;
      R.src.push(x); await step(x); R.pos += x.length;
      const k = R.clean.n - before;
      if (k > 0 && $('monitor').checked) { R.next = Math.max(R.next, ctx.currentTime + 0.04); schedule(null, before, k, R.next); R.next += k / SR; }
    }
  } finally { R.busy = false; }
}

// ---------- drawing ----------
const cv = $('cv'), g2 = cv.getContext('2d');
function playhead() {
  if (!run) return 0;
  if (run.kind === 'mic') return run.near.length * HOP;
  const t = run.stopAt !== undefined ? run.stopAt : ctx.currentTime;
  return Math.max(0, Math.min(run.len, (t - run.t0) * SR));
}
function draw() {
  requestAnimationFrame(draw);
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  g2.setTransform(dpr, 0, 0, dpr, 0, 0); g2.clearRect(0, 0, W, H);
  const C = colours(), L = 64, R0 = W - 6, w = R0 - L;
  const yWave = 6, hWave = H * 0.2, yP = yWave + hWave + 8, hP = Math.max(60, H - yP - 72), yLab = yP + hP + 10, hLab = 14, yLk = yLab + hLab + 8, hLk = 14, yAx = yLk + hLk + 16;
  g2.font = '600 12px Manrope, system-ui, sans-serif'; g2.fillStyle = C.slate; g2.textBaseline = 'middle';
  g2.fillText('audio', 4, yWave + hWave / 2); g2.fillText('p(speech)', 4, yP + 10); g2.fillText('label', 4, yLab + hLab / 2); g2.fillText('LiveKit', 4, yLk + hLk / 2);
  g2.strokeStyle = C.line; g2.lineWidth = 1; g2.beginPath(); g2.moveTo(L, yP + 0.5); g2.lineTo(R0, yP + 0.5); g2.moveTo(L, yP + hP + 0.5); g2.lineTo(R0, yP + hP + 0.5); g2.stroke();
  const ph = playhead(), phs = ph / SR, v0 = Math.max(0, phs - SPAN), xs = t => L + (t - v0) / SPAN * w;
  // threshold
  g2.setLineDash([4, 4]); g2.strokeStyle = C.slate; g2.beginPath(); const yt = yP + hP * (1 - thr); g2.moveTo(L, yt); g2.lineTo(R0, yt); g2.stroke(); g2.setLineDash([]);
  g2.fillText(thr.toFixed(2), L - 30, yt);
  // seconds
  g2.fillStyle = C.slate; g2.textAlign = 'center';
  for (let s = Math.ceil(v0); s <= v0 + SPAN; s++) { const x = xs(s); g2.fillRect(x, yAx - 12, 1, 4); g2.fillText(s + ' s', x, yAx); }
  g2.textAlign = 'left';
  if (!run) { updateSlab(null); return; }
  const R = run, nF = Math.min(R.near.length, Math.floor(ph / HOP)), f0 = Math.max(0, Math.floor(v0 * SR / HOP)), fw = w / (SPAN * SR / HOP);
  // waveform of what you hear
  const buf = (hearClean ? R.clean : R.src), mid = yWave + hWave / 2;
  g2.fillStyle = C.none;
  for (let f = f0; f < nF; f++) {
    let e = 0; const a = f * HOP, b = Math.min(buf.n, a + HOP); for (let i = a; i < b; i++) e += buf.a[i] * buf.a[i];
    const amp = Math.min(1, Math.sqrt(e / HOP) * 4) * hWave / 2; g2.fillRect(xs(f * HOP / SR), mid - amp, Math.max(1, fw), amp * 2 + 1);
  }
  // probabilities
  for (const [arr, col, fill] of [[f => R.far[f], C.far, false], [f => nearC(R, f), C.near, true]]) {
    g2.beginPath();
    for (let f = f0; f < nF; f++) { const x = xs(f * HOP / SR), y = yP + hP * (1 - arr(f)); f === f0 ? g2.moveTo(x, y) : g2.lineTo(x, y); }
    g2.strokeStyle = col; g2.lineWidth = 2; g2.stroke();
    if (fill && nF > f0) { g2.lineTo(xs((nF - 1) * HOP / SR), yP + hP); g2.lineTo(xs(f0 * HOP / SR), yP + hP); g2.closePath(); g2.globalAlpha = 0.12; g2.fillStyle = col; g2.fill(); g2.globalAlpha = 1; }
  }
  // labels strip and LiveKit speaking, drawn as runs
  const runs = (from, to, val, y, h, x0) => {
    let st = from, cur = val(from);
    for (let i = from + 1; i <= to; i++) {
      const v = i < to ? val(i) : null;
      if (v !== cur) { if (cur) { g2.fillStyle = cur; g2.fillRect(x0(st), y, x0(i) - x0(st), h); } st = i; cur = v; }
    }
  };
  const fx = f => xs(f * HOP / SR);
  if (nF > f0) runs(f0, nF, f => nearC(R, f) >= thr ? C.near : R.far[f] >= thr ? C.far : C.none, yLab, hLab, fx);
  const nW = Math.min(R.speak.length, Math.floor(nF / 4)), k0 = Math.floor(f0 / 4);
  if (nW > k0) runs(k0, nW, k => R.speak[k] ? C.ink : null, yLk, hLk, k => xs(k * 0.032));
  // playhead
  g2.fillStyle = C.ink; g2.fillRect(xs(phs), yWave, 1.5, yLk + hLk - yWave);
  updateSlab(R, nF, nW, phs);
}
let lastEv = -1;
function updateSlab(R, nF, nW, phs) {
  if (!R || nF < 1) return;
  let a = 0, b = 0, k = 0; for (let f = Math.max(0, nF - 4); f < nF; f++) { a += nearC(R, f); b += R.far[f]; k++; }
  const near = a / k, far = b / k;
  const lab = near >= thr ? ['Near speech', '#1f5eff'] : far >= thr ? ['Background', '#c85f00'] : ['No speech', '#8a939c'];
  if ($('label').textContent !== lab[0]) { $('label').textContent = lab[0]; $('dot').style.background = lab[1]; }
  $('nearBar').style.width = (near * 100).toFixed(0) + '%'; $('farBar').style.width = (far * 100).toFixed(0) + '%';
  $('nearV').textContent = near.toFixed(2); $('farV').textContent = far.toFixed(2);
  const sp = nW > 0 && R.speak[nW - 1];
  $('lk').textContent = sp ? 'speaking' : 'silent';
  const evs = R.events.filter(e => e.t <= phs + 1e-6);
  if (evs.length !== lastEv) {
    lastEv = evs.length;
    $('events').innerHTML = evs.slice(-16).map(e => `<span><b>${e.ev === 'start' ? 'START' : 'END'}</b> ${e.t.toFixed(2)} s</span>`).join('') || '<span>No events yet</span>';
  }
  const rtf = R.audio ? R.cpu / R.audio : 0;
  status(`${R.name} · ${fmt(phs)}${R.kind === 'file' ? ' / ' + fmt(R.len / SR) : ''} · model ${rtf.toFixed(2)}× real time · hearing ${hearClean ? 'filtered' : 'original'}${R.stopped ? ' · stopped' : ''}`);
}

// ---------- recordings / files ----------
async function loadList() {
  let list = [];
  try { const r = await fetch('audio/list.json'); if (r.ok) list = await r.json(); } catch (e) {}
  if (!list.length) { $('noRecs').hidden = false; return; }
  $('recs').innerHTML = list.map((it, i) => `<button class="rec" id="rec${i}" aria-pressed="false">${esc(it.title)}<small>${esc(it.sub)}</small></button>`).join('');
  list.forEach((it, i) => $('rec' + i).addEventListener('click', () => openRec(it, i)));
}
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function setCurrent(c) {
  current = c;
  document.querySelectorAll('.rec').forEach(b => b.setAttribute('aria-pressed', !!(c && b.id === c.id)));
  $('play').disabled = !c;
}
async function openRec(it, i) {
  if (!engine) return;
  ensureCtx(); stop();
  status('Loading ' + it.title + '…');
  const x = await decode(await fetchBytes('audio/' + it.file, it.title));
  setCurrent({ id: 'rec' + i, x, name: it.title }); playFile(x, it.title); save(); showStage();
}
async function openFile(f) {
  if (!engine || !f) return;
  ensureCtx(); stop();
  try { const x = await decode(new Uint8Array(await f.arrayBuffer())); setCurrent({ id: null, x, name: f.name }); playFile(x, f.name); showStage(); }
  catch (e) { status('Could not read ' + f.name + ': ' + (e.message || e)); }
}

function showStage() {
  const r = document.querySelector('.stage').getBoundingClientRect();
  if (r.top < 0 || r.bottom > innerHeight) document.querySelector('.stage').scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start' });
}

// ---------- remembered settings ----------
function save() { try { localStorage.setItem('nf-vad-demo', JSON.stringify({ hearClean, primary, thr, check })); } catch (e) {} }
function restore() {
  try {
    const s = JSON.parse(localStorage.getItem('nf-vad-demo') || '{}');
    if (typeof s.thr === 'number') { thr = s.thr; $('thr').value = thr; $('thrV').textContent = thr.toFixed(2); }
    if (s.primary === 'any') setPrimary('any');
    if (s.hearClean) setHear(true);
    if (s.check === false) setCheck(false);
  } catch (e) {}
}
function setPrimary(p) {
  primary = p; $('primNear').setAttribute('aria-pressed', p === 'near'); $('primAny').setAttribute('aria-pressed', p === 'any');
  relabel(); lastEv = -1; save();
}

function setCheck(c) {
  check = c; $('chkOn').setAttribute('aria-pressed', c); $('chkOff').setAttribute('aria-pressed', !c);
  relabel(); lastEv = -1; save();
}

// ---------- wiring ----------
$('chkOn').addEventListener('click', () => setCheck(true));
$('chkOff').addEventListener('click', () => setCheck(false));
$('hearRaw').addEventListener('click', () => setHear(false));
$('hearClean').addEventListener('click', () => setHear(true));
$('primNear').addEventListener('click', () => setPrimary('near'));
$('primAny').addEventListener('click', () => setPrimary('any'));
$('thr').addEventListener('input', e => { thr = +e.target.value; $('thrV').textContent = thr.toFixed(2); relabel(); lastEv = -1; save(); });
$('play').addEventListener('click', () => { if (current) { ensureCtx(); playFile(current.x, current.name); } });
$('stop').addEventListener('click', stop);
$('mic').addEventListener('click', () => { if (engine) startMic(); });
$('file').addEventListener('change', e => openFile(e.target.files[0]));
addEventListener('dragover', e => { e.preventDefault(); document.body.classList.add('drop'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('drop'); });
addEventListener('drop', e => { e.preventDefault(); document.body.classList.remove('drop'); openFile(e.dataTransfer.files[0]); });

// test hook: Silero probabilities for a whole file (parity with the LiveKit plugin)
window.__silTest = async url => { const x = await decode(await fetchBytes(url, 'test')); silero.reset(); return silero.process(x); };
window.__run = () => run;

// test hook: process a whole file offline in 512-sample chunks (used to check parity with the Python package)
window.__nfTest = async url => {
  const x = await decode(await fetchBytes(url, 'test')); engine.reset();
  const near = [], far = [], clean = [];
  for (let i = 0; i < x.length; i += CHUNK) { const r = await engine.process(x.subarray(i, i + CHUNK)); near.push(...r.near); far.push(...r.far); clean.push(...r.clean); }
  return { n: x.length, near, far, clean };
};

restore();
requestAnimationFrame(draw);
loadModels().then(() => { status('Ready. Pick a recording, open a file, or use the microphone.'); loadList(); })
  .catch(e => status('Could not load the model: ' + (e.message || e)));
}
