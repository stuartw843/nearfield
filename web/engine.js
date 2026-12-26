// Nearfield primary-speaker VAD + voice isolation, streaming, in the browser (onnxruntime-web).
// A line-for-line port of src/nearfield/core.py (Nearfield, post "default") and src/nearfield/primary_vad.py.
// One Nearfield model call per chunk gives both the VAD features and the cleaned audio.
(function (g) {
  const SR = 16000, HOP = 128, N = 512, NB = 257, LOOK = 2, NM = 40;

  // ---- FFT (radix-2, size 512) ----
  const LOG = 9, rev = new Uint16Array(N), cs = new Float64Array(N / 2), sn = new Float64Array(N / 2);
  for (let i = 0; i < N; i++) { let r = 0; for (let b = 0; b < LOG; b++) r |= ((i >> b) & 1) << (LOG - 1 - b); rev[i] = r; }
  for (let i = 0; i < N / 2; i++) { cs[i] = Math.cos(2 * Math.PI * i / N); sn[i] = Math.sin(2 * Math.PI * i / N); }
  function fft(re, im, inv) {
    for (let i = 0; i < N; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let size = 2; size <= N; size <<= 1) {
      const half = size >> 1, step = N / size;
      for (let s = 0; s < N; s += size) for (let k = 0; k < half; k++) {
        const c = cs[k * step], w = inv ? sn[k * step] : -sn[k * step];
        const a = s + k, b = a + half, tr = re[b] * c - im[b] * w, ti = re[b] * w + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
  const WIN = new Float64Array(N);
  for (let i = 0; i < N; i++) WIN[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N);
  const fre = new Float64Array(N), fim = new Float64Array(N);
  function rfft(x, off, outRe, outIm) {            // windowed frame x[off..off+512) -> 257 bins
    for (let i = 0; i < N; i++) { fre[i] = x[off + i] * WIN[i]; fim[i] = 0; }
    fft(fre, fim, false);
    for (let k = 0; k < NB; k++) { outRe[k] = fre[k]; outIm[k] = fim[k]; }
  }
  function irfft(re, im, out) {                     // numpy.fft.irfft(Y, 512)
    fre[0] = re[0]; fim[0] = 0; fre[N / 2] = re[N / 2]; fim[N / 2] = 0;
    for (let k = 1; k < N / 2; k++) { fre[k] = re[k]; fim[k] = im[k]; fre[N - k] = re[k]; fim[N - k] = -im[k]; }
    fft(fre, fim, true);
    for (let i = 0; i < N; i++) out[i] = fre[i] / N;
  }

  // ---- log-mel (HTK, 60-8000 Hz, 40 bands) ----
  const MEL = (() => {
    const hz2mel = f => 2595 * Math.log10(1 + f / 700), mel2hz = m => 700 * (10 ** (m / 2595) - 1);
    const lo = hz2mel(60), hi = hz2mel(8000), pts = [];
    for (let i = 0; i < NM + 2; i++) pts.push(mel2hz(lo + (hi - lo) * i / (NM + 1)));
    const m = [];
    for (let i = 0; i < NM; i++) {
      const row = new Float32Array(NB), a = pts[i], c = pts[i + 1], b = pts[i + 2];
      for (let k = 0; k < NB; k++) { const f = k * SR / N; row[k] = Math.max(0, Math.min((f - a) / (c - a), (b - f) / (b - c))); }
      m.push(row);
    }
    return m;
  })();
  function logmel(re, im, out, off) {
    for (let i = 0; i < NM; i++) {
      const w = MEL[i]; let s = 0;
      for (let k = 0; k < NB; k++) if (w[k]) s += w[k] * (re[k] * re[k] + im[k] * im[k]);
      out[off + i] = Math.log(s + 1e-6);
    }
  }

  // ---- Nearfield post-processing, Post() defaults: level -18 dB, blips, pause 18 dB, tilt -5 dB ----
  class Post {
    constructor() {
      this.tilt = new Float64Array(NB);
      for (let k = 0; k < NB; k++) { const f = k * SR / N; this.tilt[k] = 10 ** (-5 * Math.min(1, Math.max(0, (f - 3000) / 2000)) / 20); }
      this.gp = new Float64Array(NB); this.g = new Float64Array(NB);
      this.top = -60; this.gate = 1; this.hold = 0; this.lvl = -26; this.gain = 1;
      this.up = 1 - Math.exp(-8 / 150); this.dn = 1 - Math.exp(-8 / 3000); this.rel = Math.exp(-8 / 80);
    }
    spec(yr, yi, xr, xi) {                          // in place on yr/yi
      const g = this.g, gp = this.gp, L = NB - 1;
      for (let k = 0; k < NB; k++) g[k] = Math.min(2, Math.hypot(yr[k], yi[k]) / (Math.hypot(xr[k], xi[k]) + 1e-9));
      let e = 0;
      for (let k = 0; k < NB; k++) {
        const ref = Math.max(gp[k ? k - 1 : 0], gp[k], gp[k < L ? k + 1 : L], g[k ? k - 1 : 0], g[k < L ? k + 1 : L]) * 1.5 + 0.03;
        let s = this.tilt[k];
        if (g[k] > ref) s = s * ref / Math.max(g[k], 1e-9);
        yr[k] *= s; yi[k] *= s; e += yr[k] * yr[k] + yi[k] * yi[k];
      }
      this.gp = g; this.g = gp;
      const db = 10 * Math.log10(e / (N * N * 0.375) * 2 + 1e-12);
      this.top = db > this.top ? db : this.top - 0.004;
      const thr = Math.max(-70, this.top - 32);
      let want = 1;
      if (db >= thr) this.hold = 12; else if (this.hold > 0) this.hold--; else want = 10 ** (Math.max(-18, db - thr) / 20);
      this.gate = want >= this.gate ? want : this.gate * this.rel + want * (1 - this.rel);
      if (this.gate < 1) for (let k = 0; k < NB; k++) { yr[k] *= this.gate; yi[k] *= this.gate; }
    }
    time(y) {
      if (!y.length) return y;
      let m = 0; for (const v of y) m += v * v;
      const db = 10 * Math.log10(m / y.length + 1e-12);
      if (db > Math.max(-55, this.lvl - 25)) this.lvl += (db > this.lvl ? this.up : this.dn) * (db - this.lvl);
      const want = 10 ** (Math.min(18, Math.max(-12, -18 - this.lvl)) / 20), g1 = this.gain + (want - this.gain) * 0.08;
      const out = new Float32Array(y.length);
      for (let i = 0; i < y.length; i++) {
        let v = y[i] * (this.gain + (g1 - this.gain) * i / y.length);
        const a = Math.abs(v);
        if (a > 0.5) v = Math.sign(v) * (0.5 + 0.45 * Math.tanh((a - 0.5) / 0.45));
        out[i] = v;
      }
      this.gain = g1;
      return out;
    }
  }

  // ---- the streaming engine ----
  class Engine {
    constructor(ort, nfSession, headSession) { this.ort = ort; this.nf = nfSession; this.hd = headSession; this.reset(); }
    reset() {
      this.state = new Float32Array(4 * 64 * 128);
      this.s1 = new Float32Array(80 * 2); this.s2 = new Float32Array(128 * 4); this.h = new Float32Array(2 * 128);
      this.buf = new Float32Array(N / 2);
      this.hist = []; this.xmHist = [];
      this.post = new Post(); this.ola = new Float64Array(N); this.skip = N / 2; this.frames = 0;
    }
    // audio: Float32Array at 16 kHz. Returns {near, far, clean}: per-frame probabilities (8 ms, content-aligned, in order)
    // and the cleaned samples that are ready (output sample i is the cleaned input sample i).
    async process(audio) {
      const T = this.ort.Tensor;
      const b = new Float32Array(this.buf.length + audio.length); b.set(this.buf); b.set(audio, this.buf.length); this.buf = b;
      const n = b.length >= N ? Math.floor((b.length - N) / HOP) + 1 : 0;
      if (!n) return { near: new Float32Array(0), far: new Float32Array(0), clean: new Float32Array(0) };
      const X = [], Xd = [], x = new Float32Array(n * NB * 2), xd = new Float32Array(n * NB * 2);
      for (let t = 0; t < n; t++) {
        const re = new Float64Array(NB), im = new Float64Array(NB);
        rfft(b, t * HOP, re, im);
        X.push([re, im]);
        this.hist.push([re, im]);
        Xd.push(this.hist.length > LOOK ? this.hist.shift() : [new Float64Array(NB), new Float64Array(NB)]);
        for (let k = 0; k < NB; k++) {
          const o = (t * NB + k) * 2;
          x[o] = re[k]; x[o + 1] = im[k]; xd[o] = Xd[t][0][k]; xd[o + 1] = Xd[t][1][k];
        }
      }
      this.buf = b.slice(n * HOP);
      const r = await this.nf.run({ x: new T('float32', x, [n, NB, 2]), xd: new T('float32', xd, [n, NB, 2]), state: new T('float32', this.state, [4, 64, 128]) });
      const y = r.y.data; this.state = r.new_state.data;

      // features: row = [logmel(input frame s-2), logmel(separated frame s-2)]
      const rows = [];
      const xm = new Float32Array(NM), yre = new Float64Array(NB), yim = new Float64Array(NB);
      const Y = [];
      for (let t = 0; t < n; t++) {
        const re = new Float64Array(NB), im = new Float64Array(NB);
        for (let k = 0; k < NB; k++) { re[k] = y[(t * NB + k) * 2]; im[k] = y[(t * NB + k) * 2 + 1]; }
        Y.push([re, im]);
        const xmt = new Float32Array(NM); logmel(X[t][0], X[t][1], xmt, 0);
        this.xmHist.push(xmt);
        if (this.xmHist.length > LOOK) {
          const row = new Float32Array(2 * NM); row.set(this.xmHist.shift(), 0); logmel(re, im, row, NM); rows.push(row);
        }
      }
      let near = new Float32Array(0), far = new Float32Array(0);
      if (rows.length) {
        const f = new Float32Array(rows.length * 2 * NM); rows.forEach((rw, i) => f.set(rw, i * 2 * NM));
        const o = await this.hd.run({
          feats: new T('float32', f, [1, rows.length, 2 * NM]), s1: new T('float32', this.s1, [1, 80, 2]),
          s2: new T('float32', this.s2, [1, 128, 4]), h: new T('float32', this.h, [2, 1, 128]),
        });
        const p = o.probs.data; this.s1 = o.s1_out.data; this.s2 = o.s2_out.data; this.h = o.h_out.data;
        near = new Float32Array(rows.length); far = new Float32Array(rows.length);
        for (let i = 0; i < rows.length; i++) { near[i] = p[2 * i]; far[i] = p[2 * i + 1]; }
      }

      // cleaned audio: post-process, overlap-add
      const outs = [], frame = new Float64Array(N);
      for (let t = 0; t < n; t++) {
        this.frames++;
        if (this.frames <= LOOK) continue;
        yre.set(Y[t][0]); yim.set(Y[t][1]);
        this.post.spec(yre, yim, Xd[t][0], Xd[t][1]);
        irfft(yre, yim, frame);
        for (let i = 0; i < N; i++) this.ola[i] += frame[i] * WIN[i];
        let hop = new Float32Array(HOP);
        for (let i = 0; i < HOP; i++) hop[i] = this.ola[i] / 1.5;
        this.ola.copyWithin(0, HOP); this.ola.fill(0, N - HOP);
        if (this.skip) { const d = Math.min(this.skip, HOP); hop = hop.slice(d); this.skip -= d; }
        outs.push(this.post.time(hop));
      }
      const len = outs.reduce((a, o) => a + o.length, 0), clean = new Float32Array(len);
      let off = 0; for (const o of outs) { clean.set(o, off); off += o.length; }
      return { near, far, clean };
    }
  }

  // ---- Silero VAD (the LiveKit plugin's model), one probability per 512-sample window, 64 samples of context ----
  class Silero {
    constructor(ort, session) { this.ort = ort; this.s = session; this.reset(); }
    reset() { this.state = new Float32Array(2 * 128); this.ctx = new Float32Array(64); this.buf = new Float32Array(0); }
    async process(audio) {
      const T = this.ort.Tensor, out = [];
      const b = new Float32Array(this.buf.length + audio.length); b.set(this.buf); b.set(audio, this.buf.length);
      let o = 0;
      for (; o + 512 <= b.length; o += 512) {
        const inp = new Float32Array(576); inp.set(this.ctx); inp.set(b.subarray(o, o + 512), 64);
        const r = await this.s.run({ input: new T('float32', inp, [1, 576]), state: new T('float32', this.state, [2, 1, 128]),
                                     sr: new T('int64', BigInt64Array.from([16000n]), []) });
        out.push(r.output.data[0]); this.state = r.stateN.data; this.ctx = inp.slice(512);
      }
      this.buf = b.slice(o);
      return out;
    }
  }

  // ---- LiveKit's Silero VADStream event logic (same defaults the nearfield.livekit plugin uses) ----
  class EventLogic {
    constructor(o = {}) { this.o = Object.assign({ act: 0.5, minSpeech: 0.05, minSilence: 0.55 }, o); this.reset(); }
    reset() { this.f = -1; this.speaking = false; this.sp = 0; this.si = 0; }
    // p: raw probability of one 32 ms window. Returns 'start', 'end' or null; this.speaking is the state after it.
    step(p, dur = 0.032) {
      const o = this.o, deact = Math.max(o.act - 0.15, 0.01);
      this.f = this.f < 0 ? p : 0.35 * this.f + 0.65 * p;
      const q = this.f;
      if (q >= o.act || (this.speaking && q > deact)) {
        this.sp += dur; this.si = 0;
        if (!this.speaking && this.sp >= o.minSpeech) { this.speaking = true; return 'start'; }
      } else {
        this.si += dur; this.sp = 0;
        if (this.speaking && this.si >= o.minSilence) { this.speaking = false; return 'end'; }
      }
      return null;
    }
  }

  g.Nearfield = { Engine, EventLogic, Silero, SR, HOP };
})(window);
