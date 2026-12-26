"""Primary-speaker voice activity detection on top of Nearfield.

For every 8 ms frame the detector says how likely it is that

    near  - the primary speaker (the voice close to the mic: handset, headset, laptop) is talking,
    far   - someone else is talking in the background (a colleague across the room, a TV, babble),

and so whether the frame is near-field speech, far-field speech or non-speech.

How: the Nearfield separation network (fast model) runs on the call; a small causal recurrent head reads
40 log-mel bands of the input and 40 of Nearfield's separated output and writes the two probabilities.
Decisions for a frame are ready 32 ms after the frame's centre has been heard (Nearfield looks 2 frames
ahead; the head itself looks at nothing in the future), the same as Silero's 32 ms window.

    >>> vad = PrimaryVAD()
    >>> p = vad(chunk_512_float32)          # Silero-style: probability the primary speaker is talking
    >>> vad.last_near, vad.last_far          # per-frame probabilities of the last call
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .core import HOP, N_BINS, N_FFT, SR

N_MELS = 40
LOOK = 2                                                   # Nearfield "fast" look-ahead in frames
HEAD_FILE = "primary-vad-v2.onnx"
THRESHOLD = 0.5                                            # default activation threshold (Silero's); 0.6 = fewer false starts, more missed one-word replies
_WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


def mel_matrix(n_mels: int = N_MELS, fmin: float = 60.0, fmax: float = 8000.0) -> np.ndarray:
    """HTK-style triangular mel filterbank, (n_mels, 257)."""
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    pts = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    f = np.arange(N_BINS) * SR / N_FFT
    m = np.zeros((n_mels, N_BINS), np.float32)
    for i in range(n_mels):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        m[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
    return m


MEL = mel_matrix()


def logmel(Z: np.ndarray) -> np.ndarray:
    """(T, 257) complex spectrum -> (T, 40) log-mel power."""
    p = Z.real ** 2 + Z.imag ** 2
    return np.log(p @ MEL.T + 1e-6).astype(np.float32)


def stft(x: np.ndarray) -> np.ndarray:
    """Frames centred on samples 0, 128, 256, ... (half a window of zeros in front, as Nearfield does)."""
    x = np.concatenate([np.zeros(N_FFT // 2, np.float32), np.asarray(x, np.float32), np.zeros(N_FFT // 2, np.float32)])
    n = len(x) // HOP - (N_FFT // HOP) + 1
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.fft.rfft(x[idx] * _WIN, axis=1).astype(np.complex64)


def frame_db(x: np.ndarray) -> np.ndarray:
    """Energy (dBFS of the mean square) of the frame centred on each multiple of 128 samples."""
    x = np.concatenate([np.zeros(N_FFT // 2, np.float32), np.asarray(x, np.float32), np.zeros(N_FFT // 2, np.float32)])
    n = len(x) // HOP - (N_FFT // HOP) + 1
    if n <= 0:
        return np.zeros(0)
    c = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    s = np.arange(n) * HOP
    e = (c[s + N_FFT] - c[s]) / N_FFT
    return 10 * np.log10(e + 1e-12)


def spec_db(Z: np.ndarray) -> np.ndarray:
    """(T, 257) spectrum of Hann-windowed 512-sample frames -> frame level in dBFS (mean square of the frame)."""
    p = (Z.real.astype(np.float64) ** 2 + Z.imag.astype(np.float64) ** 2).sum(-1)
    return 10 * np.log10(p / (N_FFT * N_FFT * 0.375) * 2 + 1e-12)


class LevelGate:
    """Scales the near-speech probability down for frames far quieter than the caller.

    The head judges by spectral shape, not loudness, so a faint low-frequency sound (breath, mic handling, rumble,
    30-60 dB below the caller's voice) can look like close-talk speech. The caller's speech level is tracked from frames
    the gated model calls near; a frame passes if its level (max over the last 100 ms) reaches
    max(floor_db, caller_level - rel_db), and fades to zero over `ramp_db` below that.
    """

    def __init__(self, floor_db: float = -55.0, rel_db: float = 30.0, ramp_db: float = 6.0, hold: int = 12,
                 decay_db: float = 0.01):
        self.floor_db, self.rel_db, self.ramp_db, self.hold, self.decay_db = floor_db, rel_db, ramp_db, hold, decay_db
        self.reset()

    def reset(self) -> None:
        self.ref: float | None = None
        self._hist = np.full(self.hold + 1, -120.0)
        self._i = 0

    def __call__(self, db: np.ndarray, near: np.ndarray) -> np.ndarray:
        out = np.asarray(near, np.float32).copy()
        for k in range(len(out)):
            self._hist[self._i % len(self._hist)] = db[k]; self._i += 1
            lv = self._hist.max()
            g = self.floor_db if self.ref is None else max(self.floor_db, self.ref - self.rel_db)
            out[k] *= float(np.clip((lv - g) / self.ramp_db + 1.0, 0.0, 1.0))
            if out[k] >= 0.5:
                self.ref = db[k] if self.ref is None else max(float(db[k]), self.ref - self.decay_db)
        return out


def _session(path: str, threads: int = 1):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.inter_op_num_threads = 1
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


class Frontend:
    """STFT + Nearfield separation + log-mel features.

    offline(x)  -> (T, 80) features aligned on content frames: [logmel(input), logmel(separated)].
    step(chunk) -> features for the frames completed by this chunk, in streaming order: row s holds
                   logmel(input frame s-2) and logmel(separated frame s-2), i.e. both lag 2 frames
                   (the separated frame is only ready then).
    """

    def __init__(self, model_path: str | None = None, threads: int = 1, session=None):
        from .weights import model_path as _mp
        self._sess = session or _session(model_path or _mp("fast"), threads)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((4, 64, 128), np.float32)
        self._buf = np.zeros(N_FFT // 2, np.float32)
        self._hist: list[np.ndarray] = []
        self._xm_hist: list[np.ndarray] = []
        self._db_hist: list[float] = []
        self.last_db = np.zeros(0)

    @staticmethod
    def _ri(Z):
        return np.stack([Z.real, Z.imag], -1).astype(np.float32)

    def offline(self, x: np.ndarray) -> np.ndarray:
        X = stft(x)[: len(x) // HOP]                      # frames centred on 0, 128, ..., one per hop
        T = len(X)
        Z = np.zeros((LOOK, N_BINS), np.complex64)
        xin = np.concatenate([X, Z])
        xd = np.concatenate([Z, X])
        state = np.zeros((4, 64, 128), np.float32)
        ys = []
        for i in range(0, T + LOOK, 1250):               # 10 s per call keeps memory flat
            y, state = self._sess.run(None, {"x": self._ri(xin[i:i + 1250]), "xd": self._ri(xd[i:i + 1250]), "state": state})
            ys.append(y)
        y = np.concatenate(ys)
        Y = (y[..., 0] + 1j * y[..., 1])[LOOK:LOOK + T]
        return np.concatenate([logmel(X), logmel(Y)], axis=1)

    def step(self, audio: np.ndarray) -> np.ndarray:
        self._buf = np.concatenate([self._buf, np.asarray(audio, np.float32)])
        n = (len(self._buf) - N_FFT) // HOP + 1 if len(self._buf) >= N_FFT else 0
        if n <= 0:
            return np.zeros((0, 2 * N_MELS), np.float32)
        idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
        X = np.fft.rfft(self._buf[idx] * _WIN, axis=1).astype(np.complex64)
        self._buf = self._buf[n * HOP:]
        Xd = np.zeros_like(X)
        for t in range(n):
            self._hist.append(X[t])
            if len(self._hist) > LOOK:
                Xd[t] = self._hist.pop(0)
        y, self._state = self._sess.run(None, {"x": self._ri(X), "xd": self._ri(Xd), "state": self._state})
        Y = y[..., 0] + 1j * y[..., 1]
        xm, ym, dbs = logmel(X), logmel(Y), spec_db(X)
        out, lv = [], []
        for t in range(n):
            self._xm_hist.append(xm[t]); self._db_hist.append(dbs[t])
            if len(self._xm_hist) > LOOK:
                out.append(np.concatenate([self._xm_hist.pop(0), ym[t]])); lv.append(self._db_hist.pop(0))
        self.last_db = np.array(lv)
        return np.stack(out) if out else np.zeros((0, 2 * N_MELS), np.float32)


SILERO_FILE = "silero_vad.onnx"


class Silero:
    """Silero VAD (MIT licence, the model file LiveKit's Silero plugin ships): one speech probability per 512-sample
    window, any chunk size in. Model E reads it as an input: frame t (8 ms, centred on sample 128 t) gets the window
    t // 4, which is always complete by the time frame t's Nearfield features are, so nothing waits on it."""

    WIN = 512

    def __init__(self, session=None, threads: int = 1):
        self._s = session or _session(str(Path(__file__).with_name(SILERO_FILE)), threads)
        self._sr = np.array(SR, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), np.float32)
        self._ctx = np.zeros(64, np.float32)
        self._buf = np.zeros(0, np.float32)

    def process(self, audio: np.ndarray) -> np.ndarray:
        self._buf = np.concatenate([self._buf, np.asarray(audio, np.float32)])
        out = []
        while len(self._buf) >= self.WIN:
            x = np.concatenate([self._ctx, self._buf[: self.WIN]])[None]
            p, self._state = self._s.run(None, {"input": x, "state": self._state, "sr": self._sr})
            out.append(float(p[0, 0])); self._ctx = x[0, -64:]; self._buf = self._buf[self.WIN:]
        return np.array(out, np.float32)

    @staticmethod
    def frames(win_probs: np.ndarray, n_frames: int) -> np.ndarray:
        """Window probabilities -> the per-frame input of a model-E head (frame t gets window t // 4)."""
        w = np.asarray(win_probs, np.float32)
        idx = np.minimum(np.arange(n_frames) // 4, max(len(w) - 1, 0))
        return w[idx] if len(w) else np.zeros(n_frames, np.float32)


def head_path() -> str:
    return os.environ.get("NEARFIELD_VAD_MODEL") or str(Path(__file__).with_name(HEAD_FILE))


class PrimaryVAD:
    """Streaming primary-speaker VAD at 16 kHz.

    >>> vad = PrimaryVAD()
    >>> p = vad(chunk)              # any chunk size (Silero uses 512): probability the primary speaker is talking
    >>> near, far = vad.process(x)  # per-frame probabilities (8 ms frames) for the frames completed by x

    primary: "near" (default) scores only the voice close to the mic; "any" scores any speech, near or far.
    gate: optional level gate on near speech (True = LevelGate() defaults, False/None = off (default), or a LevelGate).
        Off by default: on real recordings an absolute level floor also removes genuinely quiet callers
        (FLEURS read speech: F1 0.886 -> 0.655 with the -55 dB floor) for little gain on real noise.
    Pass sessions=(nearfield_session, head_session[, silero_session]) to share loaded models between many streams.
    A head with 81 inputs (model E) also reads Silero's probability; Silero then runs inside this class.
    """

    LABELS = ("non-speech", "near", "far")

    def __init__(self, primary: str = "near", threads: int = 1, sessions=None, head_model: str | None = None,
                 gate: "LevelGate | bool | None" = False):
        if primary not in ("near", "any"):
            raise ValueError("primary must be 'near' or 'any'")
        self.primary = primary
        nf, hd = sessions[:2] if sessions is not None else (None, None)
        self._fe = Frontend(threads=threads, session=nf)
        self._head = hd or _session(head_model or head_path(), threads)
        shp = {i.name: i.shape for i in self._head.get_inputs()}
        self._shapes = {k: [d if isinstance(d, int) else 1 for d in v] for k, v in shp.items() if k != "feats"}
        self.uses_silero = shp["feats"][-1] == 2 * N_MELS + 1
        sil = sessions[2] if sessions is not None and len(sessions) > 2 else None
        self._sil = Silero(session=sil, threads=threads) if self.uses_silero else None
        self._gate = LevelGate() if gate is True else (gate or None)
        self.reset()

    @staticmethod
    def load_sessions(threads: int = 1, head_model: str | None = None):
        from .weights import model_path as _mp
        hd = _session(head_model or head_path(), threads)
        if hd.get_inputs()[0].shape[-1] == 2 * N_MELS + 1:
            return _session(_mp("fast"), threads), hd, _session(str(Path(__file__).with_name(SILERO_FILE)), threads)
        return _session(_mp("fast"), threads), hd

    def reset(self) -> None:
        self._fe.reset()
        self._st = {k: np.zeros(v, np.float32) for k, v in self._shapes.items()}
        self.last_near = np.zeros(0, np.float32)
        self.last_far = np.zeros(0, np.float32)
        self._p = 0.0
        self._t = 0                                         # frames output so far
        self._silw = np.zeros(0, np.float32); self._silw0 = 0  # Silero windows kept, index of the first one
        if self._sil is not None:
            self._sil.reset()
        if self._gate is not None:
            self._gate.reset()

    def process(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f = self._fe.step(audio)
        if self._sil is not None:
            self._silw = np.concatenate([self._silw, self._sil.process(audio)])
            if len(f):
                k = (self._t + np.arange(len(f))) // 4 - self._silw0
                k = np.clip(k, 0, len(self._silw) - 1)
                f = np.concatenate([f, self._silw[k][:, None]], 1)
                drop = max(0, (self._t + len(f)) // 4 - self._silw0 - 1)
                self._silw = self._silw[drop:]; self._silw0 += drop
            self.last_silero = self._silw[-1] if len(self._silw) else 0.0
        self._t += len(f)
        if len(f) == 0:
            self.last_near = self.last_far = np.zeros(0, np.float32)
            return self.last_near, self.last_far
        out = self._head.run(None, {"feats": f[None].astype(np.float32), **self._st})
        p = out[0][0]
        self._st = dict(zip(self._st.keys(), out[1:]))
        near = p[:, 0].copy()
        if self._gate is not None:
            near = self._gate(self._fe.last_db, near)
        self.last_near, self.last_far = near, p[:, 1].copy()
        return self.last_near, self.last_far

    def __call__(self, audio: np.ndarray) -> float:
        near, far = self.process(audio)
        if len(near):
            p = near if self.primary == "near" else np.maximum(near, far)
            self._p = float(p.mean())
        return self._p

    @staticmethod
    def labels(near: np.ndarray, far: np.ndarray, threshold: float = THRESHOLD) -> np.ndarray:
        """0 = non-speech, 1 = near-field speech (wins when both), 2 = far-field speech."""
        return np.where(near >= threshold, 1, np.where(far >= threshold, 2, 0)).astype(np.int8)


def classify(audio: np.ndarray, sample_rate: int = SR) -> dict:
    """A whole recording: per-frame near / far probabilities, labels and near-speech segments (seconds)."""
    import soxr
    x = np.asarray(audio, np.float32)
    if sample_rate != SR:
        x = soxr.resample(x, sample_rate, SR).astype(np.float32)
    v = PrimaryVAD()
    near, far = [], []
    for i in range(0, len(x), SR):
        a, b = v.process(x[i:i + SR]); near.append(a); far.append(b)
    a, b = v.process(np.zeros(N_FFT + LOOK * HOP, np.float32)); near.append(a); far.append(b)
    near = np.concatenate(near)[: len(x) // HOP]; far = np.concatenate(far)[: len(x) // HOP]
    lab = PrimaryVAD.labels(near, far)
    segs, s = [], None
    for t, l in enumerate(np.append(lab, 0)):
        if l == 1 and s is None:
            s = t
        elif l != 1 and s is not None:
            segs.append((s * HOP / SR, t * HOP / SR)); s = None
    return dict(near=near, far=far, labels=lab, frame_s=HOP / SR, near_segments=segs)
