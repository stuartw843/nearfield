"""Simulated calls with frame labels for the primary-speaker VAD.

Each clip is 10 s at 16 kHz with:
  - a near talker (the primary speaker) 3 cm - 0.8 m from the mic: handset, headset, laptop,
    speaking LibriSpeech phrases and/or isolated Speech Commands words ("yes", "no", "stop", ...),
  - 0-5 far talkers 1.5 - 7 m away (colleague, TV through a loudspeaker, babble),
  - 0-2 noises (MUSAN noise / non-vocal music, RIRS point-source noises, ESC-50 events incl. coughs,
    laughs, breathing, sneezes, typing) placed at the mic or across the room,
  - device/channel effects (phone band, mu-law, AGC, EQ, clipping, dropped packets, mic self-noise).

Labels per 8 ms frame (frame t centred on sample t*128, matching Nearfield's STFT):
  near = the primary talker is speaking (from the dry signal)
  far  = a background talker is speaking and audible above the noise

Features per frame: 40 log-mel bands of the input, 40 of Nearfield's separated output (fast model,
which lags 2 frames: at step s the model sees X[s] and Y[s-2] and predicts the label of frame s-2).
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import fftconvolve, lfilter, butter, sosfilt

from nearfield.primary_vad import SR, HOP, N_FFT, Frontend, frame_db  # noqa: E402

L = 10 * SR
T = L // HOP
DATA = os.environ.get("VAD_DATA", "/workspace/data")
# V2 (fine-tune for real calls): primary talker up to 1.2 m (laptop / speakerphone), quieter, more phone-band audio,
# FSD50K dev non-speech sounds as extra negatives
V2 = os.environ.get("VAD_SIM_V2") == "1"
# V3 (model E): V2 plus real recorded speech as the primary talker (FLEURS train sentences, MSWC train words, labels
# from forced alignment), turn-shaped labels (pauses <= 250 ms are speech), real codecs, and Silero's probability per
# 512-sample window stored with every clip (the head's 81st input)
V3 = os.environ.get("VAD_SIM_V3") == "1"
V2 = V2 or V3
POOLS = os.environ.get("VAD_POOLS", os.path.join(DATA, "pools"))


class Pool:
    """Real recordings + aligned labels, memory-mapped (made by real_train_prep.py)."""

    def __init__(self, name):
        b = os.path.join(POOLS, f"pool_{name}")
        self.a = np.load(b + "_audio.npy", mmap_mode="r"); self.l = np.load(b + "_lab.npy", mmap_mode="r")
        self.i = np.load(b + "_idx.npy")

    def __len__(self):
        return len(self.i)

    def get(self, k):
        a0, a1, l0, l1 = self.i[k]
        return self.a[a0:a1].astype(np.float32) / 32767.0, np.array(self.l[l0:l1], bool)


_POOLS = {}


def pool(name):
    if name not in _POOLS:
        try:
            _POOLS[name] = Pool(name)
        except FileNotFoundError:
            _POOLS[name] = None
    return _POOLS[name]


# ----------------------------------------------------------------------------- source pools
def build_index(data=DATA):
    idx = {}
    ls = lambda pat: sorted(glob.glob(os.path.join(data, pat), recursive=True))
    idx["speech_train"] = ls("LibriSpeech/train-clean-100/**/*.flac") + ls("ls500/LibriSpeech/train-other-500/**/*.flac") + ls("ls100/LibriSpeech/train-clean-100/**/*.flac")
    idx["speech_test"] = ls("LibriSpeech/test-clean/**/*.flac")
    idx["speech_dev"] = ls("LibriSpeech/dev-clean/**/*.flac")
    sc = os.path.join(data, "sc")
    if os.path.isdir(sc):
        test = set(open(os.path.join(sc, "testing_list.txt")).read().split())
        val = set(open(os.path.join(sc, "validation_list.txt")).read().split())
        allw = [p for p in ls("sc/*/*.wav") if "_background_noise_" not in p]
        rel = lambda p: os.path.relpath(p, sc)
        idx["words_train"] = [p for p in allw if rel(p) not in test and rel(p) not in val]
        idx["words_test"] = [p for p in allw if rel(p) in test]
    else:
        idx["words_train"] = idx["words_test"] = []
    # noises: split by a stable hash so train/test never share a file
    import zlib
    h = lambda p: (zlib.crc32(os.path.basename(p).encode()) & 0xffff) / 0xffff
    music = []
    ann = os.path.join(data, "musan/music")
    for d in ls("musan/music/*/"):
        a = os.path.join(d, "ANNOTATIONS")
        if os.path.exists(a):
            for line in open(a):
                f = line.split()
                if len(f) >= 3 and f[2].upper() == "N":           # non-vocal music only: sung words are not labelled
                    music.append(os.path.join(d, f[0] + ".wav"))
    steady = ls("musan/noise/**/*.wav") + ls("RIRS_NOISES/pointsource_noises/*.wav") + ls("sc/_background_noise_/*.wav") + music
    esc = ls("ESC-50-master/audio/*.wav")
    vocal = {"coughing", "sneezing", "breathing", "laughing", "snoring", "drinking_sipping", "clapping", "keyboard_typing",
             "mouse_click", "door_wood_knock", "footsteps", "brushing_teeth", "can_opening"}
    meta = {}
    mp = os.path.join(data, "ESC-50-master/meta/esc50.csv")
    if os.path.exists(mp):
        for line in open(mp).read().split("\n")[1:]:
            f = line.split(",")
            if len(f) > 3:
                meta[f[0]] = (int(f[1]), f[3])
    idx["noise_train"] = [p for p in steady if h(p) < 0.9]
    idx["noise_test"] = [p for p in steady if h(p) >= 0.9]
    idx["event_train"] = [p for p in esc if meta.get(os.path.basename(p), (1, ""))[0] != 5]
    idx["event_test"] = [p for p in esc if meta.get(os.path.basename(p), (1, ""))[0] == 5]
    idx["desk_train"] = [p for p in idx["event_train"] if meta.get(os.path.basename(p), (0, ""))[1] in vocal]
    idx["desk_test"] = [p for p in idx["event_test"] if meta.get(os.path.basename(p), (0, ""))[1] in vocal]
    if V2:
        fn, fv = ls("fsd_dev/noise/*.wav"), ls("fsd_dev/vocal/*.wav")
        idx["event_train"] += fn + fv
        idx["desk_train"] += fv
    return idx


def load(path, start=None, n=None):
    info = sf.info(path)
    if start is not None and n is not None:
        k = int(n * info.samplerate / SR) + 64
        s = int(start * info.samplerate / SR)
        x, sr = sf.read(path, start=s, frames=k, dtype="float32", always_2d=True)
    else:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x[:, 0]
    if sr != SR:
        x = soxr.resample(x, sr, SR).astype(np.float32)
    return x


# ----------------------------------------------------------------------------- labels
def activity(x, rel_db=35.0, floor_db=-72.0, pct=95):
    """Speech activity per frame from a dry (clean) signal: energy within rel_db of the loud frames,
    short gaps (<= 80 ms) filled, blips (< 24 ms) removed, 8 ms of margin each side."""
    db = frame_db(x)
    if len(db) == 0:
        return np.zeros(0, bool)
    ref = np.percentile(db, pct)
    a = db > max(ref - rel_db, floor_db)
    a = fill_gaps(a, 10)
    a = drop_short(a, 3)
    d = a.copy()
    d[1:] |= a[:-1]
    d[:-1] |= a[1:]
    return d


def runs(a):
    a = np.concatenate([[False], a, [False]]).astype(np.int8)
    d = np.diff(a)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def fill_gaps(a, n):
    a = a.copy()
    r = runs(a)
    for (s0, e0), (s1, _) in zip(r[:-1], r[1:]):
        if s1 - e0 <= n:
            a[e0:s1] = True
    return a


def drop_short(a, n):
    a = a.copy()
    for s, e in runs(a):
        if e - s < n:
            a[s:e] = False
    return a


def rms_active_db(x, act=None):
    db = frame_db(x)
    if act is not None and act[:len(db)].any():
        n = min(len(db), len(act))
        db = db[:n][act[:n]]
    else:
        db = db[db > np.percentile(db, 50)] if len(db) else db
    p = np.mean(10 ** (db / 10)) if len(db) else 1e-12
    return 10 * np.log10(p + 1e-12)


# ----------------------------------------------------------------------------- room
def room_rirs(rng, near_d, far_n, noise_near_n, noise_far_n):
    """One room: RIRs for a near talker at distance near_d, far_n far talkers, noises near/far.
    Returns dict of lists of RIRs (each normalised so the direct path is at index 0)."""
    import pyroomacoustics as pra
    for _ in range(20):
        dims = np.array([rng.uniform(2.5, 10), rng.uniform(2.5, 8), rng.uniform(2.3, 4.0)])
        rt60 = rng.uniform(0.15, 1.0)
        try:
            e, mo = pra.inverse_sabine(rt60, dims)
        except ValueError:
            continue
        mic = np.array([rng.uniform(0.5, dims[0] - 0.5), rng.uniform(0.5, dims[1] - 0.5), rng.uniform(0.7, 1.6)])
        pos = {"near": [], "far": [], "nnear": [], "nfar": []}

        def place(dmin, dmax):
            for _ in range(200):
                d = np.exp(rng.uniform(np.log(dmin), np.log(dmax))) if dmax / dmin > 3 else rng.uniform(dmin, dmax)
                v = rng.normal(size=3); v[2] *= 0.3; v /= np.linalg.norm(v)
                p = mic + d * v
                if np.all(p > 0.2) and np.all(p < dims - 0.2):
                    return p
            return None
        ok = True
        if near_d is not None:
            p = place(near_d * 0.999, near_d * 1.001)
            ok &= p is not None; pos["near"].append(p)
        for _ in range(far_n):
            p = place(1.5, 7.0); ok &= p is not None; pos["far"].append(p)
        for _ in range(noise_near_n):
            p = place(0.1, 0.7); ok &= p is not None; pos["nnear"].append(p)
        for _ in range(noise_far_n):
            p = place(1.0, 7.0); ok &= p is not None; pos["nfar"].append(p)
        if not ok:
            continue
        r = pra.ShoeBox(dims, fs=SR, materials=pra.Material(e), max_order=min(mo, 60), air_absorption=True)
        r.add_microphone(mic)
        order = []
        for k in ["near", "far", "nnear", "nfar"]:
            for p in pos[k]:
                r.add_source(p); order.append(k)
        if not order:
            return {k: [] for k in pos}, rt60
        r.compute_rir()
        out = {k: [] for k in pos}
        for k, h in zip(order, r.rir[0]):
            h = np.asarray(h, np.float32)
            pk = int(np.argmax(np.abs(h)))
            h = h[max(0, pk - 8):][: int(SR * 1.2)]
            out[k].append(h / (np.abs(h).max() + 1e-9))
        return out, rt60
    raise RuntimeError("room placement failed")


def conv(x, h):
    return fftconvolve(x, h)[:len(x)].astype(np.float32)


# ----------------------------------------------------------------------------- tracks
class Sources:
    def __init__(self, idx, split, rng):
        self.rng = rng
        self.speech = idx["speech_test" if split == "test" else ("speech_dev" if split == "dev" else "speech_train")]
        self.words = idx["words_test" if split != "train" else "words_train"]
        self.noise = idx["noise_test" if split != "train" else "noise_train"]
        self.event = idx["event_test" if split != "train" else "event_train"]
        self.desk = idx["desk_test" if split != "train" else "desk_train"]

    def utterance(self, max_len):
        """A LibriSpeech phrase cropped at pauses. Returns (audio, dry activity per frame)."""
        rng = self.rng
        x = load(self.speech[rng.integers(len(self.speech))])
        a = activity(x)
        want = int(SR * rng.uniform(0.4, max(0.5, max_len)))
        if len(x) > want:
            quiet = np.where(~a)[0]
            s = int(rng.integers(0, len(x) - want))
            if len(quiet):                                         # start and end in a pause where possible
                s = int(quiet[np.argmin(np.abs(quiet * HOP - s))] * HOP)
                e = s + want
                qe = quiet[quiet * HOP > s + SR * 0.3]
                if len(qe):
                    e = int(qe[np.argmin(np.abs(qe * HOP - e))] * HOP)
                x = x[s:e]
            else:
                x = x[s:s + want]
        x = trim(x)
        return x

    def word(self):
        x = load(self.words[self.rng.integers(len(self.words))])
        return trim(x, rel_db=25.0, pad=0.06)

    def real_utt(self, max_len):
        """A real recorded sentence (FLEURS train) cropped at aligned pauses. Returns (audio, labels per frame)."""
        rng, p = self.rng, pool("fleurs_train")
        x, lab = p.get(int(rng.integers(len(p))))
        want = int(SR * rng.uniform(0.4, max(0.5, max_len)))
        if len(x) > want:
            off = np.flatnonzero(~lab)
            s = int(rng.integers(0, len(x) - want))
            if len(off):
                s = int(off[np.argmin(np.abs(off * HOP - s))] * HOP)
            e = s + want
            oe = off[off * HOP > s + SR * 0.3] if len(off) else off
            if len(oe):
                e = int(oe[np.argmin(np.abs(oe * HOP - e))] * HOP)
            x = x[s:e]; lab = lab[s // HOP: s // HOP + len(x) // HOP]
        return x, lab

    def real_word(self):
        """A real recorded single word (MSWC train), with 30-300 ms of its own recording around it."""
        rng, p = self.rng, pool("mswc_train")
        x, lab = p.get(int(rng.integers(len(p))))
        on = np.flatnonzero(lab)
        if len(on):
            a = max(0, on[0] - int(rng.uniform(4, 38))); b = min(len(lab), on[-1] + 1 + int(rng.uniform(4, 38)))
            x, lab = x[a * HOP:b * HOP], lab[a:b]
        return x, lab

    def noise_clip(self, n):
        rng = self.rng
        p = self.noise[rng.integers(len(self.noise))]
        info = sf.info(p)
        tot = int(info.frames * SR / info.samplerate)
        if tot > n + 10:
            x = load(p, start=int(rng.integers(0, tot - n)), n=n)
        else:
            x = load(p)
        if len(x) < 100:
            return np.zeros(n, np.float32)
        while len(x) < n:
            x = np.concatenate([x, x])
        return x[:n]

    def events(self, n, pool):
        rng = self.rng
        out = np.zeros(n, np.float32)
        for _ in range(int(rng.integers(1, 5))):
            x = trim(load(pool[rng.integers(len(pool))]), rel_db=30.0, pad=0.02)
            if len(x) < 10:
                continue
            x = x[: int(SR * rng.uniform(0.2, 3.0))]
            s = int(rng.integers(0, max(1, n - len(x))))
            seg = x[: n - s]
            out[s:s + len(seg)] += seg * 10 ** (rng.uniform(-6, 0) / 20)
        return out


def trim(x, rel_db=40.0, pad=0.1):
    a = activity(x, rel_db=rel_db) if len(x) > N_FFT else np.zeros(0, bool)
    if not a.any():
        return x
    i = np.where(a)[0]
    s = max(0, i[0] * HOP - int(pad * SR))
    e = min(len(x), (i[-1] + 1) * HOP + int(pad * SR))
    return x[s:e]


def near_track(src: Sources, rng, mode=None):
    """Turn-taking pattern of the primary speaker: phrases, isolated short words, or both."""
    if mode is None:
        mode = rng.choice(["utts", "words", "mixed"], p=[0.45, 0.25, 0.30]) if src.words else "utts"
    x = np.zeros(L, np.float32)
    lab = np.zeros(T, bool)
    t = int(SR * (rng.uniform(0, 3.0) if rng.random() < 0.8 else 0.0))
    while t < L - int(0.15 * SR):
        use_word = mode in ("words", "isolated") or (mode == "mixed" and rng.random() < 0.5)
        sl = None
        if V3 and use_word and pool("mswc_train") and rng.random() < 0.6:
            seg, sl = src.real_word()
        elif V3 and not use_word and pool("fleurs_train") and rng.random() < 0.6:
            seg, sl = src.real_utt(rng.uniform(0.6, 7.0))
        else:
            seg = src.word() if use_word else src.utterance(rng.uniform(0.6, 7.0))
        seg = seg[: L - t]
        if sl is None:
            sl = activity(seg)
        seg = seg * 10 ** (rng.uniform(-4, 4) / 20)                   # phrase-to-phrase loudness changes
        x[t:t + len(seg)] += seg
        f0 = t // HOP; sl = sl[: max(0, min(len(seg) // HOP, T - f0))]
        lab[f0:f0 + len(sl)] |= sl
        gap = rng.uniform(0.12, 0.6) if (rng.random() < 0.35 and mode != "isolated") else rng.uniform(0.8, 3.0)
        t += len(seg) + int(gap * SR)
    if V3:
        return x, fill_gaps(lab, 31)                                    # a turn's pauses <= 250 ms are speech
    return x


def far_track(src: Sources, rng):
    x = np.zeros(L, np.float32)
    t = int(SR * rng.uniform(-2.0, 6.0))
    end = int(SR * rng.uniform(4, 14))
    t = max(0, t)
    while t < min(end, L) - SR // 5:
        if V3 and pool("fleurs_train") and rng.random() < 0.3:
            seg = src.real_utt(rng.uniform(1.0, 8.0))[0]
        else:
            seg = src.word() if (src.words and rng.random() < 0.15) else src.utterance(rng.uniform(1.0, 8.0))
        seg = seg[: L - t]
        x[t:t + len(seg)] += seg * 10 ** (rng.uniform(-3, 3) / 20)
        t += len(seg) + int(SR * rng.uniform(0.1, 1.5))
    return x


def loudspeaker(x, rng):
    """TV / radio / speakerphone colouration: band-limited, a little compressed."""
    lo, hi = rng.uniform(120, 350), rng.uniform(4500, 7800)
    sos = butter(2, [lo, hi], btype="band", fs=SR, output="sos")
    y = sosfilt(sos, x).astype(np.float32)
    k = rng.uniform(1.5, 4)
    return (np.tanh(k * y / (np.abs(y).max() + 1e-9)) / k * (np.abs(y).max() + 1e-9)).astype(np.float32)


# ----------------------------------------------------------------------------- channel
CODECS = [
    ["-c:a", "libopus", "-b:a", "8k", "-f", "ogg"], ["-c:a", "libopus", "-b:a", "16k", "-f", "ogg"],
    ["-ar", "8000", "-c:a", "libgsm", "-f", "gsm"], ["-ar", "8000", "-c:a", "pcm_alaw", "-f", "wav"],
    ["-ar", "8000", "-c:a", "libopencore_amrnb", "-b:a", "12.2k", "-f", "amr"],
    ["-ar", "8000", "-c:a", "libopencore_amrnb", "-b:a", "5.9k", "-f", "amr"],
]


_CODECS_OK = None


def codec(y, rng):
    """Encode and decode with a real speech codec through ffmpeg (codecs this ffmpeg lacks are skipped)."""
    import subprocess
    global _CODECS_OK
    if _CODECS_OK is None:
        try:
            enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=30).stdout
        except Exception:
            enc = ""
        _CODECS_OK = [c for c in CODECS if c[c.index("-c:a") + 1] in enc]
    if not _CODECS_OK:
        return y
    opts = _CODECS_OK[int(rng.integers(len(_CODECS_OK)))]
    try:
        enc = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", *opts, "pipe:1"],
                             input=np.clip(y, -1, 1).astype(np.float32).tobytes(), capture_output=True, timeout=30).stdout
        dec = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"],
                             input=enc, capture_output=True, timeout=30).stdout
        z = np.frombuffer(dec, np.float32)
        if len(z) < len(y) * 0.9:
            return y
        return np.pad(z[: len(y)], (0, max(0, len(y) - len(z)))).astype(np.float32)
    except Exception:
        return y


def channel(y, rng):
    if V3 and rng.random() < 0.25:
        y = codec(y, rng)
    if rng.random() < (0.5 if V2 else 0.3):                            # phone line: 8 kHz, maybe mu-law
        y = soxr.resample(y, SR, 8000)
        if rng.random() < 0.5:
            mu = 255.0
            pk = np.abs(y).max() + 1e-9
            q = np.sign(y / pk) * np.log1p(mu * np.abs(y / pk)) / np.log1p(mu)
            q = np.round(q * 127) / 127
            y = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu * pk
        y = soxr.resample(y, 8000, SR).astype(np.float32)[:L]
        y = np.pad(y, (0, L - len(y)))
    if rng.random() < 0.3:                                             # EQ: high-pass / tilt
        fc = rng.uniform(60, 300)
        y = sosfilt(butter(2, fc, btype="high", fs=SR, output="sos"), y).astype(np.float32)
    if rng.random() < 0.15:                                            # device AGC
        g = 1.0
        target = 10 ** (rng.uniform(-30, -18) / 20)
        out = np.empty_like(y)
        for i in range(0, len(y), HOP):
            r = np.sqrt(np.mean(y[i:i + HOP] ** 2) + 1e-10)
            want = np.clip(target / r, 0.1, 30)
            g += (want - g) * (0.02 if want > g else 0.3)
            out[i:i + HOP] = y[i:i + HOP] * g
        y = out
    if rng.random() < 0.05:                                            # lost packets
        for _ in range(int(rng.integers(1, 6))):
            s = int(rng.integers(0, L - 1000))
            y[s:s + int(rng.integers(160, 960))] = 0
    if rng.random() < 0.05:
        c = np.abs(y).max() * rng.uniform(0.3, 0.8)
        y = np.clip(y, -c, c)
    return y


# ----------------------------------------------------------------------------- one clip
def make_clip(src: Sources, rng, force=None):
    """Returns mixture (L,), near (T,) bool, far (T,) bool, meta dict.
    force="words": an evaluation call where the primary speaker only says isolated one-word answers."""
    has_near = rng.random() < 0.75 or force == "words"
    nfar = rng.choice([0, 1, 2, 3, 5], p=[0.55, 0.25, 0.10, 0.05, 0.05] if V2 else [0.40, 0.33, 0.12, 0.08, 0.07])
    if force == "words":
        nfar = rng.choice([0, 1], p=[0.6, 0.4])
    if not has_near and nfar == 0 and rng.random() < 0.5:
        nfar = 1
    nnoise = rng.choice([0, 1, 2], p=[0.15, 0.6, 0.25])
    noise_near = [rng.random() < 0.3 for _ in range(nnoise)]
    desk = rng.random() < 0.35                                          # cough / laugh / typing at the mic
    near_d = float(np.exp(rng.uniform(np.log(0.03), np.log(1.2 if V2 else 0.8)))) if has_near else None
    rirs, rt60 = room_rirs(rng, near_d, nfar, sum(noise_near) + int(desk), nnoise - sum(noise_near))

    mix = np.zeros(L, np.float32)
    near_lab = np.zeros(T, bool)
    far_lab = np.zeros(T, bool)
    near_wet = None
    lvl_near = None
    if has_near:
        dry = near_track(src, rng, "isolated" if force == "words" else None)
        if V3:
            dry, near_lab = dry
        else:
            near_lab = activity(dry)[:T]
        near_wet = conv(dry, rirs["near"][0])
        lvl_near = rng.uniform(-60 if V2 and rng.random() < 0.3 else -42, -12)
        near_wet *= 10 ** ((lvl_near - rms_active_db(near_wet, near_lab)) / 20)
        mix += near_wet
    ref = lvl_near if has_near else rng.uniform(-45, -20)

    far_parts = []
    tv = False
    for k in range(nfar):
        dry = far_track(src, rng)
        act = activity(dry)[:T]
        if k == 0 and rng.random() < 0.25:
            dry = loudspeaker(dry, rng); tv = True
        wet = conv(dry, rirs["far"][k])
        rel = rng.uniform(-25, 3) if has_near else rng.uniform(-8, 3)
        if nfar >= 3:
            rel -= 3
        wet *= 10 ** ((ref + rel - rms_active_db(wet, act)) / 20)
        far_parts.append((wet, act))
        mix += wet

    noise = np.zeros(L, np.float32)
    i_nn = i_nf = 0
    for k in range(nnoise):
        n = src.noise_clip(L) if rng.random() < (0.45 if V2 else 0.7) or not src.event else src.events(L, src.event)
        if noise_near[k]:
            h = rirs["nnear"][i_nn]; i_nn += 1
        else:
            h = rirs["nfar"][i_nf]; i_nf += 1
        n = conv(n, h)
        snr = rng.uniform(-5, 30)
        n *= 10 ** ((ref - snr - rms_active_db(n)) / 20)
        noise += n
    if desk and src.desk:
        e = src.events(L, src.desk)
        e = conv(e, rirs["nnear"][-1])
        e *= 10 ** ((ref + rng.uniform(-15, 5) - rms_active_db(e)) / 20)
        noise += e
    selfnoise = rng.normal(size=L).astype(np.float32) * 10 ** (rng.uniform(-88, -62) / 20)
    if rng.random() < 0.5:
        selfnoise = lfilter([1.0], [1.0, -0.95], selfnoise).astype(np.float32) * 0.3
    noise += selfnoise
    mix += noise

    # far speech counts only where it is audible over the noise and not drowned by the near talker's own level by >30 dB
    ndb = frame_db(noise)[:T]
    for wet, act in far_parts:
        fdb = frame_db(wet)[:T]
        far_lab |= act & (fdb > ndb - 3) & (fdb > -70)

    mix = channel(mix, rng)
    pk = np.abs(mix).max()
    if pk > 0.99:
        mix *= 0.99 / pk
    meta = dict(near=bool(has_near), near_d=near_d, nfar=int(nfar), tv=tv, nnoise=int(nnoise), desk=bool(desk),
                rt60=float(rt60), lvl_near=lvl_near)
    return mix.astype(np.float32), near_lab, far_lab, meta


# ----------------------------------------------------------------------------- worker
_FE = None
_SIL = None


def _init():
    global _FE
    _FE = Frontend()


def work(args):
    seed, split, idx, keep_audio, force = args
    rng = np.random.default_rng(seed)
    random.seed(seed)
    src = Sources(idx, split, rng)
    for _ in range(5):
        try:
            mix, near, far, meta = make_clip(src, rng, force)
            break
        except Exception as e:                                          # bad file or placement: try again
            err = e
    else:
        raise err
    out = dict(mix=mix, near=near.astype(np.uint8), far=far.astype(np.uint8), meta=json.dumps(meta))
    if keep_audio:
        out["audio"] = (mix * 32767).astype(np.int16)
    if V3:                                                              # Silero per 512-sample window (model E input)
        global _SIL
        if _SIL is None:
            from nearfield.primary_vad import Silero
            _SIL = Silero()
        _SIL.reset()
        out["sil"] = _SIL.process(mix).astype(np.float16)
    if _FE is not None:                                                 # CPU features in the worker
        out["feats"] = _FE.offline(out.pop("mix")).astype(np.float16)
    return out


def gpu_frontends(n):
    """Nearfield on CUDA (onnxruntime-gpu), one session per feature thread."""
    import onnxruntime as ort
    from nearfield.weights import model_path
    return [Frontend(session=ort.InferenceSession(model_path("fast"), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]))
            for _ in range(n)]


def main():
    import argparse
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--shard", type=int, default=500)
    ap.add_argument("--out", default="/workspace/feats")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--audio", action="store_true")
    ap.add_argument("--force", default=None)
    ap.add_argument("--gpu", type=int, default=0, help="feature threads on the GPU (0 = features on CPU workers)")
    a = ap.parse_args()
    idx = build_index()
    print({k: len(v) for k, v in idx.items()}, flush=True)
    os.makedirs(a.out, exist_ok=True)
    seeds = [(a.seed0 + i, a.split, idx, a.audio, a.force) for i in range(a.n)]
    from concurrent.futures import ThreadPoolExecutor
    import queue, threading
    fes = gpu_frontends(a.gpu) if a.gpu else None
    if fes:
        free = queue.Queue()
        for f in fes:
            free.put(f)

        def feat(r):
            fe = free.get()
            try:
                r["feats"] = fe.offline(r.pop("mix")).astype(np.float16)
            finally:
                free.put(fe)
            return r
        tp = ThreadPoolExecutor(a.gpu)
    with Pool(a.workers, initializer=None if fes else _init) as pool:
        buf = []
        sh = 0
        it = pool.imap(work, seeds, chunksize=4)
        if fes:
            def bounded(src, k=64):
                from collections import deque
                q = deque()
                for r in src:
                    q.append(tp.submit(feat, r))
                    if len(q) >= k:
                        yield q.popleft().result()
                while q:
                    yield q.popleft().result()
            it = bounded(it)
        for i, r in enumerate(it):
            buf.append(r)
            if len(buf) == a.shard or i == a.n - 1:
                d = {k: np.stack([b[k] for b in buf]) for k in buf[0] if k != "meta"}
                d["meta"] = np.array([b["meta"] for b in buf])
                np.savez(os.path.join(a.out, f"{a.split}{'_' + a.force if a.force else ''}_{a.seed0}_{sh:04d}.npz"), **d)
                print(f"shard {sh} done ({i + 1}/{a.n})", flush=True)
                buf = []
                sh += 1


if __name__ == "__main__":
    main()
