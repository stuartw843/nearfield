"""Real-audio test sets with no background speech, from corpora never used in training.

  minds14   PolyAI/minds14 en-US/en-GB/en-AU: real phone calls to a banking voice assistant (8 kHz telephony)
  fleurs    google/fleurs en_us test: real read sentences recorded on people's own devices
  words     MLCommons/ml_spoken_words en test (real Common Voice words: yes, no, okay, ...) + free-spoken-digit test
  noise     FSD50K eval: real non-speech sounds (typing, kitchen, street, music without singing, ...)
  vocal     FSD50K eval: real non-speech mouth sounds (cough, sneeze, breathing, laughter, ...)

Speech labels come from forced alignment of the transcript (MMS-300m CTC forced aligner): a frame is speech if it lies
within 40 ms of an aligned word; pauses under 250 ms are filled. Each speech item gets 1-1.5 s of the recording's own
room tone in front and 2 s after (its quietest 100 ms, tiled with cross-fades), so the end of turn can be scored.

    python real_prep.py --raw real/raw --aligner real/aligner --out real/sets
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import re
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import soxr

from nearfield.primary_vad import SR, HOP, Frontend

FR = HOP / SR                                     # 8 ms label frames
WORDS = {"yes", "no", "yeah", "okay", "sure", "right", "hello", "hi", "hey", "thanks", "stop", "nope", "yep", "correct",
         "maybe", "please", "fine", "great", "good", "bye", "wait", "sorry", "cancel", "help", "nothing", "done", "agent"}
NO_VOICE = {"Speech", "Human_voice", "Male_speech_and_man_speaking", "Female_speech_and_woman_speaking",
            "Child_speech_and_kid_speaking", "Conversation", "Speech_synthesizer", "Singing", "Male_singing", "Female_singing",
            "Chant", "Yell", "Shout", "Screaming", "Whispering", "Chatter", "Crowd", "Cheering", "Child_singing",
            "Children_shouting", "Giggle", "Television", "Radio"}
VOCAL = {"Cough", "Sneeze", "Breathing", "Laughter", "Sigh", "Burping_and_eructation", "Hiccup", "Gasp",
         "Chewing_and_mastication", "Respiratory_sounds", "Gurgling", "Sniff"}
NOISE = {"Typing", "Computer_keyboard", "Mechanical_fan", "Water_tap_and_faucet", "Dishes_and_pots_and_pans",
         "Cutlery_and_silverware", "Door", "Knock", "Drawer_open_or_close", "Traffic_noise_and_roadway_noise", "Car",
         "Bus", "Train", "Rain", "Wind", "Dog", "Bark", "Meow", "Bird", "Ringtone", "Telephone", "Music", "Clock",
         "Tick-tock", "Microwave_oven", "Blender", "Keys_jangling", "Writing", "Scissors", "Zipper_(clothing)",
         "Printer", "Engine", "Crumpling_and_crinkling", "Tearing", "Frying_(food)", "Boiling", "Pour", "Toilet_flush",
         "Walk_and_footsteps", "Clapping", "Finger_snapping", "Hammer", "Drill", "Sawing", "Mouse_click"}


# ------------------------------------------------------------------ audio helpers
def to16k(x, sr):
    x = x.mean(1) if x.ndim > 1 else x
    return soxr.resample(x.astype(np.float32), sr, SR).astype(np.float32) if sr != SR else x.astype(np.float32)


def room_tone(x, n, rng, excl=None):
    """n samples of the recording's quietest 100 ms (outside `excl` speech mask), tiled with 10 ms cross-fades."""
    w = int(0.1 * SR)
    if len(x) < w:
        return np.zeros(n, np.float32)
    starts = np.arange(0, len(x) - w, w // 2)
    ok = [s for s in starts if excl is None or not excl[s // HOP:(s + w) // HOP + 1].any()] or list(starts)
    e = [float(np.mean(x[s:s + w] ** 2)) for s in ok]
    seg = x[ok[int(np.argmin(e))]: ok[int(np.argmin(e))] + w].copy()
    f = int(0.01 * SR); ramp = np.linspace(0, 1, f, dtype=np.float32)
    out = np.zeros(n + w, np.float32); pos = 0
    while pos < n:
        s = seg * 1.0
        s[:f] *= ramp; s[-f:] *= ramp[::-1]
        out[pos:pos + w] += s; pos += w - f
    return out[:n]


# ------------------------------------------------------------------ forced alignment (MMS-300m CTC, Viterbi)
class Aligner:
    def __init__(self, path, threads=4, device="cpu"):
        import torch
        from transformers import Wav2Vec2ForCTC
        torch.set_num_threads(threads)
        self.torch = torch
        self.dev = device
        self.m = Wav2Vec2ForCTC.from_pretrained(path).eval().to(device)
        self.vocab = json.load(open(os.path.join(path, "vocab.json")))

    def words(self, x, text):
        """x 16 kHz float; returns [(start_s, end_s, word)] and the mean log-prob of the path."""
        from num2words import num2words
        text = re.sub(r"\d+", lambda m: " " + num2words(int(m.group())) + " ", text.lower())
        ws = [re.sub(r"[^a-z']", "", w) for w in re.split(r"[\s\-]+", text)]
        ws = [w for w in ws if w and any(c in self.vocab for c in w)]
        toks, owner = [], []
        for i, w in enumerate(ws):
            for c in w:
                if c in self.vocab:
                    toks.append(self.vocab[c]); owner.append(i)
        if not toks:
            return [], -99.0
        with self.torch.no_grad():
            v = (x - x.mean()) / (x.std() + 1e-7)
            lp = self.torch.log_softmax(self.m(self.torch.from_numpy(v)[None].to(self.dev)).logits[0].float(), -1).cpu().numpy()
        T, L = len(lp), len(toks)
        S = 2 * L + 1
        ext = np.zeros(S, int); ext[1::2] = toks
        if T < L:
            return [], -99.0
        NEG = -1e9
        dp = np.full((T, S), NEG); bp = np.zeros((T, S), np.int8)
        dp[0, 0] = lp[0, 0]; dp[0, 1] = lp[0, ext[1]]
        skip = np.zeros(S, bool); skip[3::2] = np.array(toks[1:]) != np.array(toks[:-1])
        for t in range(1, T):
            a = dp[t - 1]
            b = np.concatenate([[NEG], a[:-1]])
            c = np.concatenate([[NEG, NEG], a[:-2]]); c = np.where(skip, c, NEG)
            st = np.stack([a, b, c]); k = st.argmax(0)
            dp[t] = st[k, np.arange(S)] + lp[t, ext]; bp[t] = k
        s = S - 1 if dp[-1, S - 1] >= dp[-1, S - 2] else S - 2
        path = []
        for t in range(T - 1, -1, -1):
            path.append(s); s -= int(bp[t, s])
        path = path[::-1]
        fs = len(x) / SR / T                              # seconds per output frame (20 ms)
        spans = {}
        for t, s in enumerate(path):
            if s % 2 == 1:
                i = owner[s // 2]
                a, b = spans.get(i, (t, t)); spans[i] = (min(a, t), max(b, t))
        score = float(np.mean([lp[t, ext[s]] for t, s in enumerate(path) if s % 2 == 1]))
        return [(spans[i][0] * fs, (spans[i][1] + 1) * fs, ws[i]) for i in sorted(spans)], score


def label(words, n_frames, pad=0.04, fill=0.25):
    lab = np.zeros(n_frames, bool)
    for s, e, _ in words:
        lab[max(0, int((s - pad) / FR)):min(n_frames, int(np.ceil((e + pad) / FR)))] = True
    # fill short pauses
    idx = np.flatnonzero(np.diff(np.concatenate([[0], lab.astype(int), [0]])))
    st, en = idx[::2], idx[1::2]
    for a, b in zip(en[:-1], st[1:]):
        if (b - a) * FR <= fill:
            lab[a:b] = True
    return lab


# ------------------------------------------------------------------ sources
def parquet_rows(path):
    import pyarrow.parquet as pq
    for r in pq.read_table(path).to_pylist():
        yield r


def speech_items(name, rows, al, rng, limit, min_score=-1.5):
    """rows: (id, audio float 16k, transcript). Adds room tone, aligns, labels."""
    out = []
    for rid, x, text in rows:
        if len(out) >= limit:
            break
        if len(x) < SR * 0.3 or not text.strip():
            continue
        words, score = al.words(x, text)
        if not words or score < min_score:                      # transcript does not fit the audio: skip
            continue
        core = label(words, len(x) // HOP + 1)
        lead = room_tone(x, int(rng.uniform(1.0, 1.5) * SR), rng, core)
        tail = room_tone(x, 2 * SR, rng, core)
        y = np.concatenate([lead, x, tail])
        shifted = [(s + len(lead) / SR, e + len(lead) / SR, w) for s, e, w in words]
        n = len(y) // HOP
        out.append(dict(audio=y, near=label(shifted, n), meta=dict(set=name, id=str(rid), words=len(words), score=score,
                                                                     text=text[:200])))
    return out


def minds14(raw):
    for loc in ["en-US", "en-GB", "en-AU"]:
        for r in parquet_rows(os.path.join(raw, f"PolyAI_minds14_resolve_main_{loc}_train-00000-of-00001.parquet")):
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            yield r["path"], to16k(x, sr), r["transcription"]


def fleurs(raw):
    for r in parquet_rows(os.path.join(raw, "google_fleurs_resolve_main_parquet-data_en_us_test-00000-of-00001.parquet")):
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        yield r["id"], to16k(x, sr), r["transcription"]


DIGITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def words_src(raw, rng):
    rows = []
    for r in parquet_rows(os.path.join(raw, "mteb_free-spoken-digit-dataset_resolve_main_data_test-00000-of-00001.parquet")):
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        rows.append(("fsdd/" + r["audio"]["path"], to16k(x, sr), DIGITS[r["label"]]))
    import subprocess
    mswc = []
    for shard in sorted(glob.glob(os.path.join(raw, "mswc_en_test*.tar.gz"))):    # shards are alphabetical
        with tarfile.open(shard) as tf:
            for m in tf:
                w = os.path.basename(m.name).split("_common_voice")[0]
                if m.isfile() and w in WORDS:
                    mswc.append((w, os.path.basename(m.name), tf.extractfile(m).read()))
    rng.shuffle(mswc)
    per = {}
    if True:
        for w, name, data in mswc:
            if per.get(w, 0) >= 25:
                continue
            per[w] = per.get(w, 0) + 1
            pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                                 input=data, capture_output=True).stdout
            rows.append(("mswc/" + name, np.frombuffer(pcm, np.float32).copy(), w))
    rng.shuffle(rows)
    return rows


def fsd(raw, out_dir, kind, rng, per_class=10, max_s=10.0):
    want = VOCAL if kind == "vocal" else NOISE
    rows = list(csv.DictReader(open(os.path.join(raw, "fsd_eval.csv"))))
    pick, used = [], {}
    rng.shuffle(rows)
    for r in rows:
        labs = set(r["labels"].split(","))
        if labs & NO_VOICE:
            continue
        hit = sorted(labs & want)
        if not hit or (kind == "noise" and labs & VOCAL):
            continue
        k = hit[0]
        if used.get(k, 0) >= per_class:
            continue
        used[k] = used.get(k, 0) + 1
        pick.append((r["fname"], k))
    cache = os.path.join(raw, "fsd"); os.makedirs(cache, exist_ok=True)
    items = []
    for fn, k in pick:
        p = os.path.join(cache, fn + ".wav")
        if not os.path.exists(p):
            urllib.request.urlretrieve(f"https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main/clips/eval/{fn}.wav", p)
        x, sr = sf.read(p, dtype="float32")
        x = to16k(x, sr)[: int(max_s * SR)]
        if len(x) < SR:
            x = np.concatenate([x, np.zeros(SR - len(x), np.float32)])
        items.append(dict(audio=x, near=np.zeros(len(x) // HOP, bool), meta=dict(set=kind, id=fn, cls=k)))
    return items


# ------------------------------------------------------------------ features + save
def _feat(x):
    return Frontend().offline(x)


def save(items, path, workers):
    with ProcessPoolExecutor(workers) as ex:
        feats = list(ex.map(_feat, [it["audio"] for it in items], chunksize=4))
    np.savez(path, audio=np.array([(np.clip(it["audio"], -1, 1) * 32767).astype(np.int16) for it in items], dtype=object),
             feats=np.array(feats, dtype=object), near=np.array([it["near"] for it in items], dtype=object),
             meta=np.array([json.dumps(it["meta"]) for it in items]))
    print(path, len(items), "items", round(sum(len(it["audio"]) for it in items) / SR / 60, 1), "min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--aligner", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="noise,vocal,words,minds14,fleurs")
    ap.add_argument("--minds14", type=int, default=450); ap.add_argument("--fleurs", type=int, default=250)
    ap.add_argument("--words", type=int, default=500); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(7)
    sets = a.sets.split(",")
    al = Aligner(a.aligner) if {"words", "minds14", "fleurs"} & set(sets) else None
    for s in sets:
        if s in ("noise", "vocal"):
            items = fsd(a.raw, a.out, s, rng)
        elif s == "minds14":
            rows = list(minds14(a.raw)); rng.shuffle(rows); items = speech_items(s, rows, al, rng, a.minds14)
        elif s == "fleurs":
            rows = list(fleurs(a.raw)); rng.shuffle(rows); items = speech_items(s, rows, al, rng, a.fleurs)
        elif s == "words":
            items = speech_items(s, words_src(a.raw, rng), al, rng, a.words, min_score=-4.0)   # one known word: alignment is reliable
        save(items, os.path.join(a.out, f"real_{s}.npz"), a.workers)


if __name__ == "__main__":
    main()
