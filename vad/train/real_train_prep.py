"""Real recorded speech for training model E (and real dev sets for choosing it). Never touches the test splits.

Pools (near-speaker sources for sim.py with VAD_SIM_V3=1), labels from MMS forced alignment, 8 ms frames:
  fleurs_train   google/fleurs en_us train: read sentences on people's own phones / laptops
  mswc_train     MLCommons/ml_spoken_words en train: single words cut from Common Voice (many devices and speakers)

Dev sets (real_prep.py format, used only to pick the checkpoint and threshold):
  dev_fleurs     google/fleurs en_us validation
  dev_words      ml_spoken_words en dev
  dev_noise      FSD50K dev clips held out from training (fsd_dev.py --holdout)

    python real_train_prep.py --raw /workspace/rawE --aligner /workspace/aligner --out /workspace/poolsE --device cuda
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import subprocess
import tarfile

import numpy as np
import soundfile as sf

from real_prep import HOP, SR, Aligner, label, parquet_rows, save, speech_items, to16k


def fleurs_rows(path):
    for r in parquet_rows(path):
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        yield r["id"], to16k(x, sr), r["transcription"]


def opus16k(data):
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                         input=data, capture_output=True).stdout
    return np.frombuffer(pcm, np.float32).copy()


def mswc_rows(shards, rng, limit, per_word=6):
    rows, per = [], {}
    for shard in shards:
        with tarfile.open(shard) as tf:
            for m in tf:
                if not m.isfile() or not m.name.endswith(".opus"):
                    continue
                w = os.path.basename(m.name).split("_common_voice")[0]
                if per.get(w, 0) >= per_word or rng.random() < 0.5:
                    continue
                per[w] = per.get(w, 0) + 1
                rows.append(("mswc/" + os.path.basename(m.name), tf.extractfile(m).read(), w))
    rng.shuffle(rows)
    for rid, data, w in rows[:limit]:
        yield rid, opus16k(data), w


def pool(rows, al, limit, min_score):
    """Raw recordings with aligned labels (no padding added: sim.py places them in its own timeline)."""
    audio, labs, meta = [], [], []
    for rid, x, text in rows:
        if len(audio) >= limit:
            break
        if len(x) < SR * 0.3 or not text.strip():
            continue
        words, score = al.words(x, text)
        if not words or score < min_score:
            continue
        lab = label(words, len(x) // HOP)
        if not lab.any():
            continue
        audio.append((np.clip(x, -1, 1) * 32767).astype(np.int16)); labs.append(lab); meta.append(json.dumps(dict(id=str(rid), score=score)))
        if len(audio) % 500 == 0:
            print("  pooled", len(audio), flush=True)
    return audio, labs, meta


def save_pool(base, au, lb, mt):
    """Flat arrays so sim.py workers can memory-map them: _audio.npy int16, _lab.npy bool, _idx.npy (a0, a1, l0, l1)."""
    ia = np.cumsum([0] + [len(x) for x in au]); il = np.cumsum([0] + [len(x) for x in lb])
    np.save(base + "_audio.npy", np.concatenate(au) if au else np.zeros(0, np.int16))
    np.save(base + "_lab.npy", np.concatenate(lb) if lb else np.zeros(0, bool))
    np.save(base + "_idx.npy", np.stack([ia[:-1], ia[1:], il[:-1], il[1:]], 1).astype(np.int64))
    with open(base + "_meta.jsonl", "w") as f:
        f.write("\n".join(mt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--aligner", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fleurs", type=int, default=100000); ap.add_argument("--words", type=int, default=20000)
    ap.add_argument("--sets", default="fleurs_train,mswc_train,dev_fleurs,dev_words,dev_noise")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(11)
    al = Aligner(a.aligner, device=a.device)
    for s in a.sets.split(","):
        print("==", s, flush=True)
        if s == "fleurs_train":
            au, lb, mt = pool(fleurs_rows(os.path.join(a.raw, "fleurs_en_us_train.parquet")), al, a.fleurs, -1.5)
        elif s == "mswc_train":
            au, lb, mt = pool(mswc_rows(sorted(glob.glob(os.path.join(a.raw, "mswc_en_train*.tar.gz"))), rng, a.words * 2),
                              al, a.words, -4.0)
        elif s == "dev_fleurs":
            rows = list(fleurs_rows(os.path.join(a.raw, "fleurs_en_us_validation.parquet"))); rng.shuffle(rows)
            save(speech_items("dev_fleurs", rows, al, rng, 200), os.path.join(a.out, "real_dev_fleurs.npz"), a.workers)
            continue
        elif s == "dev_words":
            rows = list(mswc_rows(sorted(glob.glob(os.path.join(a.raw, "mswc_en_dev*.tar.gz"))), rng, 600, per_word=2))
            save(speech_items("dev_words", rows, al, rng, 300, min_score=-4.0), os.path.join(a.out, "real_dev_words.npz"), a.workers)
            continue
        elif s == "dev_noise":
            items = []
            for p in sorted(glob.glob(os.path.join(a.raw, "fsd_dev_holdout", "*", "*.wav")))[:400]:
                x, sr = sf.read(p, dtype="float32")
                x = to16k(x, sr)[: 10 * SR]
                if len(x) < SR:
                    x = np.concatenate([x, np.zeros(SR - len(x), np.float32)])
                items.append(dict(audio=x, near=np.zeros(len(x) // HOP, bool), meta=dict(set="dev_noise", id=os.path.basename(p))))
            save(items, os.path.join(a.out, "real_dev_noise.npz"), a.workers)
            continue
        save_pool(os.path.join(a.out, f"pool_{s}"), au, lb, mt)
        print(s, len(au), "items", round(sum(len(x) for x in au) / SR / 3600, 2), "h", flush=True)


if __name__ == "__main__":
    main()
