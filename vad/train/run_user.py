"""Run the primary-speaker VAD and the baselines on unlabelled recordings, with Whisper words as a rough reference.

python run_user.py --ckpt /workspace/runC/best.pt --thr 0.5 --wavs /workspace/user/*.wav --out /workspace/user_out
Writes <out>/<name>.json: per-32 ms probabilities of every model, LiveKit segments (start, END_OF_SPEECH time), Whisper words.
"""
import argparse, glob, json, os
import numpy as np, soundfile as sf, soxr, torch
from evaluate import baselines, load_head, ours, to_windows, exp_filter, lk_segments, FPS
from nearfield.primary_vad import Frontend

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--thr", type=float, default=0.5)
ap.add_argument("--wavs", nargs="+"); ap.add_argument("--out", default="/workspace/user_out")
ap.add_argument("--whisper", default="large-v3")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m, nin = load_head(a.ckpt, dev)
base = baselines(["silero", "ten", "firered"])
fe = Frontend()
wh = None
try:
    from faster_whisper import WhisperModel
    wh = WhisperModel(a.whisper, device="cuda", compute_type="float16")
except Exception as e:
    print("whisper unavailable:", e)

for f in sorted(a.wavs):
    x, sr = sf.read(f, dtype="float32", always_2d=True); x = x.mean(1)
    x16 = soxr.resample(x, sr, 16000).astype(np.float32) if sr != 16000 else x
    n = len(x16) // 512
    po = ours(m, nin, fe.offline(x16), dev); pw = to_windows(po, n)
    probs = {"near": pw[:, 0], "far": pw[:, 1]}
    a16 = (np.clip(x16, -1, 1) * 32767).astype(np.int16)
    for k, b in base.items():
        p = b(a16)[:n]; probs[k] = np.pad(p, (0, n - len(p)))
    segs = {"ours (near)": lk_segments(exp_filter(probs["near"]), thr=a.thr)}
    for k in base:
        segs[k] = lk_segments(exp_filter(probs[k]))
    segs = {k: [(s / FPS, (e / FPS) if e is not None else None) for s, _, e in v] for k, v in segs.items()}
    words = []
    if wh is not None:
        ss, _ = wh.transcribe(x16, word_timestamps=True, vad_filter=False, language=None, condition_on_previous_text=False)
        for s in ss:
            for w in s.words or []:
                words.append((round(w.start, 2), round(w.end, 2), w.word.strip(), round(w.probability, 2)))
    out = dict(file=os.path.basename(f), seconds=len(x16) / 16000, thr=a.thr,
               probs={k: np.round(v, 3).tolist() for k, v in probs.items()}, segments=segs, words=words)
    json.dump(out, open(os.path.join(a.out, os.path.basename(f).replace(".wav", ".json")), "w"))
    print(os.path.basename(f), {k: len(v) for k, v in segs.items()}, len(words), "words", flush=True)
