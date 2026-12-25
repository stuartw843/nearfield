"""Choose the default activation threshold (and frame pooling) on the dev split, never on test.
Objective: event F1 of turns (turn recall x event precision) through the LiveKit state machine."""
import glob, json, sys
import numpy as np, torch
from evaluate import load_head, ours, to_windows, exp_filter, event_metrics, summarise

ckpt = sys.argv[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"
m, nin = load_head(ckpt, dev)
import os
P, L = [], []
pat = os.environ.get("DEV", "/workspace/feats/dev_*.npz")
for f in sorted(glob.glob(pat)):
    d = np.load(f)
    for i in range(len(d["feats"])):
        po = ours(m, nin, d["feats"][i], dev); n = len(po) // 4
        P.append(po); L.append(to_windows(d["near"][i][:, None].astype(np.float32), n)[:, 0] >= 0.5)
res = []
for how in ["mean"]:
    W = [to_windows(p, len(l), how)[:, 0] for p, l in zip(P, L)]
    for thr in [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]:
        s = summarise([event_metrics(exp_filter(w), l, thr=thr) for w, l in zip(W, L)])
        f1 = 2 * s["turn_recall"] * s["event_precision"] / (s["turn_recall"] + s["event_precision"])
        r = dict(how=how, thr=thr, event_f1=f1, **{k: s[k] for k in ["turn_recall", "event_precision", "false_per_min", "eou_within_1_5s", "early_eos_per_turn"]})
        res.append(r); print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
best = max(res, key=lambda r: r["event_f1"])
print("BEST", json.dumps(best))
