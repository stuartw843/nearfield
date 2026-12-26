"""Score extra checkpoints of our head against the cached baselines from real_eval.py.

    python real_compare.py --sets real/eval1 --ckpt D=runD/best.pt [--ckpt C=runC_best.pt]
Variants per checkpoint: near (primary speaker only), and near+silero-check.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle

import numpy as np

import evaluate as E
import real_eval as RE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True); ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--out", default=None); ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    res = {}
    for f in sorted(glob.glob(os.path.join(a.sets, "real_*.npz"))):
        name = os.path.basename(f)[5:-4]
        C = pickle.load(open(f[:-4] + ".cache.pkl", "rb"))
        feats = None
        r = {k: RE.score(C, [np.asarray(x) for x in C["base"][k]]) for k in ["silero", "ten", "firered"]}
        for spec in a.ckpt:
            tag, ck = spec.split("=", 1)
            cp = f[:-4] + f".ours_{tag}.pkl"
            if os.path.exists(cp):
                ours = pickle.load(open(cp, "rb"))
            else:
                if feats is None:
                    feats = list(np.load(f, allow_pickle=True)["feats"])
                m, nin = E.load_head(ck, "cpu")
                ours = [E.ours(m, nin, x, "cpu", sil=np.asarray(C["base"]["silero"][i])) for i, x in enumerate(feats)]
                pickle.dump(ours, open(cp, "wb"))
            D = dict(C, ours=ours)
            r[tag] = RE.score(D, RE.ours_windows(D), a.thr)
            r[tag + "+sil0.5"] = RE.score(D, RE.ours_windows(D, None, (0.5, 1)), a.thr)
        res[name] = r
        print("==", name, flush=True)
        for k, v in r.items():
            print(f"  {k:14s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} turnR={v['turn_recall']:.3f} "
                  f"false/min={v['false_per_min']:.2f} earlyEOS={v['early_eos_per_turn']:.3f} eou1.5={v['eou_within_1_5s']:.3f}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
