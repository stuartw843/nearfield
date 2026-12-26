"""Score our VAD and the baselines on the real-audio sets made by real_prep.py (no background speech, unseen corpora).

Every model's probabilities are computed once and cached; level-gate settings are then scored on the cached outputs.
Our frames are content-aligned but only ready 32 ms later in streaming, so they are shifted one 32 ms window late
here: onset and end-of-turn timings are comparable with the causal baselines.

    python real_eval.py --sets real/sets --ckpt runC_best.pt --out real/results.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import evaluate as E
from nearfield.primary_vad import HOP, LevelGate, spec_db, stft

FPS = E.FPS


def _baseline_job(args):
    name, audios = args
    import torch
    torch.set_num_threads(1)
    b = E.baselines([name])[name]
    return name, [b(a) for a in audios]


def compute(set_path, ckpt, cache):
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    d = np.load(set_path, allow_pickle=True)
    audios = list(d["audio"]); feats = list(d["feats"])
    part = cache + ".ours"
    if os.path.exists(part):
        ours, dbs = pickle.load(open(part, "rb"))
    else:
        import torch
        torch.set_num_threads(2)
        m, nin = E.load_head(ckpt, "cpu")
        ours = [E.ours(m, nin, f, "cpu") for f in feats]
        dbs = [spec_db(stft(a.astype(np.float32) / 32767.0)[: len(a) // HOP]) for a in audios]
        pickle.dump((ours, dbs), open(part, "wb"))
    with ProcessPoolExecutor(3) as ex:
        base = dict(ex.map(_baseline_job, [(n, audios) for n in ["silero", "ten", "firered"]]))
    out = dict(audio_len=[len(a) for a in audios], near=list(d["near"]), meta=[json.loads(s) for s in d["meta"]],
               ours=ours, db=dbs, base=base)
    pickle.dump(out, open(cache, "wb"))
    return out


def onset_delays(p, lab, thr):
    segs = E.lk_segments(p, thr=thr)
    out = []
    for ts, te in E.turns(lab):
        st = [sos for (s, sos, eos) in segs if ts - 2 <= sos <= te]
        if st:
            out.append((min(st) - ts) / FPS)
    return out


def score(C, probs, thr=0.5):
    """probs: list of per-window probability arrays (one per item)."""
    evs, cnt, ons = [], np.zeros(4, int), []
    for p, n_s, lab in zip(probs, C["audio_len"], C["near"]):
        n = n_s // E.WIN
        nl = E.to_windows(lab[:, None].astype(np.float32), n)[:, 0] >= 0.5
        p = np.pad(p[:n], (0, max(0, n - len(p))))
        ps = E.exp_filter(p)
        evs.append(E.event_metrics(ps, nl, thr=thr)); cnt += E.frame_metrics(p, nl, thr)
        ons += onset_delays(ps, nl, thr)
    s = E.summarise(evs)
    return dict(**E.prf(cnt), turn_recall=s["turn_recall"], false_per_min=s["false_per_min"],
                early_eos_per_turn=s["early_eos_per_turn"], eou_within_1_5s=s["eou_within_1_5s"],
                eou_delay_median_s=s["eou_delay_median_s"], onset_median_s=float(np.median(ons)) if ons else None,
                turns=s["turns"], minutes=s["minutes"])


def ours_windows(C, gate=None, speech_check=None):
    """speech_check=(t, hold): scale near by min(1, max(silero over the last `hold` windows) / t)."""
    out = []
    for i, (near_far, db, n_s) in enumerate(zip(C["ours"], C["db"], C["audio_len"])):
        near = near_far[:, 0]
        if gate is not None:
            g = LevelGate(**gate); near = g(db[: len(near)], near)
        n = n_s // E.WIN
        w = E.to_windows(near[:, None], n)[:, 0]
        w = np.concatenate([[w[0] if len(w) else 0.0], w[:-1]])           # ready 32 ms later in streaming
        if speech_check is not None:
            t, hold = speech_check
            sb = np.pad(np.asarray(C["base"]["silero"][i])[:n], (0, max(0, n - len(C["base"]["silero"][i]))))
            mx = np.array([sb[max(0, k - hold + 1):k + 1].max() for k in range(n)]) if n else sb
            w = w * np.clip(mx / t, 0, 1)
        out.append(w)
    return out


GATES = {"off": None}
CHECKS = {f"sil{t}_h{h}": (t, h) for t in (0.1, 0.2, 0.3, 0.5) for h in (1, 4, 8)}
for fl in (-65, -60, -55, -50):
    for rel in (25, 30, 35, 200):
        GATES[f"floor{fl}_rel{rel if rel < 200 else 'off'}"] = dict(floor_db=fl, rel_db=rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--gates", default="all")
    a = ap.parse_args()
    res = {}
    for f in sorted(glob.glob(os.path.join(a.sets, "real_*.npz"))):
        name = os.path.basename(f)[5:-4]
        C = compute(f, a.ckpt, f[:-4] + ".cache.pkl")
        r = {k: score(C, [np.asarray(x) for x in C["base"][k]]) for k in ["silero", "ten", "firered"]}
        for gname, g in GATES.items():
            if a.gates != "all" and gname not in a.gates.split(","):
                continue
            r["ours_" + gname] = score(C, ours_windows(C, g))
        for cname, c in CHECKS.items():
            for gname in ("off", "floor-55_rel30"):
                r[f"ours_{gname}+{cname}"] = score(C, ours_windows(C, GATES[gname], c))
        res[name] = r
        print("==", name, f"{r['silero']['minutes']:.1f} min, {r['silero']['turns']} turns", flush=True)
        for k in ["silero", "ten", "firered", "ours_off", "ours_floor-55_rel30"]:
            if k in r:
                v = r[k]
                print(f"  {k:22s} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} turnR={v['turn_recall']:.3f} "
                      f"false/min={v['false_per_min']:.2f} earlyEOS={v['early_eos_per_turn']:.3f} eou1.5={v['eou_within_1_5s']:.3f} "
                      f"onset={v['onset_median_s']} eouDelay={v['eou_delay_median_s']}", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
