"""Train the primary-speaker VAD head on precomputed Nearfield features.

python train.py --feats /workspace/feats --out /workspace/run1 [--no-sep]   (--no-sep: ablation without Nearfield output)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import Head


def load(pattern, silero=False):
    """silero=True: append Silero's probability as an 81st input (frame t gets window t // 4; model E)."""
    fs = sorted(glob.glob(pattern))
    X, N, Fa = [], [], []
    for f in fs:
        d = np.load(f)
        x = d["feats"]
        if silero:
            T = x.shape[1]
            idx = np.minimum(np.arange(T) // 4, d["sil"].shape[1] - 1)
            x = np.concatenate([x, d["sil"][:, idx, None].astype(x.dtype)], 2)
        X.append(x); N.append(d["near"]); Fa.append(d["far"])
    return np.concatenate(X), np.concatenate(N), np.concatenate(Fa)


def pr_metrics(p, y, thr=0.5):
    pred = p >= thr
    tp = float((pred & y).sum()); fp = float((pred & ~y).sum()); fn = float((~pred & y).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)


def auc(p, y):
    o = np.argsort(-p)
    y = y[o]
    tp = np.cumsum(y); fp = np.cumsum(~y)
    tpr = tp / max(tp[-1], 1); fpr = fp / max(fp[-1], 1)
    return float(getattr(np, "trapezoid", getattr(np, "trapz", None))(tpr, fpr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="/workspace/feats")
    ap.add_argument("--out", default="/workspace/run1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ch", type=int, default=128)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--no-sep", action="store_true")
    ap.add_argument("--far-w", type=float, default=0.5)
    ap.add_argument("--init", default=None, help="fine-tune from this checkpoint (keeps its normalisation)")
    ap.add_argument("--neg-w", type=float, default=1.0, help="loss weight on frames without near speech (fewer false starts)")
    ap.add_argument("--silero", action="store_true", help="Silero's probability as an extra input (model E)")
    ap.add_argument("--short-w", type=float, default=1.0, help="loss weight on short near segments (<1 s) and on onsets")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    Xtr, Ntr, Ftr = load(os.path.join(a.feats, "train_*.npz"), a.silero)
    Xdv, Ndv, Fdv = load(os.path.join(a.feats, "dev_*.npz"), a.silero)
    if a.no_sep:
        Xtr, Xdv = Xtr[..., :40].copy(), Xdv[..., :40].copy()
    nin = Xtr.shape[-1]
    print("train", Xtr.shape, "near %.3f far %.3f" % (Ntr.mean(), (Ftr == 1).mean()), "dev", Xdv.shape, flush=True)

    m = Head(nin=nin, ch=a.ch, hid=a.hid).to(dev)
    if a.init:
        m.load_state_dict(torch.load(a.init, map_location="cpu")["state"])
    else:
        sub = Xtr[::50].astype(np.float32).reshape(-1, nin)
        m.mu.copy_(torch.tensor(sub.mean(0))); m.sd.copy_(torch.tensor(sub.std(0) + 1e-3))
    # weights on near frames: short segments (single words) and the first 80 ms of every segment count more
    Wtr = np.ones(Ntr.shape, np.uint8)
    if a.short_w != 1.0:
        d = np.diff(np.concatenate([np.zeros((len(Ntr), 1), np.int8), (Ntr == 1).astype(np.int8), np.zeros((len(Ntr), 1), np.int8)], 1), axis=1)
        for i, j in zip(*np.where(d == 1)):
            e = j + np.argmax(d[i, j:] == -1)
            if e - j < 125:
                Wtr[i, j:e] = 2
            else:
                Wtr[i, j:j + 10] = 2
    print("weighted near frames %.3f" % (Wtr == 2).mean(), flush=True)
    print("params", sum(p.numel() for p in m.parameters()), flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
    steps_per = len(Xtr) // a.bs
    total = steps_per * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    Xg = torch.from_numpy(Xtr)                                     # stays on CPU, fp16
    Ng = torch.from_numpy(Ntr); Fg = torch.from_numpy(Ftr); Wg = torch.from_numpy(Wtr)
    T = Xtr.shape[1]
    best = -1
    log = []
    for ep in range(a.epochs):
        m.train()
        perm = torch.randperm(len(Xtr))
        t0 = time.time(); tl = 0
        for i in range(steps_per):
            b = perm[i * a.bs:(i + 1) * a.bs]
            x = Xg[b].to(dev).float(); yn = Ng[b].to(dev).float(); yf = Fg[b].to(dev).float()
            wn = torch.where(Wg[b].to(dev) == 2, a.short_w, 1.0)
            if a.neg_w != 1.0:
                wn = torch.where(Ng[b].to(dev) == 0, a.neg_w, wn)
            # feature-space augmentation: overall level (same offset on input and separated bands), band dropout
            nm = 80 if nin >= 80 else 40                            # mel columns (Silero's column is not a level)
            x[:, :, :nm] = x[:, :, :nm] + (torch.rand(len(b), 1, 1, device=dev) * 6 - 3)
            if np.random.rand() < 0.3:
                f0 = np.random.randint(0, 40 - 6); w = np.random.randint(1, 6)
                x[:, :, f0:f0 + w] = x[:, :, f0:f0 + w].mean()
                if nin >= 80:
                    x[:, :, 40 + f0:40 + f0 + w] = x[:, :, 40 + f0:40 + f0 + w].mean()
            if nin == 81 and np.random.rand() < 0.15:               # Silero sometimes wrong or flat: keep the head's own evidence
                x[:, :, 80] = x[:, :, 80] * torch.rand(len(b), 1, device=dev)
            s = np.random.randint(0, 300)                           # start some sequences mid-call
            x, yn, yf, wn = x[:, s:], yn[:, s:], yf[:, s:], wn[:, s:]
            lo = m(x)
            fm = (yf != 255).float()                                # 255 = far label unknown (real headset crosstalk)
            ln = (F.binary_cross_entropy_with_logits(lo[..., 0], yn, reduction="none") * wn).sum() / wn.sum()
            lf = (F.binary_cross_entropy_with_logits(lo[..., 1], yf.clamp(max=1), reduction="none") * fm).sum() / fm.sum().clamp(min=1)
            loss = ln + a.far_w * lf
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step()
            tl += loss.item()
        # validation
        m.eval()
        P = []
        with torch.no_grad():
            for i in range(0, len(Xdv), 128):
                P.append(torch.sigmoid(m(torch.from_numpy(Xdv[i:i + 128]).to(dev).float())).cpu().numpy())
        P = np.concatenate(P)
        yn = Ndv.astype(bool).ravel(); km = Fdv.ravel() != 255; yf = Fdv.ravel()[km] == 1
        pn, pf = P[..., 0].ravel(), P[..., 1].ravel()
        r = dict(ep=ep, loss=tl / steps_per, near_auc=auc(pn, yn), far_auc=auc(pf[km], yf),
                 near_prf=pr_metrics(pn, yn), far_prf=pr_metrics(pf[km], yf), sec=time.time() - t0)
        log.append(r)
        print(json.dumps(r), flush=True)
        score = r["near_auc"] + 0.5 * r["near_prf"][2]
        if score > best:
            best = score
            torch.save({"state": m.state_dict(), "args": vars(a), "nin": nin}, os.path.join(a.out, "best.pt"))
        torch.save({"state": m.state_dict(), "args": vars(a), "nin": nin}, os.path.join(a.out, "last.pt"))
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
