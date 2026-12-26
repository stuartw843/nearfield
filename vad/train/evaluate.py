"""Primary-speaker VAD vs Silero, through the same LiveKit VAD state machine.

Sets:
  sim     simulated calls from held-out speakers, noises and rooms (test split)
  words   held-out Speech Commands words said one at a time ("yes", "no", "stop", ...) by the primary speaker
  ami     real meetings (AMI), individual headset channels: the wearer is near, the others are crosstalk;
          plus the distant table microphone, where everyone is far and only "any speech" is scored

Every model gives one probability per 32 ms window (512 samples), fed to the same LiveKit state machine.
Silero: the LiveKit plugin's own ONNX model and wrapper. TEN VAD: two 16 ms hops averaged. FireRedVAD-Stream:
10 ms frames around the window centre averaged. Ours: mean of the four 8 ms frames whose centres fall in the window.

python evaluate.py --ckpt /workspace/run1/best.pt --sim /workspace/feats/test_*.npz --words /workspace/feats/test_words_*.npz \
    --ami /workspace/ami_feats --out /workspace/eval
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch

from model import Head

WIN = 512
FPS = 31.25                                                   # windows per second


# ----------------------------------------------------------------------------- models
class Silero:
    def __init__(self):
        try:
            from livekit.plugins.silero import onnx_model
            self.sess = onnx_model.new_inference_session(True)
            self.mk = lambda: onnx_model.OnnxModel(onnx_session=self.sess, sample_rate=16000)
        except Exception:                                      # same model file shipped by the silero-vad package
            import importlib.resources, onnxruntime as ort
            p = str(importlib.resources.files("silero_vad") / "data" / "silero_vad.onnx")
            o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
            self.sess = ort.InferenceSession(p, o, providers=["CPUExecutionProvider"])
            self.mk = None

    def __call__(self, audio):
        x = audio.astype(np.float32) / (32767.0 if audio.dtype == np.int16 else 1.0)
        n = len(x) // WIN
        out = np.zeros(n, np.float32)
        if self.mk is not None:
            m = self.mk()
            for i in range(n):
                out[i] = m(x[i * WIN:(i + 1) * WIN])
            return out
        ctx = np.zeros((1, 64), np.float32); st = np.zeros((2, 1, 128), np.float32); sr = np.array(16000, np.int64)
        for i in range(n):
            inp = np.concatenate([ctx, x[None, i * WIN:(i + 1) * WIN]], 1)
            o, st = self.sess.run(None, {"input": inp, "state": st, "sr": sr})
            ctx = inp[:, -64:]; out[i] = o.item()
        return out


class TenVAD:
    """TEN VAD (TEN framework), hop 256 (16 ms); two hops averaged per 32 ms window."""
    def __init__(self):
        from ten_vad import TenVad
        self.cls = TenVad

    def __call__(self, audio):
        x = audio if audio.dtype == np.int16 else (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        v = self.cls(256, 0.5)
        n = len(x) // 256
        p = np.zeros(n, np.float32)
        for i in range(n):
            p[i], _ = v.process(np.ascontiguousarray(x[i * 256:(i + 1) * 256]))
        n2 = len(x) // WIN
        return p[: n2 * 2].reshape(n2, 2).mean(1)


class FireRed:
    """FireRedVAD streaming model (DFSMN, 10 ms frames), raw frame probabilities averaged per 32 ms window."""
    def __init__(self, model_dir=os.environ.get("FIRERED_DIR", "/workspace/models/FireRedVAD/Stream-VAD")):
        from fireredvad import FireRedStreamVad, FireRedStreamVadConfig
        self.v = FireRedStreamVad.from_pretrained(model_dir, FireRedStreamVadConfig(use_gpu=False))

    def __call__(self, audio):
        x = audio if audio.dtype == np.int16 else (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        self.v.reset()
        feats, _ = self.v.audio_feat.extract(x)
        with torch.no_grad():
            probs, _ = self.v.vad_model.forward(feats.unsqueeze(0))
        p = probs.cpu().numpy().reshape(-1)                    # frame k covers [10k, 10k+25) ms
        n = len(x) // WIN
        t = (np.arange(n) * WIN + WIN / 2) / 16000             # window centre
        k = np.clip(np.round((t - 0.0125) / 0.01).astype(int), 0, len(p) - 1)
        out = np.zeros(n, np.float32)
        for j in (-1, 0, 1):
            out += p[np.clip(k + j, 0, len(p) - 1)]
        return out / 3


def baselines(names):
    mk = {"silero": Silero, "ten": TenVAD, "firered": FireRed}
    out = {}
    for n in names:
        try:
            out[n] = mk[n]()
        except Exception as e:
            print("baseline", n, "unavailable:", e, flush=True)
    return out


def load_head(ckpt, dev):
    c = torch.load(ckpt, map_location="cpu")
    a = c["args"]
    m = Head(nin=c["nin"], ch=a["ch"], hid=a["hid"])
    m.load_state_dict(c["state"]); m.eval().to(dev)
    return m, c["nin"]


def ours(m, nin, feats, dev, sil=None, audio=None):
    """Model E (nin 81) also reads Silero: pass its window probabilities (sil) or the audio to compute them."""
    if nin == 81 and feats.shape[1] == 80:
        from nearfield.primary_vad import Silero
        if sil is None:
            x16 = audio.astype(np.float32) / (32767.0 if audio.dtype == np.int16 else 1.0)
            sil = Silero().process(x16)
        feats = np.concatenate([feats, Silero.frames(sil, len(feats))[:, None]], 1)
    x = torch.from_numpy(feats[None, :, :nin].astype(np.float32)).to(dev)
    with torch.no_grad():
        if x.shape[1] <= 20000:
            return torch.sigmoid(m(x))[0].cpu().numpy()
        s1 = torch.zeros(1, nin, m.p1, device=dev); s2 = torch.zeros(1, m.c1.out_channels, m.p2, device=dev); h = None
        out = []
        for i in range(0, x.shape[1], 10000):                 # long recordings: streaming form, state carried over
            p, s1, s2, h = m.step(x[:, i:i + 10000].contiguous(), s1, s2, h)
            out.append(p[0])
        return torch.cat(out).cpu().numpy()
    return None                                                  # (T, 2) per 8 ms frame


def to_windows(frames, n, how="mean"):
    """(T,...) per 8 ms frame -> (n,...) per 32 ms window (frames 4i..4i+3)."""
    f = frames[: n * 4]
    if len(f) < n * 4:
        f = np.concatenate([f, np.zeros((n * 4 - len(f),) + f.shape[1:], f.dtype)])
    f = f.reshape((n, 4) + f.shape[1:]).astype(np.float32)
    return f.max(1) if how == "max" else f.mean(1)


# ----------------------------------------------------------------------------- LiveKit state machine
def exp_filter(p, alpha=0.35):
    out = np.empty_like(p); f = None
    for i, s in enumerate(p):
        f = s if f is None else alpha * f + (1 - alpha) * s
        out[i] = f
    return out


def lk_segments(p, thr=0.5, deact=None, min_speech=0.05, min_silence=0.55):
    """Replays livekit.plugins.silero.VADStream decisions. Returns [(start_win, sos_win, eos_win)]:
    speech judged to start at start_win, START_OF_SPEECH emitted at sos_win, END_OF_SPEECH at eos_win (or None)."""
    deact = max(thr - 0.15, 0.01) if deact is None else deact
    w = 1 / FPS
    speaking = False; sp = 0.0; si = 0.0; segs = []; cur = None
    for i, x in enumerate(p):
        is_sp = x >= thr or (speaking and x > deact)
        if is_sp:
            sp += w; si = 0.0
            if not speaking and sp >= min_speech - 1e-9:
                speaking = True
                cur = [i - int(round(sp * FPS)) + 1, i, None]
        else:
            si += w; sp = 0.0
            if speaking and si >= min_silence - 1e-9:
                speaking = False
                cur[2] = i; segs.append(tuple(cur)); cur = None
    if cur is not None:
        segs.append(tuple(cur))
    return segs


def runs(a):
    a = np.concatenate([[False], a.astype(bool), [False]]).astype(np.int8)
    d = np.diff(a)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def turns(lab, gap_s=0.55):
    """True turns: runs of target speech joined across pauses shorter than the VAD's own min_silence."""
    r = runs(lab)
    out = []
    for s, e in r:
        if out and s - out[-1][1] < gap_s * FPS:
            out[-1][1] = e
        else:
            out.append([s, e])
    return out


def event_metrics(p, lab, other=None, eou_window_s=1.5, thr=0.5):
    """p: smoothed probability per window; lab: target speech per window (bool).
    Counts what an agent cares about: turns caught, false triggers, early cut-offs, end of turn signalled in time."""
    segs = lk_segments(p, thr=thr)
    tr = turns(lab)
    n = len(lab)
    # a detection is "true" if its speech span overlaps target speech (2 windows tolerance)
    lab_d = lab.copy()
    for s, e in runs(lab):
        lab_d[max(0, s - 2):e + 2] = True
    det_true = []
    for s, sos, eos in segs:
        e = eos if eos is not None else n
        det_true.append(bool(lab_d[max(0, s):max(s + 1, e - int(0.55 * FPS) + 1)].any()))
    caught = 0; eou_ok = 0; split = 0; delays = []; eligible = 0
    W = int(eou_window_s * FPS)
    for k, (ts, te) in enumerate(tr):
        ov = [k for k, (s, sos, eos) in enumerate(segs) if s < te + 2 and (eos if eos is not None else n) > ts - 2]
        if ov:
            caught += 1
        # premature END_OF_SPEECH: emitted inside the turn (before its last word)
        split += sum(1 for (s, sos, eos) in segs if eos is not None and ts < eos < te)
        # end of turn signalled: an END_OF_SPEECH within eou_window_s after the turn's last word
        # only turns followed by >= eou_window_s of quiet from the primary speaker (and not cut by the clip end)
        nxt_start = tr[k + 1][0] if k + 1 < len(tr) else n
        if te + W > n or nxt_start < te + W:
            continue
        eligible += 1
        nxt = [eos for (s, sos, eos) in segs if eos is not None and te <= eos <= te + W]
        if nxt:
            eou_ok += 1
            delays.append((min(nxt) - te) / FPS)
    minutes = n / FPS / 60
    return dict(turns=len(tr), caught=caught, det=len(segs), false_det=int(sum(not t for t in det_true)),
                split=split, eou_ok=eou_ok, eligible=eligible, eou_delay=delays, minutes=minutes)


def frame_metrics(p, lab, thr=0.5):
    pred = p >= thr
    tp = int((pred & lab).sum()); fp = int((pred & ~lab).sum()); fn = int((~pred & lab).sum()); tn = int((~pred & ~lab).sum())
    return np.array([tp, fp, fn, tn])


def prf(c):
    tp, fp, fn, tn = c
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-9), fpr=fp / max(fp + tn, 1))


def roc_auc(p, y):
    o = np.argsort(-p); y = y[o]
    tp = np.cumsum(y); fp = np.cumsum(~y)
    tpr = tp / max(tp[-1], 1); fpr = fp / max(fp[-1], 1)
    return float(getattr(np, "trapezoid", getattr(np, "trapz", None))(tpr, fpr))


def pr_auc(p, y):
    o = np.argsort(-p); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def summarise(ev):
    keys = ["turns", "caught", "det", "false_det", "split", "eou_ok", "eligible", "minutes"]
    s = {k: sum(e[k] for e in ev) for k in keys}
    d = sum((e["eou_delay"] for e in ev), [])
    return dict(turn_recall=s["caught"] / max(s["turns"], 1), detections=s["det"],
                false_triggers=s["false_det"], false_per_min=s["false_det"] / max(s["minutes"], 1e-9),
                event_precision=1 - s["false_det"] / max(s["det"], 1),
                early_eos_per_turn=s["split"] / max(s["turns"], 1),
                eou_within_1_5s=s["eou_ok"] / max(s["eligible"], 1),
                eou_delay_median_s=float(np.median(d)) if d else None, turns=s["turns"], minutes=s["minutes"])


# ----------------------------------------------------------------------------- runners
def _block(p, lab, evs, thr=0.5):
    return dict(**prf(frame_metrics(p, lab, thr)), threshold=thr, roc_auc=roc_auc(p, lab), pr_auc=pr_auc(p, lab),
                **{"ev_" + k: v for k, v in summarise(evs).items()})


OURS_THR = 0.5


def run_set(items, m, nin, dev, base, tag):
    """items: iterable of (feats (T,80), audio int16, near (T,), far (T,), meta dict).
    base: {name: callable(audio) -> prob per 32 ms window}. 'ours' scores near for the primary task, max(near, far) for any speech."""
    names = ["ours"] + list(base)
    P = {k: [] for k in names}; PA = {k: [] for k in names}
    NL, AL = [], []
    ev = {k: [] for k in names}; ev_any = {k: [] for k in names}
    by = {}
    tcomp = {k: 0.0 for k in names}
    for feats, audio, near, far, meta in items:
        n = len(audio) // WIN
        t = time.time(); po = ours(m, nin, feats, dev, audio=audio); tcomp["ours"] += time.time() - t
        pw = to_windows(po, n)
        probs = {"ours": (pw[:, 0], np.maximum(pw[:, 0], pw[:, 1]))}
        for k, f in base.items():
            t = time.time(); pb = f(audio)[:n]; tcomp[k] += time.time() - t
            if len(pb) < n:
                pb = np.pad(pb, (0, n - len(pb)))
            probs[k] = (pb, pb)
        nl = to_windows(near[:, None].astype(np.float32), n)[:, 0] >= 0.5
        al = to_windows((near | far)[:, None].astype(np.float32), n)[:, 0] >= 0.5
        NL.append(nl); AL.append(al)
        sc = meta.get("scenario", "all")
        b = by.setdefault(sc, {k: {"ev": [], "c": np.zeros(4, int)} for k in names})
        for k in names:
            pn, pa = probs[k]
            th = OURS_THR if k == "ours" else 0.5
            P[k].append(pn); PA[k].append(pa)
            e = event_metrics(exp_filter(pn), nl, thr=th)
            ev[k].append(e); ev_any[k].append(event_metrics(exp_filter(pa), al, thr=th))
            b[k]["ev"].append(e); b[k]["c"] += frame_metrics(pn, nl, th)
    nl, al = np.concatenate(NL), np.concatenate(AL)
    res = {"set": tag, "windows": int(len(nl)), "primary": {}, "any_speech": {}, "by_scenario": {}, "compute_s": tcomp}
    for k in names:
        p, pa = np.concatenate(P[k]), np.concatenate(PA[k])
        th = OURS_THR if k == "ours" else 0.5
        res["primary"][k] = _block(p, nl, ev[k], th)
        res["any_speech"][k] = _block(pa, al, ev_any[k], th)
    for sc, v in by.items():
        res["by_scenario"][sc] = {k: dict(**prf(v[k]["c"]), **summarise(v[k]["ev"])) for k in names}
    return res


def scenario(meta):
    if meta.get("force") == "words":
        return "words"
    n, f = meta["near"], meta["nfar"] > 0
    if n and f:
        return "near+far" + ("(tv)" if meta.get("tv") else "")
    if n:
        return "near only"
    if f:
        return "far only" + ("(tv)" if meta.get("tv") else "")
    return "noise only"


def npz_items(pattern, force=None):
    for f in sorted(glob.glob(pattern)):
        d = np.load(f)
        for i in range(len(d["feats"])):
            meta = json.loads(str(d["meta"][i]))
            if force:
                meta["force"] = force
            meta["scenario"] = scenario(meta)
            yield d["feats"][i], d["audio"][i], d["near"][i].astype(bool), d["far"][i].astype(bool), meta


def ami_items(root):
    for f in sorted(glob.glob(os.path.join(root, "*.npz"))):
        d = np.load(f)
        meta = json.loads(str(d["meta"]))
        meta["scenario"] = meta["kind"]
        yield d["feats"], d["audio"], d["near"].astype(bool), d["far"].astype(bool), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sim")
    ap.add_argument("--words")
    ap.add_argument("--ami")
    ap.add_argument("--out", default="/workspace/eval")
    ap.add_argument("--tag", default="")
    ap.add_argument("--baselines", default="silero,ten,firered")
    ap.add_argument("--ours-thr", type=float, default=0.5, help="activation threshold for our model (baselines keep 0.5)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, nin = load_head(a.ckpt, dev)
    global OURS_THR
    OURS_THR = a.ours_thr
    sil = baselines(a.baselines.split(","))
    allres = {}
    sets = []
    if a.sim:
        sets.append(("sim", lambda: npz_items(a.sim)))
    if a.words:
        sets.append(("words", lambda: npz_items(a.words, "words")))
    if a.ami:
        sets.append(("ami_headset", lambda: (x for x in ami_items(a.ami) if x[4]["kind"] == "headset")))
        sets.append(("ami_distant", lambda: (x for x in ami_items(a.ami) if x[4]["kind"] == "distant")))
    for name, it in sets:
        allres[name] = run_set(it(), m, nin, dev, sil, name)
        json.dump(allres, open(os.path.join(a.out, f"results{a.tag}.json"), "w"), indent=1, default=float)
        print("finished", name, flush=True)
    for k, r in allres.items():
        print("==", k, r["windows"], "windows")
        for t in ["primary", "any_speech"]:
            for who in r[t]:
                v = r[t][who]
                print(f"  {t:10s} {who:22s} " + " ".join(f"{kk}={vv:.3f}" for kk, vv in v.items() if isinstance(vv, float)))


if __name__ == "__main__":
    main()
