"""Real-recording evaluation set from AMI meetings.

Headset channel of speaker S: near = S's words, far = anyone else's words while S is silent (crosstalk).
Distant table mic (Array1-01): everyone is far; near is empty.
Word times are the AMI manual word alignments; vocal sounds (coughs, laughs) are left as non-speech.

python ami_prep.py --data /workspace/data --out /workspace/ami_feats --minutes 15
"""
from __future__ import annotations

import argparse
import json
import os
import re
from multiprocessing import Pool

import numpy as np
import soundfile as sf
import soxr

from nearfield.primary_vad import HOP, SR, Frontend
from sim import fill_gaps, drop_short

FE = None


def words(ann, meeting, agent):
    p = os.path.join(ann, "words", f"{meeting}.{agent}.words.xml")
    if not os.path.exists(p):
        return []
    out = []
    for m in re.finditer(r'<w [^>]*starttime="([\d.]+)" endtime="([\d.]+)"([^>]*)>', open(p, encoding="latin-1").read()):
        if 'punc="true"' in m.group(3):
            continue
        s, e = float(m.group(1)), float(m.group(2))
        if e > s:
            out.append((s, e))
    return out


def channels(ann):
    txt = open(os.path.join(ann, "corpusResources", "meetings.xml"), encoding="latin-1").read()
    res = {}
    for mm in re.finditer(r'observation="(\w+)"(.*?)</meeting>', txt, re.S):
        res[mm.group(1)] = {int(c): a for c, a in re.findall(r'channel="(\d)" nxt_agent="(\w)"', mm.group(2))}
        res[mm.group(1)].update({int(c): a for a, c in re.findall(r'nxt_agent="(\w)"[^>]*channel="(\d)"', mm.group(2))})
    return res


def mask(iv, T):
    a = np.zeros(T, bool)
    for s, e in iv:
        a[int(s * SR / HOP):int(np.ceil(e * SR / HOP)) + 1] = True
    return drop_short(fill_gaps(a, 10), 2)


def _init():
    global FE
    FE = Frontend()


def job(args):
    path, out, meta, near_iv, far_iv, secs = args
    if os.path.exists(out):
        return out
    x, sr = sf.read(path, dtype="float32", always_2d=True, frames=int(secs * sf.info(path).samplerate))
    x = x[:, 0]
    if sr != SR:
        x = soxr.resample(x, sr, SR).astype(np.float32)
    x = x[: int(secs * SR)]
    T = len(x) // HOP
    near = mask(near_iv, T)
    far = mask(far_iv, T) & ~near
    feats = FE.offline(x)
    pk = np.abs(x).max() + 1e-9
    audio = (x / max(pk, 1.0) * 32767).astype(np.int16)
    np.savez(out, feats=feats.astype(np.float16), audio=audio, near=near.astype(np.uint8), far=far.astype(np.uint8), meta=json.dumps(meta))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--out", default="/workspace/ami_feats")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    ann = os.path.join(a.data, "ami_ann")
    ch = channels(ann)
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    secs = a.minutes * 60
    for f in sorted(os.listdir(os.path.join(a.data, "ami"))):
        m = re.match(r"(\w+)\.(Headset-(\d)|Array1-01)\.wav", f)
        if not m or os.path.getsize(os.path.join(a.data, "ami", f)) < 1e6:
            continue
        meeting = m.group(1)
        agents = ch.get(meeting, {})
        allw = {ag: words(ann, meeting, ag) for ag in set(agents.values())}
        if m.group(3) is not None:
            c = int(m.group(3))
            if c not in agents:
                continue
            ag = agents[c]
            near_iv = allw[ag]
            far_iv = [w for o, ws in allw.items() if o != ag for w in ws]
            meta = dict(meeting=meeting, channel=c, agent=ag, kind="headset")
        else:
            near_iv = []
            far_iv = [w for ws in allw.values() for w in ws]
            meta = dict(meeting=meeting, kind="distant")
        jobs.append((os.path.join(a.data, "ami", f), os.path.join(a.out, f.replace(".wav", ".npz")), meta, near_iv, far_iv, secs))
    print(len(jobs), "channels", flush=True)
    if a.gpu:
        global FE
        from sim import gpu_frontends
        FE = gpu_frontends(1)[0]
        for j in jobs:
            print(job(j), flush=True)
        return
    with Pool(a.workers, initializer=_init) as p:
        for r in p.imap_unordered(job, jobs):
            print(r, flush=True)


if __name__ == "__main__":
    main()
