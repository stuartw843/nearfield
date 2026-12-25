"""Real-recording training shards from AMI training meetings (speakers disjoint from the AMI test meetings).

Headset of speaker S: near = S's words; far = 0 where nobody is talking, 255 (ignored) where others talk:
  crosstalk in a headset may or may not be audible, so it teaches "not near" but nothing about "far".
Distant table mic: near = 0, far = anyone's words.
Each recording (up to --minutes) is processed whole, then cut into 10 s clips (1250 frames).

python ami_train_prep.py --data /workspace/data --out /workspace/feats --minutes 30
"""
import argparse
import json
import os
import re

import numpy as np
import soundfile as sf

from ami_prep import channels, mask, words
from nearfield.primary_vad import HOP, SR
from sim import gpu_frontends

CLIP = 1250


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--out", default="/workspace/feats")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--shard", type=int, default=1000)
    a = ap.parse_args()
    ann = os.path.join(a.data, "ami_ann")
    ch = channels(ann)
    fe = gpu_frontends(1)[0]
    buf = {"feats": [], "near": [], "far": [], "meta": []}
    sh = 0

    def flush():
        nonlocal sh
        if not buf["feats"]:
            return
        np.savez(os.path.join(a.out, f"train_ami_{sh:04d}.npz"), feats=np.stack(buf["feats"]), near=np.stack(buf["near"]),
                 far=np.stack(buf["far"]), meta=np.array(buf["meta"]))
        print("shard", sh, len(buf["feats"]), flush=True)
        sh += 1
        for k in buf:
            buf[k].clear()

    d = os.path.join(a.data, "ami_train")
    for f in sorted(os.listdir(d)):
        m = re.match(r"(\w+)\.(Headset-(\d)|Array1-01)\.wav$", f)
        if not m:
            continue
        meeting = m.group(1)
        agents = ch.get(meeting, {})
        allw = {ag: words(ann, meeting, ag) for ag in set(agents.values())}
        if not any(allw.values()):
            continue
        info = sf.info(os.path.join(d, f))
        x, sr = sf.read(os.path.join(d, f), dtype="float32", always_2d=True, frames=int(a.minutes * 60 * info.samplerate))
        x = x[:, 0]
        assert sr == SR
        T = len(x) // HOP
        anyone = mask([w for ws in allw.values() for w in ws], T)
        if m.group(3) is not None:
            c = int(m.group(3))
            if c not in agents:
                continue
            near = mask(allw[agents[c]], T)
            far = np.where(anyone | near, 255, 0).astype(np.uint8)
            kind = "headset"
        else:
            near = np.zeros(T, bool)
            far = anyone.astype(np.uint8)
            kind = "distant"
        feats = fe.offline(x).astype(np.float16)
        for i in range(0, T - CLIP + 1, CLIP):
            buf["feats"].append(feats[i:i + CLIP]); buf["near"].append(near[i:i + CLIP].astype(np.uint8))
            buf["far"].append(far[i:i + CLIP]); buf["meta"].append(json.dumps(dict(meeting=meeting, kind=kind, real=True)))
            if len(buf["feats"]) == a.shard:
                flush()
        print(f, T, flush=True)
    flush()


if __name__ == "__main__":
    main()
