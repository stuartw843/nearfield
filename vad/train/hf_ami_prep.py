"""Real training shards from the Hugging Face copy of AMI (diarizers-community/ami, train split, full meetings).

ihm (Mix-Headset: every speaker on a close-talk mic): near = anyone talking; far = 255 (unknown) there, 0 elsewhere.
sdm (single distant mic: every speaker far):            near = 0; far = anyone talking.
The AMI test meetings used for evaluation (ES2004, IS1009, TS3003, EN2002) are skipped.

python hf_ami_prep.py ihm /workspace/data/hfami/ihm /workspace/feats --minutes 20
"""
import argparse, glob, io, json, os
import numpy as np, pyarrow.parquet as pq, soundfile as sf
from ami_prep import mask
from nearfield.primary_vad import HOP, SR
from sim import gpu_frontends

TEST = ("ES2004", "IS1009", "TS3003", "EN2002")
CLIP = 1250

ap = argparse.ArgumentParser()
ap.add_argument("kind"); ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--minutes", type=float, default=20); ap.add_argument("--shard", type=int, default=1000)
a = ap.parse_args()
fe = gpu_frontends(1)[0]
buf = {"feats": [], "near": [], "far": [], "meta": []}; sh = 0


def flush():
    global sh
    if buf["feats"]:
        np.savez(os.path.join(a.out, f"train_hf{a.kind}_{sh:04d}.npz"), feats=np.stack(buf["feats"]), near=np.stack(buf["near"]),
                 far=np.stack(buf["far"]), meta=np.array(buf["meta"]))
        print("shard", sh, len(buf["feats"]), flush=True); sh += 1
        for k in buf: buf[k].clear()


for f in sorted(glob.glob(os.path.join(a.src, "*.parquet"))):
    pf = pq.ParquetFile(f)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg)
        for r in t.to_pylist():
            name = os.path.basename(r["audio"]["path"] or "")
            if name.startswith(TEST):
                print("skip test meeting", name); continue
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            x = x[: int(a.minutes * 60 * sr), 0]
            assert sr == SR, sr
            T = len(x) // HOP
            anyone = mask(list(zip(r["timestamps_start"], r["timestamps_end"])), T)
            if a.kind == "ihm":
                near = anyone.astype(np.uint8); far = np.where(anyone, 255, 0).astype(np.uint8)
            else:
                near = np.zeros(T, np.uint8); far = anyone.astype(np.uint8)
            feats = fe.offline(x).astype(np.float16)
            for i in range(0, T - CLIP + 1, CLIP):
                buf["feats"].append(feats[i:i + CLIP]); buf["near"].append(near[i:i + CLIP]); buf["far"].append(far[i:i + CLIP])
                buf["meta"].append(json.dumps(dict(meeting=name, kind=a.kind, real=True)))
                if len(buf["feats"]) == a.shard: flush()
            print(name, T, "speech %.2f" % anyone.mean(), flush=True)
flush()
