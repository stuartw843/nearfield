"""Download FSD50K *dev* non-speech clips as training negatives (the FSD50K eval split is a test set).

About 10% of clips (stable hash of the file name) go to fsd_dev_holdout/ for the real dev set and are never trained on.

    python fsd_dev.py /workspace/data --noise 120 --vocal 300
"""
import argparse
import csv
import os
import random
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

from real_prep import NO_VOICE, NOISE, VOCAL

BASE = "https://huggingface.co/datasets/Fhrozen/FSD50k/resolve/main"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--noise", type=int, default=120); ap.add_argument("--vocal", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    csvp = os.path.join(a.out, "fsd_dev.csv")
    if not os.path.exists(csvp):
        urllib.request.urlretrieve(f"{BASE}/labels/dev.csv", csvp)
    rows = list(csv.DictReader(open(csvp)))
    random.Random(0).shuffle(rows)
    used, pick = {}, []
    for r in rows:
        labs = set(r["labels"].split(","))
        if labs & NO_VOICE:
            continue
        hit = sorted(labs & (VOCAL | NOISE))
        if not hit:
            continue
        k = hit[0]
        if used.get(k, 0) >= (a.vocal if k in VOCAL else a.noise):
            continue
        used[k] = used.get(k, 0) + 1
        hold = (zlib.crc32(r["fname"].encode()) & 0xffff) / 0xffff < 0.1
        pick.append((r["fname"], "vocal" if labs & VOCAL else "noise", "fsd_dev_holdout" if hold else "fsd_dev"))
    print(len(pick), "clips", flush=True)

    def get(t):
        fn, kind, top = t
        d = os.path.join(a.out, top, kind)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, fn + ".wav")
        if os.path.exists(p):
            return
        try:
            urllib.request.urlretrieve(f"{BASE}/clips/dev/{fn}.wav", p + ".tmp")
            os.rename(p + ".tmp", p)
        except Exception as e:
            print("fail", fn, e, flush=True)

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(get, pick))
    print("done", flush=True)


if __name__ == "__main__":
    main()
