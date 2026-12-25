"""Unpack HF LibriSpeech parquet shards into LibriSpeech-style flac files."""
import glob, io, os, sys
import pyarrow.parquet as pq
out = sys.argv[2]
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.parquet"))):
    t = pq.read_table(f, columns=["audio", "speaker_id", "chapter_id", "id"])
    for a, s, c, i in zip(*(t.column(k).to_pylist() for k in ["audio", "speaker_id", "chapter_id", "id"])):
        d = os.path.join(out, str(s), str(c)); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, i + ".flac"), "wb").write(a["bytes"])
    print(f, t.num_rows, flush=True)
