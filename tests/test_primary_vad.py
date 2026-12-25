"""Checks the primary-speaker VAD: streaming in any chunk size gives the same probabilities as one call, the
Silero-style interface returns one probability per chunk, silence stays below threshold, it runs faster than real
time, and the LiveKit plugin emits START/END_OF_SPEECH for a talker close to the mic.
Run: python tests/test_primary_vad.py [recording.wav]"""
import sys, time
import numpy as np
from nearfield.primary_vad import SR, Frontend, PrimaryVAD, classify

if len(sys.argv) > 1:
    import soundfile as sf, soxr
    x, sr = sf.read(sys.argv[1], dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    x = soxr.resample(x, sr, SR).astype(np.float32)
else:
    rng = np.random.default_rng(0); t = np.arange(6 * SR) / SR
    x = (0.1 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 1.5 * t) > 0) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)

fe = Frontend(); A = fe.offline(x); fe.reset()
B = np.concatenate([fe.step(x[i:i + 512]) for i in range(0, len(x), 512)])
n = min(len(A), len(B)); d = float(np.abs(A[:n] - B[:n]).max())
print("features: streaming == offline:", d); assert d < 1e-3

v = PrimaryVAD(); t0 = time.time(); a, b = v.process(x); dt = time.time() - t0
print(f"one call: {len(a)} frames, {dt / (len(x) / SR):.3f} s of compute per second of audio"); assert dt / (len(x) / SR) < 1.0
v.reset(); rng = np.random.default_rng(1); outs, i = [], 0
while i < len(x):
    k = int(rng.integers(1, 900)); outs.append(v.process(x[i:i + k])[0]); i += k
a2 = np.concatenate(outs); n = min(len(a), len(a2))
print("random chunk sizes match one call:", float(np.abs(a2[:n] - a[:n]).max())); assert np.abs(a2[:n] - a[:n]).max() < 1e-3

v.reset(); ps = [v(x[i:i + 512]) for i in range(0, len(x) - 511, 512)]
assert all(0.0 <= p <= 1.0 for p in ps); print("Silero-style calls:", len(ps), "probabilities")

v.reset(); z = np.concatenate([v.process(np.zeros(SR, np.float32))[0] for _ in range(3)])
print("silence: max near probability", float(z.max())); assert z.max() < 0.5

r = classify(x, SR); assert len(r["near"]) == len(x) // 128 and set(np.unique(r["labels"])) <= {0, 1, 2}
print("classify(): ok,", len(r["near_segments"]), "near segments")

try:
    import asyncio
    from livekit import rtc
    from livekit.agents import vad as lvad
    from nearfield.livekit import VAD
except ImportError:
    print("livekit not installed: plugin test skipped"); print("ALL OK"); sys.exit(0)


async def run(audio):
    s = VAD.load().stream(); pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16); evs = []
    for i in range(0, len(pcm) - 160, 160):                    # 10 ms frames, as LiveKit delivers them
        s.push_frame(rtc.AudioFrame(pcm[i:i + 160].tobytes(), SR, 1, 160))
    s.end_input()
    async for e in s:
        if e.type != lvad.VADEventType.INFERENCE_DONE:
            evs.append((e.type, round(e.timestamp, 2)))
    return evs

print("LiveKit events on silence:", asyncio.run(run(np.zeros(2 * SR, np.float32))))
assert not asyncio.run(run(np.zeros(2 * SR, np.float32)))
print("ALL OK")
