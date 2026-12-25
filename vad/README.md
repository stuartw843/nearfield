# Nearfield primary-speaker VAD

A streaming voice activity detector that labels every 8 ms frame as one of three things:

- **near**: the primary speaker, meaning the voice close to the mic (handset, headset or laptop).
- **far**: anyone else who can be heard, such as colleagues, a TV or room babble.
- **non-speech**: everything else.

Its job in a voice agent is to say when *the caller* starts and stops talking, so that a voice in the background neither opens a turn nor holds one open. In LiveKit it replaces `silero.VAD` directly. With the Speechmatics plugin in `EXTERNAL` turn-detection mode, every `END_OF_SPEECH` it emits calls `finalize()`, which forces Speechmatics' end of utterance.

## How it works

```
16 kHz audio ─► Nearfield v2.3.1 "fast" (frozen) ─► 40 log-mel of the input + 40 log-mel of Nearfield's separated voice
                                                     └► causal conv ×2 ─► 2-layer GRU (128) ─► sigmoid(near), sigmoid(far)
```

- The head has 278k parameters and is a 1.1 MB ONNX file: `src/nearfield/primary-vad-v1.onnx`.
- Decisions are 32 ms behind the audio. Silero-style calls take 512-sample windows.
- On one CPU thread the whole pipeline runs at about 0.2× real time. Almost all of that is Nearfield; the head costs about 1%.
- Using Nearfield's separated output as an input feature is what makes near/far possible. The same head without it scored dev near F1 0.771 against 0.819.

## Labelling vs removal

These are two separate switches.

| | VAD (`nearfield.livekit.VAD`) | Cleaner (`nearfield.livekit.CleanAudio`) |
|---|---|---|
| What it does | Decides when the caller talks. Background speech is labelled `far` and fires no events. | Removes background voices, TV and noise from the audio sent to STT. |
| Toggle | `VAD.load(primary="near")`, or `"any"` to fire on any speech, as Silero does | `clean.enabled = True/False`, live during the call |
| Cost | ≈0.2× real time | ≈0.16× real time, plus 48 ms of delay on the STT audio |

With the VAD alone, Speechmatics still hears and may transcribe the background. Turns open and close only on the caller. Adding the cleaner also keeps background words out of the transcript. See `examples/livekit_speechmatics_agent.py`.

## Results (test sets, activation threshold 0.5, Silero's LiveKit event logic for every model)

Silero, TEN VAD and FireRedVAD (Stream-VAD) are scored the same way as ours. In "primary" rows, only near speech counts as speech, so a baseline that fires on a background talker is charged a false trigger.

- **turn recall**: share of caller turns that get a START_OF_SPEECH.
- **false/min**: START_OF_SPEECH events with no caller speech.
- **EOU ≤1.5 s**: END_OF_SPEECH arrives within 1.5 s of the caller stopping.
- **early EOS**: the turn is cut while the caller is still talking.

**Simulated calls, primary speaker** (rooms with far talkers, TV and noise; 1,000 clips):

| | precision | F1 | turn recall | false/min | EOU ≤1.5 s |
|---|---|---|---|---|---|
| **ours** | **0.849** | **0.842** | 0.951 | **2.23** | **0.850** |
| Silero | 0.652 | 0.723 | 0.905 | 2.42 | 0.660 |
| TEN VAD | 0.576 | 0.667 | 0.928 | 2.46 | 0.459 |
| FireRedVAD | 0.579 | 0.691 | 0.968 | 3.18 | 0.631 |

**One-word answers** ("yes", "no", "stop", … in noise and background speech):

| | precision | F1 | turn recall | false/min |
|---|---|---|---|---|
| **ours** | **0.750** | **0.740** | **0.949** | 1.17 |
| Silero | 0.615 | 0.582 | 0.819 | 0.65 |
| TEN VAD | 0.486 | 0.540 | 0.877 | 0.66 |
| FireRedVAD | 0.527 | 0.586 | 0.939 | 1.11 |

**Real meetings, AMI headset mic** (near = the wearer; far = the others, who leak into the headset):

| | precision | F1 | turn recall | false/min | early EOS / turn |
|---|---|---|---|---|---|
| **ours** | **0.734** | **0.814** | 0.942 | 2.77 | **0.09** |
| Silero | 0.505 | 0.614 | 0.947 | 2.85 | 0.55 |
| TEN VAD | 0.402 | 0.544 | 0.976 | 2.65 | 0.12 |
| FireRedVAD | 0.542 | 0.627 | 0.944 | **1.36** | 0.64 |

**Real meetings, AMI distant mic** (nobody is near):

| | false near triggers / min | any-speech F1 |
|---|---|---|
| **ours** | **0.11** | **0.943** |
| Silero | 7.95 | 0.816 |
| TEN VAD | 4.83 | 0.846 |
| FireRedVAD | 8.54 | 0.729 |

**Threshold 0.6** (`activation_threshold=0.6`):

- Simulated: precision rises to 0.885 and false/min falls to 1.87.
- AMI headset: precision 0.787, false/min 2.22.
- One-word turn recall falls to 0.924, below FireRed's 0.939.

The default stays at 0.5 because short replies matter most. The full numbers are in `vad/results/eval_C.json` (0.5) and `eval_C6.json` (0.6).

## Limits

- **Agent playback is "near".** If the agent's own TTS comes out of a loudspeaker next to the mic (as in the sample calls), it is scored as near speech, as Silero scores it. Use echo cancellation (WebRTC AEC, LiveKit's noise/echo cancellation, a headset) or gate the VAD while the agent speaks.
- **Very short, quiet replies are still the hardest case.** "Hi" said softly off-axis was below 0.5 for every model tested.
- **AMI headset false triggers** (2.8/min) are mostly loud crosstalk from the next seat. FireRedVAD fires less often here but cuts turns early 7× as often.
- **Only real-data source is AMI.** The test meetings (ES2004, IS1009, TS3003, EN2002) are held out. Phone lines, other languages and accents will differ.
- **16 kHz only.** LiveKit resamples for you.

## Try it in the browser

`web/` holds a demo page that runs the same two ONNX files in the browser (onnxruntime-web, one wasm thread, about 0.45x real time). It shows near / far / non-speech live, plays the audio original or filtered, and shows LiveKit's START / END events:

```bash
python web/serve.py                     # http://localhost:8000, microphone works here
python web/serve.py --audio calls/      # also list a folder of recordings
```

The browser port matches the Python package: probabilities within 0.0006, identical labels on every frame, filtered audio within 0.01% RMS.

## Retraining

Scripts are in `vad/train/`. Model C was trained on a single-GPU RunPod pod.

1. Data:
   - LibriSpeech train-other-500 / dev / test
   - Speech Commands (single words)
   - MUSAN noise and music, RIRS_NOISES, ESC-50
   - AMI ihm/sdm from `diarizers-community/ami` (`hf_ami_prep.py`)
2. `sim.py --split train --n 30000 --gpu 1 --workers 14`: pyroomacoustics rooms (near talker 3 cm–0.8 m, far talkers 1.5–7 m, TV, noise, phone-channel augmentation). Labels come from the dry signals and features from Nearfield on the GPU. Use `--force words` for one-word clips.
3. `train.py --feats … --epochs 20 --short-w 2` weights short near segments and turn onsets ×2.
4. `export_onnx.py`, `calibrate.py` (threshold sweep on dev), `evaluate.py` (all baselines).

`vad/pod/` holds the small HTTP agent used to drive the RunPod pod.
