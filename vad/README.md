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

- The head has 278k parameters and is a 1.1 MB ONNX file: `src/nearfield/primary-vad-v2.onnx` (model D: model C fine-tuned for real calls, see below).
- In LiveKit, Silero runs alongside as a **speech check**: the near probability is scaled by min(1, silero / 0.5) on the same 32 ms window (`VAD.load(speech_check=0.5)`, `None` turns it off). Silero vetoes non-speech sounds; our head still decides near vs far.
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

## Results, model C (simulated and AMI test sets, threshold 0.5, Silero's LiveKit event logic for every model)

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

## Real audio, no background speech (unseen corpora)

Validation for the plain voice-agent case: one person talking, no other voices. None of these corpora were used in training.

- **MINDS-14**: real phone calls to a banking bot (en-US/GB/AU, 450 calls, 88 min, narrowband)
- **FLEURS** en-US test: read speech on laptop/phone mics (250 clips, 55 min)
- **Words**: one-word answers, Multilingual Spoken Words en test plus spoken digits (500 clips, 34 min)
- **FSD50K eval**: real non-speech sounds (49 min of noise, 6 min of coughs, breaths, laughs and other mouth sounds)

Labels come from MMS-300m forced alignment (word ±40 ms, pauses ≤250 ms filled). Every clip has 1–1.5 s of room tone before and 2 s after. Our probabilities are shifted one 32 ms window late to match streaming. All models use LiveKit's Silero event logic at 0.5. Built with `vad/train/real_prep.py`, scored with `real_eval.py` / `real_compare.py`; numbers are in `vad/results/real_D.json`.

| Set | Model | Precision | F1 | Turn recall | False starts /min | Early EOS /turn | EOU ≤1.5 s |
|---|---|---|---|---|---|---|---|
| MINDS-14 | Silero | 0.868 | **0.900** | 1.000 | 0.48 | **0.056** | **0.940** |
| | C (previous) | 0.840 | 0.856 | 0.987 | 0.93 | 0.094 | 0.857 |
| | **D + speech check** | **0.869** | 0.872 | 0.999 | **0.47** | 0.096 | 0.924 |
| FLEURS | Silero | 0.962 | **0.955** | 1.000 | **0.02** | **0.020** | 0.976 |
| | C | 0.920 | 0.886 | 0.997 | 0.24 | 0.125 | 0.862 |
| | **D + speech check** | **0.967** | 0.948 | 1.000 | **0.02** | 0.044 | **0.980** |
| Words | Silero | **0.727** | **0.758** | 0.994 | **0.15** | 0.000 | **0.980** |
| | C | 0.524 | 0.632 | **0.998** | 1.03 | 0.002 | 0.944 |
| | **D + speech check** | 0.697 | 0.730 | 0.996 | 0.30 | 0.000 | 0.978 |
| Noise | Silero / TEN / FireRed | | | | 0.25 / 6.15 / 2.40 | | |
| | C → **D + check** | | | | 1.86 → **0.18** | | |
| Mouth sounds | Silero / TEN / FireRed | | | | 4.03 / 12.26 / 11.03 | | |
| | C → **D + check** | | | | 8.58 → **2.80** | | |

What changed, and why:

- **Model C lost real speech to "far".** On narrowband calls and arm's-length laptop mics, 6–9% of the caller's speech frames were labelled far, which cut turns early (FLEURS early EOS 0.125). Model D fine-tunes C (8 epochs on CPU, lr 5e-4) on 5,000 new clips: primary talker out to 1.2 m, 30% of callers at −60…−42 dB, phone band on 50% of clips, more clips with no background talker, and FSD50K *dev* non-speech sounds as negatives (`VAD_SIM_V2=1 sim.py`). Background-speech rejection is unchanged on a fresh simulated test: primary F1 0.827 vs 0.823 for C, against Silero's 0.709.
- **Quiet sounds triggered near speech.** The head judges by spectral shape, not loudness, so faint low-frequency sounds 30–60 dB below the voice could look like close speech. A level gate (`LevelGate`) was tried and rejected: any absolute floor also drops genuinely quiet callers (FLEURS F1 0.886 → 0.655 at −55 dB, → 0.871 even at −65 dB). The Silero speech check fixes it instead. On the sample calls the spurious near spikes in the first second fall from 0.89 to 0.13 and from 0.40 to 0.05, and false starts on real noise fall from 1.86 to 0.18/min, below Silero. `LevelGate` remains available as an opt-in (`PrimaryVAD(gate=True)`) but is off by default.
- **Where Silero is still ahead:** turns cut early on phone calls (0.096 vs 0.056 per turn) and frame recall on narrowband speech (0.876 vs 0.934). Closing this needs real telephone training data, not more simulation.

## Limits

- **Agent playback is "near".** If the agent's own TTS comes out of a loudspeaker next to the mic (as in the sample calls), it is scored as near speech, as Silero scores it. Use echo cancellation (WebRTC AEC, LiveKit's noise/echo cancellation, a headset) or gate the VAD while the agent speaks.
- **Very short, quiet replies are still the hardest case.** "Hi" said softly off-axis was below 0.5 for every model tested.
- **AMI headset false triggers** (2.8/min) are mostly loud crosstalk from the next seat. FireRedVAD fires less often here but cuts turns early 7× as often.
- **Real training data is only AMI.** The test meetings (ES2004, IS1009, TS3003, EN2002) are held out. Real phone calls were used only for testing (above). Other languages and accents will differ.
- **16 kHz only.** LiveKit resamples for you.

## Try it in the browser

`web/` holds a demo page that runs the same ONNX files (Nearfield, the head and Silero for the speech check, which can be switched off) in the browser (onnxruntime-web, one wasm thread, about 0.45x real time). It shows near / far / non-speech live, plays the audio original or filtered, and shows LiveKit's START / END events:

```bash
python web/serve.py                     # http://localhost:8000, microphone works here
python web/serve.py --audio calls/      # also list a folder of recordings
```

The browser port matches the Python package: probabilities within 0.0006, identical labels on every frame, filtered audio within 0.01% RMS.

## Retraining

Scripts are in `vad/train/`. Model C was trained on a single-GPU RunPod pod; model D was fine-tuned from it on CPU (`VAD_SIM_V2=1 sim.py --n 5000`, then `train.py --init runC.pt --lr 5e-4 --epochs 8 --bs 32 --short-w 2`).

1. Data:
   - LibriSpeech train-other-500 / dev / test
   - Speech Commands (single words)
   - MUSAN noise and music, RIRS_NOISES, ESC-50
   - AMI ihm/sdm from `diarizers-community/ami` (`hf_ami_prep.py`)
2. `sim.py --split train --n 30000 --gpu 1 --workers 14`: pyroomacoustics rooms (near talker 3 cm–0.8 m, far talkers 1.5–7 m, TV, noise, phone-channel augmentation). Labels come from the dry signals and features from Nearfield on the GPU. Use `--force words` for one-word clips.
3. `train.py --feats … --epochs 20 --short-w 2` weights short near segments and turn onsets ×2.
4. `export_onnx.py`, `calibrate.py` (threshold sweep on dev), `evaluate.py` (all baselines).

`vad/pod/` holds the small HTTP agent used to drive the RunPod pod.
