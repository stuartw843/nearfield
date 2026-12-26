"""Primary-speaker VAD for LiveKit Agents: a drop-in for `silero.VAD` that only reacts to the voice close to the mic.

Background talkers, a TV or a room of babble do not start a turn and do not keep one open, so the end of the
caller's turn is signalled on time. With the Speechmatics plugin in EXTERNAL turn detection mode, each
END_OF_SPEECH from this VAD makes the plugin call `finalize()`, i.e. it forces Speechmatics' end of utterance:

    from livekit.plugins import speechmatics
    from nearfield.livekit import VAD

    vad = VAD.load()                                        # in prewarm: loads the models once per process
    stt = speechmatics.STT(turn_detection_mode=speechmatics.TurnDetectionMode.EXTERNAL, vad=vad)
    session = AgentSession(stt=stt, vad=vad, ...)           # the same VAD for barge-in / interruptions

The event logic is Silero's own LiveKit stream (same options, same START_OF_SPEECH / INFERENCE_DONE / END_OF_SPEECH
events, prefix padding and speech buffers); only the model underneath is replaced. Requires livekit-plugins-silero.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from livekit import agents
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given
from livekit.plugins.silero import vad as _silero

from .primary_vad import THRESHOLD, PrimaryVAD

SPEECH_CHECK = 0.5


class _Model:
    """Adapter with the interface Silero's VADStream expects from its OnnxModel.

    With speech_check=t, the primary-speaker probability is scaled by min(1, silero / t) on the same 32 ms window:
    Silero vetoes non-speech sounds (taps, birds, coughs) that the near/far head can mistake for close speech,
    and the head still decides near vs far.
    """

    def __init__(self, sessions, primary: str, speech_check: float | None = None, silero_session=None):
        self._v = PrimaryVAD(primary=primary, sessions=sessions)
        self._check, self._sil_sess = speech_check, silero_session
        self._sil = None
        if self._check:
            self._sil = _silero.onnx_model.OnnxModel(onnx_session=self._sil_sess, sample_rate=16000)

    sample_rate = 16000
    window_size_samples = 512
    context_size = 0

    def reset(self) -> None:
        self._v.reset()
        if self._check:
            self._sil = _silero.onnx_model.OnnxModel(onnx_session=self._sil_sess, sample_rate=16000)

    def __call__(self, x: np.ndarray) -> float:
        p = self._v(x)
        if self._sil is not None:
            p *= min(1.0, float(self._sil(x)) / self._check)
        return p


class VAD(_silero.VAD):
    """Nearfield primary-speaker VAD (near-field speech only by default)."""

    @classmethod
    def load(
        cls,
        *,
        primary: Literal["near", "any"] = "near",
        min_speech_duration: float = 0.05,
        min_silence_duration: float = 0.55,
        prefix_padding_duration: float = 0.5,
        max_buffered_speech: float = 60.0,
        activation_threshold: float = THRESHOLD,
        deactivation_threshold: NotGivenOr[float] = NOT_GIVEN,
        threads: int = 1,
        speech_check: float | None = SPEECH_CHECK,
    ) -> "VAD":
        """Same options and defaults as `silero.VAD.load` (activation 0.5, deactivation = activation - 0.15). Raise
        activation_threshold to 0.6 for fewer false starts in noisy rooms, at the cost of more missed one-word replies.

        primary: "near" (default) reacts only to the primary speaker; "any" to any speech, near or far.
        threads: onnxruntime threads per model call.
        speech_check: Silero probability at which the primary-speaker probability counts in full (it is scaled by
            min(1, silero / speech_check)); None turns the check off. Cuts false starts on real non-speech sounds.
        """
        if is_given(deactivation_threshold) and deactivation_threshold <= 0:
            raise ValueError("deactivation_threshold must be greater than 0")
        opts = _silero._VADOptions(
            min_speech_duration=min_speech_duration,
            min_silence_duration=min_silence_duration,
            prefix_padding_duration=prefix_padding_duration,
            max_buffered_speech=max_buffered_speech,
            activation_threshold=activation_threshold,
            deactivation_threshold=deactivation_threshold if is_given(deactivation_threshold) else max(activation_threshold - 0.15, 0.01),
            sample_rate=16000,
        )
        sil = _silero.onnx_model.new_inference_session(force_cpu=True) if speech_check else None
        return cls(sessions=PrimaryVAD.load_sessions(threads), opts=opts, primary=primary, speech_check=speech_check,
                   silero_session=sil)

    def __init__(self, *, sessions, opts, primary: str = "near", speech_check: float | None = None,
                 silero_session=None) -> None:
        agents.vad.VAD.__init__(self, capabilities=agents.vad.VADCapabilities(update_interval=0.032))
        import weakref
        self._sessions = sessions
        self._opts = opts
        self._primary = primary
        self._check, self._sil_sess = speech_check, silero_session
        self._streams = weakref.WeakSet()

    @property
    def model(self) -> str:
        return f"nearfield-primary-vad-{self._primary}"

    @property
    def provider(self) -> str:
        return "nearfield"

    def stream(self) -> _silero.VADStream:
        s = _silero.VADStream(self, self._opts, _Model(self._sessions, self._primary, self._check, self._sil_sess))
        self._streams.add(s)
        return s


class CleanAudio:
    """Nearfield voice isolation for the audio LiveKit sends to STT, with an on/off switch.

    The VAD above only decides *when* the caller is talking; the STT still hears the whole room. Put this in front
    of the STT to remove background voices, TV and noise from what gets transcribed:

        clean = CleanAudio()                       # enabled=True by default

        class MyAgent(Agent):
            async def stt_node(self, audio, model_settings):
                async for ev in Agent.default.stt_node(self, clean(audio), model_settings):
                    yield ev

        clean.enabled = False                      # at any time: raw audio goes to STT again (and back with True)

    Frames always come out mono at 16 kHz, cleaned or not, so the STT never sees a sample-rate change. Cleaning
    adds 48 ms of delay and costs about 0.16 x real time on one CPU thread (the same model the VAD runs).
    post: Nearfield clean-up setting ("default", "level", "none" or a Post).
    """

    SR = 16000

    def __init__(self, enabled: bool = True, post="default", threads: int = 1):
        from .core import Nearfield

        self.enabled = enabled
        self._nf = Nearfield(post=post, threads=threads)

    def __call__(self, audio):
        return self._run(audio)

    async def _run(self, audio):
        from livekit import rtc

        self._nf.reset()
        resampler: rtc.AudioResampler | None = None
        src_sr = None
        was_on = self.enabled
        async for frame in audio:
            if not isinstance(frame, rtc.AudioFrame):
                yield frame
                continue
            if frame.sample_rate != src_sr:
                src_sr = frame.sample_rate
                resampler = None if src_sr == self.SR else rtc.AudioResampler(src_sr, self.SR, num_channels=1)
            x = np.frombuffer(frame.data, dtype=np.int16).reshape(-1, frame.num_channels)
            x = (x.mean(axis=1) if frame.num_channels > 1 else x[:, 0]).astype(np.int16)
            mono = rtc.AudioFrame(x.tobytes(), src_sr, 1, len(x))
            for f in (resampler.push(mono) if resampler else [mono]):
                y = np.frombuffer(f.data, dtype=np.int16).astype(np.float32) / 32768.0
                on = self.enabled
                if on and not was_on:
                    self._nf.reset()                 # start clean from the switch-on point
                was_on = on
                if on:
                    y = self._nf.process(y)
                    if not len(y):
                        continue
                out = np.clip(y * 32768.0, -32768, 32767).astype(np.int16)
                yield rtc.AudioFrame(out.tobytes(), self.SR, 1, len(out))
