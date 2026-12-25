"""LiveKit voice agent: Speechmatics STT whose end of utterance is forced by the Nearfield primary-speaker VAD.

The VAD only fires on the voice close to the mic. When the caller stops talking it emits END_OF_SPEECH after
`min_silence_duration`, even if a TV or a colleague keeps talking in the background, and the Speechmatics
plugin (EXTERNAL turn detection) turns that into a forced end of utterance: final transcript now.

    pip install "nearfield[livekit] @ git+https://github.com/ground-state-foundry/nearfield"
    pip install livekit-agents livekit-plugins-speechmatics livekit-plugins-openai
    SPEECHMATICS_API_KEY=... LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=... OPENAI_API_KEY=... \
        python livekit_speechmatics_agent.py dev
"""
from livekit.agents import Agent, AgentSession, JobContext, JobProcess, WorkerOptions, cli
from livekit.plugins import openai, speechmatics

from nearfield.livekit import VAD, CleanAudio


class CallerAgent(Agent):
    """Optionally strips background voices / TV / noise from the audio Speechmatics transcribes."""

    def __init__(self, clean: CleanAudio, **kw):
        super().__init__(**kw)
        self.clean = clean                 # self.clean.enabled = False/True toggles it live

    async def stt_node(self, audio, model_settings):
        async for ev in Agent.default.stt_node(self, self.clean(audio), model_settings):
            yield ev


def prewarm(proc: JobProcess):
    # Loads Nearfield and the VAD head once per worker process; every call gets its own stream state.
    proc.userdata["vad"] = VAD.load(
        min_silence_duration=0.4,      # how long the caller must be quiet before the turn is closed
        min_speech_duration=0.05,      # keeps one-word answers ("yes", "no", "yeah")
    )


async def entrypoint(ctx: JobContext):
    vad = ctx.proc.userdata["vad"]
    stt = speechmatics.STT(
        turn_detection_mode=speechmatics.TurnDetectionMode.EXTERNAL,
        vad=vad,                       # END_OF_SPEECH -> finalize(): Speechmatics force end of utterance
    )
    session = AgentSession(
        stt=stt,
        vad=vad,                       # the same detector for barge-in: background voices do not interrupt the agent
        llm=openai.LLM(model="gpt-4.1-mini"),
        tts=openai.TTS(),
    )
    agent = CallerAgent(
        CleanAudio(enabled=True),          # False: the VAD still ignores background talk, but STT hears it
        instructions="You are a helpful voice assistant. Keep answers short.",
    )
    await session.start(agent=agent, room=ctx.room)
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
