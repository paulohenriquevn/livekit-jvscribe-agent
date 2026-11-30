"""Voice agent in Brazilian Portuguese whose speech-to-text runs on the local CPU.

jvscribe transcribes the user's speech with no network call. `VOICE_STACK` picks the rest:

- `openai` (default): OpenAI answers and speaks, and the same audio also goes to a cloud STT,
  only for the side-by-side comparison shown by the web panel. The agent never reads the
  cloud transcript.
- `local`: a local OpenAI-compatible LLM server answers and Piper speaks, so no audio or text
  leaves the machine and there is no cloud comparison.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncGenerator, AsyncIterable, Callable
from typing import Any

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    ModelSettings,
    cli,
    llm,
    stt,
)
from livekit.agents.voice.events import AgentStateChangedEvent, ConversationItemAddedEvent
from livekit.agents.voice.io import TimedString
from livekit.plugins import openai, silero

from livekit_jvscribe import JvscribeSTT
from livekit_piper import PiperTTS
from livekit_piper.tts import DEFAULT_VOICE

load_dotenv()

logger = logging.getLogger("jvscribe-agent")

PANEL_TOPIC = "jvscribe-panel"
LOCAL_SOURCE = "jvscribe"
CLOUD_SOURCE = "openai"

VOICE_STACK_VAR = "VOICE_STACK"
OPENAI_STACK = "openai"
LOCAL_STACK = "local"
LOCAL_LLM_BASE_URL = "http://127.0.0.1:8081/v1"
LOCAL_LLM_MODEL = "gemma-4-E2B-it"


class UnknownVoiceStackError(ValueError):
    """`VOICE_STACK` holds a value other than `openai` or `local`."""


def voice_stack() -> str:
    """The stack chosen by `VOICE_STACK`, `openai` when unset."""
    stack = os.environ.get(VOICE_STACK_VAR, OPENAI_STACK)
    if stack not in (OPENAI_STACK, LOCAL_STACK):
        raise UnknownVoiceStackError(
            f"{VOICE_STACK_VAR}={stack!r} is not supported, use {OPENAI_STACK!r} or {LOCAL_STACK!r}"
        )
    return stack

INSTRUCTIONS = """\
Você é uma assistente de voz que conversa em português do Brasil.
Responda em uma ou duas frases curtas, em tom de conversa, sem listas, sem markdown e sem emoji.
O que a pessoa fala chega a você por um reconhecedor de fala que erra nomes próprios e palavras
raras. Quando uma palavra parecer trocada, deduza pelo contexto; se não der, peça para repetir.
"""

LOCAL_GREETING = "Oi! Como posso te ajudar?"

Publish = Callable[[dict[str, Any]], None]


class CloudTranscriber:
    """Feeds the user's audio to a cloud STT and reports each final transcript."""

    def __init__(self, *, cloud_stt: stt.STT, vad: silero.VAD, publish: Publish) -> None:
        self._adapter = stt.StreamAdapter(stt=cloud_stt, vad=vad)
        self._publish = publish
        self._stream: stt.RecognizeStream | None = None
        self._reader: asyncio.Task[None] | None = None
        self._stopped = False

    def push_frame(self, frame: rtc.AudioFrame) -> None:
        if self._stopped:
            return
        if self._stream is None:
            self._stream = self._adapter.stream()
            self._reader = asyncio.create_task(self._read(self._stream))
        self._stream.push_frame(frame)

    async def _read(self, stream: stt.RecognizeStream) -> None:
        try:
            async for event in stream:
                if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT and event.alternatives:
                    self._publish(
                        {
                            "type": "transcript",
                            "source": CLOUD_SOURCE,
                            "final": True,
                            "text": event.alternatives[0].text,
                            "at": time.time(),
                        }
                    )
        except Exception as error:
            # The comparison is a side channel: the conversation goes on without it, and the
            # panel shows that the cloud column stopped and why.
            self._stopped = True
            logger.exception("cloud STT comparison stopped")
            self._publish({"type": "comparison_error", "source": CLOUD_SOURCE, "error": str(error)})

    async def aclose(self) -> None:
        if self._stream is not None:
            await self._stream.aclose()
        if self._reader is not None:
            await asyncio.gather(self._reader, return_exceptions=True)


class Assistant(Agent):
    def __init__(
        self,
        *,
        cloud: CloudTranscriber | None,
        publish: Publish,
        fixed_greeting: str | None = None,
    ) -> None:
        """
        Args:
            fixed_greeting: spoken as is, instead of asking the LLM for a greeting. A local
                LLM keeps the prompt it has already read, and a greeting generated from extra
                instructions makes it read the whole conversation again on the first question.
        """
        super().__init__(instructions=INSTRUCTIONS)
        self._cloud = cloud
        self._publish = publish
        self._fixed_greeting = fixed_greeting
        self._warm_up: asyncio.Task[None] | None = None

    async def on_enter(self) -> None:
        if self._fixed_greeting is None:
            self.session.generate_reply(
                instructions="Cumprimente em uma frase e pergunte como pode ajudar."
            )
            return
        self.session.say(self._fixed_greeting)
        self._warm_up = asyncio.create_task(self._read_prompt_ahead(self._fixed_greeting))

    async def _read_prompt_ahead(self, greeting: str) -> None:
        """Makes the local LLM read the instructions while the greeting is being spoken."""
        chat_ctx = llm.ChatContext()
        chat_ctx.add_message(role="system", content=INSTRUCTIONS)
        chat_ctx.add_message(role="assistant", content=greeting)
        chat_ctx.add_message(role="user", content="oi")
        try:
            async with self.session.llm.chat(chat_ctx=chat_ctx) as stream:
                async for _ in stream:
                    break
        except Exception:
            # Only the first answer gets slower without it, so the conversation goes on.
            logger.exception("local LLM warm-up failed")

    async def stt_node(
        self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings
    ) -> AsyncGenerator[stt.SpeechEvent | str, None]:
        async def shared_audio() -> AsyncGenerator[rtc.AudioFrame, None]:
            async for frame in audio:
                if self._cloud is not None:
                    self._cloud.push_frame(frame)
                yield frame

        async for event in Agent.default.stt_node(self, shared_audio(), model_settings):
            if isinstance(event, stt.SpeechEvent) and event.alternatives:
                data = event.alternatives[0]
                is_final = event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
                if is_final or event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
                    self._publish(
                        {
                            "type": "transcript",
                            "source": LOCAL_SOURCE,
                            "final": is_final,
                            "text": data.text,
                            "at": time.time(),
                            **(data.metadata or {}),
                        }
                    )
            yield event

    async def transcription_node(
        self, text: AsyncIterable[str | TimedString], model_settings: ModelSettings
    ) -> AsyncGenerator[str | TimedString, None]:
        """Sends the answer to the panel while it is written, so the caption follows the voice."""
        self._publish({"type": "answer", "event": "start"})
        async for delta in text:
            self._publish({"type": "answer", "event": "delta", "text": str(delta)})
            yield delta


def turn_metrics(event: ConversationItemAddedEvent) -> dict[str, Any] | None:
    """The latency figures LiveKit attaches to a finished user or assistant turn."""
    item = event.item
    if getattr(item, "type", None) != "message" or item.role not in ("user", "assistant"):
        return None
    return {
        "type": "turn",
        "role": item.role,
        "text": item.text_content or "",
        "metrics": dict(item.metrics or {}),
    }


def prewarm(proc: JobProcess) -> None:
    """Loads the models once per worker process, so a new room does not wait for them."""
    proc.userdata["vad"] = silero.VAD.load()
    proc.userdata["stt"] = JvscribeSTT()
    if voice_stack() == LOCAL_STACK:
        proc.userdata["tts"] = PiperTTS(voice=os.environ.get("PIPER_VOICE", DEFAULT_VOICE))


server = AgentServer(setup_fnc=prewarm)


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    pending: set[asyncio.Task[None]] = set()

    def publish(message: dict[str, Any]) -> None:
        task = asyncio.create_task(
            ctx.room.local_participant.publish_data(
                json.dumps(message, ensure_ascii=False), topic=PANEL_TOPIC
            )
        )
        pending.add(task)
        task.add_done_callback(pending.discard)

    vad: silero.VAD = ctx.proc.userdata["vad"]
    cloud: CloudTranscriber | None = None
    cloud_model: str | None = None
    fixed_greeting: str | None = None
    if voice_stack() == LOCAL_STACK:
        llm_model = os.environ.get("LOCAL_LLM_MODEL", LOCAL_LLM_MODEL)
        # The local server checks no key, but the client refuses to start without one.
        answer_llm = openai.LLM(
            model=llm_model,
            base_url=os.environ.get("LOCAL_LLM_BASE_URL", LOCAL_LLM_BASE_URL),
            api_key="local",
        )
        speech = ctx.proc.userdata["tts"]
        fixed_greeting = LOCAL_GREETING
    else:
        llm_model = os.environ.get("OPENAI_LLM_MODEL", "gpt-4.1-mini")
        answer_llm = openai.LLM(model=llm_model)
        speech = openai.TTS(instructions="Fale em português do Brasil, em tom natural de conversa.")
        cloud_model = os.environ.get("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe")
        cloud = CloudTranscriber(
            cloud_stt=openai.STT(model=cloud_model, language="pt", use_realtime=False),
            vad=vad,
            publish=publish,
        )
        ctx.add_shutdown_callback(cloud.aclose)

    session = AgentSession(
        stt=ctx.proc.userdata["stt"],
        llm=answer_llm,
        tts=speech,
        vad=vad,
        # Both choices keep the turn logic on this machine: the default interruption model
        # is a LiveKit Cloud service, which a local server cannot reach.
        turn_handling={"turn_detection": "vad", "interruption": {"mode": "vad"}},
    )

    @session.on("conversation_item_added")
    def on_item(event: ConversationItemAddedEvent) -> None:
        message = turn_metrics(event)
        if message is not None:
            publish(message)

    @session.on("agent_state_changed")
    def on_state(event: AgentStateChangedEvent) -> None:
        publish({"type": "state", "state": event.new_state})

    publish(
        {
            "type": "models",
            "stack": voice_stack(),
            "local": session.stt.model,
            "cloud": cloud_model,
            "llm": llm_model,
            "tts": speech.model,
        }
    )
    await session.start(
        room=ctx.room,
        agent=Assistant(cloud=cloud, publish=publish, fixed_greeting=fixed_greeting),
    )


if __name__ == "__main__":
    cli.run_app(server)
