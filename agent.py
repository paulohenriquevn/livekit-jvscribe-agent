"""Voice agent in Brazilian Portuguese whose speech-to-text runs on the local CPU.

jvscribe transcribes the user's speech with no network call and feeds the live caption. With
`FINAL_STT_MODEL` set, a Whisper model, also on the CPU, transcribes each finished utterance again
and the agent answers from that text: `small` makes about half the word errors of jvscribe and
costs about a second and more than a gigabyte of memory, so it is off by default.
`VOICE_STACK` picks the rest:

- `openai` (default): OpenAI answers and speaks, and the same audio also goes to a cloud STT,
  only for the side-by-side comparison shown by the web panel. The agent never reads the
  cloud transcript.
- `local`: a local OpenAI-compatible LLM server answers and Piper speaks, so no audio leaves
  the machine and there is no cloud comparison.

In both stacks the agent can look up the time, the weather, an exchange rate and the web. Those
lookups are the only network calls of the `local` stack, and they carry the search terms only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    APIConnectOptions,
    JobContext,
    JobProcess,
    ModelSettings,
    RunContext,
    ToolError,
    cli,
    function_tool,
    llm,
    stt,
)
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.agents.voice.events import (
    AgentStateChangedEvent,
    ConversationItemAddedEvent,
)
from livekit.agents.voice.io import TimedString
from livekit.agents.voice.tool_executor import ToolHandlingOptions
from livekit.plugins import openai, silero

import assistant_tools
from gemma_tool_text import tool_calls_from_text, tool_history_as_text
from livekit_faster_whisper import FasterWhisperSTT
from livekit_jvscribe import JvscribeSTT
from livekit_piper import PiperTTS
from livekit_piper.tts import DEFAULT_VOICE

load_dotenv()

logger = logging.getLogger("jvscribe-agent")

PANEL_TOPIC = "jvscribe-panel"
LOCAL_SOURCE = "jvscribe"
REFINED_SOURCE = "refined"
FINAL_STT_OFF = "off"
# Audio kept before the recognizer reports speech: it reports after the first word is decoded.
REFINE_PREROLL_SECONDS = 2.0
# Longest utterance transcribed again. Whisper reads at most 30 s at a time.
REFINE_MAX_SECONDS = 28.0
# Conversation items a local LLM reads besides the instructions, about three turns with a
# lookup each. Its context is fixed (4096 tokens by default) and a turn with a search adds
# about 500, so an unbounded history made every request fail after six to eight lookups.
LOCAL_HISTORY_ITEMS = 12
# Loading the models took 29 s on a busy laptop and downloads them on the first run. The
# default of 10 s kills the process, and then nobody joins the room.
MODEL_LOADING_TIMEOUT_SECONDS = 300.0

# A web search that takes longer than SEARCH_GRACE_SECONDS goes on in the background (LiveKit
# async tools): its progress update hands the turn back, the agent says it is searching,
# and the result is spoken when it arrives. A faster one is answered directly, because
# saying "I am searching" takes the LLM and the TTS longer than the search took. The other
# lookups answer in about a second and never go to the background.
SEARCH_GRACE_SECONDS = 2.5
SEARCH_STARTED = "buscando na web por {query}"
SEARCH_STILL_RUNNING = "Ainda estou buscando, só mais um instante."
SEARCH_FILLER_DELAY_SECONDS = 4.0
SEARCH_FILLER_INTERVAL_SECONDS = 8.0
SEARCH_FILLER_MAX = 2

# What the LLM reads around a background lookup, in the language it answers in.
TOOL_HANDLING: ToolHandlingOptions = {
    "async_options": {
        "update_template": (
            "A ferramenta `{function_name}` avisou: {message}.\n"
            "A consulta ainda não terminou. Diga em uma frase curta que está buscando e que "
            "já volta com a resposta. Não invente nenhum resultado."
        ),
        "reply_at_tail_template": (
            "Chegou o resultado da consulta que estava em andamento. Responda agora com ele, "
            "seguindo a orientação que veio junto do resultado."
        ),
        "reply_maybe_covered_template": (
            "Chegou o resultado de uma consulta que estava em andamento. Se você já disse tudo "
            "o que ele traz, não responda nada. Senão, diga só o que falta, seguindo a "
            "orientação que veio junto do resultado."
        ),
    }
}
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


# A 2-billion-parameter model only calls tools reliably when the rule comes first, is categorical
# and nothing competes with it. Right tool on 22 short written commands, Gemma 4 E2B at
# temperature 0.2: this text, 21 (twice); the same text without the widened list of subjects and
# the three examples, 9; with tool names in it, 12, because the model writes the name as plain
# text; with a section on how to phrase each kind of answer, 13, because the model then writes an
# answer in that format from memory. One more example ("explique Docker") dropped it to 16 and 17.
# So this text only decides what to do, and how to phrase the answer travels with each tool
# result, in `ANSWER_GUIDES`. Measure before changing a word.
INSTRUCTIONS = """\
Você é uma assistente de voz em português do Brasil.

Você não sabe a hora, a data, o clima, a cotação de moedas, as notícias, fatos atuais nem o que são
tecnologias, produtos e empresas. Nunca responda essas coisas de memória. Sempre que a pessoa falar
de hora ou data, tempo ou clima, dólar, euro ou outra moeda, notícias, pessoas em cargos, resultados
de esporte, pedir uma pesquisa ou pedir para explicar o que é alguma coisa, chame a ferramenta certa
imediatamente, sem avisar e sem perguntar nada antes. A pessoa fala pouco, como quem dá um comando:
"notícias" quer dizer as últimas notícias do Brasil, "dólar" quer dizer a cotação do dólar, "tempo
em SP" quer dizer a previsão do tempo em São Paulo.

Para cumprimento, agradecimento, piada, conta ou conselho, responda direto, sem ferramenta.

Depois que o resultado de uma ferramenta chegar, responda usando só o que ele diz e siga a
orientação que vem junto dele. Fale em frases corridas, sem listas e sem emoji.

O texto da pessoa vem de um reconhecedor de fala que erra nomes próprios; deduza pelo contexto.
"""

ANSWER_RULES = (
    "Use só o que está acima, sem inventar. Fale em frases curtas e corridas, sem símbolos e sem "
    "endereços de sites. Não faça introdução, não repita a pergunta e não ofereça ajuda no fim."
)
# How to phrase the answer, appended to the tool result so it is the last thing the model reads.
# The guides keep an answer under about fifteen seconds of speech: the full forecast took fifty.
# How many news items are read is decided by `assistant_tools.NEWS_SPOKEN`, not asked here, so
# the model is never told to list more items than it was given.
ANSWER_GUIDES = {
    assistant_tools.NEWS_KIND: (
        "Responda agora com as notícias acima, uma frase curta para cada uma, de até quinze "
        "palavras, na ordem, começando cada frase por Primeira, Segunda e assim por diante. Não "
        "fale de notícia que não está acima. " + ANSWER_RULES
    ),
    "weather": (
        "Se a pessoa perguntou uma coisa só, como se vai chover, a umidade, o vento ou um dia "
        "certo, responda só isso em uma frase. Senão, responda em três frases curtas: a "
        "temperatura e o céu de agora; a máxima, a mínima e a chance de chuva de hoje; e o mesmo "
        "de amanhã. " + ANSWER_RULES
    ),
    assistant_tools.WEB_KIND: (
        "Responda agora à pergunta da pessoa em no máximo duas frases curtas, começando pela "
        "resposta direta. Se ela pediu para explicar o que é uma coisa, a segunda frase diz para "
        "que serve. " + ANSWER_RULES
    ),
    "value": (
        "Responda agora em uma única frase curta com esse valor. Se o resultado diz de que dia é "
        "a cotação, diga o dia."
    ),
}


class UnknownTimezoneError(ValueError):
    """`AGENT_TIMEZONE` is not an IANA time zone name."""


def agent_timezone() -> str:
    """The time zone of `AGENT_TIMEZONE`, checked at start instead of at the first question."""
    name = os.environ.get("AGENT_TIMEZONE", "America/Sao_Paulo")
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise UnknownTimezoneError(
            f"AGENT_TIMEZONE={name!r} is not an IANA time zone such as 'America/Sao_Paulo'"
        ) from error
    return name


TIMEZONE = agent_timezone()
TOOL_FAILED = "A consulta falhou agora. Diga que não conseguiu consultar e ofereça tentar de novo."

LOCAL_GREETING = "Oi! Como posso te ajudar?"

Publish = Callable[[dict[str, Any]], None]


class UtteranceAudio:
    """Keeps the audio of the utterance being spoken, for the second transcription.

    Outside speech only a short pre-roll is kept, so a short utterance after a long silence is
    not transcribed with the silence, which is when Whisper invents text. An utterance longer
    than the limit is given up on: transcribing its end alone would replace a whole transcript
    with a part of it.
    """

    def __init__(self, *, preroll_seconds: float, max_seconds: float) -> None:
        self._preroll_seconds = preroll_seconds
        self._max_seconds = max_seconds
        self._frames: deque[rtc.AudioFrame] = deque()
        self._seconds = 0.0
        self._speaking = False
        self._lost_its_start = False

    def push(self, frame: rtc.AudioFrame) -> None:
        self._frames.append(frame)
        self._seconds += frame.duration
        limit = self._max_seconds if self._speaking else self._preroll_seconds
        while self._seconds > limit:
            self._seconds -= self._frames.popleft().duration
            self._lost_its_start = self._lost_its_start or self._speaking

    def speech_started(self) -> None:
        self._speaking = True

    def take(self) -> list[rtc.AudioFrame] | None:
        """The audio of the finished utterance, or None when its start was dropped."""
        frames = None if self._lost_its_start else list(self._frames)
        self._frames.clear()
        self._seconds = 0.0
        self._speaking = self._lost_its_start = False
        return frames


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
            self._publish(
                {
                    "type": "comparison_error",
                    "source": CLOUD_SOURCE,
                    "error": str(error),
                }
            )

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
        text_tool_calls: bool = False,
        final_stt: stt.STT | None = None,
    ) -> None:
        """
        Args:
            final_stt: transcribes each finished utterance again; its text replaces the
                streaming transcript the LLM would otherwise read.
            text_tool_calls: the LLM writes its tool calls as text, see `gemma_tool_text`.
            fixed_greeting: spoken as is, instead of asking the LLM for a greeting. A local
                LLM keeps the prompt it has already read, and a greeting generated from extra
                instructions makes it read the whole conversation again on the first question.
        """
        super().__init__(instructions=INSTRUCTIONS)
        self._cloud = cloud
        self._publish = publish
        self._fixed_greeting = fixed_greeting
        self._text_tool_calls = text_tool_calls
        self._final_stt = final_stt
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
            async with self.session.llm.chat(
                chat_ctx=chat_ctx, tools=self.tools, conn_options=LOCAL_LLM_CONNECT
            ) as stream:
                async for _ in stream:
                    break
        except Exception:
            # Only the first answer gets slower without it, so the conversation goes on.
            logger.exception("local LLM warm-up failed")

    async def stt_node(
        self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings
    ) -> AsyncGenerator[stt.SpeechEvent | str, None]:
        utterance_audio = UtteranceAudio(
            preroll_seconds=REFINE_PREROLL_SECONDS, max_seconds=REFINE_MAX_SECONDS
        )

        async def shared_audio() -> AsyncGenerator[rtc.AudioFrame, None]:
            async for frame in audio:
                if self._final_stt is not None:
                    utterance_audio.push(frame)
                if self._cloud is not None:
                    self._cloud.push_frame(frame)
                yield frame

        async for event in Agent.default.stt_node(self, shared_audio(), model_settings):
            if isinstance(event, stt.SpeechEvent) and event.alternatives:
                data = event.alternatives[0]
                is_final = event.type == stt.SpeechEventType.FINAL_TRANSCRIPT
                if is_final or event.type == stt.SpeechEventType.INTERIM_TRANSCRIPT:
                    utterance_audio.speech_started()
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
                if is_final and self._final_stt is not None:
                    utterance = utterance_audio.take()
                    if utterance is None:
                        logger.info(
                            "utterance longer than %.0f s, keeping the streaming transcript",
                            REFINE_MAX_SECONDS,
                        )
                    else:
                        event = await self._refined(event, utterance)
            yield event

    async def _refined(
        self, event: stt.SpeechEvent, utterance: list[rtc.AudioFrame]
    ) -> stt.SpeechEvent:
        """The final transcript with its text replaced by the second, slower transcription."""
        started = time.perf_counter()
        try:
            refined = await self._final_stt.recognize(utterance)
        except Exception:
            # The streaming transcript is still a usable answer to "what was said".
            logger.exception("second transcription failed, keeping the streaming transcript")
            return event
        text = refined.alternatives[0].text.strip()
        if not text:
            return event
        self._publish(
            {
                "type": "transcript",
                "source": REFINED_SOURCE,
                "final": True,
                "text": text,
                "model": self._final_stt.model,
                "seconds": time.perf_counter() - started,
            }
        )
        language = event.alternatives[0].language
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language=language, text=text)],
        )

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[llm.ChatChunk | str, None]:
        if not self._text_tool_calls:
            async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
                yield chunk
            return
        recent_history = tool_history_as_text(chat_ctx, max_items=LOCAL_HISTORY_ITEMS)
        answer = Agent.default.llm_node(self, recent_history, tools, model_settings)
        # Every argument of the tools below is a string.
        async for chunk in tool_calls_from_text(answer, string_arguments=True):
            yield chunk

    async def _use_tool(
        self,
        name: str,
        detail: str,
        lookup: Awaitable[str | assistant_tools.SearchAnswer],
        guide: str | None = None,
    ) -> str:
        """Runs one lookup and tells the panel when it starts, ends or fails.

        The LLM receives the result followed by `ANSWER_GUIDES[guide]`; the panel, the result.
        A search says itself which guide fits, because a query for news can end in web results.
        """
        started = time.perf_counter()
        self._publish({"type": "tool", "event": "start", "name": name, "detail": detail})

        def report(event: str, **fields: Any) -> None:
            seconds = time.perf_counter() - started
            self._publish(
                {
                    "type": "tool",
                    "event": event,
                    "name": name,
                    "detail": detail,
                    "seconds": seconds,
                }
                | fields
            )

        try:
            found = await lookup
        except (
            assistant_tools.PlaceNotFoundError,
            assistant_tools.UnknownCurrencyError,
        ) as error:
            report("error", error=str(error))
            raise ToolError(f"Não encontrei: {detail}. Peça para a pessoa repetir.") from error
        except Exception as error:
            logger.exception("tool %s failed", name)
            report("error", error=f"{type(error).__name__}: {error}")
            raise ToolError(TOOL_FAILED) from error
        if isinstance(found, assistant_tools.SearchAnswer):
            result, guide = found.text, found.kind
        else:
            result = found
        report("done", result=result)
        return f"{result}\n\n{ANSWER_GUIDES[guide]}"

    @function_tool
    async def get_current_time(self) -> str:
        """Diz a hora e a data de agora."""
        return await self._use_tool("hora", TIMEZONE, _current_time(), "value")

    @function_tool
    async def get_weather(self, city: str) -> str:
        """Diz o tempo de agora e a previsão de hoje, amanhã e depois de amanhã em uma cidade.

        Args:
            city: nome da cidade, com o estado se a pessoa disser, por exemplo "Bom Sucesso MG" ou "SP".
        """
        return await self._use_tool("clima", city, assistant_tools.weather(city), "weather")

    @function_tool
    async def get_exchange_rate(self, currency: str) -> str:
        """Diz quanto vale uma moeda estrangeira em reais.

        Args:
            currency: código de três letras da moeda, por exemplo "USD" para dólar ou "EUR" para euro.
        """
        rate = assistant_tools.exchange_rate(currency)
        return await self._use_tool("câmbio", currency, rate, "value")

    # A second call with the same query while the first one runs is answered with a note
    # that it is already running. The tool is not cancellable: that would show the LLM two
    # more tools, and a search ends by itself in at most four engine timeouts.
    @function_tool(on_duplicate="reject", duplicate_scope="name_and_args")
    async def search_web(self, ctx: RunContext, query: str) -> str:
        """Busca na web notícias, fatos atuais, pessoas, e a documentação de tecnologias e produtos.

        Args:
            query: termos da busca, por exemplo "últimas notícias do Brasil hoje" ou "NestJS documentação oficial o que é".
        """
        search = asyncio.ensure_future(
            self._use_tool("busca na web", query, assistant_tools.search_web(query))
        )
        try:
            await asyncio.wait({search}, timeout=SEARCH_GRACE_SECONDS)
            if search.done():
                return search.result()
            await ctx.update(SEARCH_STARTED.format(query=query))
            async with ctx.with_filler(
                SEARCH_STILL_RUNNING,
                delay=SEARCH_FILLER_DELAY_SECONDS,
                interval=SEARCH_FILLER_INTERVAL_SECONDS,
                max_steps=SEARCH_FILLER_MAX,
            ):
                return await search
        finally:
            search.cancel()

    async def transcription_node(
        self, text: AsyncIterable[str | TimedString], model_settings: ModelSettings
    ) -> AsyncGenerator[str | TimedString, None]:
        """Sends the answer to the panel while it is written, so the caption follows the voice."""
        self._publish({"type": "answer", "event": "start"})
        async for delta in text:
            self._publish({"type": "answer", "event": "delta", "text": str(delta)})
            yield delta


async def _current_time() -> str:
    return assistant_tools.current_time(TIMEZONE)


def turn_metrics(event: ConversationItemAddedEvent) -> dict[str, Any] | None:
    """The latency figures LiveKit attaches to a finished user or assistant turn."""
    item = event.item
    if getattr(item, "type", None) != "message" or item.role not in (
        "user",
        "assistant",
    ):
        return None
    return {
        "type": "turn",
        "role": item.role,
        "text": item.text_content or "",
        "metrics": dict(item.metrics or {}),
    }


def final_stt_model() -> str | None:
    """Whisper model for the second transcription, from `FINAL_STT_MODEL`; none when unset."""
    model = os.environ.get("FINAL_STT_MODEL", FINAL_STT_OFF)
    return None if model == FINAL_STT_OFF else model


def prewarm(proc: JobProcess) -> None:
    """Loads the models once per worker process, so a new room does not wait for them."""
    proc.userdata["vad"] = silero.VAD.load()
    proc.userdata["stt"] = JvscribeSTT()
    model = final_stt_model()
    proc.userdata["final_stt"] = (
        FasterWhisperSTT(model=model, threads=int(os.environ.get("FINAL_STT_THREADS", "4")))
        if model
        else None
    )
    if voice_stack() == LOCAL_STACK:
        proc.userdata["tts"] = PiperTTS(voice=os.environ.get("PIPER_VOICE", DEFAULT_VOICE))


# A local LLM server answers one request at a time and reads a long prompt slowly on a busy CPU.
# The default 10 s limit with three retries made it worse: each retry queued behind the request
# the client had given up on.
LOCAL_LLM_CONNECT = APIConnectOptions(max_retry=0, timeout=60.0)


def always_available() -> float:
    """Load reported to the LiveKit server, which stops sending rooms to a busy worker.

    The default is the CPU use of the whole machine. This demo is one worker for one room on a
    machine that also runs the LLM, so with the CPU busy the server answered "no servers
    available" and nobody joined the room.
    """
    return 0.0


server = AgentServer(
    setup_fnc=prewarm,
    load_fnc=always_available,
    initialize_process_timeout=MODEL_LOADING_TIMEOUT_SECONDS,
)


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
    connect = SessionConnectOptions()
    if voice_stack() == LOCAL_STACK:
        connect = SessionConnectOptions(llm_conn_options=LOCAL_LLM_CONNECT)
        llm_model = os.environ.get("LOCAL_LLM_MODEL", LOCAL_LLM_MODEL)
        # The local server checks no key, but the client refuses to start without one.
        answer_llm = openai.LLM(
            model=llm_model,
            base_url=os.environ.get("LOCAL_LLM_BASE_URL", LOCAL_LLM_BASE_URL),
            # Low, so the choice between answering and calling a tool does not vary by run.
            temperature=0.2,
            api_key="local",
        )
        speech = ctx.proc.userdata["tts"]
        fixed_greeting = LOCAL_GREETING
    else:
        llm_model = os.environ.get("OPENAI_LLM_MODEL", "gpt-4.1-mini")
        answer_llm = openai.LLM(model=llm_model)
        speech = openai.TTS(
            instructions="Fale em português do Brasil, em tom natural de conversa e ritmo ágil."
        )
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
        conn_options=connect,
        # Both choices keep the turn logic on this machine: the default interruption model
        # is a LiveKit Cloud service, which a local server cannot reach.
        turn_handling={"turn_detection": "vad", "interruption": {"mode": "vad"}},
        tool_handling=TOOL_HANDLING,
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
            "final": final_stt_model(),
            "cloud": cloud_model,
            "llm": llm_model,
            "tts": speech.model,
        }
    )
    await session.start(
        room=ctx.room,
        agent=Assistant(
            cloud=cloud,
            publish=publish,
            fixed_greeting=fixed_greeting,
            text_tool_calls=voice_stack() == LOCAL_STACK,
            final_stt=ctx.proc.userdata["final_stt"],
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
