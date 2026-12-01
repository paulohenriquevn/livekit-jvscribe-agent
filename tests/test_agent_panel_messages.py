"""What the agent sends to the web panel."""

from __future__ import annotations

import asyncio

import pytest
from livekit import rtc
from livekit.agents import llm, stt
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.plugins import silero

import agent
import assistant_tools
from agent import CloudTranscriber, turn_metrics


def test_user_turn_carries_its_text_and_latency_metrics():
    message = llm.ChatMessage(
        role="user", content=["bom dia"], metrics={"transcription_delay": 0.4}
    )

    panel_message = turn_metrics(ConversationItemAddedEvent(item=message))

    assert panel_message == {
        "type": "turn",
        "role": "user",
        "text": "bom dia",
        "metrics": {"transcription_delay": 0.4},
    }


def test_system_messages_are_not_sent_to_the_panel():
    message = llm.ChatMessage(role="system", content=["instructions"])

    assert turn_metrics(ConversationItemAddedEvent(item=message)) is None


class FailingSTT(stt.STT):
    """A cloud STT whose stream fails as soon as it starts, like a rejected API key."""

    def __init__(self) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=True, interim_results=False))

    async def _recognize_impl(self, buffer, *, language=None, conn_options=None):
        raise RuntimeError("api key rejected")


async def test_a_failing_cloud_stt_is_reported_once_and_stops_receiving_audio(monkeypatch):
    published: list[dict] = []
    transcriber = CloudTranscriber(
        cloud_stt=FailingSTT(), vad=silero.VAD.load(), publish=published.append
    )

    class BrokenStream:
        def push_frame(self, frame):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("api key rejected")

        async def aclose(self):
            pass

    opened = []
    monkeypatch.setattr(
        transcriber._adapter, "stream", lambda: opened.append(1) or BrokenStream()
    )
    frame = rtc.AudioFrame(bytes(320), 16000, 1, 160)

    transcriber.push_frame(frame)
    await asyncio.sleep(0.05)
    transcriber.push_frame(frame)
    await transcriber.aclose()

    assert published == [
        {"type": "comparison_error", "source": "openai", "error": "api key rejected"}
    ]
    assert len(opened) == 1


def test_voice_stack_defaults_to_openai(monkeypatch):
    monkeypatch.delenv("VOICE_STACK", raising=False)

    assert agent.voice_stack() == "openai"


def test_voice_stack_local_is_selected_by_the_environment(monkeypatch):
    monkeypatch.setenv("VOICE_STACK", "local")

    assert agent.voice_stack() == "local"


def test_unknown_voice_stack_fails_naming_the_supported_values(monkeypatch):
    monkeypatch.setenv("VOICE_STACK", "cloud")

    with pytest.raises(agent.UnknownVoiceStackError, match="'openai' or 'local'"):
        agent.voice_stack()


def test_second_transcription_is_off_unless_a_model_is_named(monkeypatch):
    monkeypatch.delenv("FINAL_STT_MODEL", raising=False)
    assert agent.final_stt_model() is None

    monkeypatch.setenv("FINAL_STT_MODEL", "off")
    assert agent.final_stt_model() is None


def test_second_transcription_uses_the_model_named_in_the_environment(monkeypatch):
    monkeypatch.setenv("FINAL_STT_MODEL", "small")

    assert agent.final_stt_model() == "small"


class FixedSTT(stt.STT):
    """An STT that returns the same text for any audio."""

    def __init__(self, text: str) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False, interim_results=False))
        self._text = text

    @property
    def model(self) -> str:
        return "fixed"

    async def _recognize_impl(self, buffer, *, language=None, conn_options=None):
        if self._text == "fail":
            raise RuntimeError("decoder crashed")
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language="pt", text=self._text)],
        )


def streaming_final(text: str) -> stt.SpeechEvent:
    return stt.SpeechEvent(
        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[stt.SpeechData(language="pt-BR", text=text)],
    )


SILENCE = [rtc.AudioFrame(bytes(640), 16000, 1, 320)]


async def test_second_transcription_replaces_the_text_the_llm_reads_and_reaches_the_panel():
    sent = []
    assistant = agent.Assistant(cloud=None, publish=sent.append, final_stt=FixedSTT("tempo em Goiânia"))

    event = await assistant._refined(streaming_final("tempo em luyânia"), SILENCE)

    assert event.alternatives[0].text == "tempo em Goiânia"
    assert [(m["source"], m["text"], m["model"]) for m in sent] == [
        ("refined", "tempo em Goiânia", "fixed")
    ]


async def test_streaming_transcript_is_kept_when_the_second_transcription_fails_or_is_empty():
    for text in ("fail", ""):
        assistant = agent.Assistant(cloud=None, publish=lambda m: None, final_stt=FixedSTT(text))

        event = await assistant._refined(streaming_final("tempo em luyânia"), SILENCE)

        assert event.alternatives[0].text == "tempo em luyânia"


def frames_of(seconds: float) -> list[rtc.AudioFrame]:
    """Silent 20 ms frames adding up to `seconds`."""
    return [rtc.AudioFrame(bytes(640), 16000, 1, 320) for _ in range(round(seconds / 0.02))]


def seconds_of(frames: list[rtc.AudioFrame]) -> float:
    return sum(frame.duration for frame in frames)


def test_a_short_utterance_after_a_long_silence_is_kept_without_the_silence():
    audio = agent.UtteranceAudio(preroll_seconds=2.0, max_seconds=28.0)
    for frame in frames_of(30.0):
        audio.push(frame)

    audio.speech_started()
    for frame in frames_of(1.0):
        audio.push(frame)

    assert seconds_of(audio.take()) == pytest.approx(3.0, abs=0.05)


def test_an_utterance_longer_than_the_limit_is_not_handed_over_without_its_start():
    audio = agent.UtteranceAudio(preroll_seconds=2.0, max_seconds=28.0)
    audio.speech_started()
    for frame in frames_of(30.0):
        audio.push(frame)

    assert audio.take() is None


def test_after_a_dropped_utterance_the_next_one_is_handed_over():
    audio = agent.UtteranceAudio(preroll_seconds=2.0, max_seconds=5.0)
    audio.speech_started()
    for frame in frames_of(6.0):
        audio.push(frame)
    audio.take()

    audio.speech_started()
    for frame in frames_of(1.0):
        audio.push(frame)

    assert seconds_of(audio.take()) == pytest.approx(1.0)


async def found(result):
    return result


async def test_a_news_query_answered_with_web_results_gets_the_web_guide():
    assistant = agent.Assistant(cloud=None, publish=lambda m: None)
    web = assistant_tools.SearchAnswer("1. Portal: texto", assistant_tools.WEB_KIND)

    told = await assistant._use_tool("busca na web", "notícias de tecnologia", found(web))

    assert told == "1. Portal: texto\n\n" + agent.ANSWER_GUIDES[assistant_tools.WEB_KIND]


async def test_a_lookup_that_fails_is_reported_to_the_panel_and_to_the_llm():
    sent = []
    assistant = agent.Assistant(cloud=None, publish=sent.append)

    async def not_found():
        raise assistant_tools.PlaceNotFoundError("no place named 'Xyz'")

    with pytest.raises(agent.ToolError, match="Não encontrei: Xyz"):
        await assistant._use_tool("clima", "Xyz", not_found(), "weather")

    assert [(m["event"], m.get("error")) for m in sent] == [
        ("start", None),
        ("error", "no place named 'Xyz'"),
    ]


def test_the_news_guide_never_asks_for_a_fixed_number_of_items():
    guide = agent.ANSWER_GUIDES[assistant_tools.NEWS_KIND]

    assert "três" not in guide and "Terceira" not in guide


def test_a_time_zone_that_does_not_exist_stops_the_agent_at_start(monkeypatch):
    monkeypatch.setenv("AGENT_TIMEZONE", "America/Sao_Pualo")

    with pytest.raises(agent.UnknownTimezoneError, match="America/Sao_Pualo"):
        agent.agent_timezone()


def test_the_worker_gives_the_models_longer_than_the_default_ten_seconds_to_load():
    assert agent.server._initialize_process_timeout == agent.MODEL_LOADING_TIMEOUT_SECONDS > 30
