"""What the agent sends to the web panel."""

from __future__ import annotations

import asyncio

import pytest

from livekit import rtc
from livekit.agents import llm, stt
from livekit.agents.voice.events import ConversationItemAddedEvent
from livekit.plugins import silero

import agent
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
