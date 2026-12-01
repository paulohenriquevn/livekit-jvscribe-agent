"""A slow web search goes on in the background: the agent speaks before it ends."""

from __future__ import annotations

import asyncio
import json

from livekit.agents import AgentSession, llm
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS

import agent
import assistant_tools

SEARCH_RESULT = "1. Portal: o texto encontrado"


class ScriptedLLM(llm.LLM):
    """Calls the web search for a user message and repeats any tool output it is given."""

    def __init__(self) -> None:
        super().__init__()
        self.spoke_about: list[str] = []
        self.spoke = asyncio.Event()

    def chat(self, *, chat_ctx, tools=None, conn_options=DEFAULT_API_CONNECT_OPTIONS, **_):
        return ScriptedStream(self, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)


class ScriptedStream(llm.LLMStream):
    async def _run(self) -> None:
        last = next(
            (
                item
                for item in reversed(self._chat_ctx.items)
                if item.type == "function_call_output"
                or (item.type == "message" and item.role == "user")
            ),
            None,
        )
        if last is None:
            delta = llm.ChoiceDelta(role="assistant", content="olá")
        elif last.type == "message":
            call = llm.FunctionToolCall(
                name="search_web", arguments=json.dumps({"query": "notícias"}), call_id="call_1"
            )
            delta = llm.ChoiceDelta(role="assistant", tool_calls=[call])
        else:
            self._llm.spoke_about.append(last.output)
            self._llm.spoke.set()
            delta = llm.ChoiceDelta(role="assistant", content="entendido")
        self._event_ch.send_nowait(llm.ChatChunk(id="chunk", delta=delta))


async def run_search(monkeypatch, search, *, tool_outputs: int) -> ScriptedLLM:
    """Asks for a search and waits until the LLM has been given `tool_outputs` tool outputs."""
    monkeypatch.setattr(assistant_tools, "search_web", search)
    monkeypatch.setattr(agent, "SEARCH_GRACE_SECONDS", 0.05)
    scripted = ScriptedLLM()
    async with AgentSession(llm=scripted, tool_handling=agent.TOOL_HANDLING) as session:
        await session.start(agent.Assistant(cloud=None, publish=lambda message: None))
        await asyncio.wait_for(session.run(user_input="quais são as notícias?"), timeout=20)
        # The run ends with the agent's first answer; a background result comes after it.
        async with asyncio.timeout(10):
            while len(scripted.spoke_about) < tool_outputs:
                await asyncio.sleep(0.02)
    return scripted


async def test_the_agent_says_it_is_searching_before_the_search_ends(monkeypatch):
    scripted_llm: list[ScriptedLLM] = []

    async def search_that_waits_for_the_agent_to_speak(query: str):
        await asyncio.wait_for(scripted_llm[0].spoke.wait(), timeout=10)
        return assistant_tools.SearchAnswer(SEARCH_RESULT, assistant_tools.WEB_KIND)

    original = ScriptedLLM.__init__

    def remember(self) -> None:
        original(self)
        scripted_llm.append(self)

    monkeypatch.setattr(ScriptedLLM, "__init__", remember)

    scripted = await run_search(
        monkeypatch, search_that_waits_for_the_agent_to_speak, tool_outputs=2
    )

    in_progress, result = scripted.spoke_about
    assert "notícias" in in_progress and SEARCH_RESULT not in in_progress
    assert result.startswith(SEARCH_RESULT)


async def test_a_search_that_ends_within_the_grace_period_is_answered_directly(monkeypatch):
    async def fast_search(query: str):
        return assistant_tools.SearchAnswer(SEARCH_RESULT, assistant_tools.WEB_KIND)

    scripted = await run_search(monkeypatch, fast_search, tool_outputs=1)

    (only,) = scripted.spoke_about
    assert only.startswith(SEARCH_RESULT)


async def test_a_search_that_fails_in_the_background_is_told_to_the_llm(monkeypatch):
    async def failing_search(query: str):
        await asyncio.sleep(0.2)
        raise RuntimeError("every engine timed out")

    scripted = await run_search(monkeypatch, failing_search, tool_outputs=2)

    assert agent.TOOL_FAILED in scripted.spoke_about[-1]
