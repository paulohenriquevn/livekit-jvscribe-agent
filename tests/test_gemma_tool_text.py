"""Tool calls that a Gemma model writes as text."""

from __future__ import annotations

import json

import pytest
from livekit.agents import llm

from gemma_tool_text import (
    MALFORMED_CALL_REPLY,
    ToolCallSyntaxError,
    parse_tool_calls,
    render_tool_call,
    tool_calls_from_text,
    tool_history_as_text,
)

WEATHER_CALL = '<|tool_call>call:get_weather{city:<|"|>Goiânia<|"|>}<tool_call|>'


async def stream_of(*pieces: str):
    for piece in pieces:
        yield llm.ChatChunk(id="c1", delta=llm.ChoiceDelta(role="assistant", content=piece))


async def collect(*pieces: str, **options) -> tuple[str, list[llm.FunctionToolCall]]:
    text, calls = "", []
    async for chunk in tool_calls_from_text(stream_of(*pieces), **options):
        text += chunk.delta.content or ""
        calls += chunk.delta.tool_calls
    return text, calls


def test_a_call_with_a_string_argument_is_parsed():
    assert parse_tool_calls(WEATHER_CALL) == [("get_weather", {"city": "Goiânia"})]


def test_numbers_booleans_lists_and_nested_arguments_are_parsed():
    text = (
        '<|tool_call>call:plan{days:3,metric:true,cities:[<|"|>Rio<|"|>,<|"|>Natal<|"|>],'
        'options:{unit:<|"|>celsius<|"|>}}<tool_call|>'
    )

    assert parse_tool_calls(text) == [
        ("plan", {"days": 3, "metric": True, "cities": ["Rio", "Natal"], "options": {"unit": "celsius"}})
    ]


def test_a_string_argument_keeps_commas_and_braces():
    text = '<|tool_call>call:search_web{query:<|"|>dólar, euro {hoje}<|"|>}<tool_call|>'

    assert parse_tool_calls(text) == [("search_web", {"query": "dólar, euro {hoje}"})]


def test_a_call_without_arguments_and_two_calls_in_a_row_are_parsed():
    text = "<|tool_call>call:get_current_time{}<tool_call|>" + WEATHER_CALL

    assert parse_tool_calls(text) == [("get_current_time", {}), ("get_weather", {"city": "Goiânia"})]


def test_a_call_cut_before_its_closing_brace_fails_with_the_position():
    with pytest.raises(ToolCallSyntaxError, match="position"):
        parse_tool_calls('<|tool_call>call:get_weather{city:<|"|>Goiânia')


def test_rendering_a_call_gives_back_the_text_the_model_wrote():
    assert render_tool_call("get_weather", {"city": "Goiânia"}) == WEATHER_CALL


async def test_an_answer_written_as_a_call_becomes_a_tool_call_and_no_speech():
    text, calls = await collect("<|tool", '_call>call:get_weather{city:<|"|>Goi', 'ânia<|"|>}<tool_call|>')

    assert text == ""
    assert [(call.name, json.loads(call.arguments)) for call in calls] == [
        ("get_weather", {"city": "Goiânia"})
    ]


async def test_a_spoken_answer_passes_through_unchanged():
    text, calls = await collect("Oi", "! Tudo bem", " por aqui.")

    assert (text, calls) == ("Oi! Tudo bem por aqui.", [])


async def test_a_short_answer_that_never_leaves_the_undecided_prefix_is_still_spoken():
    text, calls = await collect("<")

    assert (text, calls) == ("<", [])


def test_past_tool_calls_and_results_reach_the_model_as_plain_messages():
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="user", content="como está o tempo em Goiânia")
    chat_ctx.items.append(
        llm.FunctionCall(call_id="call_1", name="get_weather", arguments='{"city": "Goiânia"}')
    )
    chat_ctx.items.append(
        llm.FunctionCallOutput(call_id="call_1", name="get_weather", output="27 graus", is_error=False)
    )

    flattened = tool_history_as_text(chat_ctx)

    assert [(item.role, item.text_content) for item in flattened.items] == [
        ("user", "como está o tempo em Goiânia"),
        ("assistant", WEATHER_CALL),
        ("user", "Resultado da ferramenta get_weather: 27 graus"),
    ]


async def test_a_call_written_after_a_sentence_runs_and_its_markup_is_not_spoken():
    text, calls = await collect("Vou verificar. <|tool", '_call>call:get_weather{city:<|"|>Goiânia<|"|>}<tool_call|>')

    assert text == "Vou verificar. "
    assert [call.name for call in calls] == ["get_weather"]


async def test_a_call_that_cannot_be_read_is_answered_aloud_instead_of_with_silence():
    text, calls = await collect("<|tool_call>call:get_weather{city:São Paulo, SP}<tool_call|>")

    assert (text, calls) == (MALFORMED_CALL_REPLY, [])


def test_a_call_without_braces_has_no_arguments():
    assert parse_tool_calls("<|tool_call>call:get_current_time<tool_call|>") == [("get_current_time", {})]


def test_an_argument_in_ordinary_quotes_keeps_its_comma():
    text = '<|tool_call>call:search_web{query:"dólar, euro"}<tool_call|>'

    assert parse_tool_calls(text) == [("search_web", {"query": "dólar, euro"})]


async def test_with_string_arguments_an_unquoted_number_is_passed_as_text():
    _, calls = await collect("<|tool_call>call:search_web{query:2026}<tool_call|>", string_arguments=True)

    assert json.loads(calls[0].arguments) == {"query": "2026"}


def test_a_long_conversation_keeps_its_instructions_and_only_its_last_items():
    chat_ctx = llm.ChatContext.empty()
    chat_ctx.add_message(role="system", content="instruções")
    for turn in range(10):
        chat_ctx.add_message(role="user", content=f"pergunta {turn}")
        chat_ctx.add_message(role="assistant", content=f"resposta {turn}")

    flattened = tool_history_as_text(chat_ctx, max_items=4)

    assert [item.text_content for item in flattened.items] == [
        "instruções", "pergunta 8", "resposta 8", "pergunta 9", "resposta 9",
    ]  # fmt: skip
    assert len(chat_ctx.items) == 21
