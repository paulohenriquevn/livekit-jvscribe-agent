"""Tool calls for a Gemma model served without tool-call parsing.

`llama-cpp-python` gives Gemma the tool declarations, and the model answers in its own text
format, `<|tool_call>call:get_weather{city:<|"|>Goiânia<|"|>}<tool_call|>`, which the server
returns as plain content. In the other direction the server rejects the OpenAI form of a past
tool call. So both directions are handled here as text: calls are parsed out of the answer, and
past calls and their results go back to the model as ordinary messages.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

from livekit.agents import llm, utils

CALL_OPEN = "<|tool_call>"
CALL_CLOSE = "<tool_call|>"
STRING_QUOTE = '<|"|>'
RESULT_PREFIX = "Resultado da ferramenta"


class ToolCallSyntaxError(ValueError):
    """The model wrote something after `<|tool_call>` that is not a well-formed call."""


class _Reader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.position = 0

    def fail(self, expected: str) -> ToolCallSyntaxError:
        return ToolCallSyntaxError(
            f"expected {expected} at position {self.position} of tool call {self.text!r}"
        )

    def take(self, token: str) -> bool:
        if self.text.startswith(token, self.position):
            self.position += len(token)
            return True
        return False

    def expect(self, token: str) -> None:
        if not self.take(token):
            raise self.fail(repr(token))

    def until(self, stops: str) -> str:
        start = self.position
        while self.position < len(self.text) and self.text[self.position] not in stops:
            self.position += 1
        return self.text[start : self.position].strip()

    def value(self) -> Any:
        if self.take(STRING_QUOTE):
            end = self.text.find(STRING_QUOTE, self.position)
            if end < 0:
                raise self.fail(f"closing {STRING_QUOTE}")
            string = self.text[self.position : end]
            self.position = end + len(STRING_QUOTE)
            return string
        if self.take("{"):
            return self.mapping()
        if self.take("["):
            items: list[Any] = []
            while not self.take("]"):
                items.append(self.value())
                self.take(",")
            return items
        literal = self.until(",}]")
        try:
            return json.loads(literal)
        except json.JSONDecodeError:
            if not literal:
                raise self.fail("a value") from None
            # An unquoted word: the small model sometimes drops the string quotes.
            return literal

    def mapping(self) -> dict[str, Any]:
        """Reads `key:value,...}` after the opening brace."""
        result: dict[str, Any] = {}
        while not self.take("}"):
            key = self.until(":}")
            self.expect(":")
            if not key:
                raise self.fail("an argument name")
            result[key] = self.value()
            self.take(",")
            if self.position >= len(self.text):
                raise self.fail("'}'")
        return result


def parse_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Every `(tool name, arguments)` the model asked for in `text`."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for block in text.split(CALL_OPEN)[1:]:
        reader = _Reader(block.split(CALL_CLOSE)[0].strip())
        reader.expect("call:")
        name = reader.until("{")
        if not name:
            raise reader.fail("a tool name")
        reader.expect("{")
        calls.append((name, reader.mapping()))
    return calls


def render_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """The text the model itself writes for this call, to show it its own past request."""

    def render(value: Any) -> str:
        if isinstance(value, str):
            return f"{STRING_QUOTE}{value}{STRING_QUOTE}"
        if isinstance(value, dict):
            return "{" + ",".join(f"{key}:{render(item)}" for key, item in value.items()) + "}"
        if isinstance(value, list):
            return "[" + ",".join(render(item) for item in value) + "]"
        return json.dumps(value)

    return f"{CALL_OPEN}call:{name}{render(arguments)}{CALL_CLOSE}"


def tool_history_as_text(chat_ctx: llm.ChatContext) -> llm.ChatContext:
    """A copy of the conversation where tool calls and results are plain messages."""
    flattened = llm.ChatContext.empty()
    for item in chat_ctx.items:
        if item.type == "function_call":
            arguments = json.loads(item.arguments or "{}")
            flattened.add_message(role="assistant", content=render_tool_call(item.name, arguments))
        elif item.type == "function_call_output":
            flattened.add_message(
                role="user", content=f"{RESULT_PREFIX} {item.name}: {item.output}"
            )
        else:
            flattened.items.append(item)
    return flattened


async def tool_calls_from_text(
    chunks: AsyncIterable[llm.ChatChunk | str | Any],
) -> AsyncIterator[llm.ChatChunk | str | Any]:
    """Passes an LLM stream through, turning an answer written as tool calls into tool calls.

    Only the first characters are held back, until they can no longer be the start of
    `<|tool_call>`, so a spoken answer is not delayed.
    """
    held = ""
    deciding = True
    last_id = ""
    async for chunk in chunks:
        content = chunk.delta.content if isinstance(chunk, llm.ChatChunk) and chunk.delta else None
        if not deciding or not content:
            # Text after the decision, and chunks that carry no text (token usage).
            yield chunk
            continue
        last_id = chunk.id
        held += content
        start = held.lstrip()
        if start.startswith(CALL_OPEN) or CALL_OPEN.startswith(start):
            continue
        deciding = False
        yield llm.ChatChunk(id=chunk.id, delta=llm.ChoiceDelta(role="assistant", content=held))
        held = ""

    if not held:
        return
    if not held.lstrip().startswith(CALL_OPEN):
        yield llm.ChatChunk(id=last_id, delta=llm.ChoiceDelta(role="assistant", content=held))
        return
    calls = [
        llm.FunctionToolCall(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
            call_id=utils.shortuuid("call_"),
        )
        for name, arguments in parse_tool_calls(held)
    ]
    yield llm.ChatChunk(id=last_id, delta=llm.ChoiceDelta(role="assistant", tool_calls=calls))
