"""Tool calls for a Gemma model served without tool-call parsing.

`llama-cpp-python` gives Gemma the tool declarations, and the model answers in its own text
format, `<|tool_call>call:get_weather{city:<|"|>Goiânia<|"|>}<tool_call|>`, which the server
returns as plain content. In the other direction the server rejects the OpenAI form of a past
tool call. So both directions are handled here as text: calls are parsed out of the answer, and
past calls and their results go back to the model as ordinary messages.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterable, AsyncIterator
from typing import Any

from livekit.agents import llm, utils

logger = logging.getLogger("jvscribe-agent.tool-text")

CALL_OPEN = "<|tool_call>"
CALL_CLOSE = "<tool_call|>"
STRING_QUOTE = '<|"|>'
RESULT_PREFIX = "Resultado da ferramenta"
# Spoken when the model writes a call that cannot be read, so the turn does not end in silence.
MALFORMED_CALL_REPLY = "Não consegui fazer essa consulta. Pode repetir o pedido?"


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
        # The model's own string quote, or the ordinary one it falls back to at times.
        for quote in (STRING_QUOTE, '"'):
            if self.take(quote):
                end = self.text.find(quote, self.position)
                if end < 0:
                    raise self.fail(f"closing {quote}")
                string = self.text[self.position : end]
                self.position = end + len(quote)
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
        # A call with no arguments is sometimes written without its braces.
        calls.append((name, reader.mapping() if reader.take("{") else {}))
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


def tool_history_as_text(
    chat_ctx: llm.ChatContext, *, max_items: int | None = None
) -> llm.ChatContext:
    """A copy of the conversation where tool calls and results are plain messages.

    Args:
        max_items: keeps the instructions and only the last items of the conversation. A local
            server has a fixed context, and every request fails once the conversation is longer
            than it. A call is never kept without the request that led to it.
    """
    if max_items is not None:
        chat_ctx = chat_ctx.copy().truncate(max_items=max_items)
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


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _possible_call_start(text: str) -> int:
    """Length of the end of `text` that may be the beginning of `<|tool_call>`."""
    for length in range(min(len(text), len(CALL_OPEN) - 1), 0, -1):
        if CALL_OPEN.startswith(text[-length:]):
            return length
    return 0


async def tool_calls_from_text(
    chunks: AsyncIterable[llm.ChatChunk | str | Any],
    *,
    string_arguments: bool = False,
    malformed_reply: str = MALFORMED_CALL_REPLY,
) -> AsyncIterator[llm.ChatChunk | str | Any]:
    """Passes an LLM stream through, turning the tool calls written in it into tool calls.

    Text is passed on as it arrives, except an ending that may be the start of `<|tool_call>`,
    so a spoken answer is not delayed. From the first `<|tool_call>` on, nothing is spoken:
    the calls may come after a sentence such as "Vou verificar.", and their markup must not
    reach the text-to-speech. A call that cannot be read becomes `malformed_reply`, spoken.

    Args:
        string_arguments: every tool argument is a string, so a number or a boolean the model
            wrote without quotes is passed as its text instead of failing the tool's validation.
    """

    def spoken(text: str, chunk_id: str) -> llm.ChatChunk:
        return llm.ChatChunk(id=chunk_id, delta=llm.ChoiceDelta(role="assistant", content=text))

    pending = ""
    call_text: str | None = None
    said_something = False
    last_id = ""
    async for chunk in chunks:
        content = chunk.delta.content if isinstance(chunk, llm.ChatChunk) and chunk.delta else None
        if not content:
            # Chunks that carry no text, such as token usage.
            yield chunk
            continue
        last_id = chunk.id
        if call_text is not None:
            call_text += content
            continue
        pending += content
        call_at = pending.find(CALL_OPEN)
        if call_at >= 0:
            ready, call_text, pending = pending[:call_at], pending[call_at:], ""
        else:
            held = _possible_call_start(pending)
            ready, pending = pending[: len(pending) - held], pending[len(pending) - held :]
        if not said_something and not ready.strip():
            # White space before a call is not an answer.
            pending = ready + pending if call_text is None else pending
            continue
        said_something = True
        yield spoken(ready, chunk.id)

    if call_text is None:
        if pending:
            yield spoken(pending, last_id)
        return
    try:
        parsed = parse_tool_calls(call_text)
    except ToolCallSyntaxError:
        logger.exception("the model wrote a tool call that cannot be read")
        yield spoken(malformed_reply, last_id)
        return
    if string_arguments:
        parsed = [(name, {key: _as_text(value) for key, value in arguments.items()}) for name, arguments in parsed]
    calls = [
        llm.FunctionToolCall(
            name=name,
            arguments=json.dumps(arguments, ensure_ascii=False),
            call_id=utils.shortuuid("call_"),
        )
        for name, arguments in parsed
    ]
    yield llm.ChatChunk(id=last_id, delta=llm.ChoiceDelta(role="assistant", tool_calls=calls))
