"""LiveKit Agents STT plugin backed by jvscribe, running on the local CPU."""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass

import numpy as np
from livekit.agents import APIConnectOptions, stt, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr

from livekit_pcm import buffer_to_float32, frame_to_float32

from .engine import SAMPLE_RATE, JvscribeEngine, load_engine

LANGUAGE = "pt-BR"
PROVIDER = "jvscribe"
MODEL_NAME = "jvscribe-ptbr-zipformer-ctc-64m"


@dataclass(frozen=True)
class DecodeStats:
    """Cost of the decoding done for one finalized segment."""

    audio_seconds: float
    decode_seconds: float
    decode_calls: int

    @property
    def real_time_factor(self) -> float:
        """Decode time divided by audio time; below 1.0 means faster than real time."""
        return self.decode_seconds / self.audio_seconds if self.audio_seconds else 0.0


class JvscribeSTT(stt.STT):
    """Streaming Brazilian Portuguese speech-to-text on CPU, with no network call.

    A segment is finalized when the stream is flushed. Inside an `AgentSession` the framework
    flushes at the VAD end of speech. Without a flush, a segment is finalized once no new word
    has been recognized for `idle_reset_seconds`.
    """

    def __init__(
        self,
        *,
        jvscribe_home: str | os.PathLike[str] | None = None,
        model_dir: str | os.PathLike[str] | None = None,
        threads: int | None = None,
        hop_seconds: float = 0.5,
        idle_reset_seconds: float = 3.0,
        idle_context_seconds: float = 1.0,
    ) -> None:
        """
        Args:
            jvscribe_home: jvscribe source checkout. Defaults to `JVSCRIBE_HOME`, then
                `.vendor/jvscribe`.
            model_dir: directory with the model, card and vocabulary. Defaults to a download
                from the Hugging Face repository `paulohenriquevn/jvscribe`.
            threads: ONNX Runtime threads. Defaults to what jvscribe derives from the CPU.
            hop_seconds: audio accumulated between two decodes.
            idle_reset_seconds: with no new word for this long, a segment with no words restarts
                the decoder, so that silence does not grow the decoding window, and a segment
                with words is finalized as if flushed. Without that, a word recognized in audio
                the VAD did not take for speech stayed in the segment, which grew with every
                hop and prefixed the next utterance.
            idle_context_seconds: audio kept across an idle restart, so a word that starts
                at the boundary is not cut.
        """
        if hop_seconds <= 0:
            raise ValueError(f"hop_seconds must be positive, got {hop_seconds}")
        if idle_context_seconds >= idle_reset_seconds:
            raise ValueError(
                f"idle_context_seconds ({idle_context_seconds}) must be smaller than "
                f"idle_reset_seconds ({idle_reset_seconds})"
            )
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                offline_recognize=True,
                manual_flush=True,
            )
        )
        self._engine: JvscribeEngine = load_engine(
            jvscribe_home=jvscribe_home, model_dir=model_dir, threads=threads
        )
        self._hop_seconds = hop_seconds
        self._idle_reset_seconds = idle_reset_seconds
        self._idle_context_seconds = idle_context_seconds

    @property
    def model(self) -> str:
        return MODEL_NAME

    @property
    def provider(self) -> str:
        return PROVIDER

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        text = await asyncio.to_thread(self._engine.transcribe, buffer_to_float32(buffer))
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language=LANGUAGE, text=text)],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> JvscribeStream:
        return JvscribeStream(stt=self, conn_options=conn_options)


class JvscribeStream(stt.RecognizeStream):
    def __init__(self, *, stt: JvscribeSTT, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._jvscribe = stt
        self._hop_samples = int(stt._hop_seconds * SAMPLE_RATE)
        self._reset_segment()

    def _reset_segment(self, carry: np.ndarray | None = None) -> None:
        self._decoder = self._jvscribe._engine.new_stream(hop_s=self._jvscribe._hop_seconds)
        self._pending = carry if carry is not None else np.zeros(0, dtype=np.float32)
        self._final_words: list[str] = []
        self._tentative_words: list[str] = []
        self._speaking = False
        self._last_text = ""
        self._unchanged_seconds = 0.0
        self._audio_seconds = 0.0
        self._decode_seconds = 0.0
        self._decode_calls = 0

    async def _decode_pending(self) -> None:
        audio, self._pending = self._pending, np.zeros(0, dtype=np.float32)
        started = time.perf_counter()
        new_final, tentative = await asyncio.to_thread(self._decoder.update, audio)
        self._decode_seconds += time.perf_counter() - started
        self._decode_calls += 1
        self._audio_seconds += len(audio) / SAMPLE_RATE
        self._final_words.extend(new_final)
        self._tentative_words = tentative
        self._mark_provider_progress()

    def _text(self) -> str:
        return " ".join(self._final_words + self._tentative_words)

    def _emit(self, event_type: stt.SpeechEventType, text: str = "", **metadata: object) -> None:
        alternatives = (
            [stt.SpeechData(language=LANGUAGE, text=text, metadata=metadata or None)]
            if text
            else []
        )
        self._event_ch.send_nowait(stt.SpeechEvent(type=event_type, alternatives=alternatives))

    async def _run(self) -> None:
        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):
                await self._finalize_segment()
                continue

            self._pending = np.concatenate([self._pending, frame_to_float32(item)])
            if len(self._pending) < self._hop_samples:
                continue

            decoded_seconds = len(self._pending) / SAMPLE_RATE
            await self._decode_pending()
            text = self._text()
            if text and text != self._last_text:
                self._last_text, self._unchanged_seconds = text, 0.0
                if not self._speaking:
                    self._speaking = True
                    self._emit(stt.SpeechEventType.START_OF_SPEECH)
                self._emit(stt.SpeechEventType.INTERIM_TRANSCRIPT, text)
            elif text:
                self._unchanged_seconds += decoded_seconds
                if self._unchanged_seconds >= self._jvscribe._idle_reset_seconds:
                    await self._finalize_segment()
            elif len(self._decoder.buf) > self._jvscribe._idle_reset_seconds * SAMPLE_RATE:
                context = int(self._jvscribe._idle_context_seconds * SAMPLE_RATE)
                self._reset_segment(carry=self._decoder.buf[-context:].copy())

    async def _finalize_segment(self) -> None:
        audio, self._pending = self._pending, np.zeros(0, dtype=np.float32)
        started = time.perf_counter()
        words = await asyncio.to_thread(
            self._jvscribe._engine.finish_segment, self._decoder, audio, self._final_words
        )
        self._decode_seconds += time.perf_counter() - started
        self._decode_calls += 1
        self._audio_seconds += len(audio) / SAMPLE_RATE
        self._mark_provider_progress()

        text = " ".join(words)
        if text:
            stats = DecodeStats(self._audio_seconds, self._decode_seconds, self._decode_calls)
            if not self._speaking:
                self._speaking = True
                self._emit(stt.SpeechEventType.START_OF_SPEECH)
            self._emit(
                stt.SpeechEventType.FINAL_TRANSCRIPT,
                text,
                audio_seconds=stats.audio_seconds,
                decode_seconds=stats.decode_seconds,
                decode_calls=stats.decode_calls,
                real_time_factor=stats.real_time_factor,
            )
            self._event_ch.send_nowait(
                stt.SpeechEvent(
                    type=stt.SpeechEventType.RECOGNITION_USAGE,
                    recognition_usage=stt.RecognitionUsage(audio_duration=stats.audio_seconds),
                )
            )
        if self._speaking:
            self._emit(stt.SpeechEventType.END_OF_SPEECH)
        self._reset_segment()
