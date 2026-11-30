"""LiveKit Agents STT plugin backed by faster-whisper, running on the local CPU."""

from __future__ import annotations

import asyncio

import numpy as np
from faster_whisper import WhisperModel
from livekit import rtc
from livekit.agents import APIConnectOptions, stt, utils
from livekit.agents.types import NOT_GIVEN, NotGivenOr

SAMPLE_RATE = 16000
PROVIDER = "faster-whisper"


class FasterWhisperSTT(stt.STT):
    """Transcribes one finished utterance at a time, with no network call once the model is on disk.

    Whisper reads a whole utterance, so this STT does not stream: call `recognize` with the
    audio of the utterance. Its cost is close to constant for utterances under 30 s, because the
    encoder always processes a 30 s window.
    """

    def __init__(
        self,
        *,
        model: str = "small",
        language: str = "pt",
        threads: int = 4,
        compute_type: str = "int8",
    ) -> None:
        """
        Args:
            model: faster-whisper model size or a local model directory.
            language: language spoken, as a Whisper language code.
            threads: CPU threads used by the decoder.
            compute_type: CTranslate2 quantization, `int8` being the fastest on CPU.
        """
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=False, interim_results=False, offline_recognize=True
            )
        )
        self._model_name = model
        self._language = language
        self._whisper = WhisperModel(
            model, device="cpu", compute_type=compute_type, cpu_threads=threads
        )

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider(self) -> str:
        return PROVIDER

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> str:
        """Text of mono float32 audio sampled at 16 kHz. Blocks while it decodes."""
        segments, _ = self._whisper.transcribe(
            audio,
            language=language or self._language,
            beam_size=1,
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()

    async def _recognize_impl(
        self,
        buffer: utils.AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        frame = rtc.combine_audio_frames(buffer)
        if frame.sample_rate != SAMPLE_RATE:
            resampler = rtc.AudioResampler(frame.sample_rate, SAMPLE_RATE)
            frame = rtc.combine_audio_frames([*resampler.push(frame), *resampler.flush()])
        samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
        if frame.num_channels > 1:
            samples = samples.reshape(-1, frame.num_channels).mean(axis=1)
        chosen = language if isinstance(language, str) else self._language
        text = await asyncio.to_thread(self.transcribe, samples, chosen)
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language=chosen, text=text)],
        )
