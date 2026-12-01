"""faster-whisper through the LiveKit STT interface, with the real `small` model."""

from __future__ import annotations

import numpy as np
import pytest
from livekit import rtc

from livekit_faster_whisper import FasterWhisperSTT


@pytest.fixture(scope="module")
def whisper() -> FasterWhisperSTT:
    return FasterWhisperSTT(model="small", threads=2)


def frame_from(samples: np.ndarray, sample_rate: int) -> rtc.AudioFrame:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    return rtc.AudioFrame(pcm.tobytes(), sample_rate, 1, len(pcm))


async def test_a_recorded_utterance_is_transcribed_in_portuguese(whisper, utterance_samples):
    event = await whisper.recognize(frame_from(utterance_samples, 16000))

    assert "controle do carro" in event.alternatives[0].text.lower()


async def test_audio_at_48_khz_gives_the_same_words_as_16_khz(whisper, utterance_samples):
    samples = utterance_samples
    upsampled = np.interp(
        np.linspace(0, len(samples) - 1, len(samples) * 3), np.arange(len(samples)), samples
    ).astype(np.float32)

    event = await whisper.recognize(frame_from(upsampled, 48000))

    assert "controle do carro" in event.alternatives[0].text.lower()


def test_stt_reports_the_model_and_provider_for_metrics(whisper):
    assert (whisper.model, whisper.provider) == ("small", "faster-whisper")
