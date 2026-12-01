"""Shared fixtures: the real jvscribe model and one real Brazilian Portuguese utterance."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from livekit import rtc

from livekit_jvscribe import JvscribeCheckoutNotFoundError, JvscribeSTT

FIXTURES = Path(__file__).parent / "fixtures"
UTTERANCE_WAV = FIXTURES / "fleurs_ptbr_fisichella.wav"
FRAME_SAMPLES = 320  # 20 ms at 16 kHz, the frame size a LiveKit room delivers


@pytest.fixture(scope="session")
def jvscribe_stt() -> JvscribeSTT:
    try:
        return JvscribeSTT(jvscribe_home=os.environ.get("JVSCRIBE_HOME"))
    except JvscribeCheckoutNotFoundError as error:
        pytest.skip(str(error))


@pytest.fixture(scope="session")
def utterance_samples() -> np.ndarray:
    if not UTTERANCE_WAV.is_file():
        pytest.skip(f"{UTTERANCE_WAV} is missing, run scripts/fetch_test_audio.py")
    samples, sample_rate = sf.read(UTTERANCE_WAV, dtype="float32")
    assert sample_rate == 16000
    return samples


def to_frames(samples: np.ndarray, sample_rate: int = 16000) -> list[rtc.AudioFrame]:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    step = FRAME_SAMPLES * sample_rate // 16000
    return [
        rtc.AudioFrame(pcm[i : i + step].tobytes(), sample_rate, 1, len(pcm[i : i + step]))
        for i in range(0, len(pcm), step)
    ]
