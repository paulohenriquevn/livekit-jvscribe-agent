"""Audio conversion shared by the speech-to-text plugins of this repository."""

from __future__ import annotations

import numpy as np
from livekit import rtc
from livekit.agents import utils

SAMPLE_RATE = 16000


def frame_to_float32(frame: rtc.AudioFrame) -> np.ndarray:
    """Converts a 16-bit PCM frame to mono float32 in [-1, 1]."""
    samples = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
    if frame.num_channels > 1:
        samples = samples.reshape(-1, frame.num_channels).mean(axis=1)
    return samples


def buffer_to_float32(buffer: utils.AudioBuffer) -> np.ndarray:
    """A whole audio buffer as mono float32 at 16 kHz, the input both recognizers expect."""
    frame = rtc.combine_audio_frames(buffer)
    if frame.sample_rate != SAMPLE_RATE:
        resampler = rtc.AudioResampler(frame.sample_rate, SAMPLE_RATE)
        frame = rtc.combine_audio_frames([*resampler.push(frame), *resampler.flush()])
    return frame_to_float32(frame)


__all__ = ["SAMPLE_RATE", "buffer_to_float32", "frame_to_float32"]
