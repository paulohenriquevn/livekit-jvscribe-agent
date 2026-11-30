"""Piper synthesis through the LiveKit TTS interface, with the real voice model."""

from __future__ import annotations

import numpy as np
import pytest

from livekit_piper import PiperTTS, PiperVoiceNameError, voice_files

SENTENCE = "Oi, tudo bem? Eu rodo inteira neste computador."


@pytest.fixture(scope="module")
def piper() -> PiperTTS:
    return PiperTTS()


def test_voice_name_maps_to_its_files_in_the_voice_repository():
    assert voice_files("pt_BR-cadu-medium") == (
        "pt/pt_BR/cadu/medium/pt_BR-cadu-medium.onnx",
        "pt/pt_BR/cadu/medium/pt_BR-cadu-medium.onnx.json",
    )


@pytest.mark.parametrize("name", ["cadu", "pt_BR-cadu", "ptBR-cadu-medium", "pt_BR--medium"])
def test_malformed_voice_name_is_rejected_with_the_expected_form(name: str):
    with pytest.raises(PiperVoiceNameError, match="pt_BR-cadu-medium"):
        voice_files(name)


async def test_a_sentence_becomes_mono_audio_of_plausible_duration(piper: PiperTTS):
    frame = await piper.synthesize(SENTENCE).collect()

    assert frame.sample_rate == piper.sample_rate == 22050
    assert frame.num_channels == 1
    assert 1.5 < frame.duration < 8.0


async def test_synthesized_audio_is_not_silence(piper: PiperTTS):
    frame = await piper.synthesize(SENTENCE).collect()

    samples = np.frombuffer(frame.data, dtype=np.int16)
    assert np.abs(samples).max() > 3000


def test_tts_reports_the_voice_and_provider_for_metrics(piper: PiperTTS):
    assert (piper.model, piper.provider) == ("pt_BR-cadu-medium", "piper")
