"""The plugin transcribes real speech through the LiveKit streaming interface."""

from __future__ import annotations

import asyncio
import itertools
import re
import unicodedata

import numpy as np
from livekit.agents import stt

from .conftest import to_frames


def normalize(text: str) -> list[str]:
    stripped = unicodedata.normalize("NFKD", text.lower())
    stripped = "".join(c for c in stripped if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]", " ", stripped).split()


def word_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, 1):
        current = [i]
        for j, hyp_word in enumerate(hypothesis, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref_word != hyp_word))
            )
        previous = current
    return previous[-1] / len(reference)


# The model's accuracy is measured by jvscribe's own evaluation. These tests check that the
# plugin delivers the audio intact, so they look for the part of the utterance without the
# foreign proper name, which the model gets right in a one-pass decode.
EXPECTED_PHRASE = "perdeu o controle do carro e acabou a corrida"


async def collect(stream: stt.RecognizeStream) -> list[stt.SpeechEvent]:
    return [event async for event in stream]


async def test_flush_finalizes_the_segment_with_the_spoken_words(
    jvscribe_stt, utterance_samples
):
    stream = jvscribe_stt.stream()
    for frame in to_frames(utterance_samples):
        stream.push_frame(frame)
    stream.end_input()
    events = await collect(stream)

    finals = [e for e in events if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert len(finals) == 1
    assert EXPECTED_PHRASE in " ".join(normalize(finals[0].alternatives[0].text))


async def test_final_transcript_stays_close_to_a_one_pass_decode_of_the_same_audio(
    jvscribe_stt, utterance_samples
):
    stream = jvscribe_stt.stream()
    for frame in to_frames(utterance_samples):
        stream.push_frame(frame)
    stream.end_input()
    final = next(
        e for e in await collect(stream) if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    )
    one_pass = await jvscribe_stt.recognize(to_frames(utterance_samples))

    # Feeding the audio in 20 ms frames moves a word boundary now and then ("a largada"
    # against "alargada"), so the two decodes may differ by a word or two, not more.
    difference = word_error_rate(
        normalize(one_pass.alternatives[0].text), normalize(final.alternatives[0].text)
    )
    assert difference <= 0.15, final.alternatives[0].text


async def test_interim_transcripts_arrive_before_the_final_one(jvscribe_stt, utterance_samples):
    stream = jvscribe_stt.stream()
    for frame in to_frames(utterance_samples):
        stream.push_frame(frame)
    stream.end_input()
    types = [e.type for e in await collect(stream)]

    assert types[0] == stt.SpeechEventType.START_OF_SPEECH
    assert stt.SpeechEventType.INTERIM_TRANSCRIPT in types
    assert types.index(stt.SpeechEventType.INTERIM_TRANSCRIPT) < types.index(
        stt.SpeechEventType.FINAL_TRANSCRIPT
    )
    assert types[-1] == stt.SpeechEventType.END_OF_SPEECH


async def test_each_flush_yields_its_own_final_transcript(jvscribe_stt, utterance_samples):
    stream = jvscribe_stt.stream()
    for _ in range(2):
        for frame in to_frames(utterance_samples):
            stream.push_frame(frame)
        stream.flush()
    stream.end_input()
    finals = [
        e.alternatives[0].text
        for e in await collect(stream)
        if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    ]

    assert len(finals) == 2
    assert finals[0] == finals[1]


async def test_final_transcript_reports_decoding_faster_than_real_time(
    jvscribe_stt, utterance_samples
):
    stream = jvscribe_stt.stream()
    for frame in to_frames(utterance_samples):
        stream.push_frame(frame)
    stream.end_input()
    final = next(
        e for e in await collect(stream) if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    )

    metadata = final.alternatives[0].metadata
    assert metadata["audio_seconds"] > 0
    assert 0 < metadata["real_time_factor"] < 1.0


async def test_silence_yields_no_transcript_and_keeps_the_window_bounded(jvscribe_stt):
    stream = jvscribe_stt.stream()
    for frame in to_frames(np.zeros(16000 * 10, dtype=np.float32)):
        stream.push_frame(frame)
    while stream._input_ch.qsize() > 0:
        await asyncio.sleep(0.05)
    window_seconds = len(stream._decoder.buf) / 16000
    stream.end_input()
    events = await collect(stream)

    assert [e for e in events if e.alternatives] == []
    assert window_seconds <= 3.5


async def test_48khz_input_is_resampled_before_decoding(
    jvscribe_stt, utterance_samples
):
    upsampled = np.interp(
        np.arange(0, len(utterance_samples), 1 / 3), np.arange(len(utterance_samples)), utterance_samples
    ).astype(np.float32)
    stream = jvscribe_stt.stream()
    for frame in to_frames(upsampled, sample_rate=48000):
        stream.push_frame(frame)
    stream.end_input()
    final = next(
        e for e in await collect(stream) if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    )

    assert EXPECTED_PHRASE in " ".join(normalize(final.alternatives[0].text))


async def test_recognize_transcribes_a_whole_buffer(
    jvscribe_stt, utterance_samples
):
    event = await jvscribe_stt.recognize(to_frames(utterance_samples))

    assert EXPECTED_PHRASE in " ".join(normalize(event.alternatives[0].text))


async def test_speech_followed_by_silence_is_finalized_without_a_flush(
    jvscribe_stt, utterance_samples
):
    stream = jvscribe_stt.stream()
    silence = np.zeros(16000 * 5, dtype=np.float32)
    for frame in to_frames(np.concatenate([utterance_samples, silence])):
        stream.push_frame(frame)

    async def first_final() -> stt.SpeechEvent:
        async for event in stream:
            if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                return event
        raise AssertionError("the stream ended with no final transcript")

    final = await asyncio.wait_for(first_final(), timeout=60)
    stream.end_input()
    later_finals = [
        e for e in await collect(stream) if e.type == stt.SpeechEventType.FINAL_TRANSCRIPT
    ]

    assert EXPECTED_PHRASE in " ".join(normalize(final.alternatives[0].text))
    assert later_finals == []


async def test_an_interim_transcript_is_sent_only_when_its_text_changes(
    jvscribe_stt, utterance_samples
):
    stream = jvscribe_stt.stream()
    for frame in to_frames(utterance_samples):
        stream.push_frame(frame)
    stream.end_input()
    interims = [
        e.alternatives[0].text
        for e in await collect(stream)
        if e.type == stt.SpeechEventType.INTERIM_TRANSCRIPT
    ]

    assert all(text != previous for previous, text in itertools.pairwise(interims))
