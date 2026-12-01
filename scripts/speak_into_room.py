"""Joins a room as a visitor, plays a WAV file as the microphone and prints what the panel gets.

Lets you exercise the agent without a browser or a microphone:

    uv run python scripts/speak_into_room.py tests/fixtures/fleurs_ptbr_fisichella.wav
"""

from __future__ import annotations

import argparse
import asyncio
import json
import urllib.request

import numpy as np
import soundfile as sf
from livekit import rtc

PANEL_TOPIC = "jvscribe-panel"
SAMPLE_RATE = 16000
FRAME_SAMPLES = SAMPLE_RATE // 100


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wav", help="16 kHz mono WAV file")
    parser.add_argument("--panel", default="http://127.0.0.1:8080", help="web panel address")
    parser.add_argument("--listen-seconds", type=float, default=15.0,
                        help="how long to keep listening after the audio ends")
    parser.add_argument("--lead-in-seconds", type=float, default=8.0,
                        help="silence before the audio, while the agent joins and greets")
    args = parser.parse_args()

    samples, sample_rate = sf.read(args.wav, dtype="float32")
    if sample_rate != SAMPLE_RATE or samples.ndim != 1:
        raise SystemExit(f"{args.wav}: expected 16 kHz mono, got {sample_rate} Hz, {samples.ndim} dim")
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)

    def fetch_access() -> dict[str, str]:
        with urllib.request.urlopen(f"{args.panel}/token") as response:
            return json.load(response)

    access = await asyncio.to_thread(fetch_access)

    room = rtc.Room()

    @room.on("data_received")
    def on_data(packet: rtc.DataPacket) -> None:
        if packet.topic == PANEL_TOPIC:
            print(packet.data.decode("utf-8"), flush=True)

    await room.connect(access["url"], access["token"])
    source = rtc.AudioSource(SAMPLE_RATE, 1)
    track = rtc.LocalAudioTrack.create_audio_track("microphone", source)
    await room.local_participant.publish_track(
        track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    )

    silence = np.zeros(FRAME_SAMPLES, dtype=np.int16)
    lead_in = [silence] * int(args.lead_in_seconds * 100)
    speech = [pcm[i : i + FRAME_SAMPLES] for i in range(0, len(pcm) - FRAME_SAMPLES + 1, FRAME_SAMPLES)]
    tail = [silence] * int(args.listen_seconds * 100)
    for chunk in [*lead_in, *speech, *tail]:
        await source.capture_frame(rtc.AudioFrame(chunk.tobytes(), SAMPLE_RATE, 1, FRAME_SAMPLES))

    await room.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
