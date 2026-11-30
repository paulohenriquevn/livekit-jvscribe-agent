"""LiveKit Agents TTS plugin backed by Piper, running on the local CPU."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from livekit.agents import APIConnectOptions, tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS
from piper import PiperVoice

VOICE_REPO = "rhasspy/piper-voices"
DEFAULT_VOICE = "pt_BR-cadu-medium"
PROVIDER = "piper"
NUM_CHANNELS = 1


class PiperVoiceNameError(ValueError):
    """The voice name does not follow Piper's `<language>_<REGION>-<speaker>-<quality>` form."""


def voice_files(voice_name: str) -> tuple[str, str]:
    """Paths of the model and its config inside the `rhasspy/piper-voices` repository."""
    parts = voice_name.split("-")
    if len(parts) != 3 or "_" not in parts[0] or not all(parts):
        raise PiperVoiceNameError(
            f"invalid Piper voice name {voice_name!r}, expected a name such as {DEFAULT_VOICE!r}"
        )
    locale, speaker, quality = parts
    language = locale.split("_")[0]
    model = f"{language}/{locale}/{speaker}/{quality}/{voice_name}.onnx"
    return model, f"{model}.json"


def download_voice(voice_name: str) -> Path:
    """Returns the local path of the voice model, downloading it and its config if needed."""
    from huggingface_hub import hf_hub_download

    model, config = voice_files(voice_name)
    hf_hub_download(VOICE_REPO, config)
    return Path(hf_hub_download(VOICE_REPO, model))


class PiperTTS(tts.TTS):
    """Speech synthesis on CPU with no network call once the voice is on disk.

    Piper synthesizes one whole text per call, so inside an `AgentSession` the framework
    splits the answer into sentences and calls `synthesize` for each one.
    """

    def __init__(
        self,
        *,
        voice: str = DEFAULT_VOICE,
        model_path: str | os.PathLike[str] | None = None,
    ) -> None:
        """
        Args:
            voice: Piper voice name, used to download the model from `rhasspy/piper-voices`.
            model_path: local `.onnx` voice with its `.onnx.json` beside it. When given,
                nothing is downloaded and `voice` is only a label.
        """
        self._voice_name = voice
        self._voice = PiperVoice.load(Path(model_path) if model_path else download_voice(voice))
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=self._voice.config.sample_rate,
            num_channels=NUM_CHANNELS,
        )

    @property
    def model(self) -> str:
        return self._voice_name

    @property
    def provider(self) -> str:
        return PROVIDER

    def synthesize_pcm(self, text: str) -> bytes:
        """16-bit mono PCM of the whole text, at `sample_rate`."""
        return b"".join(chunk.audio_int16_bytes for chunk in self._voice.synthesize(text))

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> PiperChunkedStream:
        return PiperChunkedStream(tts=self, input_text=text, conn_options=conn_options)


class PiperChunkedStream(tts.ChunkedStream):
    def __init__(
        self, *, tts: PiperTTS, input_text: str, conn_options: APIConnectOptions
    ) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._piper = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._piper.sample_rate,
            num_channels=NUM_CHANNELS,
            mime_type="audio/pcm",
        )
        output_emitter.push(await asyncio.to_thread(self._piper.synthesize_pcm, self.input_text))
        output_emitter.flush()
