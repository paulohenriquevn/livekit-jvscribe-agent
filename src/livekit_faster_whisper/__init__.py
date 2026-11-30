"""LiveKit Agents speech-to-text plugin backed by faster-whisper, running on the local CPU."""

from .stt import FasterWhisperSTT

__all__ = ["FasterWhisperSTT"]
