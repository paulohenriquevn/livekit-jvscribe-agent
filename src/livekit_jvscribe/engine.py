"""Loads the jvscribe inference engine and its published model.

jvscribe is not a pip-installable package yet: its modules import each other by flat name
(`from audio import SR`) and expect `jvscribe/common` on `sys.path`. This module is the only
place that knows about that layout, so the rest of the plugin imports nothing from jvscribe
directly.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
MODEL_REPO = "paulohenriquevn/jvscribe"
JVSCRIBE_HOME_VAR = "JVSCRIBE_HOME"
MODEL_FILES = ("model.int8.onnx", "model_card.json", "tokens.txt")


class JvscribeCheckoutNotFoundError(RuntimeError):
    """The jvscribe source checkout is missing or is not a jvscribe repository."""


@dataclass(frozen=True)
class JvscribeEngine:
    """An ONNX session plus vocabulary, shared by every stream of one STT instance."""

    session: Any
    id2tok: dict[int, str]
    model_path: Path
    _streaming: Any

    def new_stream(self, *, hop_s: float) -> Any:
        """A fresh sliding-window decoder (jvscribe's `StreamingCTC`) over the shared session."""
        return self._streaming.StreamingCTC(self.session, self.id2tok, hop_s=hop_s)

    def finish_segment(self, decoder: Any, audio: np.ndarray, final_words: list[str]) -> list[str]:
        """Feeds the last audio of a segment and returns every word of that segment.

        While the window was never trimmed it still holds the whole segment, so its full
        decode is the answer and matches a one-pass decode. Joining confirmed and tentative
        words instead can repeat the last word, because the tentative tail is re-decoded
        with more context ("alargada" confirmed, then "a largada" tentative).
        """
        if decoder.t0 > 0.0:
            new_final, tentative = decoder.update(audio)
            return [*final_words, *new_final, *tentative]
        decoder.buf = np.concatenate([decoder.buf, audio])
        decoder.cache.append(audio)
        words, _ = decoder._decode()
        return words

    def transcribe(self, audio: np.ndarray) -> str:
        """Decodes a whole utterance in one pass (greedy CTC)."""
        if len(audio) == 0:
            return ""
        cache = self._streaming.FeatureCache()
        cache.append(audio)
        feats = cache.features()
        if len(feats) == 0:
            return ""
        log_probs, _ = self.session.run(
            ["log_probs", "log_probs_len"],
            {
                "x": feats[None].astype(np.float32),
                "x_lens": np.array([feats.shape[0]], dtype=np.int64),
            },
        )
        path = log_probs[0].argmax(-1)
        stride = (len(audio) / SAMPLE_RATE) / max(1, len(path))
        words, _ = self._streaming.ctc_words(path, self.id2tok, stride, 0.0)
        return " ".join(words)


def resolve_jvscribe_home(jvscribe_home: str | os.PathLike[str] | None = None) -> Path:
    """Returns the jvscribe checkout: the argument, then `JVSCRIBE_HOME`, then `.vendor/jvscribe`."""
    candidate = Path(
        jvscribe_home or os.environ.get(JVSCRIBE_HOME_VAR) or Path.cwd() / ".vendor" / "jvscribe"
    )
    common = candidate / "jvscribe" / "common"
    if not (common / "streaming.py").is_file():
        raise JvscribeCheckoutNotFoundError(
            f"no jvscribe checkout at {candidate} (expected {common / 'streaming.py'}). "
            f"Clone https://github.com/paulohenriquevn/jvscribe there or set {JVSCRIBE_HOME_VAR}."
        )
    return candidate


def download_model(model_dir: str | os.PathLike[str] | None = None) -> Path:
    """Returns a directory holding the model, its card and its vocabulary."""
    if model_dir is not None:
        return Path(model_dir)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL_REPO, allow_patterns=list(MODEL_FILES)))


def load_engine(
    *,
    jvscribe_home: str | os.PathLike[str] | None = None,
    model_dir: str | os.PathLike[str] | None = None,
    threads: int | None = None,
) -> JvscribeEngine:
    """Loads the model declared by `model_card.json`, validated against its vocabulary."""
    home = resolve_jvscribe_home(jvscribe_home)
    common = str(home / "jvscribe" / "common")
    if common not in sys.path:
        sys.path.insert(0, common)

    import streaming  # type: ignore[import-not-found]  # jvscribe/common/streaming.py
    from engine import Motor  # type: ignore[import-not-found]  # jvscribe/common/engine.py

    directory = download_model(model_dir)
    card = json.loads((directory / "model_card.json").read_text(encoding="utf-8"))
    motor = Motor.carregar(
        model=str(directory / card["model_file"]),
        tokens=str(directory / card["tokens_file"]),
        threads=threads,
    )
    return JvscribeEngine(
        session=motor.sessao,
        id2tok=motor.id2tok,
        model_path=Path(motor.modelo),
        _streaming=streaming,
    )
