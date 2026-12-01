"""Downloads the FLEURS pt_br utterance the tests use (Google, CC-BY-4.0).

The audio archive is read as a stream and the download stops at the first match, so only
the beginning of the archive is transferred.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/pt_br/"
UTTERANCE = "10083615766068544069.wav"
TARGET = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "fleurs_ptbr_fisichella.wav"


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with (
        urllib.request.urlopen(BASE + "audio/test.tar.gz") as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        for member in archive:
            if member.isfile() and Path(member.name).name == UTTERANCE:
                TARGET.write_bytes(archive.extractfile(member).read())
                print(f"wrote {TARGET}")
                return
    raise SystemExit(f"{UTTERANCE} not found in the FLEURS pt_br test archive")


if __name__ == "__main__":
    main()
