# livekit-jvscribe-agent

A LiveKit voice agent that speaks Brazilian Portuguese and transcribes the user on the local CPU.
The speech-to-text is [jvscribe](https://github.com/paulohenriquevn/jvscribe), a 64M-parameter
Zipformer-CTC model for pt-BR, wrapped as a LiveKit Agents STT plugin. The user's audio is not sent
to a cloud STT for the conversation.

A web panel shows, for every turn:

- the jvscribe transcript as it forms, and how fast the CPU decoded it;
- the transcript a cloud STT (OpenAI) produced for the same audio, and how much later it arrived;
- how long each stage took: final transcript, end of turn, first LLM token, first TTS audio.

The cloud transcript exists only for the comparison. The agent answers from the jvscribe transcript.

## Status

This is a demo that runs on one machine. It was exercised with a recorded utterance played into a
room through a local LiveKit server; the list under [What was checked](#what-was-checked) says what
that covered. The LLM and the TTS use the OpenAI API, so the conversation needs network access and
an OpenAI key. Only the speech-to-text is local.

## Run it

Requirements: Linux on x86_64 or arm64, [uv](https://docs.astral.sh/uv/), git, and an OpenAI API key.

```bash
uv sync
scripts/setup.sh          # clones jvscribe into .vendor/, downloads livekit-server into .bin/
$EDITOR .env              # set OPENAI_API_KEY
scripts/run.sh            # LiveKit server, agent and panel
```

Open <http://127.0.0.1:8080>, click **Conversar** and speak Portuguese. The first run downloads the
model (71 MB) from the Hugging Face repository `paulohenriquevn/jvscribe`.

Without a microphone, play a 16 kHz mono WAV file into a room and read the panel messages in the
terminal:

```bash
uv run python scripts/fetch_test_audio.py
uv run python scripts/speak_into_room.py tests/fixtures/fleurs_ptbr_fisichella.wav
```

## Use the plugin in your own agent

```python
from livekit.agents import AgentSession
from livekit.plugins import silero
from livekit_jvscribe import JvscribeSTT

session = AgentSession(
    stt=JvscribeSTT(),
    vad=silero.VAD.load(),
    turn_handling={"turn_detection": "vad"},
    # llm=..., tts=...
)
```

`JvscribeSTT` streams interim transcripts every 0.5 s of audio and emits the final transcript when
the stream is flushed. Inside an `AgentSession` the framework flushes at the VAD end of speech, so
the session needs a VAD. The final transcript carries `audio_seconds`, `decode_seconds` and
`real_time_factor` in `SpeechData.metadata`.

jvscribe is not a pip package yet. The plugin loads its engine from a source checkout: the
`jvscribe_home` argument, then the `JVSCRIBE_HOME` variable, then `.vendor/jvscribe`.

## What was checked

On an Intel Core i7-1355U laptop, 2026-11-30, LiveKit Agents 1.9.0 and livekit-server 1.13.11:

- `uv run pytest` passes 11 tests. Eight of them run the real model on a FLEURS pt_br utterance
  through the LiveKit streaming interface, including 48 kHz input and silence.
- The same utterance played into a room reached the panel as interim and final jvscribe
  transcripts, with the turn metrics LiveKit computes, and the agent answered through the OpenAI
  LLM and TTS.
- In two runs with the agent process already warm, the streaming decode took 0.22 and 0.32 s per
  second of audio, the final jvscribe transcript came 0.80 and 0.83 s after the end of speech, and
  the OpenAI transcript of the same audio (`gpt-4o-mini-transcribe`) arrived 1.30 and 1.76 s after
  the jvscribe one. OpenAI wrote the sentence correctly except for the driver's name; jvscribe
  also changed "a largada" to "alargada" and, in one of the runs, "logo" to "longo".
- With a rejected OpenAI key the conversation stops at the LLM, and the panel shows the error for
  the cloud comparison.
- Not checked yet: a conversation with a live microphone in a browser.

The accuracy of the model is measured in the jvscribe repository, not here. Its model card reports
a WER of 15.99% on FLEURS pt_br `test[0:100]` (2,552 words, greedy CTC).

## Limits

- jvscribe gets foreign proper names wrong. On the test utterance it writes "Giancarlo Fisichella"
  as "che o car fetiqueila". The agent's instructions tell the LLM to expect that.
- The telephone-audio milestone of jvscribe is deferred, so 8 kHz call audio is out of scope here.
- The comparison shows one cloud model on your own voice. It is not a benchmark.
- The 40x real-time figure on the jvscribe model card is a one-pass decode. Streaming re-decodes a
  sliding window, so the speed the panel shows is lower.
