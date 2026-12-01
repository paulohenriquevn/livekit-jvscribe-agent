# livekit-jvscribe-agent

A LiveKit voice agent that speaks Brazilian Portuguese and transcribes the user on the local CPU.
The speech-to-text is [jvscribe](https://github.com/paulohenriquevn/jvscribe), a 64M-parameter
Zipformer-CTC model for pt-BR, wrapped as a LiveKit Agents STT plugin. The user's audio is not sent
to a cloud STT for the conversation.

https://github.com/user-attachments/assets/c243817b-eb9d-4232-91aa-9934d72b88a0

The video is a 71 s recording of the web panel on the `openai` stack, with the agent on a server.
The three questions (the time, the weather, the dollar) were synthesized with Piper and fed in
place of the microphone, so the voice asking is not a person. The pauses are not cut: the agent
started each answer 4.0 to 7.6 s after the end of the question.

A web panel shows, for every turn:

- the jvscribe transcript as it forms, and how fast the CPU decoded it;
- the transcript a cloud STT (OpenAI) produced for the same audio, and how much later it arrived;
- how long each stage took: final transcript, end of turn, first LLM token, first TTS audio.

The cloud transcript exists only for the comparison. The agent answers from the jvscribe transcript.

With `VOICE_STACK=local` the whole conversation stays on the machine: a local LLM (Gemma 4 E2B
through `llama-cpp-python`) answers and [Piper](https://github.com/OHF-Voice/piper1-gpl) speaks.
That mode needs no API key, no GPU and, once the models are on disk, no internet. The panel then
shows no cloud comparison.

The agent can also look things up while it talks: the current time, the weather in a city
(Open-Meteo), an exchange rate in reais (Frankfurter) and the web (`ddgs` and Wikipedia). None
of them needs a key. In the `local` stack these lookups are the only network calls, and the panel
lists each one with its duration and result.

## Status

This is a demo that runs on one machine. It was exercised with a recorded utterance played into a
room through a local LiveKit server; the list under [What was checked](#what-was-checked) says what
that covered. In the default `openai` stack the LLM and the TTS use the OpenAI API, so the
conversation needs network access and an OpenAI key, and only the speech-to-text is local. The
`local` stack was measured on a server CPU and not yet on a laptop.

## Run it

Requirements: Linux on x86_64 or arm64, [uv](https://docs.astral.sh/uv/), git, and an OpenAI API key.

```bash
uv sync
scripts/setup.sh          # clones jvscribe into .vendor/, downloads livekit-server into .bin/
$EDITOR .env              # set OPENAI_API_KEY
scripts/run.sh            # LiveKit server, agent and panel
```

Open <http://127.0.0.1:8080>, click **Iniciar conversa** and speak Portuguese. The first run downloads the
model (71 MB) from the Hugging Face repository `paulohenriquevn/jvscribe`.

To run with no key, set `VOICE_STACK=local` in `.env` instead of the OpenAI key. `scripts/run.sh`
then also starts the LLM server on port 8081. The first run downloads the LLM (2.8 GB) and the
Piper voice `pt_BR-cadu-medium` (63 MB); after that the demo runs offline. `LOCAL_LLM_BASE_URL`
points the agent at any other OpenAI-compatible server, and `.env.example` lists the other
settings.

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

`PiperTTS` from `livekit_piper` is the text-to-speech counterpart: `tts=PiperTTS()` downloads the
voice `pt_BR-cadu-medium` from `rhasspy/piper-voices`, and `PiperTTS(voice="pt_BR-faber-medium")`
picks another one. It synthesizes one sentence per call, so the session splits the answer into
sentences.

## What was checked

On an Intel Core i7-1355U laptop, 2026-11-30, LiveKit Agents 1.9.0 and livekit-server 1.13.11:

- `uv run pytest` passes 84 tests. Ten of them run the real model on a FLEURS pt_br utterance
  through the LiveKit streaming interface, including 48 kHz input, silence and speech that is
  never flushed, and three synthesize speech with the real Piper voice.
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
- In the browser panel, with the agent on the VPS described below and the `openai` stack, four
  questions synthesized with Piper were fed in place of the microphone ("que horas são", "tempo
  em Bom Sucesso, Minas Gerais", "quanto está o dólar hoje", "notícias de tecnologia"). In the
  take that was kept, the agent called the right tool for each and started speaking 4.0 to 7.6 s
  after the end of the question. In two of five takes jvscribe misheard a question ("que oda
  são", and "do ara" for the single word "dólar").
- Not checked yet: a conversation with a live microphone in a browser.

The `local` stack, on 8 vCPUs of an AMD EPYC 9355P VPS that was also running other workloads,
2026-11-30, with the LLM limited to 4 threads:

- Four spoken questions, synthesized with another Piper voice, were played into a room twice. The
  agent started answering 1.5 to 3.6 s after the end of each question (eight turns, median 2.5 s).
- Inside that time, the final jvscribe transcript took 0.61 to 0.67 s, the LLM finished its first
  sentence 0.8 to 2.4 s after it was asked, and Piper returned the first audio 0.06 to 0.49 s after
  receiving the sentence.
- The answers were short and in correct Portuguese. In one of the eight turns jvscribe heard
  "agente de voz" as "age de voz" and the LLM answered about something else.
- The processes of the demo held 6.7 GB of memory, 4.7 GB of it in the LLM server.
- With the tools declared, a turn that needs no tool still started in 2.3 s. A turn that called a
  tool started 3.7 to 4.9 s after the question, because the LLM runs twice: once to ask for the
  tool and once to phrase the result. A web search added about 4 s on top of that.
- Gemma 4 E2B called the right tool, or none, in 21 of 22 short written commands such as
  "dólar", "tempo em SP" and "o que é NestJS", in two runs. The miss was "explique sobre docker",
  answered from memory. The wording is fragile: the same instructions with the tools mentioned in
  passing got 5 of 16, with the tool names written out 12 of 22, and with one more example 16 and
  17 of 22. The comment above `INSTRUCTIONS` in `agent.py` lists what was tried.
- How to phrase the answer travels with each tool result and not in the instructions. A section
  on answer format in the instructions made the model write a well-formatted answer from memory.
- In a spoken conversation it called the time, weather, exchange-rate and search tools. The
  weather lookup failed in one run because jvscribe heard "Goiânia" as "luyânia", and in another
  run the LLM corrected "no iania" to "Goiânia" by itself.
- On 40 FLEURS pt_br utterances (1,035 words, mean 13.6 s, 4 threads), jvscribe had a WER of
  15.27% and decoded an utterance in 0.17 s; faster-whisper `small` had 7.25% in 0.96 s and
  `large-v3-turbo` had 3.38% in 3.27 s, all with greedy decoding and int8 weights.
- With `FINAL_STT_MODEL=small` the agent answered from the Whisper text, and a turn that called the
  time tool started after 4.6 s instead of 3.7 to 3.9 s. In that run the demo passed the 7.5 GB
  memory limit it was given and was stopped, so the option is off by default.
- Not checked yet: the `local` stack on a laptop CPU, and a conversation with the network cable
  unplugged. The figures above were also not measured again after the answers were shortened,
  the conversation history was capped and the tool-call reader started accepting a call written
  after a sentence; the instructions that decide which tool to call are the measured text.

The accuracy of the model is measured in the jvscribe repository, not here. Its model card reports
a WER of 15.99% on FLEURS pt_br `test[0:100]` (2,552 words, greedy CTC).

## Limits

- jvscribe gets foreign proper names wrong. On the test utterance it writes "Giancarlo Fisichella"
  as "che o car fetiqueila". The agent's instructions tell the LLM to expect that.
- The telephone-audio milestone of jvscribe is deferred, so 8 kHz call audio is out of scope here.
- The local LLM has about 2 billion effective parameters. It handles small talk and short factual
  questions; it was not evaluated on anything harder, and it does not recover from a transcript
  that lost the key word.
- The local LLM sometimes answers from memory a question that needed the web search, and then the
  answer can be wrong or out of date. Asking it to search ("pesquisa na web...") avoids that.
- `llama-cpp-python` does not parse Gemma's tool calls, so `gemma_tool_text.py` reads them from the
  answer text. Another local model needs its own reader or a server that returns OpenAI tool calls.
- The local LLM reads the instructions and the last twelve items of the conversation, about three
  turns with a lookup each, because its context is fixed. It forgets what was said before that.
- A city said with a Brazilian state abbreviation is looked up in Brazil only, and when no city
  of that name is in that state the agent says it did not find it. Without the abbreviation, the
  most populous place of that name is used, which can be in another country.
- A web search that takes more than 2.5 s goes on in the background, with LiveKit async tools:
  the agent says it is searching, the person can keep talking, and the result is spoken when it
  arrives. Asking for the same search again while it runs starts no second one. A faster search
  is answered directly. In one conversation on the `openai` stack with the search always in the
  background, the agent said "Estou buscando as últimas notícias de tecnologia, já volto com a
  resposta" and started the first news item about 16 s after the end of the question; the
  search itself had taken 1.15 s, which is why the
  2.5 s wait exists. With the wait, the same question was answered directly 4.2 s after it
  ended. Not checked yet: a search slow enough to go to the background in a real conversation,
  and the `local` stack.
- The web search has no official source. At most three news items are read out, and a result
  whose snippet is a cookie notice is dropped. News come from the `ddgs` news search, web results from
  the Yahoo and Bing engines of `ddgs`, which answer an unofficial client, and the Wikipedia API
  is the last resort. From the test server each engine alone returned nothing for one query in
  four; with the three in a row, eight of eight test queries got results in 0.7 to 5.9 s.
- The comparison shows one cloud model on your own voice. It is not a benchmark.
- The 40x real-time figure on the jvscribe model card is a one-pass decode. Streaming re-decodes a
  sliding window, so the speed the panel shows is lower.

## License

Apache-2.0, see [LICENSE](LICENSE). One dependency has other terms: `piper-tts`, which the
`local` stack uses to speak, is GPL-3.0-or-later. Its terms apply to whoever distributes this
project together with it.
