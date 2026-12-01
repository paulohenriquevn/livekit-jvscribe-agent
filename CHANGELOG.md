# Changelog

## [Unreleased]

## [0.1.0] - 2026-12-01

### Added
- `JvscribeSTT`, a LiveKit Agents speech-to-text plugin that runs jvscribe on the local CPU, with interim transcripts sent when the text changes and a final transcript on flush or after three seconds with no new word (#1)
- Voice agent in Brazilian Portuguese that answers from the jvscribe transcript and sends the same audio to OpenAI STT for a side-by-side comparison (#1)
- Web panel built around an audio-reactive core that shows whether the agent is listening, writing or speaking, with the live transcript, both recognizers on the same audio, the answer as a caption and the latency of each stage per turn (#1)
- The web panel loads the LiveKit browser client from `web/vendor/`, fetched by `scripts/setup.sh`, so it opens with no internet (#1)
- `scripts/setup.sh` and `scripts/run.sh` to fetch jvscribe at a pinned commit and livekit-server, and to start the server, the agent and the panel (#1)
- `scripts/speak_into_room.py` to play a WAV file into a room and print the panel messages (#1)
- `VOICE_STACK=local` runs the whole conversation on the machine, with a local LLM server and Piper, and needs no API key; with `LOCAL_LLM_BASE_URL` set, the agent uses that server and `scripts/run.sh` starts none (#1)
- `PiperTTS`, a LiveKit Agents text-to-speech plugin that runs Piper on the local CPU (#1)
- The agent looks up the current time, the weather, an exchange rate and the web through tools, and the panel lists each lookup (#1)
- The agent takes short spoken commands and answers in a few short sentences: "notícias" returns up to three news items in one sentence each, "tempo em SP" the conditions now plus today and tomorrow, and "o que é NestJS" a direct answer in up to two sentences (#1)
- A web search that takes more than 2.5 s goes on in the background: the agent says it is searching, keeps listening and speaks the result when it arrives (#1)
- The weather lookup accepts a Brazilian state abbreviation after the city or alone, where it means the state capital, and ignores "Brasil" at the end (#1)
- `FINAL_STT_MODEL` makes a local Whisper model transcribe each finished utterance of up to 28 s again, and `FasterWhisperSTT` wraps faster-whisper as a LiveKit Agents plugin (#1)
- `AGENT_TIMEZONE` sets the time zone of the time lookup, and a name that is not an IANA time zone stops the agent at start (#1)
