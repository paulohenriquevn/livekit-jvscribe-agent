# Changelog

## [Unreleased]

### Added
- `JvscribeSTT`, a LiveKit Agents speech-to-text plugin that runs jvscribe on the local CPU, with interim transcripts and a final transcript on flush (#1)
- Voice agent in Brazilian Portuguese that answers from the jvscribe transcript and sends the same audio to OpenAI STT for a side-by-side comparison (#1)
- Web panel that shows the live transcript, both recognizers on the same audio and the latency of each stage per turn (#1)
- `scripts/setup.sh` and `scripts/run.sh` to fetch jvscribe and livekit-server and start the server, the agent and the panel (#1)
- `scripts/speak_into_room.py` to play a WAV file into a room and print the panel messages (#1)
- `VOICE_STACK=local` runs the whole conversation on the machine, with a local LLM server and Piper, and needs no API key (#1)
- `PiperTTS`, a LiveKit Agents text-to-speech plugin that runs Piper on the local CPU (#1)
- The agent looks up the current time, the weather, an exchange rate and the web through tools, and the panel lists each lookup (#1)
- `FINAL_STT_MODEL` makes a local Whisper model transcribe each finished utterance again, and `FasterWhisperSTT` wraps faster-whisper as a LiveKit Agents plugin (#1)

### Changed
- The agent takes short spoken commands and answers in a few short sentences: "notícias" returns three news items in one sentence each, "tempo em SP" the conditions now plus today and tomorrow, and "o que é NestJS" a direct answer in up to two sentences (#1)
- The weather lookup accepts a Brazilian state abbreviation after the city or alone, where it means the state capital, and ignores "Brasil" at the end (#1)
- The web panel loads the LiveKit browser client from `web/vendor/`, fetched by `scripts/setup.sh`, so it opens with no internet (#1)
- The web panel is redrawn around an audio-reactive core that shows whether the agent is listening, writing or speaking, with the answer as a live caption and the response time of each turn beside it (#1)

### Fixed
- The agent joins the room when the machine's CPU is busy; before, the LiveKit server answered "no servers available" and nobody answered the visitor (#1)
- `scripts/run.sh` starts the local LLM from the model already on disk when Hugging Face does not answer, and stops with an error when the LLM server exits; before, it waited forever (#1)
- A slow local LLM gets 60 s to answer and no retry; before, each retry after 10 s queued behind the request the client had given up on (#1)
- The news lookup drops a result whose snippet is the cookie notice of the page; before, the agent read it out as the first news item (#1)
