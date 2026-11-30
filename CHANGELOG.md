# Changelog

## [Unreleased]

### Added
- `JvscribeSTT`, a LiveKit Agents speech-to-text plugin that runs jvscribe on the local CPU, with interim transcripts and a final transcript on flush (#1)
- Voice agent in Brazilian Portuguese that answers from the jvscribe transcript and sends the same audio to OpenAI STT for a side-by-side comparison (#1)
- Web panel that shows the live transcript, both recognizers on the same audio and the latency of each stage per turn (#1)
- `scripts/setup.sh` and `scripts/run.sh` to fetch jvscribe and livekit-server and start the server, the agent and the panel (#1)
- `scripts/speak_into_room.py` to play a WAV file into a room and print the panel messages (#1)
