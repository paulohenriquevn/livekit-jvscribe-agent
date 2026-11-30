#!/usr/bin/env bash
# Starts the LiveKit server, the agent and the web panel. Ctrl+C stops the three.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
trap 'kill 0' EXIT

"$ROOT/.bin/livekit-server" --dev &
uv run python agent.py dev &
uv run python web/server.py &
wait
