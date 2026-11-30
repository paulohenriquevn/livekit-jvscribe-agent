#!/usr/bin/env bash
# Starts the LiveKit server, the agent and the web panel. Ctrl+C stops them all.
# With VOICE_STACK=local it also starts the local LLM server the agent talks to.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
set -a
[ -f .env ] && . ./.env
set +a
trap 'kill 0' EXIT

"$ROOT/.bin/livekit-server" --dev &
if [ "${VOICE_STACK:-openai}" = "local" ]; then
  uv run python -m llama_cpp.server \
    --hf_model_repo_id "${LOCAL_LLM_REPO:-ggml-org/gemma-4-E2B-it-GGUF}" \
    --model "${LOCAL_LLM_FILE:-gemma-4-E2B-it-Q4_0.gguf}" \
    --model_alias "${LOCAL_LLM_MODEL:-gemma-4-E2B-it}" \
    --n_ctx "${LOCAL_LLM_CONTEXT:-4096}" --n_threads "${LOCAL_LLM_THREADS:-4}" \
    --host 127.0.0.1 --port 8081 &
  # The agent's first turn would fail if it ran before the model finished loading.
  until curl -fsS -o /dev/null http://127.0.0.1:8081/v1/models; do sleep 1; done
fi
uv run python agent.py dev &
uv run python web/server.py &
wait
