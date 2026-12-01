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

# scripts/setup.sh downloads the server into .bin/; where it has no prebuilt binary it asks for
# one on PATH.
livekit_server="$ROOT/.bin/livekit-server"
[ -x "$livekit_server" ] || livekit_server="$(command -v livekit-server || true)"
if [ -z "$livekit_server" ]; then
  echo "livekit-server not found in .bin/ or on PATH. Run scripts/setup.sh first." >&2
  exit 1
fi

"$livekit_server" --dev &
# With LOCAL_LLM_BASE_URL set, the agent talks to that server and none is started here.
if [ "${VOICE_STACK:-openai}" = "local" ] && [ -z "${LOCAL_LLM_BASE_URL:-}" ]; then
  # The model is resolved to a file first: given a repository, the server lists it online on
  # every start and exits when Hugging Face does not answer, even with the model on disk.
  model_path="$(uv run python -c 'import sys
from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], sys.argv[2]))' \
    "${LOCAL_LLM_REPO:-ggml-org/gemma-4-E2B-it-GGUF}" "${LOCAL_LLM_FILE:-gemma-4-E2B-it-Q4_0.gguf}")"
  uv run python -m llama_cpp.server \
    --model "$model_path" \
    --model_alias "${LOCAL_LLM_MODEL:-gemma-4-E2B-it}" \
    --n_ctx "${LOCAL_LLM_CONTEXT:-4096}" --n_threads "${LOCAL_LLM_THREADS:-4}" \
    --host 127.0.0.1 --port 8081 &
  llm_pid=$!
  # The agent's first turn would fail if it ran before the model finished loading.
  until curl -fsS -o /dev/null http://127.0.0.1:8081/v1/models 2>/dev/null; do
    if ! kill -0 "$llm_pid" 2>/dev/null; then
      echo "The local LLM server exited before answering. Its error is above." >&2
      exit 1
    fi
    sleep 1
  done
fi
uv run python agent.py dev &
uv run python web/server.py &
wait
