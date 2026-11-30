#!/usr/bin/env bash
# Fetches what the demo needs besides the Python dependencies:
# the jvscribe source (its engine is not a pip package yet) and the LiveKit server binary.
set -euo pipefail

LIVEKIT_VERSION="1.13.11"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ ! -d "$ROOT/.vendor/jvscribe" ]; then
  git clone --depth 1 https://github.com/paulohenriquevn/jvscribe.git "$ROOT/.vendor/jvscribe"
fi

if [ ! -x "$ROOT/.bin/livekit-server" ]; then
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) asset="livekit_${LIVEKIT_VERSION}_linux_amd64.tar.gz" ;;
    Linux-aarch64) asset="livekit_${LIVEKIT_VERSION}_linux_arm64.tar.gz" ;;
    *)
      echo "No prebuilt livekit-server for $(uname -s)-$(uname -m) in this script." >&2
      echo "Install it from https://docs.livekit.io/transport/self-hosting/local/ and put it on PATH." >&2
      exit 1
      ;;
  esac
  base="https://github.com/livekit/livekit/releases/download/v${LIVEKIT_VERSION}"
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  curl -fsSL -o "$tmp/$asset" "$base/$asset"
  curl -fsSL -o "$tmp/checksums.txt" "$base/checksums.txt"
  (cd "$tmp" && grep " $asset\$" checksums.txt | sha256sum --check --quiet)
  mkdir -p "$ROOT/.bin"
  tar -xzf "$tmp/$asset" -C "$ROOT/.bin" livekit-server
fi

[ -f "$ROOT/.env" ] || cp "$ROOT/.env.example" "$ROOT/.env"
echo "Ready. Put your OpenAI key in .env, then run: scripts/run.sh"
