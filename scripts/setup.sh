#!/usr/bin/env bash
# Fetches what the demo needs besides the Python dependencies:
# the jvscribe source (its engine is not a pip package yet), the LiveKit server binary and the
# LiveKit browser client, kept on disk so the panel works with no internet.
set -euo pipefail

# The plugin reads internals of jvscribe's streaming decoder (`buf`, `cache`, `t0`, `_decode`),
# so the checkout is pinned to the commit the tests ran against.
JVSCRIBE_COMMIT="0d271ade5ce3d47915a18b4476b23a01dbd2c7aa"
LIVEKIT_VERSION="1.13.11"
LIVEKIT_CLIENT_VERSION="2.24.1"
LIVEKIT_CLIENT_SHA256="5527d144aeca06079576f0c0fd6e72d23752f424708023afd87a1d78837a46d9"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ ! -d "$ROOT/.vendor/jvscribe" ]; then
  git init --quiet "$ROOT/.vendor/jvscribe"
  git -C "$ROOT/.vendor/jvscribe" remote add origin https://github.com/paulohenriquevn/jvscribe.git
  git -C "$ROOT/.vendor/jvscribe" fetch --quiet --depth 1 origin "$JVSCRIBE_COMMIT"
  git -C "$ROOT/.vendor/jvscribe" switch --quiet --detach FETCH_HEAD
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

client="$ROOT/web/vendor/livekit-client.umd.js"
if [ ! -f "$client" ]; then
  mkdir -p "$ROOT/web/vendor"
  curl -fsSL -o "$client.part" \
    "https://cdn.jsdelivr.net/npm/livekit-client@${LIVEKIT_CLIENT_VERSION}/dist/livekit-client.umd.js"
  echo "$LIVEKIT_CLIENT_SHA256  $client.part" | sha256sum --check --quiet
  mv "$client.part" "$client"
fi

[ -f "$ROOT/.env" ] || cp "$ROOT/.env.example" "$ROOT/.env"
echo "Ready. Run scripts/run.sh after putting your OpenAI key in .env,"
echo "or set VOICE_STACK=local in .env to run with no key and no internet."
