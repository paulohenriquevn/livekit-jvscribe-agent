"""Serves the web panel and issues the LiveKit token the browser needs to join a room."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from aiohttp import web
from dotenv import load_dotenv
from livekit import api

load_dotenv()

PAGE = Path(__file__).parent / "index.html"
# The LiveKit browser client, fetched by scripts/setup.sh so the panel also works offline.
VENDOR = Path(__file__).parent / "vendor"
HOST = os.environ.get("PANEL_HOST", "127.0.0.1")
PORT = int(os.environ.get("PANEL_PORT", "8080"))


async def index(_: web.Request) -> web.FileResponse:
    return web.FileResponse(PAGE)


async def token(_: web.Request) -> web.Response:
    room = f"jvscribe-{secrets.token_hex(4)}"
    grant = api.VideoGrants(room_join=True, room=room)
    jwt = (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity(f"visitor-{secrets.token_hex(3)}")
        .with_grants(grant)
        .to_jwt()
    )
    return web.json_response({"url": os.environ["LIVEKIT_URL"], "room": room, "token": jwt})


def main() -> None:
    app = web.Application()
    if not (VENDOR / "livekit-client.umd.js").is_file():
        raise FileNotFoundError(
            f"{VENDOR / 'livekit-client.umd.js'} is missing, run scripts/setup.sh to fetch it"
        )
    app.add_routes([web.get("/", index), web.get("/token", token), web.static("/vendor", VENDOR)])
    web.run_app(app, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
