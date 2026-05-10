from __future__ import annotations

import argparse
import asyncio
import json

import uvicorn

from jarvis.api.server import create_app
from jarvis.config import load_settings
from jarvis.logging import configure_logging
from jarvis.runtime import build_runtime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Jarvis OS control surface")
    subcommands = parser.add_subparsers(dest="command")

    serve = subcommands.add_parser("serve", help="Run the Jarvis API and UI server")
    serve.add_argument("--host", default=None, help="Override bind host")
    serve.add_argument("--port", type=int, default=None, help="Override bind port")

    chat = subcommands.add_parser("chat", help="Process a single text request")
    chat.add_argument("text", help="User message to process")
    chat.add_argument("--session", default=None, help="Session identifier")
    chat.add_argument("--execute", action="store_true", help="Execute safe automation actions")

    voice = subcommands.add_parser("voice", help="Run the realtime voice loop")
    voice.add_argument("--session", default=None, help="Session identifier")
    voice.add_argument("--mood", default="neutral", help="User mood for greeting selection")
    voice.add_argument("--once", action="store_true", help="Run a single passive listening cycle")

    subcommands.add_parser("inspect", help="Print runtime configuration summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    settings = load_settings()
    configure_logging(settings.log_level)

    if args.command in (None, "serve"):
        runtime = build_runtime(settings)
        app = create_app(runtime)
        uvicorn.run(
            app,
            host=args.host or settings.host,
            port=args.port or settings.port,
            log_level=settings.log_level.lower(),
        )
        return 0

    if args.command == "inspect":
        print(json.dumps(settings.redacted_dict(), indent=2, default=str))
        return 0

    if args.command == "chat":
        runtime = build_runtime(settings)
        response = asyncio.run(
            runtime.process_text(
                session_id=args.session or settings.default_session_id,
                text=args.text,
                source="cli",
                metadata={"execute": args.execute},
            )
        )
        print(json.dumps(response.to_dict(), indent=2, default=str))
        return 0

    if args.command == "voice":
        runtime = build_runtime(settings)

        async def run_voice() -> int:
            await runtime.startup()
            session_id = args.session or settings.default_session_id
            if args.once:
                await runtime.voice.run_once(session_id=session_id, mood=args.mood)
                print(json.dumps(runtime.voice.snapshot(), indent=2, default=str))
                return 0

            await runtime.voice.start(session_id=session_id, mood=args.mood)
            print("Jarvis voice loop is active. Press Ctrl+C to stop.")
            try:
                while runtime.voice.state.active:
                    await asyncio.sleep(0.5)
            except KeyboardInterrupt:
                pass
            await runtime.voice.stop()
            print(json.dumps(runtime.voice.snapshot(), indent=2, default=str))
            return 0

        return asyncio.run(run_voice())

    parser.print_help()
    return 1
