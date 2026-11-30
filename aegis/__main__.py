"""`python -m aegis` (or the `aegis` command) starts the web app."""

from __future__ import annotations

import argparse
import logging


def main() -> None:
    parser = argparse.ArgumentParser(prog="aegis", description="Start the Aegis web app.")
    parser.add_argument("--host", default="127.0.0.1", help="Address to listen on (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000).")
    parser.add_argument("--reload", action="store_true", help="Restart when code changes (development).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # Put API keys from .env (GEMINI_API_KEY etc.) into the environment the providers read.
    # Variables already set in the shell win over the file.
    from dotenv import load_dotenv

    if load_dotenv(".env", override=False):
        print("Loaded settings from .env")

    import uvicorn

    print(f"Aegis is starting on http://{args.host}:{args.port}")
    uvicorn.run("aegis.api.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
