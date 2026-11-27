"""FastAPI application for Aegis."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from aegis import __version__
from aegis.api.routes import router as api_router
from aegis.config import get_settings
from aegis.llm.pricing import load_pricing_registry
from aegis.services.runs import get_run_manager, set_run_manager

logger = logging.getLogger("aegis")

WEB_DIST = Path(__file__).resolve().parent.parent.parent / "web" / "dist"


def load_corpus() -> int:
    """Indexes the reference documents for document search. Returns the chunk count."""
    from aegis.rag.ingest import ingest_corpus

    corpus_dir = get_settings().corpus_dir
    if not Path(corpus_dir).is_dir():
        logger.warning("No corpus folder at %s: document search will return nothing.", corpus_dir)
        return 0
    t0 = time.perf_counter()
    count = ingest_corpus(corpus_dir)
    logger.info("Indexed %d document chunks in %.1fs.", count, time.perf_counter() - t0)
    return count


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_pricing_registry()  # fail fast on a broken pricing file
    load_corpus()
    get_run_manager()  # created here so earlier runs saved in runs/ are loaded at startup
    yield
    set_run_manager(None)


app = FastAPI(
    title="Aegis",
    description="A maintenance analyst agent that checks every claim against the data before it reports.",
    version=__version__,
    lifespan=lifespan,
)

# Only the Vite dev server needs cross-origin access; the built UI is served from this app.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(api_router)

if (WEB_DIST / "index.html").is_file():
    if (WEB_DIST / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str) -> FileResponse:
        """Serves the built UI; unknown paths get index.html so client-side routes work."""
        if path == "api" or path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found.")
        candidate = (WEB_DIST / path).resolve()
        if path and candidate.is_file() and WEB_DIST.resolve() in candidate.parents:
            return FileResponse(candidate)
        return FileResponse(WEB_DIST / "index.html")
