"""
main.py — FastAPI entry point for the Satellite Intelligence Platform.
Run: uvicorn main:app --reload --port 8000
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import model_utils as mu

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Lifespan — load models once at startup
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading models …")
    app.state.unet      = mu.load_unet()
    app.state.samcd     = mu.load_samcd()
    app.state.fastsam   = mu.load_fastsam_backbone()
    app.state.gemini_key = _load_gemini_key()
    logger.info("All models loaded.")
    yield
    logger.info("Shutting down.")


def _load_gemini_key() -> str | None:
    try:
        import gemini_config
        return gemini_config.GEMINI_API_KEY
    except Exception:
        return None


# ─────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────
app = FastAPI(
    title="Satellite Intelligence Platform",
    description="Multitemporal satellite image analysis: segmentation, change detection, edge detection, medical imaging, AI analysis.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Routers
# ─────────────────────────────────────────────
from routers import segment, change, detect, edit, ai, batch

app.include_router(segment.router, prefix="/api/segment", tags=["Segmentation"])
app.include_router(change.router,  prefix="/api/change",  tags=["Change Detection"])
app.include_router(detect.router,  prefix="/api/detect",  tags=["Detection"])
app.include_router(edit.router,    prefix="/api/edit",    tags=["Interactive Editing"])
app.include_router(ai.router,      prefix="/api/ai",      tags=["AI Analysis"])
app.include_router(batch.router,   prefix="/api/batch",   tags=["Batch Processing"])

# ─────────────────────────────────────────────
# Status endpoint
# ─────────────────────────────────────────────
@app.get("/api/models/status", tags=["Health"])
async def model_status(request: Request):
    return {
        "unet":    "loaded" if request.app.state.unet    else "failed",
        "samcd":   "loaded" if request.app.state.samcd   else "failed",
        "fastsam": "loaded" if request.app.state.fastsam else "failed",
        "gemini":  "configured" if request.app.state.gemini_key else "not configured",
    }


# ─────────────────────────────────────────────
# Serve frontend SPA
# ─────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/", include_in_schema=False)
async def serve_index():
    return FileResponse("frontend/index.html")
