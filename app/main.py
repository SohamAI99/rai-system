"""
app/main.py — FastAPI application entry point.

Wires together:
- Application lifecycle (startup / shutdown)
- Rate limiting via slowapi
- CORS (permissive during dev, locked down in prod)
- All API routers under /api/v1/
- Global exception handler
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.api.routes import health
from app.config import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ── Rate limiter ───────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address, default_limits=["10/minute"])


# ── Lifespan ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup tasks, yield control to the app, then run shutdown tasks."""
    logger.info(
        "Starting AI Research Assistant API | environment=%s",
        settings.environment,
    )
    # Future startup: Qdrant collection init, Redis ping, etc.
    yield
    logger.info("Shutting down AI Research Assistant API.")


# ── App instance ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Research Assistant",
    description=(
        "A RAG + Multi-Agent system that retrieves, analyses, and summarises "
        "academic research papers automatically."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── Middleware ─────────────────────────────────────────────────────────────────
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

_cors_origins = (
    ["*"]
    if settings.environment == "dev"
    else ["https://your-streamlit-app.streamlit.app"]  # lock down in prod
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global exception handler ───────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "Unhandled exception on %s %s: %s",
        request.method,
        request.url.path,
        exc,
        exc_info=True,
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal server error occurred. Please try again.",
            "path": str(request.url.path),
        },
    )


# ── Routers ────────────────────────────────────────────────────────────────────
API_PREFIX = "/api/v1"

app.include_router(health.router, prefix=API_PREFIX)

# Stub routers — will be filled in on Days 6 and 13
# app.include_router(research.router, prefix=API_PREFIX)
# app.include_router(upload.router, prefix=API_PREFIX)
# app.include_router(status.router, prefix=API_PREFIX)
# app.include_router(report.router, prefix=API_PREFIX)


# ── Root redirect ──────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    return {"message": "AI Research Assistant API. See /docs for endpoints."}
