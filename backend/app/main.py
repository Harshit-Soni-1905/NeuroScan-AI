"""
NeuroScan AI - FastAPI Application Entrypoint
Configures CORS, lifespan events for model loading/unloading, exception handlers, and API router.
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi.errors import RateLimitExceeded

from backend.app.api.limiter import limiter
from backend.app.api.routes import router as api_router
from backend.app.config import settings
from backend.app.schemas.prediction import ErrorResponse
from backend.app.services.model_service import model_service

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager handling startup model loading
    and shutdown cleanup of hooks and GPU VRAM references.
    """
    logger.info("Starting NeuroScan AI FastAPI backend...")
    try:
        model_service.load_model()
        logger.info("Model checkpoint successfully loaded into ModelService singleton.")
    except Exception as e:
        logger.error(f"Failed to load model checkpoint during startup: {e}", exc_info=True)
        # We permit the app to start even if checkpoint is missing so /health can report degraded status

    yield

    logger.info("Shutting down NeuroScan AI FastAPI backend...")
    model_service.unload_model()
    logger.info("Backend shutdown complete.")


# Initialize FastAPI app
app = FastAPI(
    title=settings.PROJECT_NAME,
    description=settings.PROJECT_DESCRIPTION,
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Attach slowapi rate limiter to app state and exception handler
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    """Custom handler for RateLimitExceeded returning HTTP 429 Too Many Requests."""
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content=ErrorResponse(
            detail=f"Rate limit exceeded: {exc.detail}",
            error_code="RATE_LIMIT_EXCEEDED",
        ).model_dump(),
    )


# Configure CORS middleware restricted strictly to local frontend dev origins and required methods/headers
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# Include API routes
app.include_router(api_router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler preventing internal traceback leaks to API clients."""
    logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            detail="An internal server error occurred while processing your request.",
            error_code="INTERNAL_SERVER_ERROR",
        ).model_dump(),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.app.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
