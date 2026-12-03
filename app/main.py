import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from starlette.exceptions import HTTPException as StarletteHTTPException
from app.core.config import settings
from app.core.database import AsyncSessionLocal, close_db, ensure_db_initialized
from app.routers import analytics_router, auth_router, demo_router, reports_router, tickets_router
from app.services.ml_client import MLServiceError, ml_client

# Configure structured logging
logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("road_damage_app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager handling startup, seeding, and shutdown events."""
    logger.info(f"Starting {settings.PROJECT_NAME} v{settings.VERSION}...")

    # 1. Ensure uploads directory exists
    try:
        upload_dir = settings.upload_path
        logger.info(f"Storage directory ensured at: {upload_dir.resolve()}")
    except Exception as exc:
        logger.warning(f"Storage directory check warning: {exc}")

    # 2. Initialize database schema & seed demo data if empty
    try:
        await ensure_db_initialized()
    except Exception as exc:
        logger.warning(f"Database initialization warning in lifespan: {exc}")

    # 3. Pre-warm ML HTTP client
    try:
        await ml_client.get_client()
        logger.info(f"Connected to ML Service base URL: {settings.ml_base_url}")
    except Exception as exc:
        logger.warning(f"Could not pre-warm ML client: {exc}")

    yield

    # 4. Cleanup on shutdown
    logger.info("Application shutting down...")
    try:
        await ml_client.close()
    except Exception:
        pass
    try:
        await close_db()
    except Exception:
        pass
    logger.info("Application shutdown complete.")


# Instantiate FastAPI application
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "Production-ready backend API for Road Damage Detection, Automated Maintenance Ticket "
        "Generation, Corridor Work-Order Bundling, and AI Proof-of-Repair Verification using "
        "YOLO Computer Vision inference."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
)

# Configure CORS Middleware (allow_origins=["*"], all methods & headers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Mount Uploads directory as Static Files for image/video access
try:
    app.mount(
        "/uploads",
        StaticFiles(directory=str(settings.upload_path)),
        name="uploads",
    )
except Exception as exc:
    logger.warning(f"Could not mount static uploads directory: {exc}")


# Specific Exception handler for external ML detection service errors
@app.exception_handler(MLServiceError)
async def ml_service_exception_handler(request: Request, exc: MLServiceError) -> JSONResponse:
    logger.error(f"ML Service Error occurred on {request.url.path}: {exc.message}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "ML_SERVICE_ERROR",
            "message": exc.message,
            "status_code": exc.status_code,
            "detail": exc.message,
            "type": type(exc).__name__,
        },
    )


# Global Exception Handler returning structured JSON instead of plain text 500
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Preserve client-facing HTTP exceptions (400, 404, 413, 415, 422, etc.)
    if isinstance(exc, (HTTPException, StarletteHTTPException)):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=getattr(exc, "headers", None),
        )
    if isinstance(exc, RequestValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": exc.errors()},
        )
    if isinstance(exc, MLServiceError):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": "ML_SERVICE_ERROR",
                "message": exc.message,
                "status_code": exc.status_code,
                "detail": exc.message,
                "type": type(exc).__name__,
            },
        )

    logger.exception(f"Unhandled runtime exception on {request.method} {request.url.path}: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": str(exc),
            "type": type(exc).__name__,
        },
    )


# Include API v1 Routers
app.include_router(auth_router, prefix=settings.API_V1_PREFIX)
app.include_router(reports_router, prefix=settings.API_V1_PREFIX)
app.include_router(tickets_router, prefix=settings.API_V1_PREFIX)
app.include_router(analytics_router, prefix=settings.API_V1_PREFIX)
app.include_router(demo_router, prefix=settings.API_V1_PREFIX)


# Root Endpoint - redirects to /docs
@app.get("/", tags=["System"], include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    """Redirect root to OpenAPI interactive documentation."""
    return RedirectResponse(url="/docs", status_code=status.HTTP_307_TEMPORARY_REDIRECT)


# Health Check Endpoints
@app.get(
    f"{settings.API_V1_PREFIX}/health",
    tags=["System"],
    status_code=status.HTTP_200_OK,
    summary="API v1 Health & ML Service Status",
)
@app.get("/health", tags=["System"], status_code=status.HTTP_200_OK, include_in_schema=False)
async def health_check() -> Dict[str, Any]:
    """Check health of backend, database connectivity, and external ML inference service."""
    db_status = "connected"
    try:
        await ensure_db_initialized()
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
    except Exception as exc:
        db_status = f"unhealthy: {str(exc)}"

    ml_health = await ml_client.health()
    ml_healthy = ml_health.get("status") in ("ok", "healthy") or ml_health.get("model_loaded") is True

    overall_status = "healthy" if db_status == "connected" and ml_healthy else "degraded"

    return {
        "status": overall_status,
        "version": settings.VERSION,
        "service": settings.PROJECT_NAME,
        "database": db_status,
        "ml_service": {
            "base_url": settings.ml_base_url,
            **ml_health,
        },
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
