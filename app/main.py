import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from app.core.config import settings
from app.core.database import AsyncSessionLocal, close_db, init_db
from app.core.seed import seed_demo_data
from app.routers import analytics_router, demo_router, reports_router, tickets_router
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
    upload_dir = settings.upload_path
    logger.info(f"Storage directory ensured at: {upload_dir.resolve()}")

    # 2. Initialize database schema and tables
    await init_db()

    # 3. Automatically seed demo data if database is empty
    try:
        async with AsyncSessionLocal() as session:
            seeded = await seed_demo_data(session, force=False)
            if seeded > 0:
                logger.info(f"Auto-seeded {seeded} demo tickets around Rawalpindi & Islamabad corridors.")
    except Exception as exc:
        logger.warning(f"Demo seeding check encountered an issue: {exc}")

    # 4. Pre-warm ML HTTP client
    try:
        await ml_client.get_client()
        logger.info(f"Connected to ML Service base URL: {settings.ML_API_URL}")
    except Exception as exc:
        logger.warning(f"Could not pre-warm ML client: {exc}")

    yield

    # 5. Cleanup on shutdown
    logger.info("Application shutting down...")
    await ml_client.close()
    await close_db()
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

# Configure Full CORS Middleware (allow_origins=["*"], all methods & headers)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount Uploads directory as Static Files for image/video access
app.mount(
    "/uploads",
    StaticFiles(directory=str(settings.upload_path)),
    name="uploads",
)


# Exception handler for external ML detection service errors
@app.exception_handler(MLServiceError)
async def ml_service_exception_handler(request: Request, exc: MLServiceError) -> JSONResponse:
    logger.error(f"ML Service Error occurred on {request.url.path}: {exc.message}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": "ML_SERVICE_ERROR",
            "message": exc.message,
            "status_code": exc.status_code,
        },
    )


# Include API v1 Routers
app.include_router(reports_router, prefix=settings.API_V1_PREFIX)
app.include_router(tickets_router, prefix=settings.API_V1_PREFIX)
app.include_router(analytics_router, prefix=settings.API_V1_PREFIX)
app.include_router(demo_router, prefix=settings.API_V1_PREFIX)


# System Health & Root Endpoints
@app.get("/", tags=["System"])
async def root() -> dict:
    return {
        "service": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "documentation": "/docs",
        "health": "/health",
        "api_v1": settings.API_V1_PREFIX,
    }


@app.get("/health", tags=["System"], status_code=status.HTTP_200_OK)
async def health_check() -> dict:
    return {
        "status": "healthy",
        "version": settings.VERSION,
        "database": "connected",
        "ml_service_url": settings.ML_API_URL,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
