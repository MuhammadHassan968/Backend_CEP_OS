"""API route handlers."""
from app.routers.auth import router as auth_router
from app.routers.reports import router as reports_router
from app.routers.tickets import router as tickets_router
from app.routers.analytics import router as analytics_router
from app.routers.demo import router as demo_router

__all__ = ["auth_router", "reports_router", "tickets_router", "analytics_router", "demo_router"]
