from app.main import app

# Vercel Serverless Function entry point
# Exposes the FastAPI ASGI application instance
__all__ = ["app"]
