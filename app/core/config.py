import logging
import os
from pathlib import Path
from typing import List, Optional, Union
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

_DEFAULT_DEV_JWT_SECRET = "dev-local-jwt-secret-key-change-in-production"
_warned_jwt_fallback = False


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application settings
    PROJECT_NAME: str = "Road Damage Detection & Repair Prioritization System"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"
    DEBUG: bool = False

    # Database settings
    DATABASE_URL: Optional[str] = "sqlite+aiosqlite:///./road_damage.db"

    # CORS Configuration
    CORS_ORIGINS: List[str] = ["*"]

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def assemble_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            if v.startswith("[") and v.endswith("]"):
                import json
                try:
                    return json.loads(v)
                except Exception:
                    pass
            return [i.strip() for i in v.split(",") if i.strip()]
        elif isinstance(v, list):
            return v
        return ["*"]

    # File Upload settings
    UPLOAD_DIR: str = "uploads"
    MAX_UPLOAD_SIZE_MB: int = 10
    MAX_VIDEO_UPLOAD_SIZE_MB: int = 50
    ALLOWED_EXTENSIONS: set[str] = {"jpg", "jpeg", "png", "webp"}
    ALLOWED_MIME_TYPES: set[str] = {
        "image/jpeg",
        "image/png",
        "image/webp",
    }
    ALLOWED_VIDEO_EXTENSIONS: set[str] = {"mp4", "mov", "avi", "mkv"}

    # External ML YOLO API settings
    ML_API_BASE_URL: str = "https://d27aph0gu4g2ie.cloudfront.net"
    ML_API_URL: Optional[str] = None  # Backward-compatibility alias
    ML_API_ENDPOINT: str = "/detect"
    ML_API_HEALTH_ENDPOINT: str = "/health"
    ML_API_VIDEO_ENDPOINT: str = "/detect/video"
    ML_API_TIMEOUT_SECONDS: float = 30.0
    ML_VIDEO_TIMEOUT_SECONDS: float = 120.0
    ML_DEFAULT_CONFIDENCE: float = 0.25
    ML_MAX_RETRIES: int = 4
    ML_RETRY_DELAYS: List[float] = [1.0, 2.0, 4.0, 6.0]

    # JWT Authentication settings
    JWT_SECRET_KEY: Optional[str] = None
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440

    @property
    def jwt_secret_key(self) -> str:
        """
        Resolve JWT signing secret from environment variables, with a local development fallback.
        Logs a warning if the fallback secret is used in production / non-debug environments.
        """
        global _warned_jwt_fallback
        secret = (self.JWT_SECRET_KEY or "").strip()
        if secret and secret != "change-this-to-a-strong-random-secret-in-production":
            return secret

        is_prod = bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME") or not self.DEBUG)
        if is_prod and not _warned_jwt_fallback:
            logger.warning(
                "JWT_SECRET_KEY is not configured! Using local development fallback secret. "
                "Set a strong random JWT_SECRET_KEY environment variable in production."
            )
            _warned_jwt_fallback = True
        return _DEFAULT_DEV_JWT_SECRET

    @property
    def ml_base_url(self) -> str:
        """Resolve base URL preferring ML_API_BASE_URL or fallback to ML_API_URL, with robust sanitization."""
        raw_url = self.ML_API_BASE_URL or self.ML_API_URL or "https://d27aph0gu4g2ie.cloudfront.net"
        raw_url = raw_url.strip().strip("'\"")
        # Handle cases where markdown link was pasted into env var (e.g. [url](url))
        if "(" in raw_url and ")" in raw_url:
            raw_url = raw_url.split("(")[-1].split(")")[0].strip()
        elif raw_url.startswith("[") and raw_url.endswith("]"):
            raw_url = raw_url[1:-1].strip()

        raw_url = raw_url.strip().strip("'\"")
        if not raw_url.startswith("http://") and not raw_url.startswith("https://"):
            raw_url = f"https://{raw_url.lstrip('/')}"

        return raw_url.rstrip("/")

    @property
    def database_url_resolved(self) -> str:
        """
        Normalize and resolve database connection URL.
        - Translates postgres:// or postgresql:// to postgresql+asyncpg://
        - Strips incompatible query parameters (e.g., sslmode, channel_binding) for asyncpg
        - Translates sqlite:// to sqlite+aiosqlite://
        - Falls back to /tmp/road_damage.db on Vercel serverless when SQLite is used
        """
        raw_url = self.DATABASE_URL.strip() if self.DATABASE_URL else ""
        is_vercel = bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))

        if raw_url:
            if raw_url.startswith("postgres://"):
                raw_url = "postgresql+asyncpg://" + raw_url[len("postgres://"):]
            elif raw_url.startswith("postgresql://") and not raw_url.startswith("postgresql+asyncpg://"):
                raw_url = "postgresql+asyncpg://" + raw_url[len("postgresql://"):]

            # Strip query parameters unsupported by asyncpg in connection URLs (e.g. Neon's ?sslmode=require)
            if "postgresql+asyncpg" in raw_url:
                parsed = urlparse(raw_url)
                if parsed.query:
                    params = parse_qs(parsed.query, keep_blank_values=True)
                    for unsupported in ["sslmode", "channel_binding"]:
                        params.pop(unsupported, None)
                    new_query = urlencode(params, doseq=True)
                    raw_url = urlunparse(parsed._replace(query=new_query))
                return raw_url

            if raw_url.startswith("sqlite://") and not raw_url.startswith("sqlite+aiosqlite://"):
                sqlite_path = raw_url[len("sqlite://"):]
                if is_vercel and not sqlite_path.startswith("/tmp"):
                    return "sqlite+aiosqlite:////tmp/road_damage.db"
                return "sqlite+aiosqlite://" + sqlite_path
            if is_vercel and "sqlite" in raw_url and "/tmp" not in raw_url:
                return "sqlite+aiosqlite:////tmp/road_damage.db"
            return raw_url

        # Default fallback
        if is_vercel:
            return "sqlite+aiosqlite:////tmp/road_damage.db"
        return "sqlite+aiosqlite:///./road_damage.db"

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def max_video_upload_size_bytes(self) -> int:
        return self.MAX_VIDEO_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def upload_path(self) -> Path:
        is_vercel = bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
        if is_vercel and self.UPLOAD_DIR == "uploads":
            path = Path("/tmp/uploads")
        else:
            path = Path(self.UPLOAD_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
