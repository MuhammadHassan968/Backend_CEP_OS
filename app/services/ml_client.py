import asyncio
import logging
from typing import Any, Dict, List, Optional
import httpx
from app.core.config import settings
from app.schemas.ticket import MLDetectionResponse

logger = logging.getLogger(__name__)


class MLServiceError(Exception):
    """Base exception for ML service failures."""
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class MLConnectionError(MLServiceError):
    """Raised when unable to connect to the ML service."""
    def __init__(self, message: str = "Failed to connect to the road damage ML detection service."):
        super().__init__(message=message, status_code=503)


class MLTimeoutError(MLServiceError):
    """Raised when request to the ML service times out."""
    def __init__(self, message: str = "Road damage ML detection service timed out."):
        super().__init__(message=message, status_code=504)


class MLResponseError(MLServiceError):
    """Raised when the ML service returns an error status code or invalid payload."""
    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message=message, status_code=status_code)


class MLClient:
    """Asynchronous HTTP client for the external YOLO road damage detection API."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        retry_delays: Optional[List[float]] = None,
    ):
        raw_base = base_url or settings.ml_base_url
        if "(" in raw_base and ")" in raw_base:
            raw_base = raw_base.split("(")[-1].split(")")[0].strip()
        elif raw_base.startswith("[") and raw_base.endswith("]"):
            raw_base = raw_base[1:-1].strip()
        raw_base = raw_base.strip().strip("'\"")
        if not raw_base.startswith("http://") and not raw_base.startswith("https://"):
            raw_base = f"https://{raw_base.lstrip('/')}"

        self.base_url = raw_base.rstrip("/")
        self.endpoint = settings.ML_API_ENDPOINT
        self.health_endpoint = settings.ML_API_HEALTH_ENDPOINT
        self.video_endpoint = settings.ML_API_VIDEO_ENDPOINT
        self.timeout = timeout or settings.ML_API_TIMEOUT_SECONDS
        self.video_timeout = settings.ML_VIDEO_TIMEOUT_SECONDS
        self.max_retries = max_retries if max_retries is not None else settings.ML_MAX_RETRIES
        self.retry_delays = retry_delays or settings.ML_RETRY_DELAYS
        self._client: Optional[httpx.AsyncClient] = None

    async def get_client(self) -> httpx.AsyncClient:
        """Get or initialize persistent httpx.AsyncClient."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(self.timeout, connect=10.0),
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client session."""
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
            logger.info("ML client session closed.")

    async def health(self) -> Dict[str, Any]:
        """
        Query ML service health: GET /health.
        Returns dictionary with service status and model availability.
        """
        client = await self.get_client()
        url = self.health_endpoint
        try:
            response = await client.get(url, timeout=5.0)
            if response.status_code == 200:
                try:
                    return response.json()
                except Exception:
                    return {"status": "ok", "raw": response.text}
            return {
                "status": "degraded",
                "status_code": response.status_code,
                "detail": response.text[:200],
            }
        except httpx.TimeoutException:
            return {"status": "unhealthy", "error": "timeout", "detail": "ML health check timed out"}
        except httpx.ConnectError as exc:
            return {"status": "unreachable", "error": "connection_error", "detail": str(exc)}
        except Exception as exc:
            return {"status": "error", "error": type(exc).__name__, "detail": str(exc)}

    async def detect(
        self,
        file_bytes: bytes,
        filename: str = "image.jpg",
        content_type: str = "image/jpeg",
        confidence: float = 0.25,
    ) -> MLDetectionResponse:
        """
        Send image to external ML API for road damage detection.
        Handles HTTP 429 (Rate Limit) and 503 (Service Unavailable)
        with up to 4 exponential backoff retries: 1s, 2s, 4s, 6s.
        """
        client = await self.get_client()
        url = self.endpoint

        conf_val = max(0.01, min(1.0, float(confidence)))
        files = {"file": (filename, file_bytes, content_type)}
        data = {"confidence": str(conf_val)}

        last_exception: Optional[Exception] = None
        max_attempts = len(self.retry_delays) + 1  # 1 initial + up to 4 retries

        for attempt in range(1, max_attempts + 1):
            retry_index = attempt - 1  # 0 for first retry delay

            try:
                logger.info(
                    f"Sending detection request to {self.base_url}{url} "
                    f"(attempt {attempt}/{max_attempts}, confidence={conf_val})"
                )
                response = await client.post(url, files=files, data=data)

                if response.status_code == 200:
                    raw_json = response.json()
                    logger.info(
                        f"Detection completed successfully. Found {raw_json.get('count', 0)} damages."
                    )
                    return MLDetectionResponse.model_validate(raw_json)

                # Check for retryable HTTP status codes: 429 (Too Many Requests), 503 (Service Unavailable)
                if response.status_code in (429, 503) and attempt < max_attempts:
                    delay = self.retry_delays[retry_index] if retry_index < len(self.retry_delays) else 6.0
                    logger.warning(
                        f"ML API returned {response.status_code}. Retrying in {delay}s "
                        f"(attempt {attempt}/{max_attempts})..."
                    )
                    await asyncio.sleep(delay)
                    continue

                logger.warning(
                    f"ML API returned status {response.status_code}: {response.text[:200]}"
                )
                if response.status_code == 422:
                    raise MLResponseError(
                        f"ML service validation error: {response.text}",
                        status_code=400,
                    )
                elif response.status_code >= 500:
                    raise MLResponseError(
                        f"External ML service internal error: {response.status_code}",
                        status_code=502,
                    )
                else:
                    raise MLResponseError(
                        f"Unexpected response from ML service (status {response.status_code}): {response.text}",
                        status_code=response.status_code,
                    )

            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                is_timeout = isinstance(exc, httpx.TimeoutException)
                err_type = "Timeout" if is_timeout else "Connection error"
                logger.warning(f"{err_type} to ML API on attempt {attempt}: {exc}")

                if attempt < max_attempts:
                    delay = self.retry_delays[retry_index] if retry_index < len(self.retry_delays) else 6.0
                    logger.info(f"Retrying after {err_type} in {delay}s...")
                    await asyncio.sleep(delay)
                    continue

                if is_timeout:
                    last_exception = MLTimeoutError(f"Detection service request timed out after {self.timeout}s.")
                else:
                    last_exception = MLConnectionError(f"Could not connect to detection service at {self.base_url}: {exc}")

            except MLResponseError:
                raise
            except Exception as exc:
                logger.exception(f"Unexpected error in ML detection call: {exc}")
                raise MLServiceError(f"Error processing detection request: {str(exc)}")

        if last_exception:
            raise last_exception
        raise MLServiceError("ML detection failed after exponential backoff retries.")

    async def detect_image(
        self,
        file_bytes: bytes,
        filename: str = "image.jpg",
        content_type: str = "image/jpeg",
        confidence: float = 0.25,
    ) -> MLDetectionResponse:
        """Alias for detect() image detection."""
        return await self.detect(file_bytes, filename, content_type, confidence)

    async def detect_video(
        self,
        file_bytes: bytes,
        filename: str = "video.mp4",
        content_type: str = "video/mp4",
        confidence: float = 0.25,
        frame_stride: int = 2,
    ) -> Dict[str, Any]:
        """
        Forward video to external YOLO video detection endpoint /detect/video.
        Supports retries on 429 and 503 with exponential backoff.
        """
        url = self.video_endpoint
        conf_val = max(0.01, min(1.0, float(confidence)))
        stride_val = max(1, min(10, int(frame_stride)))

        files = {"file": (filename, file_bytes, content_type)}
        data = {
            "confidence": str(conf_val),
            "frame_stride": str(stride_val),
        }

        max_attempts = len(self.retry_delays) + 1

        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(self.video_timeout, connect=15.0),
            follow_redirects=True,
        ) as client:
            for attempt in range(1, max_attempts + 1):
                retry_index = attempt - 1
                try:
                    logger.info(
                        f"Forwarding video to {self.base_url}{url} ({len(file_bytes)} bytes, "
                        f"stride={stride_val}, attempt {attempt}/{max_attempts})"
                    )
                    response = await client.post(url, files=files, data=data)

                    if response.status_code == 200:
                        return response.json()

                    if response.status_code in (429, 503) and attempt < max_attempts:
                        delay = self.retry_delays[retry_index] if retry_index < len(self.retry_delays) else 6.0
                        logger.warning(
                            f"ML Video API returned {response.status_code}. Retrying in {delay}s..."
                        )
                        await asyncio.sleep(delay)
                        continue

                    logger.warning(
                        f"ML Video API returned status {response.status_code}: {response.text[:200]}"
                    )
                    if response.status_code == 422:
                        raise MLResponseError(f"ML video validation error: {response.text}", status_code=400)
                    else:
                        raise MLResponseError(
                            f"External ML video service error (status {response.status_code}): {response.text}",
                            status_code=response.status_code,
                        )

                except (httpx.TimeoutException, httpx.ConnectError) as exc:
                    is_timeout = isinstance(exc, httpx.TimeoutException)
                    err_name = "Timeout" if is_timeout else "Connection error"
                    logger.warning(f"Video {err_name} on attempt {attempt}: {exc}")

                    if attempt < max_attempts:
                        delay = self.retry_delays[retry_index] if retry_index < len(self.retry_delays) else 6.0
                        await asyncio.sleep(delay)
                        continue

                    if is_timeout:
                        raise MLTimeoutError("ML video analysis timed out.")
                    raise MLConnectionError(f"Failed to connect to ML video service: {exc}")
                except MLResponseError:
                    raise
                except Exception as exc:
                    raise MLServiceError(f"Network error during video detection: {exc}")

        raise MLServiceError("ML video detection failed after retries.")


# Global singleton client instance
ml_client = MLClient()
