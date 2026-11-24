import asyncio
import logging
from typing import Any, Dict, Optional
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
    ):
        self.base_url = (base_url or settings.ML_API_URL).rstrip("/")
        self.endpoint = settings.ML_API_ENDPOINT
        self.video_endpoint = "/detect/video"
        self.timeout = timeout or settings.ML_API_TIMEOUT_SECONDS
        self.max_retries = max_retries if max_retries is not None else settings.ML_MAX_RETRIES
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

    async def detect(
        self,
        file_bytes: bytes,
        filename: str = "image.jpg",
        content_type: str = "image/jpeg",
        confidence: float = 0.25,
    ) -> MLDetectionResponse:
        """Send image to external ML API for road damage detection."""
        client = await self.get_client()
        url = self.endpoint

        conf_val = max(0.01, min(1.0, float(confidence)))
        files = {"file": (filename, file_bytes, content_type)}
        data = {"confidence": str(conf_val)}

        last_exception: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 2):
            try:
                logger.info(
                    f"Sending detection request to {self.base_url}{url} "
                    f"(attempt {attempt}/{self.max_retries + 1}, confidence={conf_val})"
                )
                response = await client.post(url, files=files, data=data)

                if response.status_code == 200:
                    raw_json = response.json()
                    logger.info(
                        f"Detection completed successfully. Found {raw_json.get('count', 0)} damages."
                    )
                    return MLDetectionResponse.model_validate(raw_json)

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

            except httpx.TimeoutException as exc:
                logger.warning(f"Timeout connecting to ML API on attempt {attempt}: {exc}")
                last_exception = MLTimeoutError(
                    f"Detection service request timed out after {self.timeout}s."
                )
            except httpx.ConnectError as exc:
                logger.warning(f"Connection error to ML API on attempt {attempt}: {exc}")
                last_exception = MLConnectionError(
                    f"Could not establish connection to detection service at {self.base_url}: {exc}"
                )
            except httpx.RequestError as exc:
                logger.warning(f"HTTP request error to ML API on attempt {attempt}: {exc}")
                last_exception = MLServiceError(f"Network error calling ML service: {str(exc)}")
            except MLResponseError:
                raise
            except Exception as exc:
                logger.exception(f"Unexpected error in ML detection call: {exc}")
                raise MLServiceError(f"Error processing detection request: {str(exc)}")

            if attempt <= self.max_retries:
                await asyncio.sleep(0.5 * (2 ** (attempt - 1)))

        if last_exception:
            raise last_exception
        raise MLServiceError("ML detection failed after multiple retries.")

    async def detect_image(
        self,
        file_bytes: bytes,
        filename: str = "image.jpg",
        content_type: str = "image/jpeg",
        confidence: float = 0.25,
    ) -> MLDetectionResponse:
        """Alias for detect() as requested by requirements."""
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
        """
        # Videos may take longer, use 120s timeout
        url = self.video_endpoint
        conf_val = max(0.01, min(1.0, float(confidence)))
        stride_val = max(1, min(10, int(frame_stride)))

        files = {"file": (filename, file_bytes, content_type)}
        data = {
            "confidence": str(conf_val),
            "frame_stride": str(stride_val),
        }

        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(120.0, connect=15.0),
            follow_redirects=True,
        ) as client:
            try:
                logger.info(f"Forwarding video to {self.base_url}{url} ({len(file_bytes)} bytes)")
                response = await client.post(url, files=files, data=data)

                if response.status_code == 200:
                    return response.json()

                logger.warning(f"ML Video API returned status {response.status_code}: {response.text[:200]}")
                if response.status_code == 422:
                    raise MLResponseError(f"ML video validation error: {response.text}", status_code=400)
                else:
                    raise MLResponseError(
                        f"External ML video service error (status {response.status_code}): {response.text}",
                        status_code=response.status_code,
                    )
            except httpx.TimeoutException:
                raise MLTimeoutError("ML video analysis timed out.")
            except httpx.ConnectError as exc:
                raise MLConnectionError(f"Failed to connect to ML video service: {exc}")
            except httpx.RequestError as exc:
                raise MLServiceError(f"Network error during video detection: {exc}")


# Global client instance
ml_client = MLClient()
