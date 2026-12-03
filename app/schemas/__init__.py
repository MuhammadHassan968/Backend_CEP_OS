"""Pydantic v2 schemas for road damage detection and ticket management."""
from app.schemas.ticket import (
    DetectionItem,
    MLDetectionResponse,
    ReportCreateForm,
    TicketReportResponse,
    DamageTicketResponse,
    TicketResponse,
    TicketListResponse,
    TicketUpdate,
    TicketStatusUpdate,
    TicketPriorityUpdate,
    BundledTicketItem,
    NearbyBundleResponse,
    ProofOfRepairVerificationResponse,
    AnalyticsSummary,
)
from app.schemas.auth import (
    LoginRequest,
    RegisterRequest,
    TokenResponse,
    UserResponse,
)

__all__ = [
    "DetectionItem",
    "MLDetectionResponse",
    "ReportCreateForm",
    "TicketReportResponse",
    "DamageTicketResponse",
    "TicketResponse",
    "TicketListResponse",
    "TicketUpdate",
    "TicketStatusUpdate",
    "TicketPriorityUpdate",
    "BundledTicketItem",
    "NearbyBundleResponse",
    "ProofOfRepairVerificationResponse",
    "AnalyticsSummary",
    "LoginRequest",
    "RegisterRequest",
    "TokenResponse",
    "UserResponse",
]
