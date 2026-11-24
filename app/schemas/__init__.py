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
]
