from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field
from app.models.ticket import RepairPriority, RoadTier, SeverityLevel, SourceType, TicketStatus


# ==========================================
# External ML Detection Schemas
# ==========================================

class DetectionItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    class_id: int = Field(..., description="Numeric identifier for detected damage class")
    code: str = Field(..., description="Standard damage code (e.g., D00, D10, D20, D40)")
    class_name: str = Field(..., description="Human-readable damage class name (e.g. Pothole, Alligator Crack)")
    confidence: float = Field(..., description="Model confidence score (0.0 to 1.0)")
    bbox: List[float] = Field(..., description="Bounding box coordinates [x1, y1, x2, y2] in pixels")
    bbox_area: float = Field(..., description="Bounding box pixel area")
    relative_area: float = Field(..., description="Bounding box area relative to image area (0.0 to 1.0)")
    severity_score: float = Field(..., description="Calculated damage severity score (0.0 to 1.0)")
    severity_level: str = Field(..., description="Categorical severity level (Low, Medium, High, Critical)")
    severity_hex: Optional[str] = Field(default=None, description="Hex color for bounding box annotation")
    severity_bgr: Optional[List[int]] = Field(default=None, description="BGR color array for OpenCV rendering")


class MLDetectionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    width: int = Field(..., description="Image width in pixels")
    height: int = Field(..., description="Image height in pixels")
    count: int = Field(..., description="Total count of detected damages")
    detections: List[DetectionItem] = Field(default_factory=list, description="List of detected damage items")


# ==========================================
# Report & Ticket Input Schemas
# ==========================================

class ReportCreateForm(BaseModel):
    latitude: float = Field(..., ge=-90.0, le=90.0, description="GPS Latitude")
    longitude: float = Field(..., ge=-180.0, le=180.0, description="GPS Longitude")
    road_name: Optional[str] = Field(default=None, max_length=500, description="Road or street name")
    road_tier: RoadTier = Field(default=RoadTier.MAIN_ROAD, description="Road tier classification")
    source_type: SourceType = Field(default=SourceType.CITIZEN, description="Submission source (CITIZEN or CCTV)")
    address: Optional[str] = Field(default=None, max_length=500, description="Address or location description")
    description: Optional[str] = Field(default=None, description="Citizen or inspector comments")
    reporter_name: Optional[str] = Field(default=None, max_length=255, description="Name of citizen or reporting unit")
    reporter_contact: Optional[str] = Field(default=None, max_length=255, description="Contact email or phone")
    confidence: float = Field(default=0.25, ge=0.01, le=1.0, description="ML detection confidence threshold")


class TicketUpdate(BaseModel):
    title: Optional[str] = Field(default=None, max_length=255)
    description: Optional[str] = None
    status: Optional[TicketStatus] = None
    priority: Optional[RepairPriority] = None
    assigned_to: Optional[str] = Field(default=None, max_length=255)
    repair_notes: Optional[str] = None
    estimated_cost: Optional[float] = Field(default=None, ge=0.0)
    road_name: Optional[str] = Field(default=None, max_length=500)
    address: Optional[str] = Field(default=None, max_length=500)


class TicketStatusUpdate(BaseModel):
    status: TicketStatus = Field(..., description="New ticket lifecycle status (IN_PROGRESS or RESOLVED)")
    repair_notes: Optional[str] = Field(default=None, description="Operational notes or repair log")


class TicketPriorityUpdate(BaseModel):
    priority: RepairPriority = Field(..., description="Adjusted repair priority level")
    repair_notes: Optional[str] = Field(default=None, description="Reason for priority adjustment")


# ==========================================
# Report and Ticket Response Schemas
# ==========================================

class TicketReportResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    ticket_id: int
    source_type: str
    image_url: str
    reporter_name: Optional[str] = None
    created_at: datetime


class DamageTicketResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    ticket_code: str
    primary_class_code: str
    primary_class_name: str
    severity_level: str
    priority_score: float

    # Geospatial
    latitude: float
    longitude: float
    road_name: Optional[str] = None
    road_tier: str

    # Lifecycle
    status: str
    report_count: int

    # Imagery
    before_image_url: str
    after_image_url: Optional[str] = None
    detections_json: List[Any] = Field(default_factory=list)

    # Timestamps
    created_at: datetime
    updated_at: datetime

    # Associated Reports
    reports: List[TicketReportResponse] = Field(default_factory=list)

    # Backward Compatibility properties
    title: Optional[str] = None
    description: Optional[str] = None
    address: Optional[str] = None
    image_path: Optional[str] = None
    image_filename: Optional[str] = None
    image_url: str
    assigned_to: Optional[str] = None
    repair_notes: Optional[str] = None
    estimated_cost: Optional[float] = None
    repaired_at: Optional[datetime] = None
    reporter_name: Optional[str] = None
    reporter_contact: Optional[str] = None
    detection_count: int
    dominant_damage_type: Optional[str] = None
    damage_types: List[str] = Field(default_factory=list)
    max_severity_score: float
    priority: str


# Alias for backward compatibility
TicketResponse = DamageTicketResponse


class TicketListResponse(BaseModel):
    items: List[DamageTicketResponse]
    total: int
    page: int
    size: int
    total_pages: int


class ImageReportResultResponse(BaseModel):
    damage_detected: bool
    message: str
    ticket: Optional[DamageTicketResponse] = None
    detections: List[DetectionItem] = Field(default_factory=list)
    detection_count: int = 0


class VideoReportResultResponse(BaseModel):
    message: str
    frames_total: int
    frames_processed: int
    duration_s: Optional[float] = None
    unique_damages: int
    duplication_ratio: Optional[float] = None
    by_class: Dict[str, int] = Field(default_factory=dict)
    by_severity: Dict[str, int] = Field(default_factory=dict)
    tickets: List[DamageTicketResponse] = Field(default_factory=list)


# ==========================================
# Corridor Bundling & Repair Verification Schemas
# ==========================================

class BundledTicketItem(BaseModel):
    ticket: DamageTicketResponse
    distance_meters: float = Field(..., description="Distance in meters from target ticket")


class NearbyBundleResponse(BaseModel):
    target_ticket: DamageTicketResponse
    radius_meters: float
    bundle_count: int
    bundle_tickets: List[BundledTicketItem]


class ProofOfRepairVerificationResponse(BaseModel):
    ticket_id: int
    ticket_code: str
    resolved: bool
    status: str
    after_image_url: Optional[str] = None
    warning: Optional[str] = None
    message: str
    residual_critical_detections: List[DetectionItem] = Field(default_factory=list)


# ==========================================
# Analytics Schemas
# ==========================================

class TopCriticalTicketItem(BaseModel):
    id: int
    ticket_code: str
    primary_class_code: str
    primary_class_name: str
    severity_level: str
    priority_score: float
    latitude: float
    longitude: float
    road_name: Optional[str] = None
    status: str


class AnalyticsSummary(BaseModel):
    total_tickets: int
    by_status: Dict[str, int] = Field(default_factory=dict, description="Counts by PENDING, IN_PROGRESS, RESOLVED, NEEDS_REVIEW")
    by_class: Dict[str, int] = Field(default_factory=dict, description="Counts by D00, D10, D20, D40")
    by_severity: Dict[str, int] = Field(default_factory=dict, description="Counts by Low, Medium, High, Critical")
    top_critical_tickets: List[TopCriticalTicketItem] = Field(default_factory=list, description="Top 5 highest-priority critical tickets with GPS")

    # Compatibility attributes
    open_tickets: int = 0
    in_progress_tickets: int = 0
    repaired_tickets: int = 0
    critical_priority_tickets: int = 0
    average_severity_score: float = 0.0
    average_priority_score: float = 0.0
    by_priority: Dict[str, int] = Field(default_factory=dict)
    by_damage_type: Dict[str, int] = Field(default_factory=dict)
    recent_tickets: List[DamageTicketResponse] = Field(default_factory=list)
