import enum
from datetime import datetime
from typing import Any, List, Optional
from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.core.database import Base


class TicketStatus(str, enum.Enum):
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    RESOLVED = "RESOLVED"
    # Backward compatibility aliases
    OPEN = "PENDING"
    SCHEDULED = "IN_PROGRESS"
    REPAIRED = "RESOLVED"
    CLOSED = "RESOLVED"
    REJECTED = "NEEDS_REVIEW"


class SeverityLevel(str, enum.Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"
    NONE = "Low"


class RepairPriority(str, enum.Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class RoadTier(str, enum.Enum):
    HIGHWAY = "highway"
    MAIN_ROAD = "main_road"
    RESIDENTIAL = "residential"


class SourceType(str, enum.Enum):
    CITIZEN = "CITIZEN"
    CCTV = "CCTV"


class DamageTicket(Base):
    __tablename__ = "damage_tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_code: Mapped[str] = mapped_column(String(50), unique=True, index=True, nullable=False)

    # Core classification & severity
    primary_class_code: Mapped[str] = mapped_column(String(20), index=True, nullable=False, default="D00")
    primary_class_name: Mapped[str] = mapped_column(String(100), nullable=False, default="Undetermined")
    severity_level: Mapped[str] = mapped_column(String(50), index=True, nullable=False, default=SeverityLevel.LOW.value)
    priority_score: Mapped[float] = mapped_column(Float, index=True, nullable=False, default=0.0)

    # Geospatial & Road attributes
    latitude: Mapped[float] = mapped_column(Float, index=True, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, index=True, nullable=False)
    road_name: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    road_tier: Mapped[str] = mapped_column(String(50), index=True, nullable=False, default=RoadTier.MAIN_ROAD.value)

    # Operational lifecycle
    status: Mapped[str] = mapped_column(String(50), index=True, nullable=False, default=TicketStatus.PENDING.value)
    report_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    # Imagery & Detection Details
    before_image_url: Mapped[str] = mapped_column(String(500), nullable=False)
    after_image_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    detections_json: Mapped[List[Any]] = mapped_column(JSON, nullable=False, default=list)

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    # Compatibility attributes with existing router filters & schemas
    title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    address: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    image_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    image_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    assigned_to: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    repair_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    estimated_cost: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    repaired_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    reporter_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    reporter_contact: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # Cascade relationship to individual reports
    reports: Mapped[List["TicketReport"]] = relationship(
        "TicketReport",
        back_populates="ticket",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    __table_args__ = (
        Index("idx_ticket_coords", "latitude", "longitude"),
        Index("idx_ticket_status_class", "status", "primary_class_code"),
    )

    @property
    def image_url(self) -> str:
        return self.before_image_url

    @property
    def detection_count(self) -> int:
        return len(self.detections_json) if self.detections_json else 0

    @property
    def dominant_damage_type(self) -> Optional[str]:
        return self.primary_class_name

    @property
    def damage_types(self) -> List[str]:
        if not self.detections_json:
            return [self.primary_class_name] if self.primary_class_name else []
        return list(dict.fromkeys(d.get("class_name") for d in self.detections_json if d.get("class_name")))

    @property
    def max_severity_score(self) -> float:
        if not self.detections_json:
            return 0.0
        return max((float(d.get("severity_score", 0.0)) for d in self.detections_json), default=0.0)

    @property
    def priority(self) -> str:
        # Map priority_score to standard categorical priority
        if self.priority_score >= 80.0:
            return RepairPriority.CRITICAL.value
        elif self.priority_score >= 60.0:
            return RepairPriority.HIGH.value
        elif self.priority_score >= 35.0:
            return RepairPriority.MEDIUM.value
        return RepairPriority.LOW.value


class TicketReport(Base):
    __tablename__ = "ticket_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("damage_tickets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    source_type: Mapped[str] = mapped_column(String(50), nullable=False, default=SourceType.CITIZEN.value, index=True)
    image_url: Mapped[str] = mapped_column(String(500), nullable=False)
    reporter_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    ticket: Mapped["DamageTicket"] = relationship("DamageTicket", back_populates="reports")


# Backward compatibility alias
Ticket = DamageTicket
