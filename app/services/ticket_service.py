import datetime
import logging
import math
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import aiofiles
from fastapi import HTTPException, UploadFile, status
from sqlalchemy import desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.config import settings
from app.models.ticket import (
    DamageTicket,
    RepairPriority,
    RoadTier,
    SeverityLevel,
    SourceType,
    TicketReport,
    TicketStatus,
)
from app.schemas.ticket import (
    AnalyticsSummary,
    BundledTicketItem,
    DamageTicketResponse,
    DetectionItem,
    MLDetectionResponse,
    NearbyBundleResponse,
    ProofOfRepairVerificationResponse,
    ReportCreateForm,
    TicketListResponse,
    TicketUpdate,
    TopCriticalTicketItem,
)
from app.services.ml_client import MLClient, MLServiceError, ml_client

logger = logging.getLogger(__name__)


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great circle distance in meters between two GPS coordinates."""
    r = 6371000.0  # Earth's radius in meters
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * (math.sin(delta_lambda / 2.0) ** 2)
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return r * c


class TicketService:
    def __init__(self, ml_detector: Optional[MLClient] = None):
        self.ml_client = ml_detector or ml_client

    # ========================================================
    # Image Validation & Saving
    # ========================================================

    async def validate_and_save_image(self, file: UploadFile) -> Tuple[str, str, str, bytes]:
        """Validate uploaded image format, size and save to upload directory."""
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file must have a valid filename.",
            )

        ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
        if ext not in settings.ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported format '.{ext}'. Allowed: {', '.join(sorted(settings.ALLOWED_EXTENSIONS))}",
            )

        content_type = file.content_type or ""
        ext_mime_map = {
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "png": "image/png",
            "webp": "image/webp",
        }
        if content_type not in settings.ALLOWED_MIME_TYPES:
            if ext in ext_mime_map:
                content_type = ext_mime_map[ext]
            else:
                raise HTTPException(
                    status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                    detail=f"Unsupported MIME type '{content_type}'.",
                )

        file_bytes = await file.read()
        if len(file_bytes) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image is empty.",
            )

        if len(file_bytes) > settings.max_upload_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB}MB.",
            )

        unique_name = f"{uuid.uuid4().hex}.{ext}"
        target_dir = settings.upload_path
        file_path = target_dir / unique_name

        try:
            async with aiofiles.open(file_path, "wb") as out_file:
                await out_file.write(file_bytes)
        except Exception as exc:
            logger.warning(f"Could not persist upload to disk: {exc}")

        relative_path = f"{settings.UPLOAD_DIR}/{unique_name}"
        web_url = f"/uploads/{unique_name}"

        return relative_path, unique_name, web_url, file_bytes

    # ========================================================
    # Ticket Code Generator
    # ========================================================

    @staticmethod
    async def generate_ticket_code(db: AsyncSession) -> str:
        """Generate formatted ticket code: RD-YYYY-XXXX (e.g. RD-2026-0001)."""
        current_year = datetime.datetime.now(datetime.timezone.utc).year
        prefix = f"RD-{current_year}-"

        stmt = select(func.count(DamageTicket.id)).where(DamageTicket.ticket_code.like(f"{prefix}%"))
        count = (await db.execute(stmt)).scalar() or 0

        for attempt in range(1, 1000):
            code_candidate = f"{prefix}{count + attempt:04d}"
            exists_stmt = select(DamageTicket.id).where(DamageTicket.ticket_code == code_candidate)
            if not (await db.execute(exists_stmt)).scalar():
                return code_candidate

        return f"{prefix}{uuid.uuid4().hex[:6].upper()}"

    # ========================================================
    # Priority Scoring & Classification
    # ========================================================

    @staticmethod
    def calculate_priority_score(
        highest_detection_severity: float,
        road_tier: str,
        report_count: int,
    ) -> Tuple[float, str]:
        """
        Priority = (highest_detection_severity × 70) + road_tier_bonus + confirmation_bonus
        Road bonuses: highway: +20, main_road: +10, residential: +0
        Confirmation bonus: +5 per additional report (capped at 100 overall)
        Clamp between 0 and 100.
        Assign severity level based on score thresholds (35, 60, 80):
          - < 35: Low
          - 35 to < 60: Medium
          - 60 to <= 80: High
          - > 80: Critical
        """
        tier_normalized = str(road_tier).lower()
        if "highway" in tier_normalized:
            road_tier_bonus = 20.0
        elif "main_road" in tier_normalized:
            road_tier_bonus = 10.0
        else:
            road_tier_bonus = 0.0

        confirmation_bonus = max(0, report_count - 1) * 5.0
        raw_priority = (float(highest_detection_severity) * 70.0) + road_tier_bonus + confirmation_bonus
        clamped_score = min(100.0, max(0.0, round(raw_priority, 2)))

        if clamped_score < 35.0:
            severity = SeverityLevel.LOW.value
        elif clamped_score < 60.0:
            severity = SeverityLevel.MEDIUM.value
        elif clamped_score <= 80.0:
            severity = SeverityLevel.HIGH.value
        else:
            severity = SeverityLevel.CRITICAL.value

        return clamped_score, severity

    @staticmethod
    def extract_primary_detection(detections: List[DetectionItem]) -> Tuple[str, str, float]:
        """Determine primary class code, name and highest severity from YOLO detections."""
        if not detections:
            return "D00", "Undetermined / Clean Surface", 0.0

        sorted_dets = sorted(detections, key=lambda d: d.severity_score, reverse=True)
        top = sorted_dets[0]
        return top.code or "D00", top.class_name or "Damage", float(top.severity_score)

    # ========================================================
    # Geospatial Deduplication & Report Creation
    # ========================================================

    async def find_duplicate_ticket(
        self,
        db: AsyncSession,
        primary_class_code: str,
        latitude: float,
        longitude: float,
        radius_meters: float = 20.0,
    ) -> Optional[DamageTicket]:
        """
        Find existing non-resolved ticket with the same primary_class_code within 20 meters.
        """
        stmt = select(DamageTicket).where(
            DamageTicket.status != TicketStatus.RESOLVED.value,
            DamageTicket.primary_class_code == primary_class_code,
        )
        result = await db.execute(stmt)
        active_tickets = result.scalars().all()

        best_match: Optional[DamageTicket] = None
        min_distance = radius_meters + 1.0

        for ticket in active_tickets:
            dist = haversine_distance(latitude, longitude, ticket.latitude, ticket.longitude)
            if dist <= radius_meters and dist < min_distance:
                min_distance = dist
                best_match = ticket

        return best_match

    async def create_report_with_detection(
        self,
        db: AsyncSession,
        file: UploadFile,
        form_data: ReportCreateForm,
    ) -> DamageTicket:
        """
        Ingests road image, queries ML detection API, applies geospatial deduplication
        using Haversine formula (20m radius), creates/updates DamageTicket, and records TicketReport.
        """
        rel_path, filename, web_url, file_bytes = await self.validate_and_save_image(file)

        ml_result: MLDetectionResponse = await self.ml_client.detect(
            file_bytes=file_bytes,
            filename=filename,
            content_type=file.content_type or "image/jpeg",
            confidence=form_data.confidence,
        )

        primary_code, primary_name, highest_severity = self.extract_primary_detection(ml_result.detections)
        detections_payload = [d.model_dump() for d in ml_result.detections]
        road_tier_val = (
            form_data.road_tier.value
            if isinstance(form_data.road_tier, RoadTier)
            else str(form_data.road_tier)
        )
        source_type_val = (
            form_data.source_type.value
            if isinstance(form_data.source_type, SourceType)
            else str(form_data.source_type)
        )

        # Geospatial Deduplication Check (within 20 meters, same primary class, non-resolved)
        existing_ticket = await self.find_duplicate_ticket(
            db=db,
            primary_class_code=primary_code,
            latitude=form_data.latitude,
            longitude=form_data.longitude,
            radius_meters=20.0,
        )

        if existing_ticket:
            logger.info(
                f"Geospatial duplicate detected for {primary_code} at ({form_data.latitude}, {form_data.longitude}). "
                f"Reusing existing Ticket {existing_ticket.ticket_code} (ID: {existing_ticket.id})."
            )
            existing_ticket.report_count += 1

            report = TicketReport(
                ticket_id=existing_ticket.id,
                source_type=source_type_val,
                image_url=web_url,
                reporter_name=form_data.reporter_name,
            )
            db.add(report)

            existing_max_sev = max(existing_ticket.max_severity_score, highest_severity)
            new_score, new_sev = self.calculate_priority_score(
                highest_detection_severity=existing_max_sev,
                road_tier=existing_ticket.road_tier,
                report_count=existing_ticket.report_count,
            )
            existing_ticket.priority_score = new_score
            existing_ticket.severity_level = new_sev

            if detections_payload:
                current_detections = list(existing_ticket.detections_json or [])
                current_detections.extend(detections_payload)
                existing_ticket.detections_json = current_detections

            await db.commit()
            await db.refresh(existing_ticket)
            return existing_ticket

        # Create new Ticket and initial TicketReport
        ticket_code = await self.generate_ticket_code(db)
        priority_score, severity_level = self.calculate_priority_score(
            highest_detection_severity=highest_severity,
            road_tier=road_tier_val,
            report_count=1,
        )

        road_display = form_data.road_name or form_data.address or "Roadway"
        title = f"{primary_name} on {road_display[:50]}"

        new_ticket = DamageTicket(
            ticket_code=ticket_code,
            primary_class_code=primary_code,
            primary_class_name=primary_name,
            severity_level=severity_level,
            priority_score=priority_score,
            latitude=form_data.latitude,
            longitude=form_data.longitude,
            road_name=form_data.road_name or form_data.address,
            road_tier=road_tier_val,
            status=TicketStatus.PENDING.value,
            report_count=1,
            before_image_url=web_url,
            after_image_url=None,
            detections_json=detections_payload,
            title=title,
            description=form_data.description,
            address=form_data.address or form_data.road_name,
            image_path=rel_path,
            image_filename=filename,
            reporter_name=form_data.reporter_name,
            reporter_contact=form_data.reporter_contact,
        )
        db.add(new_ticket)
        await db.flush()

        initial_report = TicketReport(
            ticket_id=new_ticket.id,
            source_type=source_type_val,
            image_url=web_url,
            reporter_name=form_data.reporter_name,
        )
        db.add(initial_report)

        await db.commit()
        await db.refresh(new_ticket)

        logger.info(
            f"Created new Ticket {new_ticket.ticket_code} ({new_ticket.primary_class_name}, "
            f"Priority={new_ticket.priority_score}, Severity={new_ticket.severity_level})"
        )
        return new_ticket

    # ========================================================
    # Corridor Work-Order Bundling
    # ========================================================

    async def get_nearby_bundle(
        self,
        db: AsyncSession,
        ticket_id: int,
        radius_meters: float = 1000.0,
    ) -> NearbyBundleResponse:
        """
        Corridor work-order bundling:
        Find other PENDING tickets within the specified radius using Haversine distance,
        excluding the requested ticket, sorted nearest first.
        """
        target_ticket = await self.get_ticket_by_id(db, ticket_id)

        stmt = select(DamageTicket).where(
            DamageTicket.status == TicketStatus.PENDING.value,
            DamageTicket.id != ticket_id,
        )
        result = await db.execute(stmt)
        pending_candidates = result.scalars().all()

        bundled_items: List[BundledTicketItem] = []
        for cand in pending_candidates:
            dist = haversine_distance(
                target_ticket.latitude,
                target_ticket.longitude,
                cand.latitude,
                cand.longitude,
            )
            if dist <= radius_meters:
                bundled_items.append(
                    BundledTicketItem(
                        ticket=DamageTicketResponse.model_validate(cand),
                        distance_meters=round(dist, 1),
                    )
                )

        # Sort bundle by distance ascending (nearest first)
        bundled_items.sort(key=lambda x: x.distance_meters)

        return NearbyBundleResponse(
            target_ticket=DamageTicketResponse.model_validate(target_ticket),
            radius_meters=radius_meters,
            bundle_count=len(bundled_items),
            bundle_tickets=bundled_items,
        )

    # ========================================================
    # AI Proof-of-Repair Verification
    # ========================================================

    async def verify_proof_of_repair(
        self,
        db: AsyncSession,
        ticket_id: int,
        after_image: UploadFile,
    ) -> ProofOfRepairVerificationResponse:
        """
        Resolving a ticket with after_image:
        1. Send image to YOLO /detect through ML client.
        2. Check detections for D40 (Pothole) or D20 (Alligator Crack) with confidence >= 0.40.
        3. If either remains, set status to NEEDS_REVIEW and return warning.
        4. Otherwise, set status to RESOLVED and save after_image_url.
        Handle ML failures safely (never mark resolved if verification fails).
        """
        ticket = await self.get_ticket_by_id(db, ticket_id)

        rel_path, filename, web_url, file_bytes = await self.validate_and_save_image(after_image)

        try:
            ml_result: MLDetectionResponse = await self.ml_client.detect(
                file_bytes=file_bytes,
                filename=filename,
                content_type=after_image.content_type or "image/jpeg",
                confidence=0.25,
            )
        except Exception as exc:
            logger.error(f"ML verification failed for ticket {ticket.ticket_code}: {exc}")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Automated proof-of-repair verification could not be completed: {str(exc)}. Ticket status unchanged.",
            )

        # Inspect detections for D40 or D20 with confidence >= 0.40
        critical_codes = {"D40", "D20"}
        residual_critical = [
            d
            for d in ml_result.detections
            if (d.code.upper() in critical_codes or "pothole" in d.class_name.lower() or "alligator" in d.class_name.lower())
            and d.confidence >= 0.40
        ]

        ticket.after_image_url = web_url

        if residual_critical:
            ticket.status = TicketStatus.NEEDS_REVIEW.value
            warning_msg = (
                f"Unresolved critical damage detected in after-repair image: "
                f"{len(residual_critical)} instance(s) of D40/D20 with confidence >= 0.40. "
                f"Ticket marked as NEEDS_REVIEW for manual inspection."
            )
            await db.commit()
            await db.refresh(ticket)
            return ProofOfRepairVerificationResponse(
                ticket_id=ticket.id,
                ticket_code=ticket.ticket_code,
                resolved=False,
                status=ticket.status,
                after_image_url=web_url,
                warning=warning_msg,
                message="Repair verification incomplete. Critical road distress remains visible.",
                residual_critical_detections=residual_critical,
            )

        # Repair verified successfully
        ticket.status = TicketStatus.RESOLVED.value
        ticket.repaired_at = datetime.datetime.now(datetime.timezone.utc)
        await db.commit()
        await db.refresh(ticket)

        return ProofOfRepairVerificationResponse(
            ticket_id=ticket.id,
            ticket_code=ticket.ticket_code,
            resolved=True,
            status=ticket.status,
            after_image_url=web_url,
            warning=None,
            message="Proof-of-repair verified successfully. No critical damage remaining.",
            residual_critical_detections=[],
        )

    # ========================================================
    # Ticket Queries & Standard Operations
    # ========================================================

    async def get_ticket_by_id(self, db: AsyncSession, ticket_id: int) -> DamageTicket:
        result = await db.execute(select(DamageTicket).where(DamageTicket.id == ticket_id))
        ticket = result.scalar_one_or_none()
        if not ticket:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Ticket with ID {ticket_id} not found.",
            )
        return ticket

    async def get_ticket_by_code(self, db: AsyncSession, ticket_code: str) -> DamageTicket:
        result = await db.execute(select(DamageTicket).where(DamageTicket.ticket_code == ticket_code))
        ticket = result.scalar_one_or_none()
        if not ticket:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Ticket with code '{ticket_code}' not found.",
            )
        return ticket

    async def list_tickets(
        self,
        db: AsyncSession,
        status_filter: Optional[TicketStatus] = None,
        priority_filter: Optional[RepairPriority] = None,
        severity_filter: Optional[SeverityLevel] = None,
        class_code: Optional[str] = None,
        damage_type: Optional[str] = None,
        search: Optional[str] = None,
        sort_by: str = "priority_score",
        sort_order: str = "desc",
        page: int = 1,
        size: int = 20,
    ) -> TicketListResponse:
        stmt = select(DamageTicket)

        if status_filter:
            status_val = status_filter.value if isinstance(status_filter, TicketStatus) else str(status_filter)
            stmt = stmt.where(DamageTicket.status == status_val)
        if severity_filter:
            sev_val = severity_filter.value if isinstance(severity_filter, SeverityLevel) else str(severity_filter)
            stmt = stmt.where(DamageTicket.severity_level == sev_val)
        if class_code:
            stmt = stmt.where(DamageTicket.primary_class_code.ilike(f"%{class_code.strip()}%"))
        if damage_type:
            stmt = stmt.where(
                or_(
                    DamageTicket.primary_class_name.ilike(f"%{damage_type}%"),
                    DamageTicket.primary_class_code.ilike(f"%{damage_type}%"),
                )
            )
        if search:
            s = f"%{search.strip()}%"
            stmt = stmt.where(
                or_(
                    DamageTicket.ticket_code.ilike(s),
                    DamageTicket.road_name.ilike(s),
                    DamageTicket.title.ilike(s),
                    DamageTicket.description.ilike(s),
                )
            )

        count_stmt = select(func.count()).select_from(stmt.subquery())
        total = (await db.execute(count_stmt)).scalar() or 0

        sort_column = getattr(DamageTicket, sort_by, DamageTicket.priority_score)
        if sort_order.lower() == "asc":
            stmt = stmt.order_by(sort_column.asc())
        else:
            stmt = stmt.order_by(sort_column.desc())

        offset = (page - 1) * size
        stmt = stmt.offset(offset).limit(size)

        result = await db.execute(stmt)
        tickets = result.scalars().all()
        total_pages = (total + size - 1) // size if size > 0 else 0

        return TicketListResponse(
            items=[DamageTicketResponse.model_validate(t) for t in tickets],
            total=total,
            page=page,
            size=size,
            total_pages=total_pages,
        )

    async def update_ticket(
        self,
        db: AsyncSession,
        ticket_id: int,
        update_data: TicketUpdate,
    ) -> DamageTicket:
        ticket = await self.get_ticket_by_id(db, ticket_id)
        data = update_data.model_dump(exclude_unset=True)

        for field, value in data.items():
            if field == "status" and value is not None:
                new_status = value.value if isinstance(value, TicketStatus) else str(value)
                ticket.status = new_status
                if new_status == TicketStatus.RESOLVED.value and not ticket.repaired_at:
                    ticket.repaired_at = datetime.datetime.now(datetime.timezone.utc)
            elif field == "priority" and value is not None:
                pri_val = value.value if isinstance(value, RepairPriority) else str(value)
                pri_map = {"CRITICAL": 85.0, "HIGH": 65.0, "MEDIUM": 45.0, "LOW": 20.0}
                ticket.priority_score = pri_map.get(pri_val.upper(), ticket.priority_score)
            elif hasattr(ticket, field) and value is not None:
                setattr(ticket, field, value)

        await db.commit()
        await db.refresh(ticket)
        return ticket

    async def delete_ticket(self, db: AsyncSession, ticket_id: int) -> Dict[str, Any]:
        ticket = await self.get_ticket_by_id(db, ticket_id)
        img_path = ticket.image_path

        await db.delete(ticket)
        await db.commit()

        if img_path and os.path.exists(img_path):
            try:
                os.remove(img_path)
            except OSError:
                pass

        return {"deleted": True, "ticket_id": ticket_id, "ticket_code": ticket.ticket_code}

    # ========================================================
    # Analytics Engine
    # ========================================================

    async def get_analytics_summary(self, db: AsyncSession) -> AnalyticsSummary:
        total_stmt = select(func.count(DamageTicket.id))
        total_tickets = (await db.execute(total_stmt)).scalar() or 0

        if total_tickets == 0:
            return AnalyticsSummary(
                total_tickets=0,
                by_status={"PENDING": 0, "IN_PROGRESS": 0, "RESOLVED": 0, "NEEDS_REVIEW": 0},
                by_class={"D00": 0, "D10": 0, "D20": 0, "D40": 0},
                by_severity={"Low": 0, "Medium": 0, "High": 0, "Critical": 0},
                top_critical_tickets=[],
            )

        status_stmt = select(DamageTicket.status, func.count(DamageTicket.id)).group_by(DamageTicket.status)
        status_counts = dict((await db.execute(status_stmt)).all())

        class_stmt = select(DamageTicket.primary_class_code, func.count(DamageTicket.id)).group_by(DamageTicket.primary_class_code)
        class_raw = dict((await db.execute(class_stmt)).all())
        by_class = {
            "D00": class_raw.get("D00", 0),
            "D10": class_raw.get("D10", 0),
            "D20": class_raw.get("D20", 0),
            "D40": class_raw.get("D40", 0),
        }
        for k, v in class_raw.items():
            if k not in by_class:
                by_class[k] = v

        sev_stmt = select(DamageTicket.severity_level, func.count(DamageTicket.id)).group_by(DamageTicket.severity_level)
        sev_counts = dict((await db.execute(sev_stmt)).all())

        top_crit_stmt = (
            select(DamageTicket)
            .order_by(
                DamageTicket.priority_score.desc(),
                DamageTicket.created_at.desc(),
            )
            .limit(5)
        )
        top_crit_records = (await db.execute(top_crit_stmt)).scalars().all()

        top_critical_tickets = [
            TopCriticalTicketItem(
                id=t.id,
                ticket_code=t.ticket_code,
                primary_class_code=t.primary_class_code,
                primary_class_name=t.primary_class_name,
                severity_level=t.severity_level,
                priority_score=t.priority_score,
                latitude=t.latitude,
                longitude=t.longitude,
                road_name=t.road_name,
                status=t.status,
            )
            for t in top_crit_records
        ]

        avg_stmt = select(func.avg(DamageTicket.priority_score))
        avg_pri = round(float((await db.execute(avg_stmt)).scalar() or 0.0), 2)

        return AnalyticsSummary(
            total_tickets=total_tickets,
            open_tickets=status_counts.get(TicketStatus.PENDING.value, 0),
            in_progress_tickets=status_counts.get(TicketStatus.IN_PROGRESS.value, 0),
            repaired_tickets=status_counts.get(TicketStatus.RESOLVED.value, 0),
            critical_priority_tickets=sev_counts.get("Critical", 0),
            average_priority_score=avg_pri,
            by_status={
                TicketStatus.PENDING.value: status_counts.get(TicketStatus.PENDING.value, 0),
                TicketStatus.IN_PROGRESS.value: status_counts.get(TicketStatus.IN_PROGRESS.value, 0),
                TicketStatus.RESOLVED.value: status_counts.get(TicketStatus.RESOLVED.value, 0),
                TicketStatus.NEEDS_REVIEW.value: status_counts.get(TicketStatus.NEEDS_REVIEW.value, 0),
            },
            by_class=by_class,
            by_severity={
                SeverityLevel.LOW.value: sev_counts.get(SeverityLevel.LOW.value, 0),
                SeverityLevel.MEDIUM.value: sev_counts.get(SeverityLevel.MEDIUM.value, 0),
                SeverityLevel.HIGH.value: sev_counts.get(SeverityLevel.HIGH.value, 0),
                SeverityLevel.CRITICAL.value: sev_counts.get(SeverityLevel.CRITICAL.value, 0),
            },
            top_critical_tickets=top_critical_tickets,
            recent_tickets=[DamageTicketResponse.model_validate(t) for t in top_crit_records],
        )


ticket_service = TicketService()
