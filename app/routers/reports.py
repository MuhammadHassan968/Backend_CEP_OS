import logging
import os
import uuid
from typing import Any, Dict, List, Optional
import aiofiles
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.config import settings
from app.core.database import get_db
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
    DamageTicketResponse,
    DetectionItem,
    ImageReportResultResponse,
    MLDetectionResponse,
    ReportCreateForm,
    TicketListResponse,
    TicketResponse,
    VideoReportResultResponse,
)
from app.services.ml_client import MLClient, ml_client
from app.services.ticket_service import ticket_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/reports", tags=["Reports & Detection"])

ALLOWED_VIDEO_EXTENSIONS = {"mp4", "mov", "avi", "mkv"}


# ========================================================
# 1. Image Report Ingestion
# ========================================================

@router.post(
    "/image",
    response_model=ImageReportResultResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit Road Damage Image Report",
    description=(
        "Upload a road surface image. Workflow:\n"
        "1. Validates and saves the image to `uploads/`.\n"
        "2. Sends image to YOLO ML model for inference.\n"
        "3. If 0 damages detected, returns `damage_detected: false`.\n"
        "4. If damages are detected, runs geospatial deduplication (<20m), "
        "creates or updates a DamageTicket, attaches a TicketReport, and calculates priority score."
    ),
)
async def report_image_damage(
    file: UploadFile = File(..., description="Road image file (JPEG, PNG, or WebP; max 10MB)"),
    latitude: float = Form(..., ge=-90.0, le=90.0, description="GPS Latitude"),
    longitude: float = Form(..., ge=-180.0, le=180.0, description="GPS Longitude"),
    road_name: Optional[str] = Form(None, max_length=500, description="Road or street name"),
    road_tier: RoadTier = Form(RoadTier.MAIN_ROAD, description="Road tier (highway, main_road, residential)"),
    source_type: SourceType = Form(SourceType.CITIZEN, description="Reporting source (CITIZEN or CCTV)"),
    reporter_name: Optional[str] = Form(None, max_length=255, description="Citizen or operator name"),
    confidence: float = Form(0.25, ge=0.01, le=1.0, description="Detection confidence threshold"),
    db: AsyncSession = Depends(get_db),
) -> ImageReportResultResponse:
    # 1. Validate and save image
    rel_path, filename, web_url, file_bytes = await ticket_service.validate_and_save_image(file)

    # 2. Call ML YOLO detect
    ml_result: MLDetectionResponse = await ml_client.detect_image(
        file_bytes=file_bytes,
        filename=filename,
        content_type=file.content_type or "image/jpeg",
        confidence=confidence,
    )

    # 3. Check if any damages were detected
    if ml_result.count == 0 or not ml_result.detections:
        logger.info(f"Image {filename} analyzed: No road damages detected.")
        return ImageReportResultResponse(
            damage_detected=False,
            message="No road damages detected on road surface. Image inspected successfully.",
            ticket=None,
            detections=[],
            detection_count=0,
        )

    # 4. Process detections & geospatial deduplication
    form_data = ReportCreateForm(
        latitude=latitude,
        longitude=longitude,
        road_name=road_name,
        road_tier=road_tier,
        source_type=source_type,
        reporter_name=reporter_name,
        confidence=confidence,
    )

    primary_code, primary_name, highest_severity = ticket_service.extract_primary_detection(ml_result.detections)
    road_tier_val = road_tier.value if isinstance(road_tier, RoadTier) else str(road_tier)
    source_type_val = source_type.value if isinstance(source_type, SourceType) else str(source_type)
    detections_payload = [d.model_dump() for d in ml_result.detections]

    # Geospatial Deduplication check (< 20 meters, same primary class, non-resolved)
    existing_ticket = await ticket_service.find_duplicate_ticket(
        db=db,
        primary_class_code=primary_code,
        latitude=latitude,
        longitude=longitude,
        radius_meters=20.0,
    )

    if existing_ticket:
        logger.info(
            f"Geospatially deduplicated: Reusing Ticket {existing_ticket.ticket_code} (ID: {existing_ticket.id})"
        )
        existing_ticket.report_count += 1

        report = TicketReport(
            ticket_id=existing_ticket.id,
            source_type=source_type_val,
            image_url=web_url,
            reporter_name=reporter_name,
        )
        db.add(report)

        existing_max_sev = max(existing_ticket.max_severity_score, highest_severity)
        new_score, new_sev = ticket_service.calculate_priority_score(
            highest_detection_severity=existing_max_sev,
            road_tier=existing_ticket.road_tier,
            report_count=existing_ticket.report_count,
        )
        existing_ticket.priority_score = new_score
        existing_ticket.severity_level = new_sev

        if detections_payload:
            current_dets = list(existing_ticket.detections_json or [])
            current_dets.extend(detections_payload)
            existing_ticket.detections_json = current_dets

        await db.commit()
        await db.refresh(existing_ticket)

        return ImageReportResultResponse(
            damage_detected=True,
            message=f"Road damage confirmed ({ml_result.count} instances). Reused existing nearby ticket {existing_ticket.ticket_code}.",
            ticket=DamageTicketResponse.model_validate(existing_ticket),
            detections=ml_result.detections,
            detection_count=ml_result.count,
        )

    # Otherwise create brand new ticket
    ticket_code = await ticket_service.generate_ticket_code(db)
    priority_score, severity_level = ticket_service.calculate_priority_score(
        highest_detection_severity=highest_severity,
        road_tier=road_tier_val,
        report_count=1,
    )

    road_display = road_name or "Roadway"
    new_ticket = DamageTicket(
        ticket_code=ticket_code,
        primary_class_code=primary_code,
        primary_class_name=primary_name,
        severity_level=severity_level,
        priority_score=priority_score,
        latitude=latitude,
        longitude=longitude,
        road_name=road_name,
        road_tier=road_tier_val,
        status=TicketStatus.PENDING.value,
        report_count=1,
        before_image_url=web_url,
        after_image_url=None,
        detections_json=detections_payload,
        title=f"{primary_name} on {road_display[:45]}",
        address=road_name,
        image_path=rel_path,
        image_filename=filename,
        reporter_name=reporter_name,
    )
    db.add(new_ticket)
    await db.flush()

    report = TicketReport(
        ticket_id=new_ticket.id,
        source_type=source_type_val,
        image_url=web_url,
        reporter_name=reporter_name,
    )
    db.add(report)

    await db.commit()
    await db.refresh(new_ticket)

    return ImageReportResultResponse(
        damage_detected=True,
        message=f"Road damage detected ({ml_result.count} instances). Created ticket {new_ticket.ticket_code}.",
        ticket=DamageTicketResponse.model_validate(new_ticket),
        detections=ml_result.detections,
        detection_count=ml_result.count,
    )


# Backward compatibility alias for Prompt 1 POST /api/v1/reports/
@router.post(
    "/",
    response_model=TicketResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit Road Damage Image Report (Legacy Alias)",
    include_in_schema=False,
)
async def submit_damage_report_legacy(
    file: UploadFile = File(...),
    latitude: float = Form(0.0),
    longitude: float = Form(0.0),
    road_name: Optional[str] = Form(None),
    road_tier: RoadTier = Form(RoadTier.MAIN_ROAD),
    source_type: SourceType = Form(SourceType.CITIZEN),
    address: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    reporter_name: Optional[str] = Form(None),
    reporter_contact: Optional[str] = Form(None),
    confidence: float = Form(0.25),
    db: AsyncSession = Depends(get_db),
) -> TicketResponse:
    form_data = ReportCreateForm(
        latitude=latitude,
        longitude=longitude,
        road_name=road_name or address,
        road_tier=road_tier,
        source_type=source_type,
        address=address or road_name,
        description=description,
        reporter_name=reporter_name,
        reporter_contact=reporter_contact,
        confidence=confidence,
    )
    ticket = await ticket_service.create_report_with_detection(db=db, file=file, form_data=form_data)
    return TicketResponse.model_validate(ticket)


# ========================================================
# 2. Video Report Ingestion
# ========================================================

@router.post(
    "/video",
    response_model=VideoReportResultResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit Road Inspection Video Report",
    description=(
        "Upload a road inspection video (MP4, MOV, AVI, MKV; max 50MB).\n"
        "Forwards the clip to the ML `/detect/video` endpoint for multi-frame tracking.\n"
        "Extracts unique tracked damages, applies geospatial deduplication, and generates/updates tickets."
    ),
)
async def report_video_damage(
    file: UploadFile = File(..., description="Inspection video file (MP4, MOV, AVI, MKV)"),
    latitude: float = Form(..., ge=-90.0, le=90.0, description="Inspection Start Latitude"),
    longitude: float = Form(..., ge=-180.0, le=180.0, description="Inspection Start Longitude"),
    road_name: Optional[str] = Form(None, max_length=500, description="Corridor or road name"),
    road_tier: RoadTier = Form(RoadTier.MAIN_ROAD, description="Road tier"),
    confidence: float = Form(0.25, ge=0.01, le=1.0, description="Confidence threshold"),
    frame_stride: int = Form(2, ge=1, le=10, description="Frame sampling stride"),
    db: AsyncSession = Depends(get_db),
) -> VideoReportResultResponse:
    # Validate extension
    filename = file.filename or "video.mp4"
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    allowed_exts = settings.ALLOWED_VIDEO_EXTENSIONS
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported video format '.{ext}'. Allowed: {', '.join(sorted(allowed_exts))}",
        )

    # Read and save video
    video_bytes = await file.read()
    if len(video_bytes) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded video is empty.")
    if len(video_bytes) > settings.max_video_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Video exceeds maximum allowed size of {settings.MAX_VIDEO_UPLOAD_SIZE_MB}MB.",
        )

    unique_video_name = f"{uuid.uuid4().hex}.{ext}"
    video_path = settings.upload_path / unique_video_name
    try:
        async with aiofiles.open(video_path, "wb") as out:
            await out.write(video_bytes)
    except Exception as exc:
        logger.warning(f"Could not persist video to disk: {exc}")

    video_url = f"/uploads/{unique_video_name}"

    # Forward video to ML service
    ml_video_res = await ml_client.detect_video(
        file_bytes=video_bytes,
        filename=unique_video_name,
        content_type=file.content_type or "video/mp4",
        confidence=confidence,
        frame_stride=frame_stride,
    )

    tracks = ml_video_res.get("tracks", [])
    unique_damages = ml_video_res.get("unique_damages", len(tracks))
    road_tier_val = road_tier.value if isinstance(road_tier, RoadTier) else str(road_tier)

    created_or_updated_tickets: List[DamageTicketResponse] = []

    # Process each unique tracked damage into a ticket
    for idx, track in enumerate(tracks):
        best = track.get("best", {})
        code = best.get("code") or "D40"
        name = best.get("class_name") or "Damage"
        sev_score = float(best.get("severity_score") or 0.5)

        # Slightly perturb GPS coordinates along the corridor for successive detections
        lat_offset = (idx * 0.00005)
        lon_offset = (idx * 0.00005)
        det_lat = round(latitude + lat_offset, 6)
        det_lon = round(longitude + lon_offset, 6)

        existing = await ticket_service.find_duplicate_ticket(
            db=db,
            primary_class_code=code,
            latitude=det_lat,
            longitude=det_lon,
            radius_meters=20.0,
        )

        if existing:
            existing.report_count += 1
            report = TicketReport(
                ticket_id=existing.id,
                source_type=SourceType.CCTV.value,
                image_url=video_url,
                reporter_name=f"Video Inspection ({unique_video_name})",
            )
            db.add(report)
            new_score, new_sev = ticket_service.calculate_priority_score(
                highest_detection_severity=max(existing.max_severity_score, sev_score),
                road_tier=existing.road_tier,
                report_count=existing.report_count,
            )
            existing.priority_score = new_score
            existing.severity_level = new_sev
            await db.commit()
            await db.refresh(existing)
            created_or_updated_tickets.append(DamageTicketResponse.model_validate(existing))
        else:
            ticket_code = await ticket_service.generate_ticket_code(db)
            pri_score, sev_level = ticket_service.calculate_priority_score(
                highest_detection_severity=sev_score,
                road_tier=road_tier_val,
                report_count=1,
            )
            ticket = DamageTicket(
                ticket_code=ticket_code,
                primary_class_code=code,
                primary_class_name=name,
                severity_level=sev_level,
                priority_score=pri_score,
                latitude=det_lat,
                longitude=det_lon,
                road_name=road_name,
                road_tier=road_tier_val,
                status=TicketStatus.PENDING.value,
                report_count=1,
                before_image_url=video_url,
                detections_json=[best],
                title=f"{name} identified via Video Inspection",
                address=road_name,
                image_path=f"uploads/{unique_video_name}",
                image_filename=unique_video_name,
                reporter_name="CCTV Video Feed",
            )
            db.add(ticket)
            await db.flush()

            report = TicketReport(
                ticket_id=ticket.id,
                source_type=SourceType.CCTV.value,
                image_url=video_url,
                reporter_name="Video Survey Agent",
            )
            db.add(report)
            await db.commit()
            await db.refresh(ticket)
            created_or_updated_tickets.append(DamageTicketResponse.model_validate(ticket))

    return VideoReportResultResponse(
        message=f"Video analysis complete. Processed {ml_video_res.get('frames_processed', 0)} frames, identified {unique_damages} unique damages.",
        frames_total=ml_video_res.get("frames_total", 0),
        frames_processed=ml_video_res.get("frames_processed", 0),
        duration_s=ml_video_res.get("duration_s"),
        unique_damages=unique_damages,
        duplication_ratio=ml_video_res.get("duplication_ratio"),
        by_class=ml_video_res.get("by_class", {}),
        by_severity=ml_video_res.get("by_severity", {}),
        tickets=created_or_updated_tickets,
    )


# ========================================================
# 3. Report Listing & Retrieval
# ========================================================

@router.get(
    "/",
    response_model=TicketListResponse,
    summary="List Damage Reports",
    description="Retrieve reports with filtering by priority, severity, and status.",
)
async def list_reports(
    status_filter: Optional[TicketStatus] = Query(None, alias="status", description="Filter by status"),
    priority_filter: Optional[RepairPriority] = Query(None, alias="priority", description="Filter by priority"),
    severity_filter: Optional[SeverityLevel] = Query(None, alias="severity", description="Filter by severity level"),
    damage_type: Optional[str] = Query(None, description="Filter by damage type (e.g. Pothole)"),
    search: Optional[str] = Query(None, description="Search by code, title, road name, or reporter"),
    sort_by: str = Query("created_at", description="Sort field: created_at, priority_score"),
    sort_order: str = Query("desc", description="Sort direction: asc or desc"),
    page: int = Query(1, ge=1, description="Page number"),
    size: int = Query(20, ge=1, le=100, description="Page size"),
    db: AsyncSession = Depends(get_db),
) -> TicketListResponse:
    return await ticket_service.list_tickets(
        db=db,
        status_filter=status_filter,
        priority_filter=priority_filter,
        severity_filter=severity_filter,
        damage_type=damage_type,
        search=search,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        size=size,
    )


@router.get(
    "/{report_id}",
    response_model=TicketResponse,
    summary="Get Report Details by ID",
    description="Fetch complete report details including ML bounding boxes and repair priority.",
)
async def get_report_by_id(
    report_id: int,
    db: AsyncSession = Depends(get_db),
) -> TicketResponse:
    ticket = await ticket_service.get_ticket_by_id(db, report_id)
    return TicketResponse.model_validate(ticket)
