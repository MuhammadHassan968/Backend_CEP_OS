import logging
from typing import Any, Dict, Optional, Union
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import get_db
from app.core.security import require_official
from app.models.ticket import RepairPriority, SeverityLevel, TicketStatus
from app.models.user import User
from app.schemas.ticket import (
    DamageTicketResponse,
    NearbyBundleResponse,
    ProofOfRepairVerificationResponse,
    TicketListResponse,
    TicketPriorityUpdate,
    TicketResponse,
    TicketStatusUpdate,
    TicketUpdate,
)
from app.services.ticket_service import ticket_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tickets", tags=["Tickets & Maintenance"])


# ========================================================
# 1. List Tickets with Rich Filtering
# ========================================================

@router.get(
    "/",
    response_model=TicketListResponse,
    summary="List Road Damage Tickets",
    description=(
        "Retrieve paginated road damage tickets with optional filtering by status, "
        "severity level, damage class code (D00, D10, D20, D40), and sorting by priority_score."
    ),
)
async def list_tickets(
    status_filter: Optional[TicketStatus] = Query(None, alias="status", description="Filter by status (PENDING, IN_PROGRESS, NEEDS_REVIEW, RESOLVED)"),
    severity_level: Optional[SeverityLevel] = Query(None, alias="severity_level", description="Filter by severity level (Low, Medium, High, Critical)"),
    class_code: Optional[str] = Query(None, alias="class_code", description="Filter by damage class code (e.g. D40, D20, D00, D10)"),
    damage_type: Optional[str] = Query(None, description="Filter by damage class name (e.g. Pothole)"),
    search: Optional[str] = Query(None, description="Search ticket code, road name, title, or reporter"),
    sort_by: str = Query("priority_score", description="Sort field: priority_score, created_at, updated_at"),
    sort_order: str = Query("desc", description="Sort order: asc or desc"),
    page: int = Query(1, ge=1, description="Page number"),
    size: int = Query(20, ge=1, le=100, description="Items per page"),
    db: AsyncSession = Depends(get_db),
) -> TicketListResponse:
    return await ticket_service.list_tickets(
        db=db,
        status_filter=status_filter,
        severity_filter=severity_level,
        class_code=class_code,
        damage_type=damage_type,
        search=search,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        size=size,
    )


# ========================================================
# 2. Corridor Work-Order Bundling
# ========================================================

@router.get(
    "/{ticket_id}/nearby-bundle",
    response_model=NearbyBundleResponse,
    summary="Get Nearby Corridor Work-Order Bundle",
    description="Return other PENDING tickets within 1000 meters using Haversine distance, excluding the requested ticket.",
)
async def get_nearby_bundle(
    ticket_id: int,
    radius_meters: float = Query(1000.0, ge=10.0, le=50000.0, description="Search radius in meters"),
    db: AsyncSession = Depends(get_db),
) -> NearbyBundleResponse:
    return await ticket_service.get_nearby_bundle(
        db=db,
        ticket_id=ticket_id,
        radius_meters=radius_meters,
    )


# ========================================================
# 3. Status Transition & AI Proof-of-Repair
# ========================================================

@router.patch(
    "/{ticket_id}/status",
    summary="Update Ticket Status (IN_PROGRESS / RESOLVED)",
    description=(
        "Transition ticket lifecycle status (OFFICIAL role required). When resolving with an `after_image`, "
        "triggers automated AI proof-of-repair verification through YOLO detection."
    ),
)
async def update_ticket_status(
    ticket_id: int,
    request: Request,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_official),
) -> Any:
    content_type = request.headers.get("content-type", "")

    status_val = None
    repair_notes = None
    after_image_file: Optional[UploadFile] = None

    if "multipart/form-data" in content_type:
        form = await request.form()
        status_val = form.get("status")
        repair_notes = form.get("repair_notes")
        file_field = form.get("after_image")
        if file_field and hasattr(file_field, "filename") and file_field.filename:
            after_image_file = file_field
    else:
        try:
            body = await request.json()
            status_val = body.get("status")
            repair_notes = body.get("repair_notes")
        except Exception:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid request body. Expected JSON or multipart/form-data.",
            )

    if not status_val:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Status field is required (IN_PROGRESS or RESOLVED).",
        )

    # Normalize status string
    status_str = str(status_val).upper()
    if status_str not in {
        TicketStatus.PENDING.value,
        TicketStatus.IN_PROGRESS.value,
        TicketStatus.NEEDS_REVIEW.value,
        TicketStatus.RESOLVED.value,
    }:
        # Map common aliases
        if status_str in ("OPEN",):
            status_str = TicketStatus.PENDING.value
        elif status_str in ("SCHEDULED",):
            status_str = TicketStatus.IN_PROGRESS.value
        elif status_str in ("REPAIRED", "CLOSED"):
            status_str = TicketStatus.RESOLVED.value
        else:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid status '{status_val}'. Allowed: PENDING, IN_PROGRESS, NEEDS_REVIEW, RESOLVED",
            )

    # If resolving and an after_image was provided, trigger AI Proof-of-Repair Verification
    if status_str == TicketStatus.RESOLVED.value and after_image_file is not None:
        logger.info(f"Triggering AI proof-of-repair verification for ticket ID {ticket_id}")
        return await ticket_service.verify_proof_of_repair(
            db=db,
            ticket_id=ticket_id,
            after_image=after_image_file,
        )

    # Standard status update
    update_data = TicketUpdate(
        status=TicketStatus(status_str),
        repair_notes=str(repair_notes) if repair_notes else None,
    )
    ticket = await ticket_service.update_ticket(db, ticket_id, update_data)
    return DamageTicketResponse.model_validate(ticket)


# ========================================================
# 4. Single Ticket Retrieval (by ID or Code)
# ========================================================

@router.get(
    "/{ticket_id}",
    response_model=TicketResponse,
    summary="Get Ticket Details by ID or Code",
    description="Return complete ticket details including linked reports, image URLs, and bounding boxes.",
)
async def get_ticket(
    ticket_id: str,
    db: AsyncSession = Depends(get_db),
) -> TicketResponse:
    if ticket_id.isdigit():
        ticket = await ticket_service.get_ticket_by_id(db, int(ticket_id))
    else:
        ticket = await ticket_service.get_ticket_by_code(db, ticket_id)
    return TicketResponse.model_validate(ticket)


# ========================================================
# 5. Ticket Update, Priority & Delete
# ========================================================

@router.patch(
    "/{ticket_id}",
    response_model=TicketResponse,
    summary="Update Ticket Details",
    description="Update operational details, assignee, estimated repair cost, or road name.",
)
async def update_ticket(
    ticket_id: int,
    body: TicketUpdate,
    db: AsyncSession = Depends(get_db),
) -> TicketResponse:
    ticket = await ticket_service.update_ticket(db, ticket_id, body)
    return TicketResponse.model_validate(ticket)


@router.patch(
    "/{ticket_id}/priority",
    response_model=TicketResponse,
    summary="Update Ticket Repair Priority",
    description="Manually override or adjust repair priority (LOW, MEDIUM, HIGH, CRITICAL).",
)
async def update_ticket_priority(
    ticket_id: int,
    body: TicketPriorityUpdate,
    db: AsyncSession = Depends(get_db),
) -> TicketResponse:
    update_data = TicketUpdate(
        priority=body.priority,
        repair_notes=body.repair_notes,
    )
    ticket = await ticket_service.update_ticket(db, ticket_id, update_data)
    return TicketResponse.model_validate(ticket)


@router.post(
    "/{ticket_id}/resolve",
    response_model=ProofOfRepairVerificationResponse,
    summary="Dedicated AI Proof-of-Repair Verification Endpoint",
    description="Upload post-repair image to verify resolution via YOLO ML detection.",
)
async def resolve_ticket_proof(
    ticket_id: int,
    after_image: UploadFile = File(..., description="Post-repair verification image"),
    db: AsyncSession = Depends(get_db),
) -> ProofOfRepairVerificationResponse:
    return await ticket_service.verify_proof_of_repair(
        db=db,
        ticket_id=ticket_id,
        after_image=after_image,
    )


@router.delete(
    "/{ticket_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete Ticket",
    description="Permanently remove a ticket and clean up stored images.",
)
async def delete_ticket(
    ticket_id: int,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    return await ticket_service.delete_ticket(db, ticket_id)
