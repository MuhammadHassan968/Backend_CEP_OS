import logging
from typing import Any, Dict, List
from fastapi import APIRouter, Depends
from sqlalchemy import desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import get_db
from app.models.ticket import DamageTicket, SeverityLevel, TicketStatus
from app.schemas.ticket import AnalyticsSummary, DamageTicketResponse, TopCriticalTicketItem
from app.services.ticket_service import ticket_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analytics", tags=["Analytics & Insights"])


@router.get(
    "/summary",
    response_model=AnalyticsSummary,
    summary="Get Road Damage Analytics Summary",
    description=(
        "Returns comprehensive road condition metrics using efficient async aggregate queries:\n"
        "- Total tickets count.\n"
        "- Counts by status (PENDING, IN_PROGRESS, RESOLVED, NEEDS_REVIEW).\n"
        "- Counts by damage class code (D00, D10, D20, D40).\n"
        "- Counts by categorical severity (Low, Medium, High, Critical).\n"
        "- Top 5 highest-priority critical tickets with GPS coordinates and road names."
    ),
)
async def get_analytics_summary(
    db: AsyncSession = Depends(get_db),
) -> AnalyticsSummary:
    # 1. Total tickets count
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

    # 2. Counts by Status
    status_stmt = select(DamageTicket.status, func.count(DamageTicket.id)).group_by(DamageTicket.status)
    status_raw = dict((await db.execute(status_stmt)).all())
    by_status = {
        TicketStatus.PENDING.value: status_raw.get(TicketStatus.PENDING.value, 0),
        TicketStatus.IN_PROGRESS.value: status_raw.get(TicketStatus.IN_PROGRESS.value, 0),
        TicketStatus.RESOLVED.value: status_raw.get(TicketStatus.RESOLVED.value, 0),
        TicketStatus.NEEDS_REVIEW.value: status_raw.get(TicketStatus.NEEDS_REVIEW.value, 0),
    }

    # 3. Counts by Damage Class (D00, D10, D20, D40)
    class_stmt = select(DamageTicket.primary_class_code, func.count(DamageTicket.id)).group_by(DamageTicket.primary_class_code)
    class_raw = dict((await db.execute(class_stmt)).all())
    by_class = {
        "D00": class_raw.get("D00", 0),
        "D10": class_raw.get("D10", 0),
        "D20": class_raw.get("D20", 0),
        "D40": class_raw.get("D40", 0),
    }
    # Include any other classes if detected
    for k, v in class_raw.items():
        if k not in by_class:
            by_class[k] = v

    # 4. Counts by Severity (Low, Medium, High, Critical)
    sev_stmt = select(DamageTicket.severity_level, func.count(DamageTicket.id)).group_by(DamageTicket.severity_level)
    sev_raw = dict((await db.execute(sev_stmt)).all())
    by_severity = {
        SeverityLevel.LOW.value: sev_raw.get(SeverityLevel.LOW.value, 0),
        SeverityLevel.MEDIUM.value: sev_raw.get(SeverityLevel.MEDIUM.value, 0),
        SeverityLevel.HIGH.value: sev_raw.get(SeverityLevel.HIGH.value, 0),
        SeverityLevel.CRITICAL.value: sev_raw.get(SeverityLevel.CRITICAL.value, 0),
    }

    # 5. Top 5 highest-priority critical tickets with GPS & road name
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

    # Additional summary metrics
    avg_stmt = select(func.avg(DamageTicket.priority_score))
    avg_priority = round(float((await db.execute(avg_stmt)).scalar() or 0.0), 2)

    return AnalyticsSummary(
        total_tickets=total_tickets,
        by_status=by_status,
        by_class=by_class,
        by_severity=by_severity,
        top_critical_tickets=top_critical_tickets,
        open_tickets=by_status.get(TicketStatus.PENDING.value, 0),
        in_progress_tickets=by_status.get(TicketStatus.IN_PROGRESS.value, 0),
        repaired_tickets=by_status.get(TicketStatus.RESOLVED.value, 0),
        critical_priority_tickets=by_severity.get(SeverityLevel.CRITICAL.value, 0),
        average_priority_score=avg_priority,
        recent_tickets=[DamageTicketResponse.model_validate(t) for t in top_crit_records],
    )


@router.get(
    "/severity-distribution",
    response_model=Dict[str, int],
    summary="Get Severity Distribution",
)
async def get_severity_distribution(
    db: AsyncSession = Depends(get_db),
) -> Dict[str, int]:
    summary = await get_analytics_summary(db)
    return summary.by_severity


@router.get(
    "/status-distribution",
    response_model=Dict[str, int],
    summary="Get Status Distribution",
)
async def get_status_distribution(
    db: AsyncSession = Depends(get_db),
) -> Dict[str, int]:
    summary = await get_analytics_summary(db)
    return summary.by_status


@router.get(
    "/priority-distribution",
    response_model=Dict[str, int],
    summary="Get Priority Distribution",
)
async def get_priority_distribution(
    db: AsyncSession = Depends(get_db),
) -> Dict[str, int]:
    summary = await get_analytics_summary(db)
    return summary.by_priority


@router.get(
    "/damage-types",
    response_model=Dict[str, int],
    summary="Get Damage Classes Distribution",
)
async def get_damage_types_distribution(
    db: AsyncSession = Depends(get_db),
) -> Dict[str, int]:
    summary = await get_analytics_summary(db)
    return summary.by_class
