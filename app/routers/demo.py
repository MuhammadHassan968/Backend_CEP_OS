from typing import Any, Dict
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.database import get_db
from app.core.seed import seed_demo_data

router = APIRouter(prefix="/demo", tags=["Demo & Seeding"])


@router.post(
    "/seed",
    status_code=status.HTTP_201_CREATED,
    summary="Seed Realistic Demo Road Damage Tickets",
    description=(
        "Populates the database with 6 realistic damage tickets across Rawalpindi & Islamabad "
        "(Murree Road, Kashmir Highway, IJP Road, Saddar, Satellite Town, 6th Road). "
        "Includes authentic GPS coordinates, damage classes (D00, D10, D20, D40), bounding boxes, "
        "and linked citizen/CCTV reports."
    ),
)
async def seed_database(
    force: bool = Query(False, description="Force re-seed even if tickets already exist"),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    count = await seed_demo_data(db, force=force)
    return {
        "success": True,
        "message": f"Successfully seeded {count} demo damage tickets across Rawalpindi & Islamabad corridors.",
        "seeded_tickets": count,
    }
