import datetime
import logging
import os
from pathlib import Path
from PIL import Image, ImageDraw
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.core.config import settings
from app.core.database import AsyncSessionLocal
from app.models.ticket import (
    DamageTicket,
    RoadTier,
    SeverityLevel,
    SourceType,
    TicketReport,
    TicketStatus,
)

logger = logging.getLogger(__name__)


def create_demo_placeholder_image(filename: str, label: str = "Demo Road Surface") -> str:
    """Create a placeholder image in the uploads directory for demo data."""
    try:
        target_path = settings.upload_path / filename
        if not target_path.exists():
            img = Image.new("RGB", (640, 480), color=(90, 95, 100))
            draw = ImageDraw.Draw(img)
            # Draw road asphalt texture & line
            draw.line([(0, 240), (640, 240)], fill=(220, 220, 200), width=3)
            draw.text((20, 20), f"Demo Sample: {label}", fill=(255, 255, 255))
            img.save(target_path, format="JPEG", quality=85)
    except Exception as exc:
        logger.warning(f"Could not persist demo placeholder image '{filename}': {exc}")
    return f"/uploads/{filename}"


DEMO_TICKETS = [
    {
        "ticket_code": "RD-2026-0001",
        "primary_class_code": "D40",
        "primary_class_name": "Pothole",
        "severity_level": SeverityLevel.HIGH.value,
        "priority_score": 78.5,
        "latitude": 33.6025,
        "longitude": 73.0658,
        "road_name": "Murree Road (near Chandni Chowk), Rawalpindi",
        "road_tier": RoadTier.MAIN_ROAD.value,
        "status": TicketStatus.PENDING.value,
        "report_count": 2,
        "image_file": "demo_murree_road_d40.jpg",
        "description": "Severe pothole on busy commercial artery causing severe vehicle deceleration.",
        "detections_json": [
            {
                "class_id": 3,
                "code": "D40",
                "class_name": "Pothole",
                "confidence": 0.89,
                "bbox": [150.0, 280.0, 420.0, 510.0],
                "bbox_area": 62100.0,
                "relative_area": 0.067,
                "severity_score": 0.82,
                "severity_level": "High",
                "severity_hex": "#FF6B00",
                "severity_bgr": [0, 107, 255],
            }
        ],
        "reports": [
            {"source_type": SourceType.CITIZEN.value, "reporter_name": "Zahid Khan (Motorist)"},
            {"source_type": SourceType.CCTV.value, "reporter_name": "Safe City RWP Cam #44"},
        ],
    },
    {
        "ticket_code": "RD-2026-0002",
        "primary_class_code": "D40",
        "primary_class_name": "Pothole",
        "severity_level": SeverityLevel.CRITICAL.value,
        "priority_score": 88.5,
        "latitude": 33.6844,
        "longitude": 73.0479,
        "road_name": "Srinagar (Kashmir) Highway (near G-9 Exit), Islamabad",
        "road_tier": RoadTier.HIGHWAY.value,
        "status": TicketStatus.IN_PROGRESS.value,
        "report_count": 3,
        "image_file": "demo_kashmir_highway_d40.jpg",
        "description": "High-speed highway pothole on fast lane; urgent safety hazard.",
        "detections_json": [
            {
                "class_id": 3,
                "code": "D40",
                "class_name": "Pothole",
                "confidence": 0.94,
                "bbox": [210.0, 310.0, 550.0, 580.0],
                "bbox_area": 91800.0,
                "relative_area": 0.099,
                "severity_score": 0.88,
                "severity_level": "Critical",
                "severity_hex": "#FF0000",
                "severity_bgr": [0, 0, 255],
            }
        ],
        "reports": [
            {"source_type": SourceType.CCTV.value, "reporter_name": "Islamabad Traffic Police Cam #12"},
            {"source_type": SourceType.CITIZEN.value, "reporter_name": "Usman Malik"},
            {"source_type": SourceType.CITIZEN.value, "reporter_name": "Farhan Abbasi"},
        ],
    },
    {
        "ticket_code": "RD-2026-0003",
        "primary_class_code": "D20",
        "primary_class_name": "Alligator Crack",
        "severity_level": SeverityLevel.HIGH.value,
        "priority_score": 72.0,
        "latitude": 33.6428,
        "longitude": 73.0531,
        "road_name": "IJP Road (Karnal Sher Khan Shaheed Road), Rawalpindi Border",
        "road_tier": RoadTier.MAIN_ROAD.value,
        "status": TicketStatus.PENDING.value,
        "report_count": 1,
        "image_file": "demo_ijp_road_d20.jpg",
        "description": "Heavy fatigue cracking indicating sub-base structural failure due to loaded trucks.",
        "detections_json": [
            {
                "class_id": 2,
                "code": "D20",
                "class_name": "Alligator Crack",
                "confidence": 0.84,
                "bbox": [180.0, 350.0, 490.0, 590.0],
                "bbox_area": 74400.0,
                "relative_area": 0.081,
                "severity_score": 0.74,
                "severity_level": "High",
                "severity_hex": "#FF6B00",
                "severity_bgr": [0, 107, 255],
            }
        ],
        "reports": [
            {"source_type": SourceType.CITIZEN.value, "reporter_name": "CDA Field Inspector Bilal"},
        ],
    },
    {
        "ticket_code": "RD-2026-0004",
        "primary_class_code": "D00",
        "primary_class_name": "Longitudinal Crack",
        "severity_level": SeverityLevel.MEDIUM.value,
        "priority_score": 45.0,
        "latitude": 33.5972,
        "longitude": 73.0543,
        "road_name": "Bank Road, Saddar, Rawalpindi",
        "road_tier": RoadTier.MAIN_ROAD.value,
        "status": TicketStatus.RESOLVED.value,
        "report_count": 1,
        "image_file": "demo_saddar_d00.jpg",
        "after_image_file": "demo_saddar_d00_repaired.jpg",
        "description": "Longitudinal cracking along vehicle wheel path; successfully patched.",
        "detections_json": [
            {
                "class_id": 0,
                "code": "D00",
                "class_name": "Longitudinal Crack",
                "confidence": 0.78,
                "bbox": [120.0, 220.0, 190.0, 580.0],
                "bbox_area": 25200.0,
                "relative_area": 0.027,
                "severity_score": 0.50,
                "severity_level": "Medium",
                "severity_hex": "#FFD700",
                "severity_bgr": [0, 215, 255],
            }
        ],
        "reports": [
            {"source_type": SourceType.CITIZEN.value, "reporter_name": "Saddar Traders Union"},
        ],
    },
    {
        "ticket_code": "RD-2026-0005",
        "primary_class_code": "D10",
        "primary_class_name": "Equal Interval Longitudinal Crack",
        "severity_level": SeverityLevel.LOW.value,
        "priority_score": 28.0,
        "latitude": 33.6361,
        "longitude": 73.0722,
        "road_name": "Commercial Market Road, Satellite Town, Rawalpindi",
        "road_tier": RoadTier.RESIDENTIAL.value,
        "status": TicketStatus.PENDING.value,
        "report_count": 1,
        "image_file": "demo_satellite_town_d10.jpg",
        "description": "Hairline equal interval cracking in residential sector.",
        "detections_json": [
            {
                "class_id": 1,
                "code": "D10",
                "class_name": "Equal Interval Longitudinal Crack",
                "confidence": 0.72,
                "bbox": [140.0, 280.0, 220.0, 520.0],
                "bbox_area": 19200.0,
                "relative_area": 0.021,
                "severity_score": 0.30,
                "severity_level": "Low",
                "severity_hex": "#00FF00",
                "severity_bgr": [0, 255, 0],
            }
        ],
        "reports": [
            {"source_type": SourceType.CITIZEN.value, "reporter_name": "Dr. Hamza Tariq"},
        ],
    },
    {
        "ticket_code": "RD-2026-0006",
        "primary_class_code": "D40",
        "primary_class_name": "Pothole",
        "severity_level": SeverityLevel.CRITICAL.value,
        "priority_score": 84.0,
        "latitude": 33.6215,
        "longitude": 73.0684,
        "road_name": "6th Road Flyover Junction, Murree Road, Rawalpindi",
        "road_tier": RoadTier.MAIN_ROAD.value,
        "status": TicketStatus.NEEDS_REVIEW.value,
        "report_count": 2,
        "image_file": "demo_6th_road_d40.jpg",
        "after_image_file": "demo_6th_road_d40_attempt.jpg",
        "description": "Pothole near flyover ramp; partial patch failed quality verification.",
        "detections_json": [
            {
                "class_id": 3,
                "code": "D40",
                "class_name": "Pothole",
                "confidence": 0.91,
                "bbox": [160.0, 310.0, 480.0, 570.0],
                "bbox_area": 83200.0,
                "relative_area": 0.090,
                "severity_score": 0.85,
                "severity_level": "Critical",
                "severity_hex": "#FF0000",
                "severity_bgr": [0, 0, 255],
            }
        ],
        "reports": [
            {"source_type": SourceType.CCTV.value, "reporter_name": "Metro Bus Surveillance"},
            {"source_type": SourceType.CITIZEN.value, "reporter_name": "Amir Mehmood"},
        ],
    },
]


async def seed_demo_data(db: AsyncSession, force: bool = False) -> int:
    """
    Seed database with 6 realistic damage tickets across Rawalpindi & Islamabad.
    Prevents duplicate seeding unless force=True.
    """
    count_stmt = select(func.count(DamageTicket.id))
    existing_count = (await db.execute(count_stmt)).scalar() or 0

    if existing_count > 0 and not force:
        logger.info(f"Database already contains {existing_count} tickets. Skipping demo seeding.")
        return 0

    logger.info("Seeding realistic Rawalpindi / Islamabad damage tickets...")
    inserted = 0

    for item in DEMO_TICKETS:
        # Check if ticket_code already exists
        code_check = select(DamageTicket.id).where(DamageTicket.ticket_code == item["ticket_code"])
        if (await db.execute(code_check)).scalar() is not None:
            continue

        before_url = create_demo_placeholder_image(item["image_file"], item["primary_class_name"])
        after_url = None
        if "after_image_file" in item:
            after_url = create_demo_placeholder_image(item["after_image_file"], f"{item['primary_class_name']} Repaired")

        ticket = DamageTicket(
            ticket_code=item["ticket_code"],
            primary_class_code=item["primary_class_code"],
            primary_class_name=item["primary_class_name"],
            severity_level=item["severity_level"],
            priority_score=item["priority_score"],
            latitude=item["latitude"],
            longitude=item["longitude"],
            road_name=item["road_name"],
            road_tier=item["road_tier"],
            status=item["status"],
            report_count=item["report_count"],
            before_image_url=before_url,
            after_image_url=after_url,
            detections_json=item["detections_json"],
            title=f"{item['primary_class_name']} on {item['road_name'][:45]}",
            description=item["description"],
            address=item["road_name"],
            image_path=f"uploads/{item['image_file']}",
            image_filename=item["image_file"],
        )
        db.add(ticket)
        await db.flush()

        for rep_info in item["reports"]:
            rep = TicketReport(
                ticket_id=ticket.id,
                source_type=rep_info["source_type"],
                image_url=before_url,
                reporter_name=rep_info["reporter_name"],
            )
            db.add(rep)

        inserted += 1

    await db.commit()
    logger.info(f"Demo seeding finished: inserted {inserted} sample tickets.")
    return inserted


async def seed_demo_users(db: AsyncSession) -> int:
    """
    Seed demo accounts (OFFICIAL & CITIZEN) only when the users table is empty.
    Always stores bcrypt-hashed passwords.
    """
    from app.core.security import hash_password
    from app.models.user import User, UserRole

    count_stmt = select(func.count(User.id))
    existing_count = (await db.execute(count_stmt)).scalar() or 0
    if existing_count > 0:
        logger.info(f"Users table already contains {existing_count} user(s). Skipping demo user seeding.")
        return 0

    demo_users = [
        User(
            full_name="RDA Rawalpindi Official",
            email="official@rda.gov.pk",
            hashed_password=hash_password("Admin@123"),
            role=UserRole.OFFICIAL.value,
            department="RDA Rawalpindi",
            is_active=True,
        ),
        User(
            full_name="Demo Citizen",
            email="citizen@example.com",
            hashed_password=hash_password("User@123"),
            role=UserRole.CITIZEN.value,
            department=None,
            is_active=True,
        ),
    ]
    db.add_all(demo_users)
    await db.commit()
    logger.info("Seeded 2 demo user accounts (official@rda.gov.pk, citizen@example.com).")
    return len(demo_users)
