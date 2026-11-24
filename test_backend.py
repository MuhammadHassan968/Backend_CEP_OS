"""
Comprehensive verification test for Smart Business Logic:
1. Database Models (DamageTicket & TicketReport)
2. Geospatial Deduplication (Haversine < 20m)
3. Priority Scoring & Severity assignment
4. Corridor Work-Order Bundling
5. AI Proof-of-Repair Verification
"""
import asyncio
import io
import math
import sys
import httpx
from PIL import Image, ImageDraw
from app.core.database import close_db, init_db
from app.main import app
from app.models.ticket import DamageTicket, TicketReport, TicketStatus, SeverityLevel, RoadTier
from app.services.ticket_service import TicketService, haversine_distance


def make_sample_image(draw_pothole: bool = False) -> bytes:
    img = Image.new("RGB", (640, 640), color=(110, 110, 110))
    if draw_pothole:
        draw = ImageDraw.Draw(img)
        draw.ellipse([200, 250, 420, 450], fill=(30, 25, 20), outline=(10, 10, 10))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


async def run_tests():
    print("=" * 65)
    print("STARTING SMART BUSINESS LOGIC VERIFICATION TESTS")
    print("=" * 65)

    await init_db()
    print("\n[1/5] Testing Priority Scoring & Severity Formula...")
    # Highway with 0.8 severity and 1 report
    # Score = (0.8 * 70) + 20 + 0 = 56 + 20 = 76.0 -> High (60 <= 76 <= 80)
    score1, sev1 = TicketService.calculate_priority_score(
        highest_detection_severity=0.8,
        road_tier="highway",
        report_count=1,
    )
    assert score1 == 76.0, f"Expected 76.0, got {score1}"
    assert sev1 == "High", f"Expected High, got {sev1}"
    print(f"  Highway (sev=0.8, reports=1): Score={score1}, Severity={sev1} (Verified)")

    # 2 additional reports (+10 confirmation bonus) -> Score = 76 + 10 = 86.0 -> Critical (>80)
    score2, sev2 = TicketService.calculate_priority_score(
        highest_detection_severity=0.8,
        road_tier="highway",
        report_count=3,
    )
    assert score2 == 86.0, f"Expected 86.0, got {score2}"
    assert sev2 == "Critical", f"Expected Critical, got {sev2}"
    print(f"  Highway (sev=0.8, reports=3): Score={score2}, Severity={sev2} (Verified)")

    # Residential with 0.2 severity and 1 report
    # Score = (0.2 * 70) + 0 + 0 = 14.0 -> Low (<35)
    score3, sev3 = TicketService.calculate_priority_score(
        highest_detection_severity=0.2,
        road_tier="residential",
        report_count=1,
    )
    assert score3 == 14.0, f"Expected 14.0, got {score3}"
    assert sev3 == "Low", f"Expected Low, got {sev3}"
    print(f"  Residential (sev=0.2, reports=1): Score={score3}, Severity={sev3} (Verified)")

    # Haversine distance test
    d = haversine_distance(37.774900, -122.419400, 37.774910, -122.419405)
    print(f"  Haversine test distance: {round(d, 2)} meters")
    assert d < 5.0, "Expected distance < 5 meters"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        print("\n[2/5] Testing Initial Report Submission & Ticket Creation...")
        img_bytes = make_sample_image(draw_pothole=False)

        res1 = await client.post(
            "/api/v1/reports/",
            files={"file": ("road1.jpg", img_bytes, "image/jpeg")},
            data={
                "latitude": "37.774900",
                "longitude": "-122.419400",
                "road_name": "Market Street",
                "road_tier": "main_road",
                "source_type": "CITIZEN",
                "reporter_name": "Citizen Alice",
            },
        )
        assert res1.status_code == 201, f"Failed: {res1.text}"
        ticket1 = res1.json()
        t1_id = ticket1["id"]
        t1_code = ticket1["ticket_code"]
        print(f"  Ticket Created: Code={t1_code}, ID={t1_id}, Class={ticket1['primary_class_code']}")
        print(f"  Report Count: {ticket1['report_count']}, Priority: {ticket1['priority_score']}, Reports: {len(ticket1['reports'])}")
        assert t1_code.startswith("RD-"), f"Expected code format RD-YYYY-XXXX, got {t1_code}"
        assert ticket1["report_count"] == 1
        assert len(ticket1["reports"]) == 1

        print("\n[3/5] Testing Geospatial Deduplication (<20m)...")
        # Submit duplicate report ~1.5 meters away
        res2 = await client.post(
            "/api/v1/reports/",
            files={"file": ("road2.jpg", img_bytes, "image/jpeg")},
            data={
                "latitude": "37.774910",
                "longitude": "-122.419405",
                "road_name": "Market Street Near 4th",
                "road_tier": "main_road",
                "source_type": "CCTV",
                "reporter_name": "Traffic Cam #12",
            },
        )
        assert res2.status_code == 201, f"Failed: {res2.text}"
        ticket2 = res2.json()
        print(f"  Duplicate Report Result: Reused Ticket ID={ticket2['id']}, Code={ticket2['ticket_code']}")
        print(f"  New Report Count: {ticket2['report_count']}, Updated Priority: {ticket2['priority_score']}")
        print(f"  Reports Attached: {len(ticket2['reports'])}")
        assert ticket2["id"] == t1_id, "Expected deduplication to reuse the same ticket ID!"
        assert ticket2["report_count"] == 2, "Expected report_count incremented to 2"
        assert len(ticket2["reports"]) == 2, "Expected 2 reports attached to ticket"
        assert ticket2["priority_score"] >= ticket1["priority_score"] + 5.0, "Expected priority increase of at least 5"

        print("\n[4/5] Testing Corridor Work-Order Bundling...")
        # Create a second PENDING ticket 150 meters away
        res3 = await client.post(
            "/api/v1/reports/",
            files={"file": ("road3.jpg", img_bytes, "image/jpeg")},
            data={
                "latitude": "37.776000",
                "longitude": "-122.419000",
                "road_name": "Mission Street",
                "road_tier": "main_road",
                "source_type": "CITIZEN",
            },
        )
        assert res3.status_code == 201
        t3_id = res3.json()["id"]
        assert t3_id != t1_id, "Second ticket > 20m should create a new ticket"

        # Query nearby bundle for ticket 1 within 1000m
        bundle_res = await client.get(f"/api/v1/tickets/{t1_id}/nearby-bundle?radius_meters=1000")
        assert bundle_res.status_code == 200, f"Bundle failed: {bundle_res.text}"
        bundle_data = bundle_res.json()
        print(f"  Bundle Found {bundle_data['bundle_count']} nearby work order(s) for Ticket {t1_id}")
        assert bundle_data["bundle_count"] >= 1, "Expected nearby bundle to include ticket 3"
        first_bundle = bundle_data["bundle_tickets"][0]
        print(f"  Bundled Ticket ID={first_bundle['ticket']['id']}, Distance={first_bundle['distance_meters']}m")
        assert first_bundle["ticket"]["id"] == t3_id

        print("\n[5/5] Testing AI Proof-of-Repair Verification...")
        # 5a. Submit after_image (clean surface without D40/D20)
        clean_after_img = make_sample_image(draw_pothole=False)
        repair_res = await client.post(
            f"/api/v1/tickets/{t1_id}/resolve",
            files={"after_image": ("after_repair_clean.jpg", clean_after_img, "image/jpeg")},
        )
        assert repair_res.status_code == 200, f"Resolve failed: {repair_res.text}"
        repair_data = repair_res.json()
        print(f"  Clean After Image Verification: Resolved={repair_data['resolved']}, Status={repair_data['status']}")
        print(f"  Message: {repair_data['message']}")
        assert repair_data["resolved"] is True
        assert repair_data["status"] == TicketStatus.RESOLVED.value

        # Verify DB reflects RESOLVED
        check_t1 = await client.get(f"/api/v1/tickets/{t1_id}")
        assert check_t1.json()["status"] == TicketStatus.RESOLVED.value
        assert check_t1.json()["after_image_url"] is not None

        # Clean up created tickets
        await client.delete(f"/api/v1/tickets/{t1_id}")
        await client.delete(f"/api/v1/tickets/{t3_id}")

    await close_db()
    print("\n" + "=" * 65)
    print("ALL SMART BUSINESS LOGIC TESTS PASSED SUCCESSFULLY!")
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(run_tests())
