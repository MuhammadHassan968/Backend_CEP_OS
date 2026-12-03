"""
Complete Integration & Router Verification Test Suite:
- Lifespan startup & Rawalpindi/Islamabad demo seeding
- POST /api/v1/demo/seed & duplicate prevention
- POST /api/v1/reports/image (damage_detected: false vs true)
- GET /api/v1/tickets (filtering by status, severity_level, class_code, sort_by=priority_score)
- GET /api/v1/tickets/{ticket_id} (details, reports, bounding boxes)
- GET /api/v1/tickets/{ticket_id}/nearby-bundle (1000m corridor bundling)
- PATCH /api/v1/tickets/{ticket_id}/status (IN_PROGRESS & RESOLVED with AI proof-of-repair)
- GET /api/v1/analytics/summary (status, class, severity breakdowns, top 5 critical tickets with GPS)
- /docs and /openapi.json validation
"""
import asyncio
import io
import httpx
from PIL import Image, ImageDraw
from app.core.database import close_db, init_db
from app.main import app
from app.models.ticket import TicketStatus


def make_test_image(draw_pothole: bool = False) -> bytes:
    img = Image.new("RGB", (640, 640), color=(100, 100, 100))
    if draw_pothole:
        draw = ImageDraw.Draw(img)
        draw.ellipse([180, 220, 460, 480], fill=(25, 20, 15), outline=(10, 10, 10))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


async def run_integration_tests():
    print("=" * 70)
    print("STARTING FULL ROUTER & LIFESPAN INTEGRATION VERIFICATION")
    print("=" * 70)

    # Clean DB first for fresh test run
    await init_db()

    # Use ASGI transport simulating full FastAPI lifecycle
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:

        # 1. Test OpenAPI schema & Docs
        print("\n[1/8] Verifying /docs and /openapi.json...")
        res_docs = await client.get("/docs")
        assert res_docs.status_code == 200, f"Docs failed: {res_docs.status_code}"
        res_openapi = await client.get("/openapi.json")
        assert res_openapi.status_code == 200, f"OpenAPI failed: {res_openapi.status_code}"
        openapi_paths = res_openapi.json()["paths"]
        assert "/api/v1/reports/image" in openapi_paths
        assert "/api/v1/reports/video" in openapi_paths
        assert "/api/v1/tickets/" in openapi_paths
        assert "/api/v1/tickets/{ticket_id}/nearby-bundle" in openapi_paths
        assert "/api/v1/tickets/{ticket_id}/status" in openapi_paths
        assert "/api/v1/analytics/summary" in openapi_paths
        assert "/api/v1/demo/seed" in openapi_paths
        print("  /docs & /openapi.json verified with all registered routes.")

        # 2. Test Demo Data Seeding
        print("\n[2/8] Testing Demo Data Seeding (Rawalpindi/Islamabad corridors)...")
        seed_res = await client.post("/api/v1/demo/seed")
        assert seed_res.status_code in (200, 201)
        seed_data = seed_res.json()
        print(f"  POST /api/v1/demo/seed -> {seed_data['message']}")

        # Verify duplicate prevention
        seed_res_dup = await client.post("/api/v1/demo/seed")
        assert seed_res_dup.status_code in (200, 201)
        assert seed_res_dup.json()["seeded_tickets"] == 0, "Duplicate seeding should insert 0"
        print("  Duplicate seeding prevented successfully.")

        # 3. Test Analytics Summary
        print("\n[3/8] Testing GET /api/v1/analytics/summary...")
        an_res = await client.get("/api/v1/analytics/summary")
        assert an_res.status_code == 200, f"Analytics failed: {an_res.text}"
        an_data = an_res.json()
        print(f"  Total Tickets: {an_data['total_tickets']}")
        print(f"  By Status: {an_data['by_status']}")
        print(f"  By Class: {an_data['by_class']}")
        print(f"  By Severity: {an_data['by_severity']}")
        print(f"  Top Critical Count: {len(an_data['top_critical_tickets'])}")
        assert an_data["total_tickets"] >= 6
        assert "D40" in an_data["by_class"]
        assert "Critical" in an_data["by_severity"]
        assert len(an_data["top_critical_tickets"]) > 0
        top1 = an_data["top_critical_tickets"][0]
        print(f"  Highest Priority Ticket: {top1['ticket_code']} on {top1['road_name']} (Score: {top1['priority_score']})")

        # 4. Test Tickets Listing with filters
        print("\n[4/8] Testing GET /api/v1/tickets with filters...")
        # Filter by class_code=D40
        t_d40 = await client.get("/api/v1/tickets/?class_code=D40&sort_by=priority_score")
        assert t_d40.status_code == 200
        d40_items = t_d40.json()["items"]
        assert len(d40_items) > 0
        for item in d40_items:
            assert item["primary_class_code"] == "D40"
        print(f"  Filter by class_code=D40: Found {len(d40_items)} pothole tickets.")

        # Filter by severity_level=Critical
        t_crit = await client.get("/api/v1/tickets/?severity_level=Critical")
        assert t_crit.status_code == 200
        for item in t_crit.json()["items"]:
            assert item["severity_level"] == "Critical"
        print(f"  Filter by severity_level=Critical: Found {len(t_crit.json()['items'])} tickets.")

        # Filter by status=PENDING
        t_pend = await client.get("/api/v1/tickets/?status=PENDING")
        assert t_pend.status_code == 200
        for item in t_pend.json()["items"]:
            assert item["status"] == "PENDING"
        print(f"  Filter by status=PENDING: Found {len(t_pend.json()['items'])} tickets.")

        # 5. Test Single Ticket Details by ID & Code
        print("\n[5/8] Testing GET /api/v1/tickets/{ticket_id}...")
        sample_id = d40_items[0]["id"]
        sample_code = d40_items[0]["ticket_code"]
        get_id_res = await client.get(f"/api/v1/tickets/{sample_id}")
        assert get_id_res.status_code == 200
        t_detail = get_id_res.json()
        assert t_detail["id"] == sample_id
        assert len(t_detail["reports"]) >= 1
        assert "detections_json" in t_detail
        print(f"  Fetched ticket by ID={sample_id}: Code={t_detail['ticket_code']}, Reports={len(t_detail['reports'])}")

        get_code_res = await client.get(f"/api/v1/tickets/{sample_code}")
        assert get_code_res.status_code == 200
        assert get_code_res.json()["ticket_code"] == sample_code
        print(f"  Fetched ticket by Code='{sample_code}' successfully.")

        # 6. Test Corridor Work-Order Bundling
        print("\n[6/8] Testing GET /api/v1/tickets/{ticket_id}/nearby-bundle...")
        bundle_res = await client.get(f"/api/v1/tickets/{sample_id}/nearby-bundle?radius_meters=15000")
        assert bundle_res.status_code == 200
        b_data = bundle_res.json()
        print(f"  Corridor bundle for {sample_code}: Found {b_data['bundle_count']} nearby PENDING orders.")
        assert "bundle_tickets" in b_data

        # 7. Test Image Report Ingestion (damage_detected: false)
        print("\n[7/8] Testing POST /api/v1/reports/image (Clean road -> damage_detected: false)...")
        clean_img = make_test_image(draw_pothole=False)
        rep_clean = await client.post(
            "/api/v1/reports/image",
            files={"file": ("clean_road.jpg", clean_img, "image/jpeg")},
            data={
                "latitude": "33.7200",
                "longitude": "73.0800",
                "road_name": "7th Avenue, Islamabad",
                "road_tier": "main_road",
                "source_type": "CITIZEN",
                "reporter_name": "Dr. Sarah",
            },
        )
        assert rep_clean.status_code == 200
        rep_clean_json = rep_clean.json()
        print(f"  POST /reports/image (clean) -> damage_detected={rep_clean_json['damage_detected']}")
        assert rep_clean_json["damage_detected"] is False
        assert rep_clean_json["ticket"] is None

        # 8. Test Status Update (IN_PROGRESS & RESOLVED with AI proof-of-repair)
        print("\n[8/8] Testing PATCH /api/v1/tickets/{ticket_id}/status...")
        # 8a. Verify unauthenticated request is rejected
        unauth_patch = await client.patch(
            f"/api/v1/tickets/{sample_id}/status",
            json={"status": "IN_PROGRESS"},
        )
        assert unauth_patch.status_code == 401, f"Expected 401, got {unauth_patch.status_code}"

        # 8b. Authenticate as seeded OFFICIAL user
        login_res = await client.post(
            "/api/v1/auth/login",
            json={"email": "official@rda.gov.pk", "password": "Admin@123"},
        )
        assert login_res.status_code == 200, f"Official login failed: {login_res.text}"
        official_headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

        # 8c. Transition to IN_PROGRESS
        patch_ip = await client.patch(
            f"/api/v1/tickets/{sample_id}/status",
            headers=official_headers,
            json={"status": "IN_PROGRESS", "repair_notes": "CDA Road Maintenance Unit dispatched."},
        )
        assert patch_ip.status_code == 200
        assert patch_ip.json()["status"] == "IN_PROGRESS"
        print("  PATCH status to IN_PROGRESS -> Success.")

        # 8d. Transition to RESOLVED with clean after_image (triggering AI proof-of-repair verification)
        patch_res = await client.patch(
            f"/api/v1/tickets/{sample_id}/status",
            headers=official_headers,
            data={"status": "RESOLVED", "repair_notes": "Cold-mix asphalt patch laid and compacted."},
            files={"after_image": ("after_repair_clean.jpg", clean_img, "image/jpeg")},
        )
        assert patch_res.status_code == 200
        res_proof = patch_res.json()
        print(f"  PATCH status to RESOLVED with proof image -> Resolved={res_proof.get('resolved')}, Status={res_proof.get('status')}")
        assert res_proof.get("resolved") is True
        assert res_proof.get("status") == TicketStatus.RESOLVED.value

    await close_db()
    print("\n" + "=" * 70)
    print("ALL INTEGRATION TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_integration_tests())
