"""
test_live_integration.py

Live end-to-end integration test for the Road Damage Detection backend
and the live external YOLO Computer Vision service.

Tests:
1. ML Health Check (GET https://d27aph0gu4g2ie.cloudfront.net/health)
2. First Image Report (POST /api/v1/reports/image with live YOLO detection)
3. Spatial Deduplication (POST /api/v1/reports/image at nearby coordinates within 20m)
4. API Verification (GET /api/v1/tickets and GET /api/v1/analytics/summary)
"""

import os
import subprocess
import sys
import time
from typing import Optional
import requests

# Base configuration
LOCAL_BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
ML_SERVICE_URL = "https://d27aph0gu4g2ie.cloudfront.net"
SAMPLE_DAMAGE_IMAGE_PATH = "test_damage_sample.jpg"
FALLBACK_IMAGE_URL = "https://images.unsplash.com/photo-1515162816999-a0c47dc192f7?w=640"


def print_banner():
    print("=" * 75)
    print("  ROAD DAMAGE DETECTION BACKEND - LIVE INTEGRATION TEST SUITE")
    print("=" * 75)
    print(f"  Local Backend URL : {LOCAL_BACKEND_URL}")
    print(f"  Live ML YOLO URL  : {ML_SERVICE_URL}")
    print("=" * 75 + "\n")


def ensure_sample_damage_image() -> bytes:
    """Ensure a valid road-damage image is available for testing."""
    if os.path.exists(SAMPLE_DAMAGE_IMAGE_PATH):
        with open(SAMPLE_DAMAGE_IMAGE_PATH, "rb") as f:
            return f.read()

    print("[SETUP] Downloading genuine road damage sample image...")
    try:
        r = requests.get(FALLBACK_IMAGE_URL, timeout=15)
        if r.status_code == 200 and len(r.content) > 1000:
            with open(SAMPLE_DAMAGE_IMAGE_PATH, "wb") as f:
                f.write(r.content)
            return r.content
    except Exception as exc:
        print(f"[WARN] Could not download sample image: {exc}. Generating synthetic fallback.")

    # Synthetic fallback with asphalt texture and distinct dark pothole
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (640, 480), color=(85, 90, 95))
    draw = ImageDraw.Draw(img)
    draw.ellipse([160, 180, 480, 380], fill=(20, 18, 15), outline=(10, 10, 10))
    import io
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    data = buf.getvalue()
    with open(SAMPLE_DAMAGE_IMAGE_PATH, "wb") as f:
        f.write(data)
    return data


def ensure_backend_running() -> Optional[subprocess.Popen]:
    """Check if the backend is already running; if not, spawn it in background."""
    try:
        r = requests.get(f"{LOCAL_BACKEND_URL}/health", timeout=2)
        if r.status_code == 200:
            print("[SETUP] Local backend server is already running.\n")
            return None
    except requests.exceptions.RequestException:
        pass

    print("[SETUP] Starting local backend server on 127.0.0.1:8000...")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Wait for server to come up
    for _ in range(30):
        time.sleep(1)
        try:
            r = requests.get(f"{LOCAL_BACKEND_URL}/health", timeout=2)
            if r.status_code == 200:
                print("[SETUP] Local backend server started successfully.\n")
                return proc
        except requests.exceptions.RequestException:
            pass

    print("[ERROR] Timed out waiting for backend server to start.")
    if proc.poll() is not None:
        stdout, stderr = proc.communicate()
        print(f"Stdout:\n{stdout}\nStderr:\n{stderr}")
    sys.exit(1)


def test_1_ml_health_check() -> bool:
    """Test 1: Verify the live CloudFront ML service is online."""
    print("--- Test 1: ML Detection Service Health Check ---")
    url = f"{ML_SERVICE_URL}/health"
    try:
        t0 = time.time()
        res = requests.get(url, timeout=15)
        duration = round((time.time() - t0) * 1000, 1)

        if res.status_code != 200:
            print(f"[FAIL] ML service returned HTTP {res.status_code}: {res.text}")
            return False

        payload = res.json()
        status_val = payload.get("status")
        model_loaded = payload.get("model_loaded")

        if status_val == "ok" and model_loaded is True:
            print(f"[PASS] ML service is ONLINE ({duration}ms) - status: '{status_val}', model_loaded: {model_loaded}")
            return True
        else:
            print(f"[FAIL] Unexpected ML health response payload: {payload}")
            return False
    except requests.exceptions.RequestException as exc:
        print(f"[FAIL] Could not connect to ML service at {url}: {exc}")
        return False


def test_2_first_image_report(image_bytes: bytes) -> Optional[dict]:
    """Test 2: Submit first road-damage image report at Murree Road."""
    print("\n--- Test 2: Submit First Road Damage Image Report ---")
    url = f"{LOCAL_BACKEND_URL}/api/v1/reports/image"

    files = {
        "file": ("road_murree_initial.jpg", image_bytes, "image/jpeg"),
    }
    data = {
        "latitude": 33.6007,
        "longitude": 73.0679,
        "road_name": "Murree Road",
        "road_tier": "main_road",
        "source_type": "CITIZEN",
        "reporter_name": "Field Inspector Zahid",
        "confidence": 0.15,
    }

    try:
        t0 = time.time()
        res = requests.post(url, files=files, data=data, timeout=45)
        duration = round((time.time() - t0) * 1000, 1)

        if res.status_code != 200:
            print(f"[FAIL] POST /reports/image returned HTTP {res.status_code}: {res.text}")
            return None

        body = res.json()
        damage_detected = body.get("damage_detected")
        ticket = body.get("ticket")

        if not damage_detected or not ticket:
            print(f"[FAIL] Expected damage_detected=True with created ticket, got: {body}")
            return None

        ticket_code = ticket.get("ticket_code")
        ticket_id = ticket.get("id")
        class_code = ticket.get("primary_class_code")
        class_name = ticket.get("primary_class_name")
        priority_score = ticket.get("priority_score")
        report_count = ticket.get("report_count")

        print(f"[PASS] Successfully submitted and created Ticket ({duration}ms):")
        print(f"       - Ticket Code : {ticket_code} (ID: {ticket_id})")
        print(f"       - Primary Class: {class_code} ({class_name})")
        print(f"       - Priority    : {priority_score}/100 ({ticket.get('severity_level')})")
        print(f"       - Location    : {ticket.get('latitude')}, {ticket.get('longitude')} ({ticket.get('road_name')})")
        print(f"       - Report Count: {report_count}")
        print(f"       - Detections  : {body.get('detection_count')} items detected by live YOLO")

        return ticket
    except requests.exceptions.RequestException as exc:
        print(f"[FAIL] Request failed during first image report: {exc}")
        return None


def test_3_spatial_deduplication(image_bytes: bytes, original_ticket: dict) -> bool:
    """Test 3: Submit duplicate report at nearby coordinates (~7m away) and verify deduplication."""
    print("\n--- Test 3: Geospatial Deduplication (Haversine < 20m) ---")
    url = f"{LOCAL_BACKEND_URL}/api/v1/reports/image"

    # Coordinates 33.60075, 73.06795 is approx ~7 meters from 33.6007, 73.0679
    files = {
        "file": ("road_murree_duplicate.jpg", image_bytes, "image/jpeg"),
    }
    data = {
        "latitude": 33.60075,
        "longitude": 73.06795,
        "road_name": "Murree Road (near Chandni Chowk)",
        "road_tier": "main_road",
        "source_type": "CCTV",
        "reporter_name": "Safe City RWP Cam #91",
        "confidence": 0.15,
    }

    try:
        t0 = time.time()
        res = requests.post(url, files=files, data=data, timeout=45)
        duration = round((time.time() - t0) * 1000, 1)

        if res.status_code != 200:
            print(f"[FAIL] POST /reports/image returned HTTP {res.status_code}: {res.text}")
            return False

        body = res.json()
        ticket = body.get("ticket")

        if not ticket:
            print(f"[FAIL] No ticket returned in response: {body}")
            return False

        returned_id = ticket.get("id")
        original_id = original_ticket.get("id")
        new_report_count = ticket.get("report_count")
        old_report_count = original_ticket.get("report_count", 1)

        # Verification checks
        if returned_id != original_id:
            print(f"[FAIL] Deduplication failed! Created new ticket ID {returned_id} instead of reusing {original_id}.")
            return False

        if new_report_count <= old_report_count:
            print(f"[FAIL] report_count was not incremented! Old: {old_report_count}, New: {new_report_count}")
            return False

        # Verify linked reports count by fetching the ticket directly
        get_res = requests.get(f"{LOCAL_BACKEND_URL}/api/v1/tickets/{original_id}", timeout=10)
        if get_res.status_code == 200:
            fetched_ticket = get_res.json()
            reports_list = fetched_ticket.get("reports", [])
            print(f"       - Linked Reports List: {len(reports_list)} report(s) attached to ticket.")
            if len(reports_list) < 2:
                print(f"[FAIL] Expected at least 2 linked reports, got {len(reports_list)}")
                return False

        print(f"[PASS] Geospatial deduplication SUCCESS ({duration}ms):")
        print(f"       - Reused Ticket ID  : {returned_id} ({ticket.get('ticket_code')})")
        print(f"       - Incremented Count : {old_report_count} -> {new_report_count}")
        print(f"       - Priority Score    : {ticket.get('priority_score')} (+5 confirmation bonus applied)")
        return True
    except requests.exceptions.RequestException as exc:
        print(f"[FAIL] Request failed during spatial deduplication test: {exc}")
        return False


def test_4_api_verification(original_ticket_id: int) -> bool:
    """Test 4: Verify GET /api/v1/tickets and GET /api/v1/analytics/summary."""
    print("\n--- Test 4: API Verification (Tickets & Analytics) ---")
    all_passed = True

    # 4a. Verify GET /api/v1/tickets
    tickets_url = f"{LOCAL_BACKEND_URL}/api/v1/tickets?sort_by=priority_score"
    try:
        t0 = time.time()
        res = requests.get(tickets_url, timeout=10)
        duration = round((time.time() - t0) * 1000, 1)

        if res.status_code == 200:
            data = res.json()
            items = data.get("items", [])
            total = data.get("total", 0)
            print(f"[PASS] GET /api/v1/tickets ({duration}ms) - Total tickets: {total}, Retrieved: {len(items)}")
        else:
            print(f"[FAIL] GET /api/v1/tickets returned HTTP {res.status_code}: {res.text}")
            all_passed = False
    except Exception as exc:
        print(f"[FAIL] GET /api/v1/tickets exception: {exc}")
        all_passed = False

    # 4b. Verify GET /api/v1/analytics/summary
    analytics_url = f"{LOCAL_BACKEND_URL}/api/v1/analytics/summary"
    try:
        t0 = time.time()
        res = requests.get(analytics_url, timeout=10)
        duration = round((time.time() - t0) * 1000, 1)

        if res.status_code == 200:
            data = res.json()
            total_tickets = data.get("total_tickets")
            by_status = data.get("by_status", {})
            by_class = data.get("by_class", {})
            by_severity = data.get("by_severity", {})
            top_critical = data.get("top_critical_tickets", [])

            print(f"[PASS] GET /api/v1/analytics/summary ({duration}ms):")
            print(f"       - Total Tickets: {total_tickets}")
            print(f"       - By Status    : {by_status}")
            print(f"       - By Class     : {by_class}")
            print(f"       - By Severity  : {by_severity}")
            print(f"       - Top Critical : {len(top_critical)} tickets with GPS coordinates")

            if total_tickets is None or not by_status or not by_class:
                print(f"[FAIL] Analytics summary structure is incomplete: {data}")
                all_passed = False
        else:
            print(f"[FAIL] GET /api/v1/analytics/summary returned HTTP {res.status_code}: {res.text}")
            all_passed = False
    except Exception as exc:
        print(f"[FAIL] GET /api/v1/analytics/summary exception: {exc}")
        all_passed = False

    # 4c. Clean up created test ticket to maintain repeatability
    print("\n--- Cleanup Test Ticket ---")
    try:
        del_res = requests.delete(f"{LOCAL_BACKEND_URL}/api/v1/tickets/{original_ticket_id}", timeout=10)
        if del_res.status_code == 200:
            print(f"[INFO] Cleaned up temporary test ticket ID {original_ticket_id}.")
        else:
            print(f"[WARN] Cleanup returned HTTP {del_res.status_code}: {del_res.text}")
    except Exception as exc:
        print(f"[WARN] Failed to delete test ticket: {exc}")

    return all_passed


def main():
    print_banner()

    # Step 1: Ensure image is ready
    image_bytes = ensure_sample_damage_image()

    # Step 2: Ensure backend server is running
    server_process = ensure_backend_running()

    overall_success = True
    created_ticket = None

    try:
        # Test 1: ML Health Check
        test1_ok = test_1_ml_health_check()
        if not test1_ok:
            overall_success = False
            print("\n[ABORT] Live ML service is offline. Halting further tests.")
            return

        # Test 2: First Image Report
        created_ticket = test_2_first_image_report(image_bytes)
        if not created_ticket:
            overall_success = False
            print("\n[ABORT] First image report failed. Halting further tests.")
            return

        # Test 3: Spatial Deduplication
        test3_ok = test_3_spatial_deduplication(image_bytes, created_ticket)
        if not test3_ok:
            overall_success = False

        # Test 4: API Verification & Cleanup
        test4_ok = test_4_api_verification(created_ticket["id"])
        if not test4_ok:
            overall_success = False

    finally:
        # Shutdown server process if started by this script
        if server_process:
            print("\n[SHUTDOWN] Stopping spawned backend server...")
            server_process.terminate()
            try:
                server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_process.kill()

    print("\n" + "=" * 75)
    if overall_success:
        print("  >>> ALL LIVE INTEGRATION TESTS PASSED SUCCESSFULLY! <<<")
    else:
        print("  >>> ONE OR MORE TESTS FAILED. CHECK LOGS ABOVE. <<<")
    print("=" * 75)

    sys.exit(0 if overall_success else 1)


if __name__ == "__main__":
    main()
