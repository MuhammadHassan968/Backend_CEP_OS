"""
Comprehensive Authentication & Authorization Test Suite:
- Database initialization via ensure_db_initialized() & demo user seeding
- Password hashing (never plaintext, never exposed in API responses)
- Registration, duplicate registration, invalid input, and OFFICIAL role prevention
- JSON login (/api/v1/auth/login) and OAuth2 form login (/api/v1/auth/token)
- GET /api/v1/auth/me with valid, missing, invalid, expired, and inactive-user tokens
- get_optional_user dependency behavior
- Role-based protection on PATCH /api/v1/tickets/{ticket_id}/status
- Public routes remain accessible without auth
"""
import asyncio
import io
import uuid
from datetime import timedelta
from unittest.mock import AsyncMock, patch
import httpx
from PIL import Image
from sqlalchemy import delete, func, select

from app.core.database import AsyncSessionLocal, close_db, ensure_db_initialized
from app.core.security import create_access_token, get_optional_user, verify_password
from app.core.seed import seed_demo_users
from app.main import app
from app.models.user import User, UserRole
from app.schemas.ticket import MLDetectionResponse


def _make_clean_jpg() -> bytes:
    img = Image.new("RGB", (320, 320), color=(110, 110, 110))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


async def run_auth_tests():
    print("=" * 70)
    print("STARTING JWT AUTHENTICATION & RBAC VERIFICATION SUITE")
    print("=" * 70)

    # 1. Test lazy DB initialization & demo user seeding
    print("\n[1/8] Testing ensure_db_initialized() and demo user seeding...")
    await ensure_db_initialized()

    async with AsyncSessionLocal() as db:
        official = (
            await db.execute(select(User).where(User.email == "official@rda.gov.pk"))
        ).scalar_one_or_none()
        citizen = (
            await db.execute(select(User).where(User.email == "citizen@example.com"))
        ).scalar_one_or_none()
        assert official is not None, "Demo OFFICIAL user was not seeded!"
        assert citizen is not None, "Demo CITIZEN user was not seeded!"
        assert official.role == UserRole.OFFICIAL.value
        assert official.department == "RDA Rawalpindi"
        assert citizen.role == UserRole.CITIZEN.value
        assert official.hashed_password != "Admin@123"
        assert citizen.hashed_password != "User@123"
        assert verify_password("Admin@123", official.hashed_password)
        assert verify_password("User@123", citizen.hashed_password)

        # Ensure seeding does not duplicate when users table is non-empty
        second_seed = await seed_demo_users(db)
        assert second_seed == 0, f"Expected 0 seeded when table non-empty, got {second_seed}"
        total_users = (await db.execute(select(func.count(User.id)))).scalar()
        print(f"  Verified demo users seeded & hashed (total users currently: {total_users}).")

    unique_suffix = uuid.uuid4().hex[:8]
    test_email = f"test.citizen.{unique_suffix}@example.com"
    inactive_email = f"inactive.{unique_suffix}@example.com"
    created_emails = [test_email, inactive_email]

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            # 2. Registration & Duplicate / Privilege Escalation Prevention
            print("\n[2/8] Testing POST /api/v1/auth/register...")
            reg_res = await client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Ali Raza",
                    "email": test_email,
                    "password": "StrongPass@123",
                    "department": "Public Reporter",
                },
            )
            assert reg_res.status_code == 201, f"Register failed: {reg_res.text}"
            reg_data = reg_res.json()
            assert reg_data["token_type"] == "bearer"
            assert reg_data["access_token"]
            assert reg_data["user"]["email"] == test_email
            assert reg_data["user"]["role"] == "CITIZEN"
            assert "hashed_password" not in reg_data["user"]
            assert "password" not in reg_data["user"]
            print(f"  Registered user {test_email} (role={reg_data['user']['role']}).")

            # Duplicate email registration -> 409
            dup_res = await client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Ali Duplicate",
                    "email": test_email.upper(),
                    "password": "StrongPass@123",
                },
            )
            assert dup_res.status_code == 409, f"Expected 409 duplicate, got {dup_res.status_code}: {dup_res.text}"
            print("  Duplicate email rejected with HTTP 409.")

            # Attempt to register as OFFICIAL -> 403
            esc_res = await client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Fake Official",
                    "email": f"fake.official.{unique_suffix}@example.com",
                    "password": "StrongPass@123",
                    "role": "OFFICIAL",
                },
            )
            assert esc_res.status_code == 403, f"Expected 403 for OFFICIAL registration, got {esc_res.status_code}"
            print("  OFFICIAL role registration blocked with HTTP 403.")

            # Invalid email/password validation -> 422
            bad_input = await client.post(
                "/api/v1/auth/register",
                json={"full_name": "A", "email": "not-an-email", "password": "123"},
            )
            assert bad_input.status_code == 422
            print("  Invalid registration input rejected with HTTP 422.")

            # 3. JSON Login (/api/v1/auth/login)
            print("\n[3/8] Testing POST /api/v1/auth/login (JSON)...")
            login_official = await client.post(
                "/api/v1/auth/login",
                json={"email": "official@rda.gov.pk", "password": "Admin@123"},
            )
            assert login_official.status_code == 200, f"Official login failed: {login_official.text}"
            off_data = login_official.json()
            assert off_data["token_type"] == "bearer"
            assert off_data["user"]["role"] == "OFFICIAL"
            assert off_data["user"]["department"] == "RDA Rawalpindi"
            assert "hashed_password" not in off_data["user"]
            official_token = off_data["access_token"]

            login_citizen = await client.post(
                "/api/v1/auth/login",
                json={"email": "citizen@example.com", "password": "User@123"},
            )
            assert login_citizen.status_code == 200, f"Citizen login failed: {login_citizen.text}"
            cit_data = login_citizen.json()
            assert cit_data["user"]["role"] == "CITIZEN"
            citizen_token = cit_data["access_token"]

            bad_login = await client.post(
                "/api/v1/auth/login",
                json={"email": "official@rda.gov.pk", "password": "WrongPassword"},
            )
            assert bad_login.status_code == 401
            print("  JSON login passed for OFFICIAL & CITIZEN; invalid credentials returned 401.")

            # 4. OAuth2 Form Login (/api/v1/auth/token)
            print("\n[4/8] Testing POST /api/v1/auth/token (OAuth2 form for Swagger)...")
            token_res = await client.post(
                "/api/v1/auth/token",
                data={"username": "official@rda.gov.pk", "password": "Admin@123"},
            )
            assert token_res.status_code == 200, f"OAuth2 token login failed: {token_res.text}"
            tok_data = token_res.json()
            assert tok_data["token_type"] == "bearer"
            assert tok_data["access_token"]
            assert tok_data["user"]["email"] == "official@rda.gov.pk"
            print("  OAuth2 form login passed.")

            # 5. GET /api/v1/auth/me + Invalid / Expired / Inactive tokens
            print("\n[5/8] Testing GET /api/v1/auth/me and token rejection cases...")
            me_ok = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {official_token}"},
            )
            assert me_ok.status_code == 200
            me_json = me_ok.json()
            assert me_json["email"] == "official@rda.gov.pk"
            assert "hashed_password" not in me_json

            me_missing = await client.get("/api/v1/auth/me")
            assert me_missing.status_code == 401

            me_invalid = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": "Bearer invalid.jwt.token"},
            )
            assert me_invalid.status_code == 401

            expired_token = create_access_token(
                data={"sub": str(official.id), "email": official.email, "role": official.role},
                expires_delta=timedelta(minutes=-5),
            )
            me_expired = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {expired_token}"},
            )
            assert me_expired.status_code == 401

            # Inactive user token test
            reg_inactive = await client.post(
                "/api/v1/auth/register",
                json={
                    "full_name": "Inactive User",
                    "email": inactive_email,
                    "password": "StrongPass@123",
                },
            )
            assert reg_inactive.status_code == 201
            inactive_token = reg_inactive.json()["access_token"]
            inactive_id = reg_inactive.json()["user"]["id"]

            async with AsyncSessionLocal() as db:
                db_user = (await db.execute(select(User).where(User.id == inactive_id))).scalar_one()
                db_user.is_active = False
                await db.commit()

            me_inactive = await client.get(
                "/api/v1/auth/me",
                headers={"Authorization": f"Bearer {inactive_token}"},
            )
            assert me_inactive.status_code == 401, f"Expected 401 for inactive user, got {me_inactive.status_code}"

            # Check get_optional_user directly
            async with AsyncSessionLocal() as db:
                assert await get_optional_user(token=None, db=db) is None
                assert await get_optional_user(token="bad.token", db=db) is None
                assert await get_optional_user(token=inactive_token, db=db) is None
                opt_user = await get_optional_user(token=citizen_token, db=db)
                assert opt_user is not None and opt_user.email == "citizen@example.com"
            print("  /auth/me and get_optional_user verified (missing, invalid, expired, inactive rejected).")

            # 6. Role-Based Access Control on PATCH /api/v1/tickets/{ticket_id}/status
            print("\n[6/8] Testing RBAC on PATCH /api/v1/tickets/{ticket_id}/status...")
            tickets_res = await client.get("/api/v1/tickets/")
            assert tickets_res.status_code == 200
            target_ticket = tickets_res.json()["items"][0]
            target_id = target_ticket["id"]
            original_status = target_ticket["status"]

            # Unauthenticated -> 401
            unauth_res = await client.patch(
                f"/api/v1/tickets/{target_id}/status",
                json={"status": "IN_PROGRESS"},
            )
            assert unauth_res.status_code == 401, f"Expected 401, got {unauth_res.status_code}"

            # Citizen -> 403
            cit_res = await client.patch(
                f"/api/v1/tickets/{target_id}/status",
                headers={"Authorization": f"Bearer {citizen_token}"},
                json={"status": "IN_PROGRESS"},
            )
            assert cit_res.status_code == 403, f"Expected 403 for citizen, got {cit_res.status_code}"

            # Official -> 200 (IN_PROGRESS)
            off_ip_res = await client.patch(
                f"/api/v1/tickets/{target_id}/status",
                headers={"Authorization": f"Bearer {official_token}"},
                json={"status": "IN_PROGRESS", "repair_notes": "Official crew assigned."},
            )
            assert off_ip_res.status_code == 200, f"Expected 200 for official, got {off_ip_res.text}"
            assert off_ip_res.json()["status"] == "IN_PROGRESS"

            # Official -> 200 (RESOLVED with mocked ML proof-of-repair)
            with patch("app.services.ml_client.ml_client.detect", new_callable=AsyncMock) as mock_detect:
                mock_detect.return_value = MLDetectionResponse(width=320, height=320, count=0, detections=[])
                off_res = await client.patch(
                    f"/api/v1/tickets/{target_id}/status",
                    headers={"Authorization": f"Bearer {official_token}"},
                    data={"status": "RESOLVED", "repair_notes": "Repaired and verified."},
                    files={"after_image": ("repaired.jpg", _make_clean_jpg(), "image/jpeg")},
                )
                assert off_res.status_code == 200, f"Expected 200 for official resolve, got {off_res.text}"
                assert off_res.json()["status"] == "RESOLVED"

            # Restore ticket's original status so demo data stays consistent
            await client.patch(
                f"/api/v1/tickets/{target_id}/status",
                headers={"Authorization": f"Bearer {official_token}"},
                json={"status": original_status},
            )
            print("  RBAC verified: unauthenticated=401, citizen=403, official=200.")

            # 7. Public routes still work without authentication
            print("\n[7/8] Testing public GET routes & POST /api/v1/reports/image...")
            assert (await client.get("/api/v1/tickets/")).status_code == 200
            assert (await client.get(f"/api/v1/tickets/{target_id}")).status_code == 200
            assert (await client.get(f"/api/v1/tickets/{target_id}/nearby-bundle")).status_code == 200
            assert (await client.get("/api/v1/analytics/summary")).status_code == 200
            with patch("app.services.ml_client.ml_client.detect_image", new_callable=AsyncMock) as mock_img:
                mock_img.return_value = MLDetectionResponse(width=320, height=320, count=0, detections=[])
                pub_rep = await client.post(
                    "/api/v1/reports/image",
                    files={"file": ("clean.jpg", _make_clean_jpg(), "image/jpeg")},
                    data={"latitude": "33.6000", "longitude": "73.0600"},
                )
                assert pub_rep.status_code == 200
                assert pub_rep.json()["damage_detected"] is False
            print("  All public routes verified accessible without auth.")

            # 8. OpenAPI security schema verification
            print("\n[8/8] Verifying OpenAPI schema includes /api/v1/auth/* and OAuth2...")
            openapi = (await client.get("/openapi.json")).json()
            paths = openapi["paths"]
            assert "/api/v1/auth/register" in paths
            assert "/api/v1/auth/login" in paths
            assert "/api/v1/auth/token" in paths
            assert "/api/v1/auth/me" in paths
            assert "OAuth2PasswordBearer" in openapi["components"]["securitySchemes"]
            print("  OpenAPI auth routes and OAuth2PasswordBearer scheme verified.")
    finally:
        # Clean up test-created users
        async with AsyncSessionLocal() as db:
            await db.execute(delete(User).where(User.email.in_(created_emails)))
            await db.commit()
        await close_db()

    print("\n" + "=" * 70)
    print("ALL JWT AUTHENTICATION & RBAC TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(run_auth_tests())
