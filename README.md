# 🛣️ AI-Powered Road Damage Detection & Repair Prioritization System Backend

An asynchronous, production-ready, Vercel-deployable backend service built with **Python 3.10+**, **FastAPI**, **SQLAlchemy 2.0 (Async)**, **PostgreSQL (`asyncpg`)**, **SQLite (`aiosqlite`)**, **Pydantic v2**, and **HTTPX**.

This system automates municipal and highway road condition monitoring. It ingests inspection imagery and video feeds, analyzes road distress using an external **YOLO deep learning inference engine**, applies **geospatial deduplication within 20 meters**, computes a multi-factor **repair priority score (0–100)**, bundles maintenance work-orders across road corridors, and verifies repair authenticity using **AI Proof-of-Repair validation**. Ready for one-click deployment on **Vercel Serverless** with Neon/Supabase PostgreSQL or local SQLite development.

---

## 📑 Table of Contents

1. [System Overview & Architecture](#-system-overview--architecture)
2. [End-to-End System Workflow](#-end-to-end-system-workflow)
3. [Deep Learning YOLO Model & Taxonomy](#-deep-learning-yolo-model--taxonomy)
4. [Smart Business Logic & Mathematical Formulas](#-smart-business-logic--mathematical-formulas)
   - [Geospatial Deduplication (Haversine Formula)](#1-geospatial-deduplication-haversine-formula)
   - [Priority Scoring & Road Tier Weighting](#2-priority-scoring--road-tier-weighting)
   - [Corridor Work-Order Bundling](#3-corridor-work-order-bundling)
   - [AI Proof-of-Repair Verification](#4-ai-proof-of-repair-verification)
5. [Database Schema & Entity Relationships](#-database-schema--entity-relationships)
6. [Realistic Demo Seeding (Rawalpindi / Islamabad)](#-realistic-demo-seeding-rawalpindi--islamabad)
7. [Project Directory Structure](#-project-directory-structure)
8. [Installation & Setup Instructions](#-installation--setup-instructions)
9. [Configuration & Environment Variables](#-configuration--environment-variables)
10. [API Reference & Example Requests](#-api-reference--example-requests)
    - [Reports & ML Detection](#reports--ml-detection)
    - [Tickets & Maintenance Workflow](#tickets--maintenance-workflow)
    - [Analytics & Municipal Insights](#analytics--municipal-insights)
    - [Demo Seeding](#demo-seeding)
11. [Testing & Verification Suites](#-testing--verification-suites)
12. [Production Deployment Recommendations](#-production-deployment-recommendations)

---

## 🏗️ System Overview & Architecture

The architecture decouples the FastAPI web server from the asynchronous database engine and the external computer vision microservice. This guarantees non-blocking I/O throughout the detection and report submission pipeline.

```mermaid
flowchart TD
    subgraph Clients["Clients & Edge Devices"]
        CitizenApp["📱 Citizen Mobile App"]
        CCTV["📹 Smart CCTV / Dashcam"]
        MunicipalWeb["💻 Public Works Dashboard"]
    end

    subgraph Backend["FastAPI Asynchronous Backend (:8000)"]
        RouterReports["/api/v1/reports/*"]
        RouterTickets["/api/v1/tickets/*"]
        RouterAnalytics["/api/v1/analytics/*"]
        RouterDemo["/api/v1/demo/*"]

        subgraph CoreServices["Smart Business Logic Engine"]
            GeoDedup["Geospatial Deduplication (Haversine <= 20m)"]
            PriorityEngine["Priority Scoring (0-100) & Severity Classifier"]
            BundlingEngine["Corridor Bundling Engine (Radius <= 1000m)"]
            ProofVerification["AI Proof-of-Repair Verifier (Residual D40/D20)"]
        end

        LocalStorage["Local Persistent Storage (uploads/)"]
    end

    subgraph Database["Relational Storage (SQLite + aiosqlite)"]
        DamageTicketsTable[("damage_tickets Table")]
        TicketReportsTable[("ticket_reports Table (Cascading FK)")]
    end

    subgraph ExternalML["External CloudFront Inference Service"]
        YOLOImageAPI["POST /detect (Synchronous YOLO Inference)"]
        YOLOVideoAPI["POST /detect/video (Multi-frame Tracking)"]
    end

    CitizenApp -->|Image Upload| RouterReports
    CCTV -->|Video / Stream Upload| RouterReports
    MunicipalWeb -->|CRUD & Analytics| RouterTickets
    MunicipalWeb -->|Dashboard Metrics| RouterAnalytics

    RouterReports --> LocalStorage
    RouterReports --> ExternalML
    ExternalML --> CoreServices
    CoreServices --> Database
    RouterTickets --> CoreServices
    RouterAnalytics --> Database
```

---

## 🔄 End-to-End System Workflow

The sequence below illustrates how an inspection report is processed from initial citizen submission to automated ticketing, deduplication, and final proof-of-repair validation.

```mermaid
sequenceDiagram
    autonumber
    actor Citizen as Citizen / Inspector
    participant API as FastAPI Backend (/reports/image)
    participant ML as YOLO CloudFront API (/detect)
    participant Geo as Deduplication Service
    participant DB as SQLite (aiosqlite)
    actor Crew as Public Works Maintenance Crew

    Citizen->>API: Upload road image + GPS coordinates + Road Tier
    API->>API: Validate MIME type, file size & save to uploads/
    API->>ML: POST /detect (Image bytes, confidence=0.25)
    ML-->>API: 200 OK (Detections, Bounding boxes, Severity scores)

    alt No Damage Detected (count == 0)
        API-->>Citizen: 200 OK {"damage_detected": false}
    else Damage Detected (count > 0)
        API->>Geo: Check active tickets within 20m with same class_code
        alt Duplicate Found within 20m
            Geo->>DB: Increment report_count, append TicketReport
            Geo->>Geo: Recalculate priority (+5 confirmation bonus)
            Geo-->>API: Reused Ticket
        else New Incident
            Geo->>DB: Insert new DamageTicket (RD-YYYY-XXXX) & initial TicketReport
            Geo-->>API: Created Ticket
        end
        API-->>Citizen: 200 OK (Ticket details, detections, priority score)
    end

    Note over Crew, API: Repair Lifecycle & AI Proof-of-Repair
    Crew->>API: PATCH /tickets/{id}/status (status=RESOLVED + after_image)
    API->>ML: POST /detect (after_image bytes)
    ML-->>API: Residual Detections

    alt Residual D40 (Pothole) or D20 (Alligator Crack) with conf >= 0.40
        API->>DB: Set status = NEEDS_REVIEW, save after_image_url
        API-->>Crew: 200 OK {"resolved": false, "status": "NEEDS_REVIEW", "warning": "..."}
    else No Critical Damage Remaining
        API->>DB: Set status = RESOLVED, save after_image_url, repaired_at = now()
        API-->>Crew: 200 OK {"resolved": true, "status": "RESOLVED"}
    end
```

---

## 🧠 Deep Learning YOLO Model & Taxonomy

The backend connects directly to the production YOLO PyTorch inference API hosted on AWS CloudFront:

- **Base Endpoint**: `https://d27aph0gu4g2ie.cloudfront.net`
- **Model Checkpoint**: `road_damage_best.pt`
- **Supported Media**: JPEG, PNG, WebP (Images $\le 10\text{MB}$); MP4, MOV, AVI, MKV (Videos $\le 50\text{MB}$).

### Class Taxonomy & Damage Severity Matrix

| Class ID | Code | Damage Category | Description & Impact | Severity Weight | Hex Color |
| :---: | :---: | :--- | :--- | :---: | :---: |
| **0** | **`D00`** | **Longitudinal Crack** | Linear cracks along wheel tracks; moisture infiltration hazard. | `0.35` | `#FFC800` |
| **1** | **`D10`** | **Transverse Crack** | Cracks perpendicular to roadway centerline caused by thermal shrinkage. | `0.45` | `#FF8C00` |
| **2** | **`D20`** | **Alligator Crack** | Interconnected fatigue cracking indicating sub-base structural failure. | `0.75` | `#DC3C3C` |
| **3** | **`D40`** | **Pothole** | Deep surface cavity posing severe puncture, axle, and accident risk. | `1.00` | `#A028C8` |

---

## 🧮 Smart Business Logic & Mathematical Formulas

### 1. Geospatial Deduplication (Haversine Formula)

Municipal reporting systems frequently receive multiple reports from different citizens or CCTV sweeps for the same physical road distress. To prevent redundant work orders, the backend evaluates incoming reports against active (`status != RESOLVED`) tickets with the same `primary_class_code` using the **Haversine Great-Circle Distance**:

$$\Delta\phi = \text{radians}(\text{lat}_2 - \text{lat}_1), \quad \Delta\lambda = \text{radians}(\text{lon}_2 - \text{lon}_1)$$

$$a = \sin^2\left(\frac{\Delta\phi}{2}\right) + \cos(\text{radians}(\text{lat}_1)) \cdot \cos(\text{radians}(\text{lat}_2)) \cdot \sin^2\left(\frac{\Delta\lambda}{2}\right)$$

$$c = 2 \cdot \text{atan2}\left(\sqrt{a}, \sqrt{1 - a}\right)$$

$$d = R \cdot c \quad \text{where } R = 6,371,000 \text{ meters}$$

- **Threshold**: If $d \le 20.0 \text{ meters}$, the report is merged into the existing ticket.
- **Action**: Increments `report_count`, records an individual `TicketReport` entry (capturing citizen metadata and image), and recalculates the priority score.

---

### 2. Priority Scoring & Road Tier Weighting

Priority scores determine maintenance crew scheduling. Scores range strictly from **0.0 to 100.0** and are calculated using:

$$\text{Priority Score} = \min\left(100.0, \; \max\left(0.0, \; (\text{highest\_severity} \times 70) + \text{tier\_bonus} + \text{confirmation\_bonus}\right)\right)$$

#### Component Breakdown:

1. **Base Severity Factor ($0 - 70$ points)**:
   - Proportional to the maximum detection severity score ($\text{severity} \in [0.0, 1.0]$) evaluated by YOLO:
   $$\text{Base Points} = \text{highest\_detection\_severity} \times 70$$

2. **Road Tier Bonus ($0 - 20$ points)**:
   - High-speed and arterial roads carry higher traffic density and liability risks:
     - **Highway (`highway`)**: $+20.0 \text{ points}$
     - **Main Road (`main_road`)**: $+10.0 \text{ points}$
     - **Residential (`residential`)**: $+0.0 \text{ points}$

3. **Confirmation Bonus ($0 - 30$ points)**:
   - Multiple corroborating reports increase municipal urgency:
   $$\text{Confirmation Bonus} = \max(0, \text{report\_count} - 1) \times 5.0 \text{ points}$$

#### Severity Level Categorization:

```text
Priority Score: [ 0.0 ] -------- (35.0) -------- (60.0) -------- [80.0] -------- [ 100.0 ]
Severity Level:     |    Low        |    Medium     |     High      |    Critical     |
```

- **`Low`**: $\text{Score} < 35.0$
- **`Medium`**: $35.0 \le \text{Score} < 60.0$
- **`High`**: $60.0 \le \text{Score} \le 80.0$
- **`Critical`**: $\text{Score} > 80.0$

---

### 3. Corridor Work-Order Bundling

Road repair machinery (asphalt pavers, rollers, cold-mix crews) incurs significant mobilization costs. The bundling algorithm groups pending tasks along the same corridor:

- **Function**: `get_nearby_bundle(ticket_id, radius_meters=1000)`
- **Behavior**:
  - Locates the target ticket.
  - Queries all other tickets where `status == PENDING`.
  - Calculates the Haversine distance from the target ticket.
  - Filters candidates where $d \le \text{radius\_meters}$ and sorts them in ascending order of distance (nearest first).
  - Enables maintenance coordinators to dispatch a crew to fix 4–6 defects in one deployment.

---

### 4. AI Proof-of-Repair Verification

Before a ticket can be closed with `status = RESOLVED`, the contractor or crew must upload an `after_image`:

1. The image is passed to `POST /detect`.
2. The system checks detections for critical distress:
   - Damage code `D40` (Pothole) or `D20` (Alligator Crack)
   - Confidence threshold $\ge 0.40$
3. **Outcome**:
   - If residual critical damage is detected $\rightarrow$ Status changes to `NEEDS_REVIEW`. The ticket remains open with an explanatory warning flag.
   - If no critical damage remains $\rightarrow$ Status changes to `RESOLVED`, `after_image_url` is saved, and `repaired_at` is timestamped.
   - If the ML inference service is unreachable $\rightarrow$ The update fails safely with HTTP 502 Bad Gateway; tickets are never resolved without verification.

---

## 🗄️ Database Schema & Entity Relationships

The database utilizes SQLAlchemy 2.0 async with composite indexing for high-performance geospatial and status queries.

```mermaid
erDiagram
    damage_tickets ||--o{ ticket_reports : "has many (cascades on delete)"

    damage_tickets {
        int id PK
        string ticket_code UK "Indexed (e.g. RD-2026-0001)"
        string primary_class_code "Indexed (D00, D10, D20, D40)"
        string primary_class_name
        string severity_level "Indexed (Low, Medium, High, Critical)"
        float priority_score "Indexed (0.0 to 100.0)"
        float latitude "Indexed"
        float longitude "Indexed"
        string road_name
        string road_tier "highway, main_road, residential"
        string status "Indexed (PENDING, IN_PROGRESS, NEEDS_REVIEW, RESOLVED)"
        int report_count "Default 1"
        string before_image_url
        string after_image_url
        json detections_json
        datetime created_at "Indexed"
        datetime updated_at
        datetime repaired_at
        string assigned_to
        string repair_notes
        float estimated_cost
    }

    ticket_reports {
        int id PK
        int ticket_id FK "Indexed (Foreign Key -> damage_tickets.id)"
        string source_type "CITIZEN, CCTV"
        string image_url
        string reporter_name
        datetime created_at
    }
```

---

## 📍 Realistic Demo Seeding (Rawalpindi / Islamabad)

On first launch (or by triggering `POST /api/v1/demo/seed`), the system automatically provisions **6 authentic road damage records** around major transport arteries in the Twin Cities (Rawalpindi & Islamabad):

| Ticket Code | Corridor / Road Name | Coordinates | Class Code | Severity | Priority | Status | Reports |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RD-2026-0001`** | **Murree Road (near Chandni Chowk)** | `33.6025, 73.0658` | `D40` (Pothole) | High | `78.5` | `PENDING` | 2 |
| **`RD-2026-0002`** | **Srinagar (Kashmir) Highway (G-9 Exit)** | `33.6844, 73.0479` | `D40` (Pothole) | Critical | `88.5` | `IN_PROGRESS` | 3 |
| **`RD-2026-0003`** | **IJP Road (Karnal Sher Khan Road)** | `33.6428, 73.0531` | `D20` (Alligator Crack) | High | `72.0` | `PENDING` | 1 |
| **`RD-2026-0004`** | **Bank Road, Saddar Commercial** | `33.5972, 73.0543` | `D00` (Longitudinal Crack) | Medium | `45.0` | `RESOLVED` | 1 |
| **`RD-2026-0005`** | **Commercial Market, Satellite Town** | `33.6361, 73.0722` | `D10` (Transverse Crack) | Low | `28.0` | `PENDING` | 1 |
| **`RD-2026-0006`** | **6th Road Flyover Junction** | `33.6215, 73.0684` | `D40` (Pothole) | Critical | `84.0` | `NEEDS_REVIEW` | 2 |

*Seeding is idempotently guarded to prevent duplicate insertions on restarts.*

---

## 📁 Project Directory Structure

```text
road-damage-backend/
├── api/
│   └── index.py                 # Vercel Serverless Function entry point
├── app/
│   ├── __init__.py
│   ├── main.py                  # Entrypoint: lifespan startup/shutdown, CORS, static mounting
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py            # Pydantic v2 Settings, env management, directory validation
│   │   ├── database.py          # SQLAlchemy 2.0 async engine (PostgreSQL + SQLite), AsyncSessionLocal
│   │   └── seed.py              # Rawalpindi/Islamabad demo data generator & image synthesis
│   ├── models/
│   │   ├── __init__.py
│   │   └── ticket.py            # DamageTicket & TicketReport ORM entities & Enums
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── ticket.py            # Pydantic v2 schemas: Reports, Tickets, Bundles, Verification
│   ├── services/
│   │   ├── __init__.py
│   │   ├── ml_client.py         # Async HTTP client for CloudFront YOLO API (image & video + retries)
│   │   └── ticket_service.py    # Haversine deduplication, priority calculator, bundling
│   └── routers/
│       ├── __init__.py
│       ├── reports.py           # POST /reports/image, POST /reports/video
│       ├── tickets.py           # CRUD, /nearby-bundle, /status (with verification)
│       ├── analytics.py         # GET /analytics/summary, class & severity distributions
│       └── demo.py              # POST /demo/seed
├── uploads/                     # Storage for images and videos (/tmp/uploads on Vercel)
├── .env                         # Environment variables file
├── .env.example                 # Template for environment configuration
├── .gitignore                   # Ignored files (.env, *.db, __pycache__, .venv, uploads)
├── requirements.txt             # Locked Python production dependencies
├── vercel.json                  # Vercel serverless deployment configuration
├── test_backend.py              # Smart business logic test suite
├── test_integration.py          # Router integration and lifecycle test suite
├── test_live_integration.py     # Live CloudFront ML integration test script
└── README.md                    # Comprehensive documentation
```

---

## 🚀 Installation & Setup Instructions

### 1. Prerequisites
- **Python 3.10+** (Tested on Python 3.10, 3.11, 3.12, 3.14)
- **Git**
- **pip** / **venv**

### 2. Clone the Repository
```bash
git clone https://github.com/your-org/road-damage-backend.git
cd road-damage-backend
```

### 3. Create and Activate Virtual Environment
**On Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Setup Environment Variables
Copy the template environment configuration:
```bash
cp .env.example .env
```

---

## ⚙️ Configuration & Environment Variables

Configure parameters in [.env](file:///e:/PROJECTS/road-damage-backend/.env):

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `PROJECT_NAME` | `"Road Damage Detection..."` | Application name for OpenAPI docs. |
| `VERSION` | `"1.0.0"` | API semantic version. |
| `API_V1_PREFIX` | `"/api/v1"` | URL prefix for API routers. |
| `DEBUG` | `false` | Enable verbose SQLAlchemy SQL logging. |
| `DATABASE_URL` | `"sqlite+aiosqlite:///./road_damage.db"` | Async database connection string. |
| `CORS_ORIGINS` | `["*"]` | Allowed CORS origins (JSON list or comma-separated). |
| `UPLOAD_DIR` | `"uploads"` | Folder where files are stored. |
| `MAX_UPLOAD_SIZE_MB` | `10` | Maximum single-image upload size in MB. |
| `ML_API_URL` | `"https://d27aph0gu4g2ie.cloudfront.net"` | Base URL of the YOLO inference service. |
| `ML_API_ENDPOINT` | `"/detect"` | ML image detection endpoint. |
| `ML_API_TIMEOUT_SECONDS`| `30.0` | HTTP request timeout for ML calls. |
| `ML_DEFAULT_CONFIDENCE` | `0.25` | Default detection confidence threshold. |
| `ML_MAX_RETRIES` | `2` | Max automatic retries for transient ML network errors. |

---

## 💻 Running the Application

### Development Server (with Auto-Reload)
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Production Server (Multi-Worker)
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Accessing the API:
- **Interactive Swagger Documentation**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Alternative ReDoc UI**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **OpenAPI JSON Specification**: [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)
- **Health Check Endpoint**: [http://localhost:8000/health](http://localhost:8000/health)

---

## 📡 API Reference & Example Requests

### Reports & ML Detection

#### 1. Submit Road Image Report
- **Endpoint**: `POST /api/v1/reports/image`
- **Content-Type**: `multipart/form-data`

```bash
curl -X POST "http://localhost:8000/api/v1/reports/image" \
  -F "file=@pothole_sample.jpg;type=image/jpeg" \
  -F "latitude=33.6007" \
  -F "longitude=73.0679" \
  -F "road_name=Murree Road" \
  -F "road_tier=main_road" \
  -F "source_type=CITIZEN" \
  -F "reporter_name=Zahid Khan" \
  -F "confidence=0.25"
```

**Response (Damage Detected):**
```json
{
  "damage_detected": true,
  "message": "Road damage detected (1 instances). Created ticket RD-2026-0007.",
  "ticket": {
    "id": 7,
    "ticket_code": "RD-2026-0007",
    "primary_class_code": "D20",
    "primary_class_name": "Alligator Crack",
    "severity_level": "High",
    "priority_score": 68.32,
    "latitude": 33.6007,
    "longitude": 73.0679,
    "road_name": "Murree Road",
    "road_tier": "main_road",
    "status": "PENDING",
    "report_count": 1,
    "before_image_url": "/uploads/a3f2b1c8e9.jpg",
    "after_image_url": null,
    "reports": [
      {
        "id": 11,
        "ticket_id": 7,
        "source_type": "CITIZEN",
        "image_url": "/uploads/a3f2b1c8e9.jpg",
        "reporter_name": "Zahid Khan",
        "created_at": "2026-11-24T16:00:00Z"
      }
    ]
  },
  "detections": [
    {
      "class_id": 2,
      "code": "D20",
      "class_name": "Alligator Crack",
      "confidence": 0.694,
      "bbox": [133.2, 19.3, 619.7, 402.9],
      "bbox_area": 186601.6,
      "relative_area": 0.683,
      "severity_score": 0.833,
      "severity_level": "Critical",
      "severity_hex": "#E74C3C"
    }
  ],
  "detection_count": 1
}
```

**Response (Clean Road / No Damage):**
```json
{
  "damage_detected": false,
  "message": "No road damages detected on road surface. Image inspected successfully.",
  "ticket": null,
  "detections": [],
  "detection_count": 0
}
```

---

#### 2. Submit Road Inspection Video
- **Endpoint**: `POST /api/v1/reports/video`
- **Content-Type**: `multipart/form-data`

```bash
curl -X POST "http://localhost:8000/api/v1/reports/video" \
  -F "file=@survey_clip.mp4;type=video/mp4" \
  -F "latitude=33.6844" \
  -F "longitude=73.0479" \
  -F "road_name=Srinagar Highway" \
  -F "road_tier=highway" \
  -F "frame_stride=2"
```

---

### Tickets & Maintenance Workflow

#### 3. List Tickets with Filters & Sorting
- **Endpoint**: `GET /api/v1/tickets`
- **Filters**: `status`, `severity_level`, `class_code`, `sort_by`

```bash
curl -X GET "http://localhost:8000/api/v1/tickets?class_code=D40&status=PENDING&sort_by=priority_score&sort_order=desc"
```

---

#### 4. Corridor Work-Order Bundling (1000m)
- **Endpoint**: `GET /api/v1/tickets/{ticket_id}/nearby-bundle?radius_meters=1000`

```bash
curl -X GET "http://localhost:8000/api/v1/tickets/1/nearby-bundle?radius_meters=1000"
```

**Example Response:**
```json
{
  "target_ticket": {
    "id": 1,
    "ticket_code": "RD-2026-0001",
    "road_name": "Murree Road",
    "priority_score": 78.5
  },
  "radius_meters": 1000.0,
  "bundle_count": 1,
  "bundle_tickets": [
    {
      "ticket": {
        "id": 6,
        "ticket_code": "RD-2026-0006",
        "road_name": "6th Road Flyover Junction",
        "primary_class_name": "Pothole",
        "priority_score": 84.0
      },
      "distance_meters": 240.5
    }
  ]
}
```

---

#### 5. Update Status & AI Proof-of-Repair
- **Endpoint**: `PATCH /api/v1/tickets/{ticket_id}/status`

**Transition to `IN_PROGRESS` (JSON):**
```bash
curl -X PATCH "http://localhost:8000/api/v1/tickets/1/status" \
  -H "Content-Type: application/json" \
  -d '{"status": "IN_PROGRESS", "repair_notes": "Crew dispatched with hot-mix asphalt."}'
```

**Resolve with AI Proof-of-Repair (Multipart):**
```bash
curl -X PATCH "http://localhost:8000/api/v1/tickets/1/status" \
  -F "status=RESOLVED" \
  -F "repair_notes=Pothole filled and rolled." \
  -F "after_image=@post_repair_photo.jpg;type=image/jpeg"
```

---

### Analytics & Municipal Insights

#### 6. Summary Statistics & High Priority Coordinates
- **Endpoint**: `GET /api/v1/analytics/summary`

```bash
curl -X GET "http://localhost:8000/api/v1/analytics/summary"
```

**Example Response:**
```json
{
  "total_tickets": 6,
  "by_status": {
    "PENDING": 3,
    "IN_PROGRESS": 1,
    "RESOLVED": 1,
    "NEEDS_REVIEW": 1
  },
  "by_class": {
    "D00": 1,
    "D10": 1,
    "D20": 1,
    "D40": 3
  },
  "by_severity": {
    "Low": 1,
    "Medium": 1,
    "High": 2,
    "Critical": 2
  },
  "top_critical_tickets": [
    {
      "id": 2,
      "ticket_code": "RD-2026-0002",
      "primary_class_code": "D40",
      "primary_class_name": "Pothole",
      "severity_level": "Critical",
      "priority_score": 88.5,
      "latitude": 33.6844,
      "longitude": 73.0479,
      "road_name": "Srinagar (Kashmir) Highway (near G-9 Exit), Islamabad",
      "status": "IN_PROGRESS"
    }
  ]
}
```

---

### Demo Seeding

#### 7. Seed Database Manually
- **Endpoint**: `POST /api/v1/demo/seed`

```bash
curl -X POST "http://localhost:8000/api/v1/demo/seed?force=false"
```

---

## 🧪 Testing & Verification Suites

The repository contains two automated test suites:

### 1. Live Integration Test (`test_live_integration.py`)
Directly verifies the system against the **live CloudFront YOLO API** over the network:
- Checks ML Service `/health`.
- Sends an actual road distress image to `POST /reports/image`.
- Verifies that spatial deduplication increments `report_count` within 20m.
- Validates `/tickets` and `/analytics/summary`.
- Cleans up created test records upon completion.

```bash
python test_live_integration.py
```

### 2. Unit & Smart Logic Test (`test_integration.py` & `test_backend.py`)
Verifies internal business formulas without spawning network servers:
- Priority score formula calculation and tier weighting.
- Corridor bundling within 1000m.
- AI Proof-of-Repair resolution and `NEEDS_REVIEW` rejection.

```bash
python test_integration.py
python test_backend.py
```

---

## 🛡️ Production & Vercel Serverless Deployment

### 1. Vercel Serverless Deployment

The project is structured for native deployment to **Vercel Serverless Functions**:
- `api/index.py` exports the FastAPI ASGI `app`.
- `vercel.json` directs incoming traffic to `@vercel/python`.
- Temporary uploads and SQLite database fallbacks automatically resolve to `/tmp` in serverless execution contexts.

#### Deploying with Vercel CLI:
```bash
# Install Vercel CLI if needed
npm install -g vercel

# Deploy directly from repository root
vercel
```

#### Production Database on Vercel:
For persistent serverless data across cold starts, configure a managed PostgreSQL instance (e.g., [Neon](https://neon.tech), [Supabase](https://supabase.com), or AWS RDS) in your Vercel Project Environment Variables:
```ini
DATABASE_URL="postgresql+asyncpg://<username>:<password>@<neon-host>.neon.tech/<dbname>?ssl=require"
ML_API_BASE_URL="https://d27aph0gu4g2ie.cloudfront.net"
```
The application dynamically translates standard `postgres://` or `postgresql://` connection strings to `postgresql+asyncpg://` for SQLAlchemy 2 async support.

### 2. External ML YOLO Service & Exponential Backoff
The ML client communicates with `https://d27aph0gu4g2ie.cloudfront.net` (configurable via `ML_API_BASE_URL`):
- `GET /health` ensures model availability.
- `POST /detect` handles image inspection (max 10MB, confidence default 0.25).
- `POST /detect/video` handles video tracking (max 50MB, frame_stride default 2).
- HTTP `429` (Rate Limited) and `503` (Service Unavailable) automatically trigger up to 4 exponential backoff retries with delays: `1s`, `2s`, `4s`, `6s`.

### 3. Background Video Processing & Object Storage
- For heavy multi-minute video streams, consider queueing files to AWS S3 / Cloudflare R2 and processing via background workers (e.g., Celery / ARQ).

---

## 📄 License
This project is licensed under the MIT License. Open source and free to use for municipal, research, and commercial applications.
