# EC Price Prediction — ML Engineer Assessment

## Overview

This project predicts Executive Condominium (EC) prices in Singapore at two key milestones:

- **MOP (5 years)** — Minimum Occupancy Period
- **Privatisation (10 years)** — when the EC becomes a private condo

Built with XGBoost gradient boosting, it achieves **MAPE of 3.76%** (average error ~$52K on a ~$1.3M property).

Data is sourced from **URA's Private Residential Property Transactions API** (~17,000 EC transactions).

### Tech Stack

- **ML Model**: XGBoost (with Linear Regression baseline for comparison)
- **API**: FastAPI with Pydantic validation
- **Frontend**: Streamlit web app with probability distribution charts
- **Database**: PostgreSQL (Docker)
- **Containerisation**: Docker Compose (Postgres + API + Frontend)

---

## Project Structure

```
EC_ML_Assessment/
├── docker-compose.yml              # Docker Compose (Postgres + API + Frontend)
├── requirements.txt                # Python dependencies
├── .env                            # Environment variables (not in git)
│
├── db/
│   └── init.sql                    # Database schema (projects + transactions)
│
├── docker/
│   ├── Dockerfile.api              # API container
│   └── Dockerfile.frontend         # Streamlit container
│
├── src/
│   ├── data/
│   │   ├── database.py             # SQLAlchemy DB connection helper
│   │   └── pipeline.py             # URA API data pipeline (fetch + store)
│   ├── features/
│   │   └── engineering.py          # Feature engineering (8 features)
│   ├── models/
│   │   ├── train.py                # Model training (Linear Reg + XGBoost)
│   │   └── monitor.py              # Weekly monitoring (PSI drift + metrics)
│   ├── api/
│   │   └── main.py                 # FastAPI REST service
│   └── frontend/
│       └── app.py                  # Streamlit web interface
│
├── models/
│   └── model_metadata.json         # Trained model metrics & feature importance
│
└── docs/
    ├── diagrams/
    │   └── data_model.md           # Task 1: Database ER diagram
    ├── model_rationale.md          # Task 2: Why XGBoost
    ├── task3_and_4_api_docker_cloud.md  # Task 3-4: API + Docker + Cloud
    ├── task5_cloud_architecture.md # Task 5: Cloud architecture
    ├── task7_model_monitoring.md   # Task 7: Monitoring proposal
    ├── task8_automation.md         # Task 8: Automation proposal
    └── task9_model_governance.md   # Task 9: Governance proposal
```

---

## Quick Start (Run Locally)

### Prerequisites

- **Python 3.11+**
- **Docker & Docker Compose**
- **URA API AccessKey** — get one from [URA's website](https://eservice.ura.gov.sg/uraDataService/)

### Step 1: Clone and Set Up

```bash
git clone <this-repo-url>
cd EC_ML_Assessment

# Create virtual environment
python3 -m venv venv
source venv/bin/activate      # macOS/Linux
# venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables

Create a `.env` file in the project root:

```env
# URA API
ACCESS_KEY=your_ura_access_key_here

# Postgres (used by Docker and the app)
POSTGRES_USER=ec_user
POSTGRES_PASSWORD=ec_password_123
POSTGRES_DB=ec_transactions
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
```

### Step 3: Start PostgreSQL

```bash
docker-compose up -d db
```

This starts a Postgres container with the schema auto-created from `db/init.sql`.

### Step 4: Load Data from URA API

```bash
python -m src.data.pipeline
```

Fetches all 4 batches from URA, filters EC transactions, and stores them in Postgres. Expect ~17,000 records.

### Step 5: Train the Model

```bash
python -m src.models.train
```

This trains:

1. **Linear Regression** (baseline) — simple benchmark
2. **XGBoost** (main model) — gradient boosting for non-linear patterns

Output shows a side-by-side comparison. The trained model is saved to `models/xgboost_model.joblib`.

**Expected results:**
| Metric | Linear Regression | XGBoost |
|--------|------------------|---------|
| MAE | $90,861 | $52,344 |
| MAPE | 6.59% | 3.76% |
| R² | 0.8808 | 0.9491 |

### Step 6: Start the API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

The API loads the model once at startup. Visit http://localhost:8000/docs for Swagger UI.

### Step 7: Start the Frontend

```bash
streamlit run src/frontend/app.py
```

Open http://localhost:8501 in your browser.

---

## Alternative: Run Everything with Docker

After steps 1-5 (you need the trained model first):

```bash
docker-compose up -d --build
```

This starts all 3 services:
| Service | URL |
|----------|-------------------------|
| Postgres | localhost:5432 |
| API | http://localhost:8000 |
| Frontend | http://localhost:8501 |

---

## API Endpoints

| Endpoint                 | Method | Description                         |
| ------------------------ | ------ | ----------------------------------- |
| `/health`                | GET    | Health check                        |
| `/model/info`            | GET    | Model metadata and metrics          |
| `/predict`               | POST   | Predict EC price (custom age)       |
| `/predict/mop`           | POST   | Predict at MOP (5 years)            |
| `/predict/privatisation` | POST   | Predict at Privatisation (10 years) |
| `/docs`                  | GET    | Swagger UI (auto-generated)         |

### Example Request

```bash
curl -X POST http://localhost:8000/predict/mop \
  -H "Content-Type: application/json" \
  -d '{
    "area": 100,
    "floor_mid": 8,
    "district_num": 19,
    "market_segment_code": 3,
    "type_of_sale_num": 3,
    "tenure_years": 99,
    "property_age": 5,
    "contract_year": 2024
  }'
```

---

## Features Used (8 features)

| Feature               | Description                              |
| --------------------- | ---------------------------------------- |
| `area`                | Floor area in sqm                        |
| `floor_mid`           | Midpoint of floor range (e.g. 06-10 → 8) |
| `district_num`        | Postal district (1-28)                   |
| `market_segment_code` | CCR=1, RCR=2, OCR=3                      |
| `type_of_sale_num`    | New Sale=1, Sub Sale=2, Resale=3         |
| `tenure_years`        | Lease duration (99 or 999)               |
| `property_age`        | Years since lease commencement           |
| `contract_year`       | Year of transaction                      |

---

## Model Monitoring

Run the monitoring script to check model health against recent transactions:

```bash
python -m src.models.monitor
```

This computes:

- **Accuracy metrics**: MAE, RMSE, MAPE, R² on recent data
- **Data drift**: PSI (Population Stability Index) on key features
- **Alerts**: triggered if metrics breach thresholds

---

## Assessment Tasks

| Task | Description              | Deliverable                                                                        |
| ---- | ------------------------ | ---------------------------------------------------------------------------------- |
| 1    | Postgres + Data Pipeline | `docker-compose.yml`, `db/init.sql`, `src/data/`, `docs/diagrams/data_model.md`    |
| 2    | ML Model Training        | `src/models/train.py`, `src/features/engineering.py`, `docs/model_rationale.md`    |
| 3    | Python API + Docker      | `src/api/main.py`, `docker/Dockerfile.api`, `docs/task3_and_4_api_docker_cloud.md` |
| 5    | Cloud Architecture       | `docs/task5_cloud_architecture.md`                                                 |
| 6    | GitHub Repository        | This repo                                                                          |
| 7    | Model Monitoring         | `src/models/monitor.py`, `docs/task7_model_monitoring.md`                          |
| 8    | Automation Proposal      | `docs/task8_automation.md`                                                         |
| 9    | Model Governance         | `docs/task9_model_governance.md`                                                   |
| 10   | Frontend (Optional)      | `src/frontend/app.py`                                                              |

---

## Technical Decisions

1. **XGBoost** over neural networks — tabular data with ~17K rows suits tree-based models better. XGBoost also gives feature importance for interpretability.
2. **FastAPI** over Flask — auto-generates Swagger docs, built-in Pydantic validation, async support.
3. **Postgres** — reliable, SQL-based, suitable for structured transaction data with proper indexing.
4. **Docker Compose** — reproducible multi-container setup (DB + API + Frontend) for easy local development.
5. **Streamlit** — fastest way to build an interactive ML frontend in Python.

---

Built for the HDB ML Engineer Assessment. Data source: URA Private Residential Property Transactions API.
