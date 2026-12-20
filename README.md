# Disaster Management AI Agent

A role-separated disaster relief management portal powered by **Streamlit**, **SQLite**, **Pydantic v2**, **Amazon S3**, **Amazon SNS**, optional **Amazon Bedrock** (or Google Gemini), and **OSRM** closest-first road-distance routing.

## Key Features

- **Anti-hallucination AI agent (`evidence.py`, `workflows.py`):** The LLM only classifies intent and extracts candidate fields with verbatim evidence excerpts. Python deterministically verifies excerpts, exact numeric tokens, strict priority enums (`critical`, `high`, `medium`, `low`), and live SQLite catalog matches before asking for explicit confirmation.
- **Role-based access control (`rbac.py`, `auth.py`, `app.py`):**
  - **Admin:** Creates and manages `warehouse_officer` and `supply_station_officer` accounts (including station name and location). Cannot perform operational actions.
  - **Warehouse Officer:** Coordinates all warehouses — views incoming request alerts, registers warehouses/resources, restocks/updates inventory, manages road distances, generates & accepts closest-first-by-road allocation recommendations, and approves/rejects/dispatches allocations. Cannot create requests or confirm delivery.
  - **Supply Station Officer:** Scoped to their assigned station — submits requests, views their own station's requests/allocations, and confirms final delivery. Cannot restock warehouses, manage allocations, or view other stations.
- **Closest-first-by-road allocation recommender (`recommender.py`, `routing.py`):** Always pulls from the closest warehouse by road first, then moves to the next closest warehouse for remaining quantities (never double-booking stock or falling back silently when distances are missing).
- **AWS Integrations:**
  - **Amazon S3 (`aws_s3.py`):** Automatically uploads JSON dispatch manifests on dispatch, supports consistent SQLite backups, lists objects, and generates private pre-signed download URLs.
  - **Amazon SNS (`aws_sns.py`):** Automatically sends email alerts **only** when a `supply_station_officer` creates a **`high`** or **`critical`** priority request. Warehouse Officers and Admins cannot send alerts.
  - **Amazon Bedrock (`llm.py`):** Optional `LLM_PROVIDER=bedrock` (`ChatBedrockConverse`) alongside `LLM_PROVIDER=gemini`.

## Setup

```bash
uv sync                      # or: pip install -r requirements.txt
cp .env.example .env         # configure keys (never commit .env!)
```

### Seed Gujarat demo data & accounts

```bash
uv run python seed_gujarat.py --reset
```

Creates 4 Gujarat warehouses (`Bhuj`, `Rajkot`, `Ahmedabad`, `Surat`), 4 supply stations (`Versamedi`, `Dwarka`, `Palanpur`, `Valsad`), sample stock, 4 requests, and officer accounts:

- **Warehouse Officer:** `warehouse_gujarat` / `warehouse123`
- **Supply Station Officers:** `station_versamedi`, `station_dwarka`, `station_palanpur`, `station_valsad` / `station123`
- **Admin:** `ADMIN_USERNAME` / `ADMIN_PASSWORD` from `.env` (defaults to `admin` / `admin123` on first run)

### Run the portal

```bash
uv run streamlit run app.py
```

### Run tests

```bash
pytest -v
```

## AI Tools & Open-Source Credits

- **AI coding assistant used:** Antigravity (Google DeepMind)
- **Open-source libraries & public APIs:** Streamlit, Pydantic, LangChain (`langchain-core`, `langchain-aws`, `langchain-google-genai`), boto3, python-dotenv, SQLite, pytest, OSRM (`router.project-osrm.org`), OpenStreetMap Nominatim.
