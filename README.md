# Autonomous Job Hunter

Phase 1: **Candidate Intelligence Engine** — initial FastAPI & SQLAlchemy 2 project foundation.

## Tech Stack

- Python (existing local installation)
- FastAPI & Uvicorn
- SQLAlchemy 2 & Alembic
- Neon PostgreSQL (`psycopg` v3)
- Pydantic v2 & `pydantic-settings`
- PyMuPDF & `python-docx` (installed for upcoming Phase 1 features)
- pytest & httpx

## Project Structure

```text
AutonomousJobHunter/
├── app/
│   ├── main.py              # FastAPI app factory and entry point
│   ├── core/config.py       # pydantic-settings configuration
│   ├── db/
│   │   ├── base.py          # SQLAlchemy 2 DeclarativeBase & naming convention
│   │   └── session.py       # Lazy engine, sessionmaker, get_db, DB ping
│   ├── api/
│   │   ├── router.py        # Root & versioned API routers
│   │   └── routes/health.py # `/` and `/health` endpoints
│   ├── schemas/health.py    # Response schemas
│   ├── models/              # ORM models (upcoming)
│   └── services/            # Business logic services (upcoming)
├── alembic/                 # Database migrations wired to app settings & Base
├── tests/test_health.py     # Unit tests
├── alembic.ini
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup (Windows PowerShell)

1. Create and activate a virtual environment using the installed Python:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Configure environment variables:
   ```powershell
   Copy-Item .env.example .env
   ```
   Update `DATABASE_URL` in `.env` with your Neon PostgreSQL connection string (do not commit `.env`).

## Running the API

```powershell
uvicorn app.main:app --reload
```

- Root metadata: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/health`
- Swagger UI: `http://127.0.0.1:8000/docs`

## Running Tests

```powershell
pytest -v
```
