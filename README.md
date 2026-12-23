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
│   ├── models/              # SQLAlchemy 2 ORM models
│   └── services/            # Business logic services (upcoming)
├── alembic/                 # Database migrations wired to app settings & Base
├── tests/                   # Unit tests (health, config, models)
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

## Database Migrations (Safe Alembic Workflow)

Alembic reads `DATABASE_URL` dynamically from application settings (`.env`) and restricts autogenerate via `include_object` in `alembic/env.py` to tables defined in `Base.metadata` so unrelated tables in shared PostgreSQL databases are never proposed for removal.

> Never use `Base.metadata.create_all()` in place of Alembic migrations, and never apply a migration without reviewing the generated file first.

1. **Check current migration state:**
   ```powershell
   alembic current
   alembic heads
   ```
2. **Generate a new migration after changing models:**
   ```powershell
   alembic revision --autogenerate -m "describe your change"
   ```
3. **Review the generated script** under `alembic/versions/`:
   - Confirm no unintended `drop_table`, `drop_column`, or destructive `alter_column` operations exist.
   - Verify `upgrade()`, `downgrade()`, constraints, indexes, and enum values match expectations.
4. **Apply migrations:**
   ```powershell
   alembic upgrade head
   ```
5. **Verify schema alignment (zero drift):**
   ```powershell
   alembic check
   ```

## Running Tests

```powershell
pytest -v
```
