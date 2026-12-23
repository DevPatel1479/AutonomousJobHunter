# Neon PostgreSQL Backup & Recovery Guide

This guide covers safe backup, restore-testing, and migration procedures for **Autonomous Job Hunter** on Neon PostgreSQL.

> Never run destructive restore commands (`--clean`, `DROP DATABASE`, `TRUNCATE`) against your primary production database. Always restore into an **isolated test branch or database** first.

## 1. Create a Logical Backup (`pg_dump`)

Set `DATABASE_URL` in your shell from your secret manager or `.env` (never paste credentials into commands saved in shell history or source control). Use Neon's **direct (non-pooler)** endpoint for `pg_dump` / `pg_restore` when possible.

```powershell
# Custom compressed archive format (recommended for pg_restore)
pg_dump "$env:NEON_DIRECT_DATABASE_URL" `
  --format=custom `
  --no-owner `
  --no-privileges `
  --file="backups\ajh_$(Get-Date -Format 'yyyyMMdd_HHmmss').dump"
```

Store backup files outside the Git repository (encrypted at rest if they contain real candidate data).

## 2. Create a Point-in-Time Branch (Neon Native)

Neon supports instant copy-on-write database branches for safe backup testing and pre-migration rehearsals:
1. Open your Neon Console → **Branches** → **Create Branch**.
2. Choose the parent branch and point-in-time timestamp.
3. Use the new branch's connection string only for verification or dry-run migrations.

## 3. Restore Into a Separate Test Database

```powershell
# Restore ONLY into a freshly created empty test database or Neon branch
pg_restore `
  --dbname="$env:TEST_DATABASE_URL" `
  --no-owner `
  --no-privileges `
  --exit-on-error `
  "backups\ajh_YYYYMMDD_HHMMSS.dump"
```

## 4. Verify Restored Tables & Data

Run against the **restored test database** (`TEST_DATABASE_URL`):

```powershell
$env:DATABASE_URL = $env:TEST_DATABASE_URL
.\.venv\Scripts\python.exe -m alembic current
.\.venv\Scripts\python.exe -m alembic check
```

Verify expected tables and row counts:

```sql
SELECT table_name
FROM information_schema.tables
WHERE table_schema = 'public'
ORDER BY table_name;

SELECT 'users' AS tbl, COUNT(*) FROM users
UNION ALL SELECT 'candidates', COUNT(*) FROM candidates
UNION ALL SELECT 'resume_versions', COUNT(*) FROM resume_versions
UNION ALL SELECT 'candidate_memories', COUNT(*) FROM candidate_memories
UNION ALL SELECT 'application_answers', COUNT(*) FROM application_answers;
```

## 5. Safe Migration Workflow

1. Back up or create a Neon branch **before** applying schema migrations.
2. Run `alembic revision --autogenerate -m "description"` and inspect the generated file line by line.
3. Rehearse `alembic upgrade head` (and `alembic downgrade -1` if reversible) on a Neon test branch.
4. Apply `alembic upgrade head` to the target environment.
5. Verify `alembic current`, `alembic heads`, and `alembic check` report a single head and zero drift.
6. Remember to also back up the **uploaded resume files** (`uploads/` in local dev, or versioned encrypted object storage in production) — database backups alone do not include file blobs.
