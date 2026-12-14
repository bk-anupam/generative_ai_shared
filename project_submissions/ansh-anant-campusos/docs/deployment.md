# Running and deploying CampusOS AI

## CampusOS on Vercel

The existing project builds Next.js from the `frontend` directory and imports
the `campusos-ai` branch. The [frontend preview](https://campusos-agent-frontend.vercel.app)
served the three sign-in pages, while `/api/v1/health` returned HTTP 404 during
verification. Full hosted operation requires the services below.

1. Provision PostgreSQL and persistent private evidence storage. Apply Alembic
   migrations before starting FastAPI. Use a dedicated deployment database and
   store credentials only in the backend host's environment.
2. Start FastAPI and supervise `python -m app.workers.campus_analysis` from
   `backend`. Both processes need the same database and access to the evidence
   storage. For Gemma vision, run Ollama on the same host and network namespace as the
   API and worker. The adapter connects to 127.0.0.1:11434. Select the model
   using the [environment template](../.env.example). Keep Ollama private.
3. Set the server-side Vercel `BACKEND_URL` to the HTTPS origin serving FastAPI
   and redeploy. The Next.js rewrite appends `/api/v1` and keeps browser requests
   on the frontend origin.
4. Verify `/api/v1/health`, role-restricted sign-in and a synthetic photo report
   through a completed worker job. Check that another role cannot retrieve the
   evidence. Use the production safety settings below.

## Legacy CivicPulse

This is a working simulated product. It does not deliver government complaints or receive real email. Keep EMAIL_PROVIDER=mock and ALLOW_REAL_SUBMISSIONS=false. Do not publish demo credentials or a development server on the public internet.

## Local presentation

Run scripts/setup.ps1 once and scripts/dev.ps1 from the repository root (bash equivalents are available). Use mock AI and geocoding, EMAIL_PROVIDER=mock, ENABLE_SIMULATION=true and APP_ENV=development. Use the seeded Demo City directory. The complaint page's Demo tools explains the presentation journey. Every outgoing message still needs approval; simulated replies remain labelled.

1. Report a photo, edit suggestions, confirm a Demo City address and choose a department.
2. Review the letter and approve the simulated submission.
3. Skip ahead, approve a reminder, simulate acknowledgement and inspect Notifications.
4. Simulate a repair claim, upload an after photo, dispute it, approve the not-fixed message, then simulate another repair and confirm with a different after photo.
5. Open Settings to demonstrate persistent preferences. Privacy choices affect newly generated letters; existing text must be reviewed or regenerated explicitly.

## Hosted application

Use a dedicated host with Python 3.11+, Node 20.9+ and PostgreSQL 17. No Docker is required. Install dependencies from the repository lockfiles/environment instructions. Use a dedicated least-privilege database role and a persistent private directory for uploaded photos. Back up both PostgreSQL and photo storage, and test restoring them together.

Before starting the updated application, run from backend:

```powershell
.venv/Scripts/python.exe -m alembic upgrade head
.venv/Scripts/python.exe -m alembic check
```

Build frontend with npm.cmd run build, then run npm.cmd run start. Run the backend with .venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000. Put both behind an HTTPS reverse proxy; route /api/v1 directly to FastAPI and other paths to Next.js. Enforce a 12 MB upload body limit at the reverse proxy. Keep the database and backend ports private. Use a process supervisor with automatic restart and logs; run one backend process while rate limits remain in memory.

Required production settings: APP_ENV=production, COOKIE_SECURE=true, a randomly generated SECRET_KEY of at least 32 characters, ENABLE_SIMULATION=false, ALLOW_REAL_SUBMISSIONS=false. Configure DATABASE_URL, LOCAL_STORAGE_DIR and the public HTTPS origin in CORS_ORIGINS. Secrets belong only on the host. Use mock AI until the paid provider has been validated separately. Production refuses interactive simulation tools; a presentation with time travel belongs in a separate local or access-controlled development environment.

Schedule backend/.venv/Scripts/python.exe -m app.workers.run_pending every 15 minutes with the working directory set to backend (Task Scheduler on Windows or cron on Linux). The worker drafts only. Check scheduler exit codes, failed actions, API health, disk usage and backups. Do not pass --now outside a local demo.

## Release verification and rollback

Run backend pytest and Ruff, frontend Vitest/lint/typecheck/build, then stop any test-owned servers, remove only frontend/.next and run Playwright. Browser tests create e2e-*@civicpulse.example accounts in the development database; remove only those test accounts afterwards. Never use a production database for tests. Run a manual keyboard and screen-reader check of settings, notification expansion, error announcements and the complete approval journey before public release. Automated tests do not replace a screen-reader assessment.

The M7 migration adds users.notifications_last_seen_seq. It does not remove complaint data. Back up first. To roll back M7, stop the updated processes, run alembic downgrade 4b9540dbe92f, and deploy the previous code together. Never run the new code against the old schema.

## Before real service

A real email adapter and authenticated inbound delivery, verified official contacts, live AI evaluation, shared rate limiting for multiple processes, operational monitoring, a stricter page CSP and a manual accessibility assessment remain separate release work. This prototype must not claim real delivery or guaranteed resolution. No test suite can guarantee an error-free public service.

### API readiness probe

Use `GET /api/v1/health` for an uncached PostgreSQL readiness check. A healthy
database returns HTTP 200. A database connection or query failure returns
HTTP 503 with a generic response and a server-side warning. Check worker and
Ollama availability separately before declaring the full workflow ready.

## Evaluator workspace

Use a dedicated FastAPI instance, empty PostgreSQL database named
`campusos_evaluator`, and separate evidence storage. Keep normal production
HTTPS cookies and a unique backend secret. Set `EVALUATOR_DEMO=true`,
`ALLOW_REAL_SUBMISSIONS=false`, and `ENABLE_SIMULATION=false` for hosted use.
Apply migrations and run `python -m scripts.seed_campus --evaluator` from
`backend/`. This seeds only synthetic role accounts, guidance and two shared
sample cases. The resolved case is created through the normal work-order
transitions, so all three roles can inspect its persisted event history. The CLI rejects other database names and existing non-evaluator
users. Registration is disabled in this mode, and evaluator HTTP sessions
cannot perform authenticated writes. Point the Vercel `BACKEND_URL` at this
dedicated instance only after its health endpoint passes. Test all three role
sign-ins and a denied admin mutation before sharing the evaluator URL.

Run the deployment smoke check from `backend/` after configuring the origin:

~~~sh
python -m scripts.check_evaluator https://your-evaluator-origin
~~~

The checker prompts for the public demo password and checks API readiness,
all three logins, role isolation, and the shared resolved incident timeline.
It accepts local loopback HTTP for development and requires HTTPS elsewhere.
