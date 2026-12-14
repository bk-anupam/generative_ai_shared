# CampusOS AI Phase 0 repository audit

Snapshot 27 November 2026, local HEAD `342323f`. The initial branch was `main`, one commit ahead of the locally recorded `origin/main`. No local or tracking ref named `campusos-ai` was found. The untracked root `package-lock.json` is pre-existing. No branch was created or switched. This audit used local source and manifests and excluded secret files, database contents and generated assets from the source review.

| Area | Source evidence | Finding |
|---|---|---|
| Backend | `backend/app/main.py`, `api_router.py`, `app/modules` | FastAPI modular monolith, synchronous SQLAlchemy session dependency, thin feature routers, shared error and security middleware. |
| Frontend | `frontend/src/app`, `src/features`, `next.config.ts`, `package.json` | Next.js 16.4.6 and React 19.3.0 declared, TypeScript 5, Tailwind 4, Radix/shadcn, TanStack Query 5, RHF/Zod, Leaflet. |
| Staff demo | `department/index.html`, `portal.js`, `backend/app/modules/department_portal` | Separate static surface on the same origin, connected to the same complaint data through a narrow simulation API. |
| Data | `backend/app/core/database.py`, `app/models.py`, `backend/alembic` | PostgreSQL through psycopg 3, SQLAlchemy 2.1, seven linear migrations. No campus tenancy, memberships or work-order aggregate. |
| Configuration | `.env.example`, `backend/app/core/config.py`, `frontend/next.config.ts` | Cached Pydantic Settings from root dotenv/environment. Frontend rewrites use server-side backend URL. Dependency factories select providers per process. |
| Developer workflow | `scripts/setup.ps1`, `scripts/setup.sh`, `scripts/dev.ps1`, `scripts/dev.sh` | Python >=3.11, Node >=20.9 per handbook, PostgreSQL first. Setup migrates and seeds. Dev startup expects healthy local DB and API before starting Next. |
| Deployment | `docs/deployment.md`, tracked config inventory | Deployment instructions exist. No tracked Docker or GitHub Actions workflow found. Always-on worker and durable shared media are future operations tasks. |
| Tests | `backend/tests/conftest.py`, `frontend/playwright.config.ts`, frontend unit specs | Rollback-isolated backend tests, Vitest/jsdom, Playwright desktop and Pixel 7 with axe checks in selected journeys. See [executed baseline](07_TEST_BASELINE.md). |

Installed locally during audit: Python 3.13.9, Node 25.4.0, FastAPI 0.165.0, Starlette 1.10.0, Uvicorn 0.54.0, SQLAlchemy 2.1.9, psycopg 3.3.9, Alembic 1.20.1, Pydantic 2.14.4, pydantic-settings 2.16.3, Anthropic 2.10.0, Pillow 13.0.0, pytest 9.2.0 and Ruff 0.17.6. Backend requirements are compatible ranges in `backend/pyproject.toml`. Frontend resolutions are in `frontend/package-lock.json`. PostgreSQL 17 is the documented development reference.

## Strong foundations

- Ownership checks and typed errors are already centralized. Complaint transitions and timeline events provide a reusable pattern for scoped commands and audit events.
- The exact approved content is hashed. Edits invalidate approval. Simulated delivery has a DB check and an application guard.
- Provider interfaces and controlled mocks make most AI integration testable without model calls. Evidence handling validates images and strips metadata.
- Existing student-equivalent pages and the demo workspace provide useful interaction and acceptance examples.

## Debt and evidence limits

- `README.md`, `docs/presentation-guide.md` and older milestone notes describe a mock-first system. Source has Ollama plus a department portal, and the [evaluation](../../output/model-evaluation/README.md) records a prior real local run. Older recorded test counts are historical.
- The root lockfile has no corresponding root package manifest and causes a Next workspace-root warning. Preserve it during Phase 0 and resolve ownership before the next build cleanup.
- Legacy demo tools and the static portal overlap as ways to produce a department update. Both currently serve explicit demo purposes. Retire them only after authenticated staff workflow parity.
- Real delivery, institution SSO, multi-department staff membership, campus master data, graph execution and vector retrieval were not found in registered source. No source deletion is justified from this static review. Establish usage and compatibility before removing any path.
- Read [current architecture](01_CURRENT_ARCHITECTURE.md), [module decisions](02_GAP_ANALYSIS.md), [priority findings](06_SECURITY_AUDIT.md) and [roadmap](09_IMPLEMENTATION_ROADMAP.md) together. Proposed roles, departments and service targets await campus confirmation.
