# CampusOS AI

**From a campus issue photo to a verified repair.**

CampusOS AI is a Bennett University campus help desk prototype. Students can report a broken chair, a Wi-Fi outage, or another campus issue from one portal. The responsible team gets an internal work order, and the student can track it through repair verification.

[Live frontend preview](https://campusos-agent-frontend.vercel.app) / [Run locally](#run-locally) / [Demo and submission](SUBMISSION.md#demo-video-and-hosting) / [Evaluation evidence](RUBRIC_COVERAGE.md)

![CampusOS AI student dashboard with photo upload and recent reports](docs/campusos/screenshots/student-desktop.png)

[Mobile interface](docs/campusos/screenshots/student-mobile.png) / [Recorded Gemma 3 analysis](docs/campusos/screenshots/gemma-analysis.png)

> **Demo status.** Vercel hosts the landing page and three sign-in screens. The hosted API and worker are pending. Run the full workflow locally with the synthetic campus directory. [Download the 2:30 narrated demo](submission/CampusOS_AI_Demo.mp4).

## Evaluator demo accounts

These public credentials are for a dedicated **read-only synthetic workspace**.
All three users can inspect a pending chair repair and the event
timeline of a second case that staff completed and the student verified. Evaluator accounts cannot submit reports, alter work orders, change
routing policies, publish guidance, or update account settings.

| Role | Direct Vercel sign-in | Demo email |
|---|---|---|
| Student | [Student sign-in](https://campusos-agent-frontend.vercel.app/login/student) | `evaluator-student@campusos.example` |
| Department | [Department sign-in](https://campusos-agent-frontend.vercel.app/login/department) | `evaluator-department@campusos.example` |
| Administrator | [Administrator sign-in](https://campusos-agent-frontend.vercel.app/login/admin) | `evaluator-admin@campusos.example` |

**Public demo password for all three accounts** `CampusOS-Evaluator-2026!`

**Hosted status:** The sign-in pages are published. Authentication requires the
dedicated demo API and database, which are pending. To use these accounts locally,
create a fresh PostgreSQL database named `campusos_evaluator`, point the backend
`DATABASE_URL` to it, and set `EVALUATOR_DEMO=true` and
`ALLOW_REAL_SUBMISSIONS=false`. From `backend/`, run
`python -m alembic upgrade head` and `python -m scripts.seed_campus --evaluator`
in the project environment. Start the app and open the same login paths on
[localhost:3000](http://localhost:3000/). See the [deployment guide](docs/deployment.md#evaluator-workspace).

## Three portals, one workflow

| Portal | What you can do |
|---|---|
| **Student** | Upload a photo or describe the issue, confirm the campus location, check your possible duplicate reports, edit and approve the complaint, track updates, and confirm or reopen the repair. Cancel before staff accept the work. |
| **Department** | Open assigned incidents, acknowledge and start work, ask the student for clarification, and attach completion evidence for verification. |
| **Administrator** | Triage unmatched incidents, inspect trends and asset history in Campus Explorer, publish campus guidance, preview and update routing policies, and inspect actual execution records in Agent Studio. |

The three portals keep separate browser sessions. Campus membership, department scope, and evidence access are checked on the server.

## How AI and routing work

1. **Analyze the report.** Ollama runs Gemma 3 4B locally. Photo analysis suggests a category and describes visible evidence. The student reviews the suggestion and confirms the location.
2. **Check routing and retrieve guidance.** Versioned rules select an eligible department or send the case to administrator triage. The review worker checks related reports and priority, retrieves active guidance using title-weighted PostgreSQL full-text search, and attaches citations to the editable draft.
3. **Approve and deliver.** Student approval binds the exact message, evidence, and routing policy version. The backend creates the internal incident and work order idempotently.
4. **Verify the repair.** Staff submit completion evidence. The model can offer an advisory comparison and abstain when evidence is uncertain. The student confirms the repair or reopens the incident.

**Recovery and observability.** PostgreSQL persists jobs, execution steps, and completed drafts. On retry, the worker checks the route and retrieves current guidance before reusing a draft. Changed citations trigger a fresh draft. Agent Studio shows recorded step dependencies, timings, attempts, and failures. Manual reporting and standard drafting remain available if AI is unavailable.

## Architecture

~~~mermaid
flowchart LR
    Portals["Next.js<br/>Student / Department / Administrator"] -->|same-origin API| API["FastAPI<br/>Authorization / Policy routing / Approval"]
    API --> DB[("PostgreSQL<br/>Incidents / Work orders / Guidance / Jobs")]
    API --> Evidence["Private evidence storage"]
    Worker["Campus analysis worker<br/>Perception / Review / Drafting"] --> DB
    Worker --> Evidence
    Worker --> Model["Ollama / Gemma 3 4B"]
    API -->|Advisory repair comparison| Model
    Portals -->|Agent Studio reads recorded runs| API
~~~

| Layer | Stack and source |
|---|---|
| Frontend | Next.js App Router, React, TypeScript, Tailwind CSS. [Portal code](frontend/src/features/campus) |
| API and authorization | FastAPI, Pydantic, server-side sessions and CSRF. [Campus API](backend/app/modules/campus_operations/router.py) |
| Persistence | PostgreSQL, SQLAlchemy, Alembic. [Models](backend/app/modules/campus_operations/models.py) / [Migrations](backend/alembic/versions) |
| AI and retrieval | Ollama, Gemma 3 4B, PostgreSQL full-text retrieval. [Worker](backend/app/workers/campus_analysis.py) / [Review workflow](backend/app/modules/campus_operations/workflow.py) / [Knowledge](backend/app/modules/campus_operations/knowledge.py) |
| Verification | Pytest, Vitest, Playwright, Ruff, ESLint. [Backend tests](backend/tests) / [Browser tests](frontend/e2e) |

## Run locally

Install Node.js 20.9+, Python 3.11+, PostgreSQL 16+, and [Ollama](https://ollama.com/). Create a development database and set `DATABASE_URL` in the repository root `.env`. Use a separate `TEST_DATABASE_URL` for tests. See the [environment template](.env.example) and [database setup guide](docs/development.md).

From the repository root on Windows, with Ollama running:

~~~powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
ollama pull gemma3:4b
$env:AI_PROVIDER = 'ollama'
$env:OLLAMA_MODEL = 'gemma3:4b'
$env:ENABLE_SIMULATION = 'true'
Push-Location backend
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m scripts.seed_campus
Pop-Location
powershell -ExecutionPolicy Bypass -File scripts/dev.ps1
~~~

On macOS or Linux, use `bash scripts/setup.sh` and `bash scripts/dev.sh`, export the same environment variables, and run the backend commands with `.venv/bin/python`. Set `AI_PROVIDER=mock` for an offline demo with the manual path. Keep simulation scoped to local synthetic demos.

| Open locally | Seeded demo account |
|---|---|
| [Student portal](http://localhost:3000/login/student) | `student@campusos.example` |
| [Department portal](http://localhost:3000/login/department) | `facilities@campusos.example` or `network@campusos.example` |
| [Administrator portal](http://localhost:3000/login/admin) | `admin@campusos.example` |

The seed prompts for a password and preserves existing passwords. For a walkthrough, upload the [damaged-chair fixture](frontend/e2e/fixtures/damaged-chair.jpg), confirm the demo hostel room, and approve the Facilities work order. Open the work order as Facilities staff, add completion evidence, and request verification. Switch back to the student portal to confirm or reopen the incident, then open Agent Studio as the administrator.

## Verified evidence

- **Regression checks:** The Builderthon baseline passed 533 backend tests and 119 frontend tests. The latest workflow checkpoint passed the backend suite, 119 frontend tests, Ruff, ESLint, TypeScript, the production build, and Alembic schema-drift checks.
- **Live model:** A local Gemma 3 run analyzed a furniture photo, produced a cited draft, and recovered its result from a fresh database session. A regression test checks that changed guidance triggers a fresh draft.
- **Browser workflow:** Four earlier desktop and mobile Playwright checks passed. Internal delivery and student repair confirmation were exercised separately from the live Gemma run, using simulated providers.

## Scope and documentation

CampusOS uses a synthetic campus directory. The review workflow is durable, with separate execution paths for photo analysis, delivery, and verification. Campus Explorer reports observed repeat counts. Unified eight-agent orchestration, predictive maintenance, external email, automated SLA escalation, and confidential grievances remain open.

- [Implementation status and 52-task tracker](docs/campusos/IMPLEMENTATION_STATUS.md#excellence-upgrade-checkpoint)
- [Competition evidence matrix](RUBRIC_COVERAGE.md) and [submission guide](SUBMISSION.md)
- [CampusOS documentation index](docs/campusos/README.md) and [deployment guide](docs/deployment.md)
- [Legacy CivicPulse architecture](docs/architecture.md)

## License and attribution

Copyright (c) 2026 Ansh Upadhyay for original CampusOS AI contributions, licensed under the [MIT License](LICENSE). Applicable copyright, license, and attribution notices must be retained when copying, modifying, redistributing, or rebranding the project. See [NOTICE.md](NOTICE.md) for contributor and third-party credits.
