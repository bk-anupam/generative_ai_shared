# Current architecture and capabilities

The router prefix is `/api/v1` in `backend/app/api_router.py`. `main.py` installs global CSRF, CORS, upload limiting, security headers and error handlers. It mounts the department static files only for non-production simulation. Next `next.config.ts` rewrites API and department paths. The user flow is a browser client over same-origin rewrites. Protected-page middleware is an optimistic cookie check and the API remains the security boundary.

~~~mermaid
flowchart LR
  Student --> Next[Next.js citizen UI]
  Operator --> Portal[Static simulation portal]
  Next --> API[FastAPI routes and services]
  Portal --> API
  API --> PG[(PostgreSQL)]
  API --> Media[Private local storage]
  API --> AI[Mock, Ollama or Claude adapter]
  API --> Delivery[Mock email provider]
  Worker[run_pending CLI] --> Services[Monitoring service]
  Services --> PG
  Services --> AI
~~~

## API and service inventory

Paths are relative to the prefix. Feature endpoints are described fully in the existing [API reference](../api.md). Source routers take `DbSession` and normally `CurrentUser`. The department dependency is separate. Environment flags gate the simulation routes.

| Routes | Owner and behavior |
|---|---|
| GET `/health` | `api_router.py` issues SELECT 1, returning degraded JSON if DB check fails. |
| POST `/auth/register`, `/auth/login`, `/auth/logout`; GET `/auth/me` | `modules/auth` registers/authenticates, hashes token, sets/revokes cookies and resolves session. |
| PATCH `/users/me`; PUT `/users/me/settings`; POST `/users/me/password` | `modules/users` updates profile and privacy/notification preferences. Password change revokes other sessions. |
| GET/POST `/complaints`; GET/PATCH `/complaints/{id}`; POST `/complaints/{id}/cancel` or `/close`; GET `/complaints/{id}/timeline`, `/dashboard/summary` | `modules/complaints` owns drafts, filters, pagination, available actions and state transitions. |
| POST `/complaints/{id}/evidence` or `/followup-evidence`; GET `/evidence/{id}/file`; DELETE `/evidence/{id}` | `modules/evidence` validates and stores photos and loads only owned evidence. |
| `/locations/search`, `/locations/reverse` | `modules/locations/router.py` uses the geocoder abstraction. Manual address confirmation remains available. |
| GET/POST `/complaints/{id}/analysis`; POST `/complaints/{id}/complaint-draft` | `modules/ai/router.py` uses image loading, provider interface and analysis persistence. |
| `/authorities`, authority detail, complaint `/authority-matches` and `/authority` | `modules/authorities` geographically matches directory rows by fixed rules and saves a validated choice. |
| Submission preview, approve, send, communications list/edit/approve/dismiss | `modules/communications` snapshots exact message and photos, hashes approval and uses a unique delivery key. |
| Complaint monitoring, manual reply kind, simulation info/reply/advance | `modules/monitoring` applies fixed reply rules, schedules checks and drafts reminders. |
| Complaint resolution reviews, decision and reopen | `modules/resolutions` uses model comparison as advice, preserves reviews and checks allowed citizen transitions. |
| `/notifications`, `/notifications/mark-seen` | `modules/notifications` derives feed from complaint events and persists a sequence cursor. |
| `/department/reports`, `/{complaint_id}/attachments/{evidence_id}`, `/{complaint_id}/status` under reports | Shared bearer-code simulation. Selects active demo authority and reads approved simulated deliveries to it. Checks attachment membership in those deliveries. |

`complaints/status_machine.py` gates DRAFT → PENDING_REVIEW → SUBMITTED, ongoing monitoring, RESOLVED_PENDING_VERIFICATION, VERIFIED_RESOLVED and REOPENED, with CLOSED/CANCELLED transitions defined centrally. `change_status` writes its event in the same transaction. The staff demo accepts start-work or repair-complete, locks the complaint and passes an explicit structured reply kind to monitoring. It has no user identity, staff membership lifecycle or campus-wide admin queue. `department/portal.js` omits citizen cookies, holds the code in memory, uses escaped text via DOM text nodes, and refreshes every three seconds when applicable.

## AI implementation verified in source

| Provider | Evidence and behavior |
|---|---|
| mock | `integrations/ai_providers/mock_provider.py`, deterministic scenarios and reply keywords, suitable for tests and offline demos. |
| ollama | `ollama_provider.py` calls local loopback chat with JSON Schema, base64 images and temperature zero. Pydantic validates JSON. Default model setting is `gemma3:4b`; model runtime is outside the backend process. |
| anthropic | `anthropic_provider.py` uses SDK structured parsing, configurable model/effort/server-side credential, SDK retries, timeout/refusal/error mapping and reported usage fields. Runtime credential/access was not verified. |

`factory.py` selects exactly these three. `base.py` defines text/image parts and a synchronous structured generation contract returning model, mock flag, latency and optional usage. Versioned prompts and restricted schemas live in `modules/ai/prompts` and `schemas.py`. Vision suggests editable fields and never establishes location. The letter agent writes constrained prose, while templates render confirmed facts. Monitoring classifies untrusted replies and drafts follow-up prose. Resolution compares photos as advice. `ai/service.py` persists success/failure in `ai_analyses`, using success telemetry when available. Errors fall back to form entry, template, manual classification or manual repair review. Ollama offers mapped errors without orchestrated retries. The scheduled worker has its own retries for due actions. No tool dispatch, RAG, execution checkpoint or autonomous graph is implemented.

## Other integrations and execution

Mock email is the only registered delivery adapter. Geocoding has mock and Nominatim adapters. Local storage is the only registered media backend. The worker runs once per invocation via `backend/app/workers/run_pending.py`, uses due rows with SKIP LOCKED, attempts/backoff and stale-run recovery. It drafts, leaving delivery subject to approval. The app has domain audit events and AI records, but no unified actor-attributed operational audit, tracing pipeline or durable worker supervisor.
