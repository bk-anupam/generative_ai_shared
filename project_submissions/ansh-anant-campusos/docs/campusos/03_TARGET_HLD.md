# CampusOS target high-level design

Keep the existing Next.js and FastAPI modular monolith and PostgreSQL data plane. Deploy a separate process for durable jobs from the same backend package. A student, staff member or administrator uses one website. A staff queue is a campus-scoped workspace with individual accounts. External messages and integrations remain gated by exact-content approval and institutional permission.

~~~mermaid
flowchart LR
  Roles[Student, staff and admin] --> Web[Next.js role-specific surfaces]
  Web --> API[FastAPI scoped commands and queries]
  IdP[Campus identity provider] --> API
  API --> D[Campus, incident, work order and approvals]
  D --> PG[(PostgreSQL and durable jobs)]
  D --> Media[Private object storage]
  PG --> W[Background job worker]
  W --> O[Agent orchestration and tool broker]
  O --> M[AI provider adapters]
  O --> K[Scoped knowledge retrieval]
  K --> PG
  W --> N[Notification delivery]
  PG --> P[Read models for twin, studio and analytics]
  P --> API
  API --> T[Logs, metrics and traces]
  W --> T
~~~

## System boundaries

| Boundary | Purpose and operating rules |
|---|---|
| Web and API | Next renders route shells and owns UI state. FastAPI validates session, campus membership and action/object scope on every request. Student sees owned reports only. Staff sees assigned queues only. Admin authority is explicit, campus-bounded and audited. |
| Transactional domain | Incident, report, assignment and work order stay separate. Commands apply deterministic policy, update versions, and write audit/outbox rows in a transaction. No direct agent DB mutation. |
| Jobs | Worker claims eligible rows using leases and stable keys. Retries transient failures only. Exhausted runs are visible for manual triage. Writes use expected-version checks. |
| Knowledge | Ingest approved documents with owner, version, ACL and effective dates. Parse, chunk and index. Filter by campus and ACL before retrieval and recheck at synthesis. Return source chunk IDs with exact version. Stale/conflicting evidence is explicit. |
| Graph | Start with typed relational edges and provenance from assets, work orders, locations and authorized documents. Graph-assisted retrieval is optional and expands only through authorized nodes/edges. |
| Digital twin | Versioned building/floor assets map stable room/asset IDs to coordinates. Operational data arrives through read APIs; symbols and heatmaps inherit scope. Provide keyboard-accessible 2D list/floor views. |
| Prediction and simulation | Train/evaluate offline with temporal splits and coverage checks. Surface uncertainty and freshness alongside predictions. What-if uses read snapshots and saves scenario assumptions. Approval for adopting any proposed schedule. |
| Observability | Trace request, job and model calls with shared IDs. Track queue lag, retries, cost, citations, latency and permission denials. Redact private content and reserve audit access. |
| Deployment | TLS ingress with streaming body limits, private DB and object storage, separately supervised worker and least-privilege credentials. Keep local simulation isolated. Define backups, tested restore and retention before first pilot. |

## Technology adoption gates

| Candidate | Role and trade-off | Decision |
|---|---|---|
| LangGraph | Checkpoints and resumable branching once enough flows justify a graph. Adds runtime/state migration and debugging costs. Existing job table plus explicit Python transitions is smaller. | Spike only after durable work-order flow and checkpoint/replay contract. |
| pgvector | Embedding retrieval near existing authorization and document metadata. Large indexes increase storage and operational cost. PostgreSQL lexical search is the baseline. | Add only after a labelled retrieval test demonstrates benefit. |
| Three.js and React Three Fiber | Render campus geometry. R3F integrates React state but increases bundle, rendering and accessibility work. SVG/2D plan is lighter. | Start 2D. Pilot 3D after asset licensing, performance and fallback checks. |
| React Flow | Render an agent run graph once structured step telemetry exists. A list or timeline takes less effort and is easier to navigate. | Use read-only visualisation first after operator validation. |
| NetworkX or Neo4j | NetworkX suits bounded offline analysis. Neo4j adds deploy, sync and authorization overhead for traversal-heavy workloads. SQL edges and recursive queries are the baseline. | Keep PostgreSQL until realistic traversal benchmarks require a separate store. |
| scikit-learn | Transparent offline baseline for predictive maintenance. Feature leakage, data drift and sparse failures are larger risks than algorithm choice. | Compare with age/usage rules on a temporal holdout before adoption. |
| OR-Tools | Optimize dispatch subject to constraints. Requires trusted capacity, task duration and policy data. A manual queue and deterministic heuristic are the baseline. | Gate on feasible scenarios and measurable improvement in offline simulation. |

No new runtime or dependencies are adopted in Phase 0. Campus identity provider, infrastructure hosting, model/data residency, licensed floor plans, emergency escalation ownership, availability and latency targets require institutional decisions.
