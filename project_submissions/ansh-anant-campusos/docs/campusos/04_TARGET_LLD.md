# Initial low-level design

## Contracts and modules

Route dependencies inject a verified `Principal(user_id, campus_id, grants)`, a scoped SQLAlchemy unit of work and feature ports. Keep SQLAlchemy models inside modules. Use a repository only for reusable scoped aggregate queries or an adapter boundary. Pure routing and transitions receive values so they can be tested without I/O.

| Module or interface | Contract and boundary |
|---|---|
| `campus.catalog` | Resolve campus/building/floor/room/asset IDs and versioned routing policy. Validate parent and campus relationships. |
| `incidents.report` | Create draft, attach evidence, patch confirmed fields, submit with expected version. Route safely to matching queue or triage. Report stays reporter-owned. |
| `work_orders` | Assign, accept, start, propose resolution, verify/reopen via separate commands. Check role, membership, current version and transition. |
| `approvals` | Persist action, scope, actor and canonical payload SHA-256. Invalidate on change. Consume once per logical effect or return prior response. |
| `agent_execution` | Schedule run keyed to report version, persist steps and tool intent/result. Validate structured outputs and retain limited redacted evidence. |
| `ToolBroker.invoke(principal, run, capability, args)` | Check authorized capability, scope, input and quotas per call. Read-only tools by default. Return proposals for mutations through command API and approval. |
| `knowledge.search`, `media.open` | Enforce campus and document/evidence scope even when called by a worker. Reference immutable version and signed short-lived access where appropriate. |
| `audit`, `outbox`, `notifications` | Write domain event with actor/scope and stable event ID in same transaction. Worker dedupes notifications and updates recipient cursor. |

Proposed APIs under campus-prefixed versioned routes: `POST /campuses/{campus_id}/reports`, `PATCH /reports/{id}`, `POST /reports/{id}/submit`, `GET /incidents/{id}`, `GET /departments/{id}/work-orders`, `POST /work-orders/{id}/transitions`, `POST /work-orders/{id}/approvals`, `GET /agent-runs/{id}`, and recipient-scoped `/notifications`. IDs never grant access. Use typed 401/404/409/422/429 outcomes, request IDs and redacted 5xx. Expose rationale/citations, no private provider traces.

~~~mermaid
sequenceDiagram
  actor Student
  participant API
  participant DB
  participant Worker
  participant Broker
  Student->>API: Submit confirmed report with version and idempotency key
  API->>DB: Validate location and routing, commit report, order and outbox
  API-->>Student: Created ticket, scoped status
  Worker->>DB: Claim a queued analysis job
  Worker->>Broker: Request scoped evidence and approved knowledge
  Broker-->>Worker: Inputs and citations
  Worker->>DB: Record validated proposal or fallback
  Student->>API: Verify or dispute after staff reports repair
  API->>DB: Authorize and append transition and audit event
~~~

~~~mermaid
stateDiagram-v2
  state Incident {
    [*] --> Open
    Open --> Assigned
    Assigned --> Active
    Active --> PendingVerification
    PendingVerification --> Verified
    PendingVerification --> Reopened
    Verified --> Closed
    Reopened --> Assigned
  }
  state WorkOrder {
    [*] --> Queued
    Queued --> Accepted
    Accepted --> InProgress
    InProgress --> RepairReported
    RepairReported --> Completed
    RepairReported --> Rework
    Rework --> InProgress
  }
  state AgentRun {
    [*] --> Waiting
    Waiting --> Running
    Running --> AwaitingApproval
    AwaitingApproval --> Running
    Running --> Succeeded
    Running --> Retrying
    Retrying --> Waiting
    Running --> Failed
  }
~~~

Cancellation, reassignment and rejection need explicit policy before rollout. Closing an incident requires outcomes of required work orders or audited override. Quarantined evidence cannot be retrieved by the model. Event dispatch occurs after commit. Repeating a command with the same key returns the same result, and reusing the key with a different canonical payload returns 409. Remote action delivery requires a stable provider key and crash recovery from an uncertain result. Retry provider timeouts and transient transport errors with bounded jitter. Route invalid output, lack of evidence or denied tool requests to a manual path.

## Eight specialized agents

All outputs are proposals unless consumed by a separately authorized service command. Run only stages that add value. Routing, permissions, SLA clocks, idempotency and final transitions remain deterministic. Reuse `AIProvider.generate_structured`, prompt versioning and output validation.

| Agent | Inputs and structured output | Tools, scope, failure and approval |
|---|---|---|
| Perception | Authorized media or text → issue hint, visible observations, uncertainty | Scoped evidence read. On unsupported/corrupt media return manual form. Student confirms issue and location. |
| Investigation | Confirmed report, related events and assets → ranked hypotheses with evidence and missing facts | Scoped lookup and cluster candidates. If weak evidence, request clarification. Staff confirms diagnoses or merges. |
| Priority assessment | Confirmed facts and policy → suggested priority and rationale | Read authorized policy and SLA rules. Rules impose minimums. Staff reviews any override. |
| Knowledge retrieval | Scoped query → citations, dates and relevance | ACL-filtered search only. Return empty/conflict when evidence is inadequate. Human reviews policy-sensitive conclusions. |
| Resolution planning | Incident and verified evidence → tasks, dependencies and confidence | Read asset/availability facts. Staff approves work-order changes or assignment. Manual planning on uncertainty. |
| Prediction | Period metrics and asset history → scored risk with horizon and model version | Read aggregated scoped features. Abstain if data coverage is insufficient. No auto-dispatch. |
| Verification | Authorized before/after evidence → advisory outcome and cautions | Scoped pair read. Ask for better evidence or fall back to manual. Reporter or authorized verifier decides. |
| Communication | Confirmed facts, audience and policy → editable structured draft | Read scoped status and templates. Template fallback. Explicit approval of exact communication before delivery. |

## Portal session boundaries

Browser routes select the student, staff, or administrator scope. The API client sends that scope on API calls, including uploads, and evidence links carry the same scope. Authentication selects the corresponding HttpOnly session cookie and checks the scope embedded in the token before looking up its stored hash. Each scope has its own CSRF cookie and logout revokes only the selected session. Browser workspace caches are isolated by portal. The legacy API routes still accept the original unscoped session cookie for existing clients.

The scope selector cannot grant a role. Restricted sign-in checks the account's active membership, and each campus request checks role, campus and department against its current membership. The portals share committed incidents and work orders through the existing routing and authorization services. A submission becomes visible to the assigned department when its work order commits.
