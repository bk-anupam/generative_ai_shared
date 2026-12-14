# Database baseline and additive migration plan

Current metadata is registered in `backend/app/models.py`. All ten tables have UUID primary keys. Models use UTC timestamps, strings and CHECKs for domain enums, and JSONB for selected payloads. See [database reference](../database.md) and the feature model files for columns and DDL.

| Current table | References and constraints / access keys |
|---|---|
| users | Unique normalized email, profile/preferences and notifications cursor. |
| user_sessions | User CASCADE, unique hash, user index, expiry and revocation. |
| complaints | User CASCADE, authority SET NULL, unique public reference, status and coordinate checks, user/date and user/status indexes. Civic location is flattened. |
| complaint_events | Complaint CASCADE, unique identity seq, complaint/time/seq ordering index. Actor is a label. |
| evidence | Complaint CASCADE, original/followup CHECK, unique complaint/checksum, indexed complaint FK, external media key. |
| ai_analyses | Complaint CASCADE, evidence/communication SET NULL, kind/status CHECKs, lookup index, persisted result and telemetry. |
| authorities | Self-parent SET NULL, unique name/city/state/country, geographic indexes and source-backed real-record and demo constraints. |
| communications | Complaint CASCADE, authority SET NULL, seq, unique idempotency key, status/direction/type checks, simulation guard, complaint/time index. Attachments are JSON snapshots. |
| scheduled_actions | Complaint CASCADE, unique idempotency key, type/state CHECKs, due partial index and complaint history index. |
| resolution_reviews | Complaint CASCADE, unique required follow-up evidence CASCADE, original/analysis/user decision FK SET NULL, status/assessments and history index. |

Applied revision sequence in source: `53b92dc6edc7 → 741d6c9b0972 → faa6209e6495 → 695b87dd7d60 → feb37b8f5f10 → 4b9540dbe92f → m7_notification_cursor`. The final migration adds a sequence-backed notification cursor to users. No new revisions created. Delete cascades currently remove evidence metadata and event history with a complaint, while file deletion is handled separately. Existing send commits SENDING before provider I/O and commits outcome later. Evidence saves bytes before DB commit and attempts compensation on rollback. Both require reconciliation for process failures. Audit retention should not silently follow the lifecycle of user data.

## Proposed model

~~~mermaid
erDiagram
  UNIVERSITY ||--o{ CAMPUS : contains
  CAMPUS ||--o{ BUILDING : contains
  BUILDING ||--o{ FLOOR : contains
  FLOOR ||--o{ ROOM : contains
  ROOM ||--o{ ASSET : hosts
  CAMPUS ||--o{ DEPARTMENT : operates
  USER ||--o{ MEMBERSHIP : holds
  DEPARTMENT ||--o{ MEMBERSHIP : scopes
  CAMPUS ||--o{ INCIDENT : tracks
  INCIDENT ||--o{ REPORT : groups
  USER ||--o{ REPORT : files
  REPORT ||--o{ EVIDENCE : attaches
  INCIDENT ||--o{ WORK_ORDER : requires
  DEPARTMENT ||--o{ WORK_ORDER : owns
  REPORT ||--o{ AGENT_RUN : triggers
  AGENT_RUN ||--o{ AGENT_STEP : records
  AGENT_STEP ||--o{ TOOL_EXECUTION : invokes
  KNOWLEDGE_DOCUMENT ||--o{ DOCUMENT_CHUNK : versions
  DOCUMENT_CHUNK ||--o{ EMBEDDING : represents
~~~

| Data area | Constraints and ownership |
|---|---|
| universities, campuses, buildings, floors, rooms, assets | UUID PKs; unique institutional codes within parent; stable IDs and inactive flag. Scoped foreign keys enforce campus consistency. Room optional only where approved policy allows broader location. |
| users, student_profiles, department memberships, campus role grants | Reuse users. University identity unique per issuer/subject. Student profile keyed by campus/user. Staff are users with active department memberships; administrators have explicit campus grants. Only authorized admins provision roles. |
| departments, routing policies | Unique department slug per campus. Routing rule version and effective date. Reject ambiguous rules or send to triage. |
| incidents, incident_reports, clusters, cluster_members | Incident campus and scoped location/asset. Preserve reporter and source on each report. Cluster membership unique per grouping, explicit merge/unmerge history, cross-reporter data visible only via policy. |
| evidence, work_orders, work_order_events | Evidence has media type, checksum, quarantine state, private object ID and approved access. Orders have department, status, version and incident references. Unique external integration keys when used. |
| agent_runs, agent_steps, tool_executions | Unique run intent and step ordinal within run, lease and version. Persist status, provider/model/prompt, timings and redacted failure. Tool side-effect key unique per intent. |
| knowledge_documents, document_versions, chunks, embeddings, graph_edges | Document ACL and source, immutable effective/version snapshots. Unique chunk/embedding model pair. Edge type and source provenance; enforce campus scope, review and expiry. |
| approvals, notifications, predictions, audit_events | Approvals record actor, exact hash and status. Notification recipient plus event unique. Predictions preserve horizon/model/features version and expiry. Audit rows append-only via limited writer role; keep payload minimal. |

## Rollout and rollback

1. Add campus catalog, deterministic routing rules and scope keys without changing civic endpoints. Add identity/membership tables before any staff UI is reachable. Seed only explicit fixtures.
2. Add reports and incidents plus media references. Use a mapping table for imported legacy IDs and preserve civic status and address source. Never guess room, staff assignment or ownership. Dry-run, reconcile totals and surface unmapped records.
3. Add work orders, approvals, audit/outbox and idempotency constraints. Write new flow behind feature flags. Use versioned report APIs with adapters instead of changing legacy client shapes in place.
4. Add resumable agent tables, scoped knowledge, notifications and analytics in independently reversible slices. Backfill in bounded batches. Validate CHECKs/FKs before making columns mandatory. Forecast dataset retention and embedding re-index operations.
5. Roll back by disabling new routes and jobs, avoiding unsafe downgrade of populated tables. Prefer forward repair and controlled compatible coexistence. Use tested backups, constraints and maintenance windows before removing legacy columns or paths.

Test each migration from a fresh test DB and a representative sanitized prior snapshot. Validate backfill idempotency, ownership, counts and rollback behavior. Define privacy-erasure and audit retention rules before any campus data is imported.
