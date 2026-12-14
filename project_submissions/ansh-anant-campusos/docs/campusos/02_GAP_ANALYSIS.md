# CivicPulse to CampusOS gap analysis

| Existing concept | CampusOS target | Compatibility decision |
|---|---|---|
| Citizen | Student or staff reporter | Keep account IDs. Add campus memberships and profile data, then gate access through real campus identity for pilots. |
| City/street address | Campus/building/floor/room | Move to controlled location IDs. Retain original text on imported records that cannot be mapped confidently. |
| Municipal authority | University department | Provision approved routing catalog. Keep historical authorities and demo records isolated. |
| Civic complaint | Incident plus one or more reports | Preserve reporter ownership and references. Introduce grouping after a usable reporting workflow. |
| Complaint letter | Internal work order | Keep templated summary and preview pattern. Persist assignment and status in dedicated work-order records. |
| Government response | Attributed department update | Staff command and audit event replace simulated inbound reply on campus paths. |
| Civic escalation | University operational escalation | Rule-driven policy by queue and SLA. Unknown routing enters authorized triage. |
| Public infrastructure | Catalogued campus asset | Attach asset optionally after location confirmation. Never infer asset identity from an image alone. |
| Citizen verification | Reporter or explicitly authorized verifier | Preserve original photo and review history. Treat model assessment as advice. |

Proposed configurable queues: Facilities Management, Electrical Services, IT and Network Services, Hostel Administration, Plumbing and Water Services, Housekeeping, Campus Security, Laboratory Administration, Transport Services and Dining Services. These labels are proposals. Bennett’s actual assignments, staff and escalation rules need sign-off. A damaged desk photo can suggest furniture repair. Missing furniture and Wi-Fi can use text-only submissions, with screenshot optional. Routing uses confirmed issue/location, checked against a policy table.

## Module disposition

Paths are relative to `backend/app/modules/` unless specified. Complexity is relative to the existing monolith. Every legacy route remains supported during the additive rollout.

| Module | Decision | Changes, dependencies and risk |
|---|---|---|
| `auth/` | EXTEND | Add individual staff identity and campus context to the session principal. High. Token/session compatibility and university identity integration. |
| `users/` | EXTEND | Keep settings/password and add campus profile/membership relations. Medium. Avoid role self-assignment on profile updates. |
| `complaints/` | REFACTOR | Extract reusable transitions and owner scope, introduce incidents/reports and versioned campus endpoints. High. Legacy references, statuses and notifications. |
| `evidence/` | EXTEND | Keep validation and authorization, add typed quarantine and object adapter for new media only after review. High. File privacy and DB/storage reconciliation. |
| `locations/` | REPLACE | Campus catalog/search with stable room IDs. Keep existing geocoder for civic paths until migration completion. Medium. Incorrect mapping risk. |
| `authorities/` | REFACTOR | Reuse pure matching patterns and move campus routing to explicit category/location rules and departments. Medium. Ambiguous assignments and legacy records. |
| `communications/` | REFACTOR | Retain canonical approval/hashing and idempotency patterns. Move internal acceptance/work orders to their own module. High. Duplicate external effects. |
| `department_portal/` + `department/` | REMOVE LATER | Keep demo mode and add role-scoped Next workspace separately. High. Account/membership/audit parity before retirement. |
| `monitoring/` | EXTEND | Reuse scheduled actions pattern for SLA timers and notifications. Add business-hour clocks and stable leases. High. Race/retry behavior. |
| `resolutions/` | EXTEND | Reuse review workflow and AI advisory path, define explicit verifier policy on campus records. Medium. Cross-scope evidence access. |
| `notifications/` | EXTEND | Keep event-derived UX/existing cursor on legacy routes. Introduce recipient-specific delivery, dedupe and replay. Medium. Missed updates if cursor is not per recipient. |
| `ai/`, `app/integrations/ai_providers/` | EXTEND | Keep adapters, explicit prompt versions and structured outputs. Add campus-specific prompts with offline evaluation and typed agent boundaries. High. Drift and latency. |
| `app/core/`, `app/common/` | RETAIN | Reuse settings/errors/time/session setup, add scoped authorization and tracing at boundaries. Medium. Avoid putting business rules into shared layer. |
| `app/workers/` | EXTEND | Run durable campus jobs with event/outbox contracts and retry ceilings. Medium. Ownership of retries and time. |
| Integrations email, storage, geocoding | EXTEND | Keep simulated email, use storage interface for objects, leave civic geocoding in compatibility mode. Medium. Guard approved delivery and protect files. |
| `frontend/src/features` and route groups | REFACTOR | Preserve React Query/API/form infrastructure. Add student/department/admin layouts and routes incrementally. High. Maintain old URLs and keyboard access. |
| Campus, incidents, work orders, agent execution, knowledge, graph, predictions and audit | NEW IMPLEMENTATION | Add bounded modules as prerequisites mature. High. Scope isolation and permissions must lead each deployment. |

Campus MVP success is a student submitting an approved image or text report to a configured queue, named staff processing it and the student confirming or disputing repair. Preserve the civic workflow as a compatibility surface until its migration is explicitly approved.
