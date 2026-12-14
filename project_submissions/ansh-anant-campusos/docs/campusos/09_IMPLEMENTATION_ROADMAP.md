# Dependency-aware roadmap

Phase numbers identify scope. Prerequisites control execution order. Campus vocabulary and contracts can start before storage changes. Campus write paths require Phase 2, and staff/admin exposure requires Phase 3. Security and testing apply in every phase, with Phase 17 consolidating release evidence.

| Phase | Objective and scope | Dependencies and implementation | Acceptance, tests and done gate | Main risk |
|---|---|---|---|---|
| 0 | Audit and decide architecture | Existing CivicPulse, documentation only | Ten reviewed docs, baseline and scope boundaries recorded | Mistaking historical claims for verified results |
| 1 | Define campus reporting | 0. Add campus taxonomy, room and issue contracts in complaints/locations/routing using proposed fixture inputs. Keep civic routes. | Fixture tests route broken furniture, missing item and Wi-Fi deterministically or to triage. No official contact assumptions. | Incorrect department or location assumptions |
| 2 | Add campus storage | 1. Alembic, models and scoped indexes for catalog/reports/work orders. Add compatibility mapping and dry run. | Fresh and representative prior snapshots migrate. Counts reconcile. No cross-campus FK. Disable new paths safely. | Backfill ambiguity or table locks |
| 3 | Add identity and roles | 2. Auth/users plus membership dependencies, provisioning and session revoke. | Named staff, campus-scoped access, negative route and file tests, audited role lifecycle. | Overbroad grants |
| 4 | Build campus design system | 1. Next layout/theme/tokens and campus landing. Reuse shared UI. | Accessible light/dark shells and responsive previews, keyboard and axe tests. | Brand and permission assets unconfirmed |
| 5 | Ship student reporting | 1–4. New routes, text/photo intake, location confirmation, queue routing and timeline. | Student files and tracks approved report, manual fallback works, ownership and E2E tests pass. | Unnecessary required media or campus metadata |
| 6 | Ship staff and admin queues | 2–5. Work orders, role-specific Next UI, assignment and explicit verification. | Staff processes only assigned cases, admin changes audited, cross-department tests and student-to-staff E2E pass. | Accidental exposure of private reports |
| 7 | Durable agent orchestration | 5–6. Agent runs, steps, worker checkpoints/tool broker. Spike graph engine against current job tables. | Simulate failure/restart, resume and avoid duplicate effects. Permission and output validation tests pass. | Complex retries or unrestricted tool access |
| 8 | Extend multimodal intake | 5,7. Extend evidence and perception for optional audio/video with quarantine and consent. | Image/text remains usable. New codecs, limits, timeouts and deletion covered. | Sensitive recording and high compute |
| 9 | Add scoped RAG | 3,7. Knowledge ACL, versioning, retrieval eval and cited output. | Review citation/relevance metrics and access isolation before enabling proposals. | Stale policy or disclosure |
| 10 | Add relations and clustering | 2,7,9. SQL graph edges, similarity candidates and human merge/reversal. | Replay labelled duplicate/nonduplicate cases, scope checks and undo verified. | Incorrect merges |
| 11 | Add campus digital twin | 2,5,6. Approved geometry and room IDs, 2D first then 3D slice. | Location parity, keyboard fallback and frame/performance test on intended devices. | Unlicensed plans or heavy bundles |
| 12 | Add predictive intelligence | 6,10. Offline data/features and temporal split against simple heuristics. | Document coverage, precision/recall by horizon, calibration and abstention. Surface advisory risk. | Insufficient history or leakage |
| 13 | Add root-cause investigation | 7,9,10. Generate weighted hypotheses from scoped evidence and citations. | Reviewer judges factual support and uncertainty using held-out scenarios. | Confident unsupported diagnosis |
| 14 | Add what-if optimization | 6,12. Read-only scenario snapshots and constrained assignment suggestions. | Compare feasibility and outcome with existing heuristic. No automatic schedule changes. | Weak staffing assumptions |
| 15 | Extend repair verification | 5–7. Reuse manual review and optional structured compare with campus criteria. | False-resolved rate measured, mismatch/partial repair tests, human confirmation required. | Wrong location or stale evidence |
| 16 | Real-time notifications and agent monitoring | 6,7. Outbox-backed recipient streams and run observability. | Reconnect/replay, access/revoke tests, alerting and queue-lag budget. | Duplicate or missing notifications |
| 17 | Release hardening | Continuous, final sweep gates the selected release. Ingress, audit, privacy, tests, accessibility and performance. | Security review, isolation, restore drill, supported-device tests and agreed load budgets pass. | Deployment drift |
| 18 | Deployment and handover | 17 and approved institutional hosting/data decisions. Runbooks, backup, migrations and rollback. | Signed readiness, health and rollback smoke checks, operator training, owner assigned. | Operational ownership gaps |

## Release slices

Phase 1 implementation is documented in [Campus domain and routing](phase-01/IMPLEMENTATION.md). The isolated backend suite passed 513 tests, including 32 added in Phase 1. Independent review is pending. Phase 2 remains gated on that review and explicit approval.

Hackathon MVP: phases 1–6 with deterministic local routing, two or three configurable demo queues and real end-to-end student/staff interaction inside the prototype. Include image suggestions, text fallback, approved internal ticket creation, existing repair-advice patterns and one evaluated demo journey. Prefer names and locations clearly marked as demo data. Add basic audit and privacy requirements during development. An institutional pilot requires verified roles/data, security and restore gates, and the university’s approval for any official service integration.

Long-term work includes resumable agent observability, retrieval and graph reasoning, multimodal ingestion, the digital twin, prediction and optimization. Gate each on evidence quality, user need and operational readiness. Phase 1 should settle taxonomy, controlled location identifiers, scope vocabulary and deterministic routing contracts. Defer schema migrations to Phase 2 and all real outbound connectors until explicitly authorized.
