# CampusOS Phase 1 implementation

Phase 1 adds campus report contracts, synthetic fixtures and a pure, versioned routing function. It preserves the civic application and stops at a recommendation. No route registration, ORM tables, migration, dependency, or frontend changes are included.

## Modules and dependencies

| Path under `backend/` | Responsibility |
|---|---|
| `app/modules/campus/contracts.py` | University, campus, building, floor, room, asset, department and location references. |
| `app/modules/campus/catalog.py` | In-memory catalog and active-parent validation. Returns the asset selected by ID or a typed location error. |
| `app/modules/incidents/contracts.py` | Issue slugs and default display labels, severity and report input. Uses campus references. |
| `app/modules/routing/contracts.py` and `service.py` | Versioned policy and department snapshot, outcomes and pure routing. Depends on campus and incident contracts. |
| `scripts/campus_demo_data.py` | Two synthetic campuses, hostel/academic/lab spaces, chair and access point, proposed demo queues and versioned policies. Fixtures compose the domain packages. |
| `tests/test_campus_routing.py` | Contract and routing tests with no database fixtures. |

Phase 1 uses frozen Pydantic models with forbidden extra fields and UUID identifiers. Campus records reference universities, and each deeper location references its direct parent. A submitted location can stop at campus, building, floor or room, with every ancestor explicitly provided. The catalog checks existence, active status and parent membership through the university. Assets may be registered at any location depth. An asset ID is optional and, if provided, its registered location must exactly match the confirmed report location. Reports require a nonblank description and accept an empty tuple of evidence IDs. Evidence authorization belongs to the later workflow that loads the files.

~~~mermaid
classDiagram
  University "1" --> "*" Campus
  Campus "1" --> "*" Building
  Building "1" --> "*" Floor
  Floor "1" --> "*" Room
  InfrastructureAsset --> CampusLocationRef
  IncidentReportInput --> CampusLocationRef
  CampusCatalog --> University
  CampusCatalog --> InfrastructureAsset
  RoutingConfiguration --> CampusDepartment
  RoutingConfiguration --> RoutingPolicy
  RoutingPolicy --> CampusLocationRef
  RoutingDecision --> CampusDepartment
~~~

## Taxonomy and routing

The built-in taxonomy has 15 issue slugs with separate labels. Deployments can use new well-formed slugs by explicitly adding them to department responsibilities and routing policies and supplying the presentation labels. Severity is independently recorded as low, medium, high or critical. It does not change routing or trigger an emergency action.

1. Call `route_report(report, catalog, config)`. Verify the confirmed location and optional asset against the current catalog. A well-formed reference that fails catalog validation returns `INVALID_INPUT`. A malformed ID or missing ancestor fails Pydantic validation earlier.
2. Treat the reserved `other` category as unclassified. For all other categories, filter departments to active non-triage departments in the report campus with matching responsibilities and location coverage. Coverage is a list of path prefixes. Empty coverage is campus-wide.
3. A department needs an active policy for the exact issue slug and a scope covering the report. An optional asset-kind selector must match the validated asset. Stale or inapplicable rules confer no eligibility.
4. Rank each department by its best matching rule, ordered by deeper scope, presence of a matching asset-kind selector, greater policy priority, then greater department priority. If two distinct departments share the best rank, report ambiguity. Stable ordering by department slug and UUID is for display only.
5. For ambiguous and unmatched reports, flag manual triage. If a unique highest-priority active triage queue covers the location within the same campus, return it as a separate triage destination. If triage queues are tied or unavailable, leave the destination unset. Invalid requests need correction before triage. Confidence describes rule resolution and has no probability interpretation.

~~~mermaid
flowchart TD
  Input[Confirmed report and policy snapshot] --> Validate{Valid location and asset}
  Validate -->|No| Invalid[Invalid input: correct the reference]
  Validate -->|Yes| Filter[Filter by issue, campus, coverage and active policy]
  Filter --> Ranked{Highest ranked departments}
  Ranked -->|One| Matched[Matched: recommend department]
  Ranked -->|Multiple| Ambiguous[Ambiguous: return eligible candidates]
  Ranked -->|None or unclassified| Missing[No match]
  Ambiguous --> Triage[Manual triage with configured queue if unique]
  Missing --> Triage
~~~

| Decision | Reason codes | Confidence |
|---|---|---|
| Matched | `UNIQUE_BEST_POLICY` | `UNIQUE_BEST` |
| Ambiguous | `TIED_BEST_POLICIES` and triage reason | `TIED_BEST` |
| No match | `NO_ELIGIBLE_POLICY` or `UNCLASSIFIED_ISSUE` and triage reason | `NONE` |
| Invalid input | `UNKNOWN_LOCATION`, `INACTIVE_LOCATION`, `INVALID_HIERARCHY`, `CROSS_CAMPUS_LOCATION`, `UNKNOWN_ASSET`, `INACTIVE_ASSET` or `ASSET_LOCATION_MISMATCH` | `NONE` |

The triage reason is `TRIAGE_QUEUE_AVAILABLE`, `TRIAGE_QUEUE_TIED` or `TRIAGE_QUEUE_UNAVAILABLE`. Every decision includes the policy version, ordered candidate departments and human-readable explanations.

## Examples in the synthetic `demo-v1` configuration

| Confirmed report | Result |
|---|---|
| Broken chair, Demo North Hostel room, optional registered chair ID | `MATCHED` → Demo Facilities Management |
| Missing study table in the same room, text only | `MATCHED` → Demo Hostel Administration |
| Wi-Fi unavailable, Demo North Academic Building, text only | `MATCHED` → Demo IT and Network Services for North |
| Unclassified issue at a valid North location | `NO_MATCH` → manual review with Demo Central Triage available |
| Room and floor supplied under the wrong building | `INVALID_INPUT` → `INVALID_HIERARCHY` |

## Boundaries and Phase 2 prerequisites

This implementation follows the Phase 0 design, with no schema or API scope moved forward. It reuses the civic matcher’s pure-function approach and Pydantic validation patterns. Separate campus contracts avoid coupling routing to civic ORM records, ownership checks, status transitions, evidence uploads or AI providers. Routing consumes confirmed facts only. It makes no model calls, performs no writes, and can neither create work orders nor send notifications or messages.

The two campuses and all fixtures are fictional. Policy revisions must be assigned by the configuration owner. The in-memory configuration does not provide durable revision history, production tenant authorization, official campus directory data or controlled policy publishing. Phase 2 should agree on scoped relational identifiers and uniqueness, policy versioning, reference integrity, and additive migration and rollback tests. Independently review Phase 1 before continuing.

## Verification

Run from `backend/` using the existing workspace PostgreSQL client libraries and `APP_ENV=test`. A read-only preflight verified the loopback database name `civicpulse_test` and that its DSN differs from the development DSN. Existing fixtures use that test database, rollback transactions and mock external providers.

| Command | Observed result |
|---|---|
| `.venv/Scripts/python.exe -m pytest tests/test_campus_routing.py -ra` | 32 passed in 0.17 s. |
| `.venv/Scripts/python.exe -m pytest -ra` | 513 passed in 50.85 s, including all 481 existing tests. |
| `.venv/Scripts/python.exe -m ruff check .` | Passed. |
| `.venv/Scripts/python.exe -m ruff format --check .` | Passed, 157 files already formatted. |

Both pytest runs reported one Windows cache write warning. There were no failures or skips. Frontend checks were not rerun because Phase 1 changed no frontend files.
