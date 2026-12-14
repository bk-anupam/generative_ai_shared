# UI and UX architecture

## Current implementation

`frontend/src/app` has root providers, marketing, auth and authenticated layouts. Routes are /, /login, /register, /dashboard, /report, /complaints, /complaints/[id], /settings. Next rewrites /department to the standalone static UI. `src/proxy.ts` checks presence of a cookie for optimistic redirect. `components/layout/app-shell.tsx` and auth hooks use server-verified session user data. No current dashboard for individually authenticated staff or campus admins.

`src/lib/api-client.ts` handles relative APIs, CSRF, typed errors and XHR upload progress. React Query owns server cache, invalidation and polling, RHF/Zod handles form data, `lib/hydration.ts` delays cache rendering until hydration, and authenticated pages avoid server cookie reads. Shared empty/error/loading components and notifications exist. `globals.css` defines Tailwind semantic tokens, system fonts, navy/teal styling and a dark variant declaration. A complete dark-first product theme is future work. Next uses Cache Components and partial prefetching, maps are dynamically loaded through `location-map-loader.tsx`, and evidence images are protected lazy media. Frontend build prerenders route shells and partially prerenders complaint detail. The demo polls department every three seconds, selected complaint data every five seconds and notifications every thirty seconds. Measure network cost before expanding polling.

| Reuse classification | Decisions and source |
|---|---|
| Reusable | `src/components/ui`, shared form feedback, empty/error states, hydration helpers, API client, auth forms, upload progress and semantic tokens. |
| Extendable | `src/features/account`, notifications bell, dashboard activity/stat primitives, timeline, repair review and status badges. Extend data contracts and separate read scope. |
| Requires redesign | `features/complaints/report-wizard` to lead with photo or text and location catalog. `app-sidebar`, mobile nav, logo, marketing and dashboard composition need campus and role context. Preserve labels, focus order and manual paths. |
| Requires replacement on campus paths | Civic geocoder/Leaflet addresses with accessible campus selector and optional floor map, and static `department/` with authenticated Next staff workspace. Legacy paths stay available during migration. |

## Proposed information architecture

| Route | User and content |
|---|---|
| `/`, `/login`, `/register` | Marketing, identity, campus sign-in entry; provision campus roles through authorized channels. |
| `/student`, `/student/report`, `/student/incidents`, `/student/incidents/[id]` | Student dashboard, report wizard, owned tracking and verification. |
| `/department/workspace`, `/department/work-orders/[id]` | Assigned queue, filters, task detail, evidence, status updates and rework. Move the broad legacy department rewrite to explicit assets when these routes are introduced. |
| `/admin`, `/admin/departments`, `/admin/routing` | Scoped command center, staff and routing management, SLA exceptions and audit. |
| `/campus/twin`, `/campus/twin/[buildingId]` | Campus/floor visual read views and equivalent searchable lists. |
| `/studio/agents`, `/studio/agents/[runId]` | Authorized execution list, steps, trace summaries and approvals. |
| `/studio/knowledge`, `/studio/predictions`, `/studio/simulation` | Scoped graph, forecasts and scenario comparison. |
| `/notifications`, `/settings` | Recipient feed and profile, privacy, alerts and appearance. |

Use compact dark-first semantic surfaces and selectable light theme. Preserve typography rhythm and meaningful visual status without relying on color. Desktop supports a role-based sidebar and queue/detail. Tablet uses a collapsible navigation and workflows that reflow for touch. On mobile keep report and track easy to reach and replace wide panels with stacked sections. Prefer CSS responsiveness to device checks. Reserve space for skeletons, support retry and manual input, and use specific empty states for no incidents vs no matching results. Keyboard navigation, focus restoration, reduced motion, labelled regions, privacy and live region announcements are release requirements. Avoid shipping 3D packages on report paths. Validate at 320–412 px, tablet and desktop, with axe and manual keyboard/screen-reader testing. Record bundle and interaction budgets once representative campus data and hardware are available.
