"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { ArrowUpRight, ClipboardList, Radio } from "lucide-react";
import Image from "next/image";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";

import { useCurrentUser, useLogout } from "@/features/authentication/hooks";
import { campusApi, campusPath, portalLogin, rolePath, type CampusAccess, type Role } from "@/features/campus/api";
import { CampusExplorer } from "@/features/campus/components/campus-explorer";
import { CampusIncidentDetail } from "@/features/campus/components/campus-incident-detail";
import { CampusReport } from "@/features/campus/components/campus-report";
import { ObsidianShell, workspaceLink, type CampusView } from "@/features/campus/components/obsidian-shell";
import { useHydrationSafeQuery } from "@/lib/hydration";
import { isApiError } from "@/lib/api-client";

const labels = { student: "Student portal", staff: "Department operations", admin: "Command center" };
const descriptions = {
  student: "Report a campus issue, follow its progress, and verify the repair.",
  staff: "Review your department queue and record updates on assigned work.",
  admin: "Review campus activity and assign incidents that need manual triage.",
};

function CampusQueue({
  workspace, selected, onSelect, view,
}: { workspace: CampusAccess; selected: string | null; onSelect: (id: string, result?: string) => void; view: CampusView }) {
  const [offset, setOffset] = useState(0);
  const [filter, setFilter] = useState("");
  const [triageOnly, setTriageOnly] = useState(false);
  const path = campusPath(workspace.campus_id);
  const catalog = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "catalog"], queryFn: () => campusApi.catalog(path),
  }));
  const queue = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "incidents", offset], queryFn: () => campusApi.incidents(path, offset),
    refetchInterval: 12_000,
  }));
  const detail = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "incident", selected],
    queryFn: () => campusApi.incident(path, selected ?? ""),
    enabled: !!selected,
    refetchInterval: 12_000,
  }));
  const notices = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "notifications"],
    queryFn: () => campusApi.notices(path),
    refetchInterval: 12_000,
  }));
  const summary = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "summary"], queryFn: () => campusApi.summary(path),
    refetchInterval: 12_000,
  }));
  const read = useMutation({
    mutationFn: (id?: string) => campusApi.markRead(path, id),
    onSuccess: () => { void notices.refetch(); },
  });
  const active = selected ? detail.data : undefined;
  const rows = queue.data?.filter((incident) =>
    (!triageOnly || incident.status === "triage")
    && `${incident.description} ${incident.location_label} ${incident.status}`.toLowerCase().includes((workspace.role === "student" && view === "overview" ? "" : filter).toLowerCase())
  );
  const totals = summary.data;
  return (
    <div className="campus-workspace-content obs-content" data-student-overview={workspace.role === "student" && view === "overview"} data-admin-overview={workspace.role === "admin" && view === "overview"}>
      {workspace.role === "student" && view === "overview" && (
        <section className="obs-banner" aria-label="Campus overview">
          <Image src="/obsidian/bennett-greater-noida.webp" alt="" fill sizes="(max-width: 760px) 100vw, 1100px" priority />
          <div className="obs-banner-copy"><span className="obs-banner-tag"><Radio size={14} aria-hidden /> {workspace.campus_name}</span>
            <h2>Campus services</h2>
            <p>Greater Noida campus</p>
          </div>
          <a className="obs-photo-credit" href="https://commons.wikimedia.org/wiki/File:BU_DRONE_IMAGE_-2.jpg">Bennett University, Greater Noida · Photo credit</a>
        </section>
      )}
      {view === "overview" && totals && <dl className="campus-status-strip obs-metrics" aria-label="Campus incident counts">
        <div><dt>Open</dt><dd>{Object.entries(totals).reduce((sum, [status, count]) => ["resolved", "cancelled"].includes(status) ? sum : sum + count, 0)}</dd></div>
        <div><dt>{workspace.role === "admin" ? "Needs assignment" : "Awaiting verification"}</dt><dd>{totals[workspace.role === "admin" ? "triage" : "awaiting_verification"] ?? 0}</dd></div>
        <div><dt>Resolved</dt><dd>{totals.resolved ?? 0}</dd></div>
      </dl>}
      {workspace.role === "admin" && view === "overview" && totals && (
        <section className="campus-panel obs-distribution" aria-labelledby="status-distribution">
          <h2 id="status-distribution" className="text-lg font-semibold">Incident status distribution</h2>
          <ul>
            {Object.entries(totals).map(([status, count]) => (
              <li key={status}>
                <span>{status.replaceAll("_", " ")}</span>
                <meter min={0} max={Math.max(1, ...Object.values(totals))} value={count}
                  aria-label={`${status.replaceAll("_", " ")} incidents`} />
                <strong>{count}</strong>
              </li>
            ))}
          </ul>
          {Object.keys(totals).length === 0 && <p>No incidents to chart yet.</p>}
        </section>
      )}
      {summary.error && <p role="alert">{summary.error.message}</p>}
      {workspace.role === "student" && catalog.data && (view === "overview" || view === "report") && (
        <section id="report" aria-label="Report an issue">
          <CampusReport path={path} catalog={catalog.data} onSubmitted={(incident, photoFailed) => {
            onSelect(incident.id, photoFailed ? 'partial' : 'complete');
            setOffset(0);
            void queue.refetch();
            void notices.refetch();
            void summary.refetch();
          }} />
        </section>
      )}
      {(view === "overview" || view === "requests" || view === "updates" || view === "incident") &&
      <div className="obs-queue-layout" data-view={view} data-portal={workspace.role}>
      <div className="space-y-5 min-w-0">
        {catalog.isPending && <p role="status">Loading campus catalog…</p>}
        {catalog.error && <div role="alert">{catalog.error.message} <button type="button" className="underline" onClick={() => void catalog.refetch()}>Retry</button></div>}
        {(view === "overview" || view === "updates" || view === "incident") && <details id="updates" className="campus-panel obs-updates space-y-3" open={view === "updates" ? true : undefined}>
          <summary className="cursor-pointer font-semibold">
            Campus updates{notices.data ? ` (${notices.data.filter((item) => !item.is_read).length} unread shown)` : ""}
          </summary>
          {notices.isPending && <p role="status">Loading updates…</p>}
          {notices.error && <p role="alert">{notices.error.message}</p>}
          {read.error && <p role="alert">{read.error.message}</p>}
          {notices.data?.length === 0 && <p>No campus updates.</p>}
          {!!notices.data?.some((item) => !item.is_read) && (
            <button type="button" className="underline" disabled={read.isPending} onClick={() => read.mutate(undefined)}>Mark all read</button>
          )}
          <ul className="space-y-2">
            {notices.data?.map((item) => (
              <li key={item.id} className="flex flex-wrap justify-between gap-2 text-sm">
                <Link className="underline capitalize" href={`${workspaceLink(workspace.role, workspace.campus_id, "incident")}&incident=${item.incident_id}`}>
                  {item.action.replaceAll("_", " ")} · {item.status.replaceAll("_", " ")}
                </Link>
                {item.is_read ? <span>Read</span> : (
                  <button type="button" className="underline" disabled={read.isPending} onClick={() => read.mutate(item.id)}>Mark read</button>
                )}
              </li>
            ))}
          </ul>
        </details>}
        {(view === "overview" || view === "requests" || (view === "incident" && workspace.role !== "student")) && <section id="incidents" className="campus-panel obs-requests space-y-3" aria-label="Campus incident queue">
          <div className="flex items-center gap-2">
            <ClipboardList className="size-4" aria-hidden />
            <h2 className="text-lg font-semibold">{workspace.role === "student" ? view === "overview" ? "Recent requests" : "My requests" : workspace.role === "staff" ? "Assigned work" : "Campus incidents"}</h2>
            {workspace.role === "student" && view === "overview" && <Link className="obs-more" href={workspaceLink(workspace.role,workspace.campus_id,"requests")}>View all <ArrowUpRight size={14} aria-hidden /></Link>}
          </div>
          {workspace.role === "admin" && (
            <button type="button" className="campus-outline" aria-pressed={triageOnly}
              onClick={() => setTriageOnly(!triageOnly)}>{triageOnly ? "Show all on this page" : "Show triage on this page"}</button>
          )}
          {(workspace.role !== "student" || view !== "overview") && <label className="campus-field">Filter this page
            <input value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Location, issue or status" />
          </label>}
          {queue.isPending && <p role="status">Loading incidents…</p>}
          {queue.error && <div role="alert">{queue.error.message} <button type="button" className="underline" onClick={() => void queue.refetch()}>Retry</button></div>}
          {queue.data?.length === 0 && <p>No incidents on this page.</p>}
          {!!queue.data?.length && rows?.length === 0 && <p>No incidents match the filter.</p>}
          <ul className="space-y-2">
            {(workspace.role === "student" && view === "overview" ? rows?.slice(0, 4) : rows)?.map((incident) => (
              <li key={incident.id}>
                <button type="button" className="campus-queue-item obs-request" aria-pressed={active?.id === incident.id} onClick={() => onSelect(incident.id)}>
                  <span className="obs-request-icon"><ClipboardList size={16} aria-hidden /></span>
                  <span className="min-w-0">
                    <span className="block truncate font-semibold">{catalog.data?.categories[incident.category] ?? incident.category}</span>
                    <span className="block truncate text-xs">{incident.location_label}{incident.department_name && ` · ${incident.department_name}`}</span>
                  </span>
                  <span className="campus-status" data-state={incident.status}>{incident.status.replaceAll("_", " ")}</span>
                </button>
              </li>
            ))}
          </ul>
          {(offset > 0 || queue.data?.length === 50) && (
            <div className="flex gap-4">
              <button type="button" disabled={offset === 0} className="underline disabled:opacity-40" onClick={() => setOffset(offset - 50)}>Previous</button>
              <button type="button" disabled={queue.data?.length !== 50} className="underline disabled:opacity-40" onClick={() => setOffset(offset + 50)}>Next</button>
            </div>
          )}
        </section>}
      </div>
      {selected && detail.error && <p role="alert">{detail.error.message}</p>}
      {selected && detail.isPending && <p role="status">Loading incident…</p>}
      {active && catalog.data && (
        <div id="incident-detail" className="min-w-0">
        <CampusIncidentDetail key={active.id} path={path} incident={active} role={workspace.role}
          catalog={catalog.data} onChanged={() => {
            void queue.refetch();
            if (selected) void detail.refetch();
            void notices.refetch();
            void summary.refetch();
          }} />
        </div>
      )}
      </div>}
    </div>
  );
}

function AgentStudio({ path }: { path: string }) {
  const runs = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "agent-runs"],
    queryFn: () => campusApi.agentRuns(path),
    refetchInterval: 12_000,
  }));
  const [selected, setSelected] = useState<string | null>(null);
  const current = runs.data?.find((run) => run.id === selected) ?? runs.data?.[0];
  const taskLabel = (task: string) => task === "campus-review-graph.v1" ? "Complaint review workflow" : task.startsWith("campus-complaint-draft") ? "Complaint drafting" :
    task.startsWith("campus-verification") ? "Repair verification" : "Perception";
  return <section className="campus-panel obs-studio" aria-label="Recorded agent executions">
    <header><h2 className="text-xl font-semibold">Execution history</h2>
      <p className="text-sm">Select a run to see its status, model and timing.</p></header>
    {runs.isPending && <p role="status">Loading executions…</p>}
    {runs.error && <p role="alert">{runs.error.message}</p>}
    {runs.data?.length === 0 && <p>No runs recorded for this campus. Student analysis requests will appear here.</p>}
    {!!runs.data?.length && current && <div className="obs-studio-grid">
      <ol className="obs-run-list" aria-label="Recent runs">
        {runs.data.map((run) => <li key={run.id}>
          <button type="button" aria-pressed={current.id === run.id} onClick={() => setSelected(run.id)}>
            <span><strong>{taskLabel(run.task)}</strong><small>{run.used_image ? "Photo input" : "Text input"}</small></span>
            <span className="campus-status" data-state={run.status}>{run.status}</span>
          </button>
        </li>)}
      </ol>
      <section aria-label="Selected run" className="obs-run-detail">
        <h3>{taskLabel(current.task)}</h3>
        {current.steps?.length ? <ol className="obs-workflow-steps" aria-label="Recorded graph execution">
          {current.steps.filter((event, index, events) => events.findLastIndex((step) => step.node === event.node) === index)
            .map((event) => <li key={event.node}>
              <details>
                <summary><span>{event.node}</span><span>{event.status}</span></summary>
                {event.depends_on && <p>Depends on {event.depends_on}</p>}
                <p>Attempt {event.attempt}{event.duration_ms != null && ` / ${event.duration_ms} ms`} <time dateTime={event.at}>{new Date(event.at).toLocaleString()}</time></p>
              </details>
            </li>)}
        </ol> : <ol className="obs-run-timeline" aria-label="Recorded execution milestones">
          <li><span aria-hidden="true" />Started</li>
          <li data-state={current.status}><span aria-hidden="true" />{current.status === "running" ? "In progress" : current.status === "succeeded" ? "Completed" : "Failed"}</li>
        </ol>}
        <dl>
          <div><dt>Status</dt><dd>{current.status}</dd></div>
          <div><dt>Model</dt><dd>{current.model} ({current.provider})</dd></div>
          <div><dt>Started</dt><dd><time dateTime={current.started_at}>{new Date(current.started_at).toLocaleString()}</time></dd></div>
          {current.status !== "running" && <div><dt>Duration</dt><dd>{(Math.max(0, Date.parse(current.updated_at) - Date.parse(current.started_at)) / 1000).toFixed(1)} s</dd></div>}
          {current.error_code && <div><dt>Error</dt><dd>{current.error_code}</dd></div>}
          <div><dt>Run ID</dt><dd>{current.id}</dd></div>
        </dl>
      </section>
    </div>}
  </section>;
}

export function CampusWorkspace({ role, studio, explorer }: { role?: Role; studio?: boolean; explorer?: boolean }) {
  const search = useSearchParams();
  const router = useRouter();
  const campus = search.get("campus");
  const [dark, setDark] = useState(true);
  const user = useCurrentUser();
  const logout = useLogout();
  const access = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", "workspaces", role ?? "entry"],
    queryFn: async () => {
      const memberships = await campusApi.workspaces();
      if (memberships.length || (role && role !== "student")) return memberships;
      try {
        return await campusApi.enrollStudent();
      } catch (error) {
        if (isApiError(error, 404)) return memberships;
        throw error;
      }
    },
  }));
  const allowed = access.data?.filter((entry) => !role || entry.role === role);
  const workspace = allowed?.find((entry) => entry.campus_id === campus) ?? allowed?.[0];
  const alternate = access.data?.find((entry) => entry.campus_id === campus) ?? access.data?.[0];
  useEffect(() => {
    if (isApiError(access.error, 401)) {
      router.replace(`${role ? portalLogin[role] : "/login"}?next=${encodeURIComponent(window.location.pathname + window.location.search)}`);
    } else if (!role && alternate) {
      const suffix = search.toString();
      router.replace(`${rolePath[alternate.role]}${suffix ? `?${suffix}` : ""}`);
    }
  }, [access.error, alternate, role, router, search]);
  const incident = search.get("incident");
  const selected = incident && /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(incident)
    ? incident : null;
  const tab = search.get("view");
  const view: CampusView = explorer ? "explorer" : selected ? "incident" : tab === "updates" || tab === "requests" ||
    (tab === "report" && role === "student") ? tab : "overview";
  return (
    <ObsidianShell role={role ?? alternate?.role ?? "student"} view={view}
      title={workspace?.department_name ?? (role ? labels[role] : "Campus operations")}
      campus={workspace?.campus_id ?? ""} person={user.data?.name} dark={dark}
      onTheme={() => setDark(!dark)} signingOut={logout.isPending} studio={studio}
      onLogout={() => logout.mutate(undefined, { onSuccess: () => router.replace(role ? portalLogin[role] : "/login") })}>
      <header className="obs-page-header">
        <h1>{studio ? "Agent Studio" : explorer ? "Campus Explorer" : view === "report" ? "New report" : view === "updates" ? "Notifications" :
          view === "requests" ? (role === "staff" ? "Work orders" : "Incidents") :
          view === "incident" ? "Incident record" :
          workspace?.role === "student" && user.data ? `Welcome, ${user.data.name.split(" ")[0]}` :
          role ? labels[role] : "Campus operations"}</h1>
        {workspace && view === "overview" && !studio && <p>{workspace.department_name ?? descriptions[workspace.role]}</p>}
        {logout.error && <p role="alert">{logout.error.message}</p>}
      </header>
      {access.isPending && <p role="status">Loading campus access…</p>}
      {access.error && <div role="alert">{access.error.message} <button className="underline" type="button" onClick={() => void access.refetch()}>Retry</button></div>}
      {access.data && role && !workspace && <section className="campus-panel space-y-3">
        <p>This account does not have access to this portal.</p>

      </section>}
      {access.data?.length === 0 && !role && <p className="campus-panel">Student enrollment is unavailable here. Contact your campus administrator.</p>}
      {!!allowed && allowed.length > 1 && (
        <label className="campus-field max-w-sm">Campus
          <select value={workspace?.campus_id} onChange={(event) => router.replace(`${workspace ? rolePath[workspace.role] : "/campus"}?campus=${encodeURIComponent(event.target.value)}`, { scroll: false })}>
            {allowed.map((entry) => <option key={entry.campus_id} value={entry.campus_id}>{entry.campus_name}</option>)}
          </select>
        </label>
      )}
      {studio && workspace && <AgentStudio path={campusPath(workspace.campus_id)} />}
      {view === "incident" && workspace?.role === "student" && search.get("submitted") && (
        <div role="status" className="campus-panel obs-submit-result">
          <p>Report submitted.</p>
          <p>Tracking reference {selected?.slice(0, 8).toUpperCase()}. Follow the incident timeline for updates.</p>
          {search.get("submitted") === "partial" && <p>Some photos could not be saved. You can retry from the incident.</p>}
        </div>
      )}
      {explorer && workspace?.role === "admin" && <CampusExplorer key={workspace.campus_id} path={campusPath(workspace.campus_id)} />}
      {!studio && !explorer && role && workspace && <CampusQueue key={workspace.campus_id} workspace={workspace}
        selected={selected} view={view}
        onSelect={(id, result) => router.push(`${workspaceLink(workspace.role, workspace.campus_id, "incident")}&incident=${id}${result ? `&submitted=${result}` : ''}`)} />}
    </ObsidianShell>
  );
}
