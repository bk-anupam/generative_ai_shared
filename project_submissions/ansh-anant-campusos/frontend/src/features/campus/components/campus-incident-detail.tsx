"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { Camera, MapPin } from "lucide-react";
import Image from "next/image";
import { useRef, useState } from "react";

import { campusApi, type Action, type CampusCatalog, type Incident, type Role } from "@/features/campus/api";
import { API_BASE } from "@/lib/api-client";
import { portalApiPath } from "@/lib/portal-session";
import { useHydrated, useHydrationSafeQuery } from "@/lib/hydration";

const humanize = (text: string) => text.replaceAll("_", " ");

function actionsFor(incident: Incident, role: Role): [Action, string][] {
  if (role === "admin" && incident.status === "triage") return [["assign", "Assign department"]];
  if (role === "student" && incident.status === "awaiting_verification") {
    return [["verify", "Confirm repair"], ["dispute", "Reopen incident"]];
  }
  if (role === "staff") {
    if (incident.work_status === "assigned" || incident.work_status === "reopened") return [["acknowledge", "Acknowledge work order"]];
    if (incident.work_status === "acknowledged") return [["start", "Start work"]];
    if (incident.work_status === "in_progress") return [["propose_completion", "Request verification"]];
  }
  return [];
}

export function CampusIncidentDetail({
  path, incident, role, catalog, onChanged,
}: { path: string; incident: Incident; role: Role; catalog: CampusCatalog; onChanged: () => void }) {
  const picker = useRef<HTMLInputElement>(null);
  const [note, setNote] = useState("");
  const [department, setDepartment] = useState("");
  const hydrated = useHydrated();
  const incidentPath = `${path}/incidents/${incident.id}`;
  const timeline = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", incidentPath, "events"],
    queryFn: () => campusApi.events(incidentPath),
    refetchInterval: 12_000,
  }));
  const evidence = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", incidentPath, "evidence"],
    queryFn: () => campusApi.evidence(incidentPath),
  }));
  const transition = useMutation({
    mutationFn: (action: Action) => campusApi.transition(incidentPath, {
      action, version: incident.version, note: note.trim() || null, department_id: department || null,
    }),
    onSuccess: () => { onChanged(); void timeline.refetch(); setNote(""); },
  });
  const upload = useMutation({
    mutationFn: (photo: File) => campusApi.addPhoto(incidentPath, photo),
    onSuccess: () => { void evidence.refetch(); },
  });
  const advice = useMutation({ mutationFn: () => campusApi.repairAdvice(incidentPath) });
  const pendingClarification = timeline.data?.[0]?.action === "request_clarification";
  const actions: [Action, string][] = pendingClarification ? (role === "student" ? [["respond_clarification", "Send clarification"]] : []) : actionsFor(incident, role);
  if (!pendingClarification && role === "staff" && ["assigned", "acknowledged", "in_progress", "reopened"].includes(incident.work_status ?? "")) {
    actions.push(["request_clarification", "Request clarification"]);
  }
  if (role === "student" && (incident.status === "triage" || incident.work_status === "assigned")) {
    actions.push(["cancel", "Cancel report"]);
  }
  const mayUpload = role === "student"
    ? ["triage", "assigned", "in_progress"].includes(incident.status)
    : role === "staff" && ["in_progress", "awaiting_verification"].includes(incident.status);
  return (
    <article className="campus-panel obs-incident space-y-5" aria-label="Incident details">
      <div>
        <p className="campus-status" data-state={incident.status}>{humanize(incident.status)}</p>
        <h2 className="mt-2 break-words text-xl font-semibold">{catalog.categories[incident.category] ?? incident.category}</h2>
        <p className="text-xs font-mono">Reference {incident.id.slice(0, 8).toUpperCase()}</p>
        <p className="obs-incident-location"><MapPin size={15} aria-hidden />{incident.location_label}</p>
      </div>
      <p className="whitespace-pre-wrap break-words">{incident.description}</p>
      {incident.approved_complaint && <section aria-label="Approved complaint" className="obs-assist">
        <h3 className="font-semibold">{incident.approved_complaint.subject}</h3>
        <p className="whitespace-pre-wrap break-words">{incident.approved_complaint.body}</p>
        <p>{incident.department_name ? "Delivered to the internal department queue." : "Received in the internal triage queue."}</p>
      </section>}
      {role === "student" && incident.status === "awaiting_verification" &&
        evidence.data?.some((photo) => photo.kind === "report") &&
        evidence.data.some((photo) => photo.kind === "completion") && <section className="obs-assist">
          <h3 className="font-semibold">Compare repair photos</h3>
          <button type="button" className="obs-chip" disabled={advice.isPending} onClick={() => advice.mutate()}>
            {advice.isPending ? "Comparing photos..." : "Get AI comparison"}
          </button>
          {advice.error && <p role="alert">{advice.error.message}</p>}
          {advice.data && <div role="status">
            <p>{advice.data.summary}</p>
            <p>{humanize(advice.data.assessment.toLowerCase())} ? {advice.data.confidence.toLowerCase()} confidence</p>
            {advice.data.uncertainties.map((message, index) => <p key={index}>{message}</p>)}
            <p>Review the evidence before confirming or disputing the repair.</p>
          </div>}
        </section>}
      <dl className="obs-incident-meta">
        <div><dt className="font-semibold">Department</dt><dd>{incident.department_name ?? "Awaiting manual assignment"}</dd></div>
        <div><dt className="font-semibold">Routing</dt><dd>{humanize(incident.routing_outcome.toLowerCase())} · {incident.policy_version}</dd></div>
      </dl>
      {pendingClarification && <p role="status">Waiting for the student to answer a clarification request.</p>}
      {actions.length > 0 && (
        <fieldset disabled={!hydrated || transition.isPending} className="grid gap-3">
          {actions.some(([action]) => action === "assign") ? (
            <label className="campus-field">Assign to
              <select value={department} onChange={(event) => setDepartment(event.target.value)}>
                <option value="">Select a department</option>
                {catalog.departments.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
              </select>
            </label>
          ) : actions.some(([action]) => ["propose_completion", "dispute", "request_clarification", "respond_clarification"].includes(action)) && (
            <label className="campus-field">Work or verification notes
              <textarea value={note} maxLength={2000} rows={3} onChange={(event) => setNote(event.target.value)} />
            </label>
          )}
          <div className="flex flex-wrap gap-2">
            {actions.map(([action, label]) => (
              <button key={action} className="campus-button" type="button" disabled={
                (action === "assign" && !department)
                || (["propose_completion", "dispute", "request_clarification", "respond_clarification"].includes(action) && !note.trim())
              } onClick={() => { if (action !== "cancel" || window.confirm("Cancel this report?")) transition.mutate(action); }}>{label}</button>
            ))}
          </div>
        </fieldset>
      )}
      {transition.error && <p role="alert">{transition.error.message}</p>}
      <section aria-label="Evidence" className="space-y-2">
        <h3 className="font-semibold">Evidence</h3>
        {evidence.isPending && <p>Loading evidence…</p>}
        {evidence.error && <p role="alert">{evidence.error.message}</p>}
        <ul className="obs-evidence">
          {evidence.data?.map((photo, index) => (
            <li key={photo.id}>
              <a href={`${API_BASE}${portalApiPath(`${incidentPath}/evidence/${photo.id}`, role)}`} target="_blank" rel="noreferrer">
                <Image src={`${API_BASE}${portalApiPath(`${incidentPath}/evidence/${photo.id}`, role)}`} alt="" width={240} height={160} unoptimized />
                {photo.kind === "report" ? "Reported issue" : "Completed work"} photo {index + 1}
              </a>
            </li>
          ))}
        </ul>
        {evidence.data?.length === 0 && <p className="text-sm">No photos attached.</p>}
        {mayUpload && (
          <div>
            <button type="button" className="obs-chip" disabled={!hydrated || upload.isPending} onClick={() => picker.current?.click()}>
              <Camera size={16} aria-hidden />{upload.isPending ? "Uploading photo..." : role === "student" ? "Attach a photo" : "Attach a completion photo"}
            </button>
            <input hidden ref={picker} type="file" accept="image/jpeg,image/png,image/webp" disabled={!hydrated || upload.isPending}
              onChange={(event) => {
                const file = event.target.files?.[0];
                if (file) upload.mutate(file);
                event.target.value = "";
              }} />
          </div>
        )}
        {upload.error && <p role="alert">{upload.error.message}</p>}
      </section>
      <section aria-label="Incident timeline" className="space-y-2">
        <h3 className="font-semibold">Timeline</h3>
        {timeline.isPending && <p>Loading timeline…</p>}
        {timeline.error && <p role="alert">{timeline.error.message}</p>}
        <ol className="obs-timeline">
          {timeline.data?.map((event) => (
            <li key={event.version} className="obs-event">
              <p className="capitalize">{humanize(event.action)} · {humanize(event.status)}</p>
              {event.note && <p className="break-words">{event.note}</p>}
            </li>
          ))}
        </ol>
      </section>
    </article>
  );
}
