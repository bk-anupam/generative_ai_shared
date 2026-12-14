import { api, downloadPrivateFile, uploadFile } from "@/lib/api-client";

export type Role = "student" | "staff" | "admin";
export const rolePath: Record<Role, string> = {
  student: "/student",
  staff: "/department/workspace",
  admin: "/admin",
};
export const portalLogin: Record<Role, string> = {
  student: "/login/student",
  staff: "/login/department",
  admin: "/login/admin",
};
export type Action = "assign" | "acknowledge" | "start" | "propose_completion" | "verify" | "dispute" | "request_clarification" | "respond_clarification" | "cancel";

export interface CampusAccess {
  campus_id: string;
  campus_name: string;
  role: Role;
  is_demo: boolean;
  department_name: string | null;
}

export interface CampusCatalog {
  locations: { path: string[]; label: string }[];
  categories: Record<string, string>;
  departments: { id: string; name: string }[];
}

export interface Incident {
  id: string;
  category: string;
  description: string;
  location_label: string;
  status: string;
  version: number;
  department_name: string | null;
  work_status: string | null;
  approved_complaint?: { subject: string; body: string } | null;
  policy_version: string;
  routing_outcome: string;
  winning_policy_ids: string[];
}

export interface CampusEvent {
  version: number;
  action: string;
  status: string;
  note: string | null;
  created_at: string;
}

export interface CampusEvidence {
  id: string;
  kind: "report" | "completion";
}

export interface CampusNotice extends Omit<CampusEvent, "version" | "note"> {
  id: string;
  incident_id: string;
  is_read: boolean;
}

export interface KnowledgeCitation {
  id: string;
  title: string;
  version: number;
  source_url: string | null;
  excerpt: string;
  active: boolean;
}

export interface DraftFields {
  description: string;
  category: string;
  location: string | null;
  subject: string;
  body: string;
}

export interface AnalysisJob {
  id: string;
  status: "queued" | "running" | "retrying" | "completed" | "failed" | "cancelled";
  attempts: number;
  message: string | null;
}

export interface ComplaintWriting {
  subject: string;
  opening: string;
  requested_resolution: string;
  closing: string;
  sources: KnowledgeCitation[];
}

export interface ReportDraft {
  id: string;
  updated_at: string;
  expires_at: string;
  fields: DraftFields;
  photos: { mime_type: string; checksum: string }[];
  analysis: PerceptionResult | null;
  job: AnalysisJob | null;
  writing_job: AnalysisJob | null;
  writing: ComplaintWriting | null;
}

export interface PerceptionResult {
  run_id: string;
  suggestion: {
    category: string; observation: string; clarification: string | null;
    title?: string | null; subcategory?: string | null; possible_asset?: string | null;
    observed_evidence?: string | null; suggested_urgency?: string | null;
    uncertainty?: string | null; limitations?: string | null;
  };
}

export interface AgentRun {
  id: string;
  task: string;
  provider: string;
  model: string;
  status: string;
  used_image: boolean;
  error_code: string | null;
  steps: { node: string; status: "running" | "completed" | "failed"; attempt: number; at: string; duration_ms?: number | null; depends_on?: string | null }[];
  started_at: string;
  updated_at: string;
}

export interface RoutingPreview {
  outcome: string;
  policy_version: string;
  recommended_department: { id: string; name: string } | null;
  explanations: string[];
}

export const campusPath = (campusId: string) => `/campus/${campusId}`;

export const campusApi = {
  workspaces: () => api.get<CampusAccess[]>("/campus"),
  enrollStudent: () => api.post<CampusAccess[]>("/campus/enroll-student"),
  explorer: (path: string, location: string) => api.get<{
    location_label: string; categories: Record<string, number>; statuses: Record<string, number>;
    recurring_issues: { category: string; building: string; reports: number; open_reports: number }[];
  }>(`${path}/explorer${location ? `?location_id=${encodeURIComponent(location)}` : ""}`),
  knowledge: (path: string, query: string) => api.get<KnowledgeCitation[]>(`${path}/knowledge?q=${encodeURIComponent(query)}`),
  knowledgeHistory: (path: string) => api.get<KnowledgeCitation[]>(`${path}/knowledge/documents`),
  publishKnowledge: (path: string, data: { title: string; body: string; source_url: string | null }) =>
    api.post<KnowledgeCitation>(`${path}/knowledge/documents`, data),
  retireKnowledge: (path: string, id: string) => api.delete<void>(`${path}/knowledge/documents/${id}`),
  adminConfiguration: (path: string) => api.get<{ version: string; departments: unknown[]; policies: unknown[] }>(`${path}/admin-configuration`),
  publishConfiguration: (path: string, body: object) => api.put<{ version: string }>(`${path}/admin-configuration`, body),
  previewConfiguration: (path: string, body: object) => api.post<RoutingPreview>(`${path}/admin-configuration/preview`, body),
  searchDirectory: (path: string, term: string) => api.get<{
    id: string; kind: "asset" | "department" | "guidance"; title: string; detail: string;
  }[]>(`${path}/directory-search?q=${encodeURIComponent(term)}`),
  assetHistory: (path: string, asset: string) => api.get<{
    name: string; kind: string; location: string;
    reports: { id: string; category: string; location_label: string; status: string }[];
  }>(`${path}/assets/${asset}/history`),
  searchIncidents: (path: string, term: string) => api.get<{
    id: string; category: string; location_label: string; status: string;
  }[]>(`${path}/search?q=${encodeURIComponent(term)}`),
  reviewInsights: (path: string, body: object) => api.post<{
    priority: string; related_building_reports: number | null;
    possible_duplicates: { id: string; category: string; location_label: string; status: string }[];
  }>(`${path}/review-insights`, body),
  summary: (path: string) => api.get<Record<string, number>>(`${path}/summary`),
  agentRuns: (path: string) => api.get<AgentRun[]>(`${path}/agent-runs`),
  reportDraft: (path: string) => api.get<ReportDraft | null>(`${path}/report-draft`),
  saveReportDraft: (path: string, fields: DraftFields, files: File[]) => {
    const body = new FormData();
    body.set("state", JSON.stringify(fields));
    files.forEach((file) => body.append("files", file));
    return api.put<ReportDraft>(`${path}/report-draft`, body);
  },
  analyzeDraft: (path: string, draft: ReportDraft) =>
    api.post<AnalysisJob>(`${path}/report-draft/${draft.id}/analysis-jobs?updated_at=${encodeURIComponent(draft.updated_at)}`),
  queueWriting: (path: string, draft: ReportDraft, report: object) =>
    api.post<AnalysisJob>(`${path}/report-draft/${draft.id}/writing-jobs?updated_at=${encodeURIComponent(draft.updated_at)}`, report),
  cancelAnalysis: (path: string, draftId: string) =>
    api.delete<void>(`${path}/report-draft/${draftId}/analysis-jobs`),
  removeDraft: (path: string, draft: ReportDraft) =>
    api.delete<void>(`${path}/report-draft/${draft.id}?updated_at=${encodeURIComponent(draft.updated_at)}`),
  draftPhoto: (path: string, draftId: string, index: number) =>
    downloadPrivateFile(`${path}/report-draft/${draftId}/evidence/${index}`),
  analysisHealth: (path: string) => api.get<{ status: string; provider: string; model: string }>(`${path}/analysis-health`),
  analyze: (path: string, description: string, photo?: File) => {
    const body = new FormData();
    body.set("description", description);
    if (photo) body.set("file", photo);
    return api.post<PerceptionResult>(`${path}/analysis`, body);
  },
  catalog: (path: string) => api.get<CampusCatalog>(`${path}/catalog`),
  incidents: (path: string, offset: number) => api.get<Incident[]>(`${path}/incidents?offset=${offset}`),
  incident: (path: string, id: string) => api.get<Incident>(`${path}/incidents/${id}`),
  notices: (path: string) => api.get<CampusNotice[]>(`${path}/notifications`),
  markRead: (path: string, id?: string) => api.post<void>(
    `${path}/notifications/mark-read${id ? `?event_id=${encodeURIComponent(id)}` : ""}`,
  ),
  confirmedSubmit: (path: string, report: object, files: File[]) => {
    const body = new FormData();
    body.set("report", JSON.stringify(report));
    files.forEach((file) => body.append("files", file));
    return api.post<Incident>(`${path}/confirmed-incidents`, body);
  },
  draftLanguage: (path: string, body: object) => api.post<{ subject: string; opening: string; requested_resolution: string; closing: string; sources: KnowledgeCitation[] }>(`${path}/draft-language`, body),
  preview: (path: string, body: object) => api.post<RoutingPreview>(`${path}/routing-preview`, body),
  events: (path: string) => api.get<CampusEvent[]>(`${path}/events`),
  repairAdvice: (path: string) => api.post<{
    assessment: string; confidence: string; summary: string; visible_changes: string[]; uncertainties: string[];
  }>(`${path}/repair-advice`),
  evidence: (path: string) => api.get<CampusEvidence[]>(`${path}/evidence`),
  addPhoto: (path: string, photo: File, onProgress?: (percent: number) => void) =>
    uploadFile<CampusEvidence>(`${path}/evidence`, photo, { onProgress }),
  transition: (path: string, body: object) => api.post<Incident>(`${path}/transitions`, body),
};
