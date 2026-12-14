"use client";

import { zodResolver } from "@hookform/resolvers/zod";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, BedDouble, Camera, Armchair, Droplet, GraduationCap, Plus as PlusIcon, Shield, Sparkles, Utensils, WashingMachine, Wifi, X, Zap } from "lucide-react";
import Image from "next/image";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { useForm, useWatch } from "react-hook-form";
import { z } from "zod";

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { campusApi, type CampusCatalog, type Incident, type ReportDraft } from "@/features/campus/api";
import { useHydrated, useHydrationSafeQuery } from "@/lib/hydration";

const reportSchema = z.object({
  category: z.string().min(1, "Choose an issue type."),
  location: z.string().min(1, "Choose a campus location."),
  description: z.string().trim().min(1, "Describe what happened.").max(5000),
});
type ReportForm = z.infer<typeof reportSchema>;

function isProcessing(status?: string) {
  return status === "queued" || status === "running" || status === "retrying";
}

function reportPayload(values: ReportForm, catalog: CampusCatalog) {
  const option = catalog.locations.find((item) => item.path.at(-1) === values.location);
  if (!option) throw new Error("Select a location from the campus catalog.");
  const [campus_id, building_id, floor_id, room_id] = option.path;
  return {
    category: values.category, description: values.description,
    location: { campus_id, building_id, floor_id, room_id },
  };
}

export function CampusReport({
  path, catalog, onSubmitted,
}: { path: string; catalog: CampusCatalog; onSubmitted: (incident: Incident, photoFailed: boolean) => void }) {
  const form = useForm<ReportForm>({ resolver: zodResolver(reportSchema) });
  const values = useWatch({ control: form.control });
  const hydrated = useHydrated();
  const request = useRef<{ payload: string; id: string } | null>(null);
  const [photos, setPhotos] = useState<{ file: File; src: string }[]>([]);
  const photoUrls = useRef(new Set<string>());
  useEffect(() => {
    const urls = photoUrls.current;
    return () => { urls.forEach((src) => URL.revokeObjectURL(src)); };
  }, []);
  const [photoError, setPhotoError] = useState("");
  const [sensitive, setSensitive] = useState(false);
  const [editedComplaint, setEditedComplaint] = useState<{ subject: string; body: string } | null>(null);
  const [step, setStep] = useState(0);
  const [useStandardDraft, setUseStandardDraft] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const camera = useRef<HTMLInputElement>(null);
  const health = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "analysis-health"],
    queryFn: () => campusApi.analysisHealth(path),
    staleTime: 30_000,
  }));
  const queryClient = useQueryClient();
  const draftKey = ["campus", path, "report-draft"];
  const draft = useHydrationSafeQuery(useQuery({
    queryKey: draftKey,
    queryFn: () => campusApi.reportDraft(path),
    refetchInterval: ({ state }) =>
      isProcessing(state.data?.job?.status) || isProcessing(state.data?.writing_job?.status) ? 1500 : false,
  }));
  const [currentDraft, setCurrentDraft] = useState<ReportDraft | null>(null);
  function previewPhoto(file: File) {
    const src = URL.createObjectURL(file);
    photoUrls.current.add(src);
    return { file, src };
  }
  const save = useMutation({
    mutationFn: (files: File[]) => {
      const fields = form.getValues();
      return campusApi.saveReportDraft(path, {
        description: fields.description ?? "",
        category: fields.category ?? "",
        location: fields.location || null,
        subject: editedComplaint?.subject ?? "",
        body: editedComplaint?.body ?? "",
      }, files);
    },
    onSuccess: (stored) => {
      setCurrentDraft(stored);
      queryClient.setQueryData(draftKey, stored);
    },
  });
  const restore = useMutation({
    mutationFn: async (stored: ReportDraft) => {
      const files = await Promise.all(stored.photos.map(async ({ mime_type }, index) => {
        const blob = await campusApi.draftPhoto(path, stored.id, index);
        const extension = mime_type === "image/jpeg" ? "jpg" : mime_type.split("/")[1];
        return new File([blob], `draft-photo-${index + 1}.${extension}`, { type: mime_type });
      }));
      return { stored, files };
    },
    onSuccess: ({ stored, files }) => {
      setCurrentDraft(stored);
      form.reset({
        description: stored.fields.description, category: stored.fields.category,
        location: stored.fields.location ?? "",
      });
      setEditedComplaint(stored.fields.subject || stored.fields.body
        ? { subject: stored.fields.subject, body: stored.fields.body } : null);
      setPhotos(files.map(previewPhoto));
      if (stored.fields.category && stored.fields.location && stored.fields.description.trim()) {
        setStep(3);
        preview.mutate({ restored: stored });
      } else {
        setStep(1);
      }
    },
  });
  const discard = useMutation({
    mutationFn: (stored: ReportDraft) => campusApi.removeDraft(path, stored),
    onSuccess: () => { void draft.refetch(); },
  });
  function addPhotos(files: FileList | null) {
    if (!files?.length) return;
    const items = Array.from(files);
    if (items.some((file) => !["image/jpeg", "image/png", "image/webp"].includes(file.type) || file.size > 10 * 1024 * 1024)) {
      setPhotoError("Choose JPEG, PNG, or WebP photos up to 10 MB each.");
      return;
    }
    if ([...photos.map(({ file }) => file), ...items].reduce((sum, file) => sum + file.size, 0) > 10 * 1024 * 1024) {
      setPhotoError("Keep the combined photo size under 10 MB.");
      return;
    }
    setPhotoError(photos.length + items.length > 5 ? "You can attach up to five photos." : "");
    const additions = items.slice(0, 5 - photos.length).map(previewPhoto);
    const nextPhotos = [...photos, ...additions];
    setPhotos(nextPhotos);
    setEditedComplaint(null);
    if (!photos.length && additions.length) {
      setStep(1);
      analysis.mutate(nextPhotos.map(({ file }) => file));
    } else if (additions.length) {
      save.mutate(nextPhotos.map(({ file }) => file));
    }
  }
  const analysis = useMutation({
    mutationFn: async (files: File[]) => {
        const description = form.getValues("description")?.trim();
      if (!description && !files.length) throw new Error("Attach a photo or describe the issue.");
      const stored = await save.mutateAsync(files);
      return { stored, job: await campusApi.analyzeDraft(path, stored) };
    },
    onSuccess: ({ stored, job }) => {
      queryClient.setQueryData(draftKey, { ...stored, job });
    },
  });
  const cancel = useMutation({
    mutationFn: (draftId: string) => campusApi.cancelAnalysis(path, draftId),
    onSuccess: () => { void draft.refetch();
    },
  });
  const preview = useMutation({
    mutationFn: async ({ restored }: { restored?: ReportDraft }) => {
      const values = reportSchema.parse(form.getValues());
      const payload = reportPayload(values, catalog);
      const result = await campusApi.preview(path, payload);
      return { values, result, restored };
    },
    onSuccess: ({ values, result, restored }) => {
      if (result.outcome !== "INVALID_INPUT") insights.mutate(values);
      if (result.recommended_department && (health.data?.status === "available" || restored)) {
        drafting.mutate({ values, restored });
      }
    },
  });
  const insights = useMutation({
    mutationFn: (values: ReportForm) => campusApi.reviewInsights(path, reportPayload(values, catalog)),
  });
  const drafting = useMutation({
    mutationFn: async ({ values, restored }: { values: ReportForm; restored?: ReportDraft }) => {
      const stored = restored ?? await save.mutateAsync(photos.map(({ file }) => file));
      const job = await campusApi.queueWriting(path, stored, reportPayload(values, catalog));
      return { stored, job };
    },
    onSuccess: ({ stored, job }) => {
      queryClient.setQueryData(draftKey, {
        ...stored, writing_job: job,
        writing: stored.writing_job?.id === job.id ? stored.writing : null,
      });
    },
  });
  const submission = useMutation({
    mutationFn: async (values: ReportForm) => {
      if (!currentPreview || !complaint || writingPending) throw new Error("Review the complaint before sending.");
      const files = photos.map(({ file }) => file);
      const evidence_sha256 = await Promise.all(files.map(async (file) => {
        const digest = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
        return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
      }));
      const body = {
        ...reportPayload(values, catalog),
        approved_complaint: {
          subject: complaint.subject.trim(), body: complaint.body.trim(), evidence_sha256,
          department_id: currentPreview.recommended_department?.id ?? null,
          policy_version: currentPreview.policy_version,
        },
      };
      const payload = JSON.stringify(body);
      if (request.current?.payload !== payload) request.current = { payload, id: crypto.randomUUID() };
      return campusApi.confirmedSubmit(path, { ...body, request_id: request.current.id }, files);
    },
    onSuccess: async (incident) => {
      if (currentDraft) await campusApi.removeDraft(path, currentDraft).catch(() => undefined);
      onSubmitted(incident, false);
      request.current = null;
      form.reset();
      setPhotos([]);
      photoUrls.current.forEach((src) => URL.revokeObjectURL(src));
      photoUrls.current.clear();
      setEditedComplaint(null);
      setCurrentDraft(null);
      setStep(0);
      analysis.reset();
      preview.reset();
    },
  });
  const errors = form.formState.errors;
  const invalid = Object.values(errors).find(Boolean)?.message;
  const activeDraft = currentDraft?.id === draft.data?.id &&
    currentDraft?.updated_at === draft.data?.updated_at &&
    (values.description ?? "") === draft.data?.fields.description ? draft.data : null;
  const job = activeDraft?.job;
  const suggestion = activeDraft?.analysis?.suggestion;
  const processing = analysis.isPending || isProcessing(job?.status);
  const currentPreview = preview.data && preview.data.values.category === values.category
    && preview.data.values.location === values.location
    && preview.data.values.description === values.description?.trim() ? preview.data.result : null;
  const writing = useStandardDraft ? null : activeDraft?.writing;
  const writingPending = !useStandardDraft && (drafting.isPending || isProcessing(activeDraft?.writing_job?.status));
  const shortcuts = [
    ["Hostel", "hostel-maintenance", BedDouble], ["Wi-Fi", "wifi-network", Wifi],
    ["Classroom", "classroom-infrastructure", GraduationCap], ["Furniture", "furniture-damage", Armchair],
    ["Electrical", "electrical", Zap], ["Water", "plumbing-water", Droplet],
    ["Food", "dining-sanitation", Utensils], ["Laundry", "laundry", WashingMachine], ["Other", "other", PlusIcon],
  ] as const;
  const selectedLocation = catalog.locations.find((item) => item.path.at(-1) === values.location);
  const locationLabel = selectedLocation?.label;
  const recipient = currentPreview?.recommended_department?.name ?? "Campus Operations";
  const complaint = currentPreview && (editedComplaint ?? {
    subject: writing?.subject ?? `Campus issue report - ${catalog.categories[values.category ?? ""] ?? "Campus issue"}`,
    body: `Dear ${recipient} Team,\n\n${writing?.opening ?? "I would like to report a campus issue."}\n\nConfirmed location: ${locationLabel}.\n\n${values.description?.trim()}${photos.length ? `\n\nAttached photos: ${photos.length}.` : ""}\n\n${writing?.requested_resolution ?? "Please review the issue and arrange appropriate follow-up."}\n\n${writing?.closing ?? "Thank you."}`,
  });
  const readyForReview = !!values.description?.trim() && !!values.category && !!values.location;
  return (
    <form className="obs-composer" data-review={step > 0} onSubmit={form.handleSubmit((values) => {
      if (!sensitive && step === 3) submission.mutate(values);
    })}>
      <header className="obs-section-heading">
        <div><span className="obs-feature-icon"><Sparkles size={16} aria-hidden /></span><h2>See a problem? Show us.</h2></div>
        <button type="button" className="obs-chip" aria-expanded={sensitive} onClick={() => setSensitive(!sensitive)}><Shield size={14} aria-hidden /> Privacy</button>
      </header>
      {health.data && <p className="obs-provider-status" data-state={health.data.status}>
        {{ available: "Vision model available", unavailable: "AI unavailable", model_missing: "Vision model missing", vision_unsupported: "Configured model has no vision support", mock: "Mock demo mode", timeout: "AI health check timed out" }[health.data.status] ?? "AI status unknown"}
      </p>}
      {sensitive ? <div className="obs-assist" role="status">For confidential grievances, use your institution&apos;s private support channel. For urgent danger or a medical emergency, seek immediate human assistance.</div> :
      <fieldset disabled={!hydrated || submission.isPending || save.isPending || restore.isPending} className="obs-composer-inner">
        {!currentDraft && draft.data && !photos.length && !values.description && (
          <div className="obs-assist">
            <p>You have a saved private report.</p>
            <div className="obs-step-actions">
              <button type="button" className="obs-chip" disabled={discard.isPending} onClick={() => restore.mutate(draft.data!)}>Resume saved draft</button>
              <button type="button" className="obs-chip" disabled={discard.isPending} onClick={() => discard.mutate(draft.data!)}>Discard saved draft</button>
            </div>
          </div>
        )}
        {step > 0 && <ol className="obs-steps" aria-label="Report steps">{["Describe", "AI review", "Location", "Submit"].map((label,index) => <li key={label} aria-current={index === step ? "step" : undefined}>{label}</li>)}</ol>}
        {(step === 0 || step === 1) && (
          <div className={step === 1 ? "obs-analysis-grid" : ""}>
            <div className="obs-report-inputs">
              {step === 0 && <p className="obs-composer-lead">Upload a photo for an issue suggestion, or describe what happened.</p>}
              <div className="obs-dropzone" onDragOver={(event) => event.preventDefault()} onDrop={(event) => {
                event.preventDefault();
                if (!submission.isPending) addPhotos(event.dataTransfer.files);
              }}>
                <input ref={picker} type="file" hidden multiple accept="image/jpeg,image/png,image/webp" onChange={(event) => {
                  addPhotos(event.target.files); event.target.value = "";
                }} />
                <input ref={camera} type="file" hidden accept="image/*" capture="environment" onChange={(event) => {
                  addPhotos(event.target.files); event.target.value = "";
                }} />
                {photos.length ? <ul className="obs-photo-previews">{photos.map(({ file, src }, index) => <li key={src}>
                  <Image src={src} alt={file.name} width={440} height={235} unoptimized />
                  <button type="button" className="obs-chip" aria-label={`Remove ${file.name}`} onClick={() => {
                    URL.revokeObjectURL(src);
                    photoUrls.current.delete(src);
                    const remaining = photos.filter((item) => item.src !== src);
                    setPhotos(remaining);
                                    setEditedComplaint(null);
                    if (index === 0) {
                      analysis.reset();
                      if (remaining[0]) analysis.mutate(remaining.map(({ file }) => file));
                      else save.mutate([]);
                    }
                    else save.mutate(remaining.map(({ file }) => file));
                  }}><X size={14} aria-hidden /></button>
                </li>)}</ul> : <div className="obs-drop-symbol" aria-hidden="true"><Camera size={26} /></div>}
                <button type="button" className="campus-button" onClick={() => picker.current?.click()}>{photos.length ? "Add photos" : "Upload a photo"}</button>
                <button type="button" className="obs-chip obs-camera" onClick={() => camera.current?.click()}>Take a photo</button>
                {!photos.length && <p>Drag a JPEG, PNG or WebP here</p>}
              </div>
              {photoError && <p role="alert">{photoError}</p>}
              <label className="campus-field" htmlFor="obs-description">What happened?</label>
              <textarea id="obs-description" rows={2} maxLength={5000} placeholder="Add context, or describe an issue without a photo"
                {...form.register("description", { onChange: () => { analysis.reset(); preview.reset(); setEditedComplaint(null); } })}
                aria-invalid={!!errors.description} />
              {step === 0 && <div className="obs-composer-tools">
                <button type="button" className="obs-chip" disabled={!values.description?.trim()} onClick={() => {
                  setStep(1); analysis.mutate([]);
                }}>Continue with text <ArrowRight size={15} aria-hidden /></button>
              </div>}
            </div>
          {step === 1 && <div className="obs-analysis-result">
          <h3>Review the issue</h3>
            <p className="obs-analysis-note">Check the suggestion and choose the issue type.</p>
          <div className="obs-assist">
            <button type="button" className="obs-chip" disabled={processing || (!photos.length && !values.description?.trim())} onClick={() => analysis.mutate(photos.map(({ file }) => file))}><Sparkles size={15} aria-hidden />{processing ? "Analysis pending" : "Retry analysis"}</button>
            {processing && <p role="status">{job?.status === "running" ? "Analyzing evidence..." : job?.status === "retrying" ? "Analysis will retry shortly..." : "Waiting for the analysis worker..."}</p>}
            {isProcessing(job?.status) && currentDraft && <button type="button" className="obs-chip" disabled={cancel.isPending} onClick={() => cancel.mutate(currentDraft.id)}>Cancel analysis</button>}
            {job?.status === "failed" && <p role="alert">{job.message}</p>}
            {cancel.error && <p role="alert">{cancel.error.message}</p>}
            {analysis.error && <p role="alert">{analysis.error.message}</p>}
            {suggestion && <div className="obs-suggestion" aria-label="AI suggestion">
              {suggestion.title && <h3>{suggestion.title}</h3>}
              <p>{suggestion.observation}</p>
              {[
                ["Visible evidence", suggestion.observed_evidence], ["Possible asset", suggestion.possible_asset],
                ["Suggested urgency", suggestion.suggested_urgency], ["Missing information", suggestion.clarification],
                ["Uncertainty", suggestion.uncertainty], ["Limitations", suggestion.limitations],
              ].map(([label, value]) => value && <p key={label}><strong>{label}</strong> {value}</p>)}
              <button type="button" className="obs-chip" onClick={() => {
                form.setValue("category", suggestion.category, { shouldValidate: true });
                if (!form.getValues("description")?.trim()) form.setValue("description", suggestion.observation);
              }}>Use {catalog.categories[suggestion.category] ?? "Other"}</button>
            </div>}
          </div>
          <Select value={values.category ?? ""} onValueChange={(value) => { form.setValue("category", value, {shouldValidate:true}); setEditedComplaint(null); }}>
            <SelectTrigger aria-label="Issue type" className="obs-select"><SelectValue placeholder="Choose issue type" /></SelectTrigger>
            <SelectContent position="popper">{Object.entries(catalog.categories).map(([key,label]) => <SelectItem key={key} value={key}>{label}</SelectItem>)}</SelectContent>
          </Select>
          <div className="obs-step-actions"><button type="button" className="obs-chip" onClick={() => setStep(0)}>Back</button><button type="button" className="campus-button" disabled={!values.category || !values.description?.trim()} onClick={() => setStep(2)}>Confirm location <ArrowRight size={15} aria-hidden /></button></div>
          </div>}
          </div>
        )}
        {step === 0 && <details><summary className="cursor-pointer text-sm">Browse issue types</summary><div className="obs-shortcuts mt-2">{shortcuts.filter(([,category]) => category in catalog.categories).map(([label,category,Icon]) =>
          <button key={category} type="button" className="obs-chip" aria-pressed={values.category === category}
            onClick={() => { form.setValue("category", category); document.getElementById("obs-description")?.focus(); }}>
            <Icon size={14} aria-hidden />{label}
          </button>
        )}</div></details>}
        {step === 2 && <>
          <Select value={values.location ?? ""} onValueChange={(value) => { form.setValue("location", value, {shouldValidate:true}); setEditedComplaint(null); }}>
            <SelectTrigger aria-label="Campus location" className="obs-select"><SelectValue placeholder="Choose campus location" /></SelectTrigger>
            <SelectContent position="popper">{catalog.locations.map(({path,label}) => <SelectItem key={path.at(-1)} value={path.at(-1)!}>{label}</SelectItem>)}</SelectContent>
          </Select>
          <div className="obs-step-actions"><button type="button" className="obs-chip" onClick={() => setStep(1)}>Back</button><button type="button" className="campus-button" disabled={!readyForReview} onClick={() => { drafting.reset(); insights.reset(); setUseStandardDraft(false); setStep(3); preview.mutate({}); }}>Review report <ArrowRight size={15} aria-hidden /></button></div>
        </>}
        {step === 3 && <>
          <div className="obs-review-grid">
          {complaint && <div className="obs-complaint-fields">
            <p>{writingPending ? isProcessing(activeDraft?.writing_job?.status) ? "Preparing a draft in the background..." : "Saving report for drafting..." : writing && !editedComplaint ? "Draft written with AI assistance." : "Review the complaint before sending."}</p>
            {writingPending && <button type="button" className="obs-chip justify-self-start" onClick={() => setUseStandardDraft(true)}>Use standard draft now</button>}
            {!!writing?.sources.length && <details><summary>Campus guidance consulted</summary>
              <ul>{writing.sources.map((source) => <li key={source.id}>
                {source.source_url ? <a className="underline" href={source.source_url} rel="noreferrer" target="_blank">{source.title}</a> : source.title}
                {" "}(version {source.version})
              </li>)}</ul>
            </details>}
            <p>Delivery to {currentPreview?.recommended_department ? "the internal department queue" : "the internal administrator triage queue"}.</p>
            <label className="campus-field">Complaint subject
              <input value={complaint.subject} maxLength={200} onChange={(event) => setEditedComplaint({ ...complaint, subject: event.target.value })} />
            </label>
            <label className="campus-field">Complaint body
              <textarea value={complaint.body} rows={6} maxLength={10000} onChange={(event) => setEditedComplaint({ ...complaint, body: event.target.value })} />
            </label>
          </div>}
          {preview.isPending && <p role="status">Checking campus routing...</p>}
          {(drafting.error || activeDraft?.writing_job?.status === "failed") && <p role="status">The standard complaint draft is available.</p>}
          {preview.error && <p role="alert">{preview.error.message}</p>}
          <aside className="obs-review-context" aria-label="Complaint context">
            {!!photos.length && <Image className="obs-review-photo" src={photos[0].src} alt="First attached photo" width={400} height={225} unoptimized />}
          <dl className="obs-review">
            <div><dt>Issue</dt><dd>{values.category && catalog.categories[values.category]}</dd></div>
            <div><dt>Location</dt><dd>{locationLabel}</dd></div>
            <div><dt>Evidence</dt><dd>{photos.length} {photos.length === 1 ? "photo" : "photos"}</dd></div>
          </dl>
          {currentPreview && <div role="status" className="obs-assist">
            <strong>{currentPreview.recommended_department?.name ?? (currentPreview.outcome === "INVALID_INPUT" ? "Check the location" : "Manual triage")}</strong>
            <p>{currentPreview.explanations[0]}</p>
            {insights.data && <p>{insights.data.priority}</p>}
            {!!insights.data?.related_building_reports && <p>{insights.data.related_building_reports} similar reports by category in this building over the last 30 days.</p>}
          </div>}
          {!!insights.data?.possible_duplicates?.length && <section className="obs-assist" aria-label="Possible duplicate reports">
            <strong>You may have reported this already</strong>
            <p>Check your open reports before sending another request.</p>
            <ul>
              {insights.data.possible_duplicates.map((match) => <li key={match.id}>
                <Link className="underline" target="_blank" rel="noopener noreferrer"
                  href={{ pathname: "/student", query: { campus: selectedLocation?.path[0], view: "incident", incident: match.id } }}>
                  {match.category} / {match.location_label} / {match.status.replaceAll("_", " ")} (opens in a new tab)
                </Link>
              </li>)}
            </ul>
          </section>}
          </aside>
          </div>
          <div className="obs-step-actions"><button type="button" className="obs-chip" onClick={() => setStep(2)}>Back</button>
            <button type="submit" className="campus-button" disabled={writingPending || !complaint || complaint.subject.trim().length < 5 || complaint.body.trim().length < 20 || currentPreview?.outcome === "INVALID_INPUT"}>{submission.isPending ? "Sending..." : "Confirm & Send"}</button>
          </div>
        </>}
      </fieldset>}
      {!sensitive && (values.description || photos.length > 0) && <div className="obs-step-actions">
        <button type="button" className="obs-chip" disabled={!hydrated || submission.isPending || analysis.isPending || save.isPending}
          onClick={() => save.mutate(photos.map(({ file }) => file))}>Save private draft</button>
        {save.isPending ? <span role="status">Saving private draft...</span> : save.isSuccess && <span>Draft saved</span>}
      </div>}
      {save.error && !analysis.error && <p role="alert">{save.error.message}</p>}
      {restore.error && <p role="alert">{restore.error.message}</p>}
      {discard.error && <p role="alert">{discard.error.message}</p>}
      {invalid && <p role="alert">{invalid}</p>}
      {submission.error && <p role="alert">{submission.error.message}</p>}
    </form>
  );
}
