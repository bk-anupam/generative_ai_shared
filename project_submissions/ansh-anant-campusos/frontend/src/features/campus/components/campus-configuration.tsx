"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { campusApi, type CampusCatalog } from "@/features/campus/api";
import { useHydrationSafeQuery } from "@/lib/hydration";

export function CampusConfiguration({ path, catalog }: { path: string; catalog?: CampusCatalog }) {
  const [open, setOpen] = useState(false);
  const [editor, setEditor] = useState<{ text: string; baseVersion: string } | null>(null);
  const [category, setCategory] = useState("");
  const [location, setLocation] = useState("");
  const settings = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "admin-configuration"],
    queryFn: () => campusApi.adminConfiguration(path),
    enabled: open,
  }));
  function changes() {
    if (!settings.data) throw new Error("Load the current version first.");
    return { expected_version: editor?.baseVersion ?? settings.data.version, configuration: editor ? JSON.parse(editor.text) : settings.data };
  }
  const publish = useMutation({
    mutationFn: () => campusApi.publishConfiguration(path, changes()),
    onSuccess: async () => { await settings.refetch(); setEditor(null); preview.reset(); },
  });
  const preview = useMutation({
    mutationFn: () => {
      const option = catalog?.locations.find((entry) => entry.path.at(-1) === location);
      if (!option) throw new Error("Select a campus location.");
      const [campus_id, building_id, floor_id, room_id] = option.path;
      return campusApi.previewConfiguration(path, {
        ...changes(),
        report: { category, location: { campus_id, building_id, floor_id, room_id }, description: "Sample routing preview" },
      });
    },
  });
  return <details className="campus-panel obs-knowledge" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary className="cursor-pointer text-lg font-semibold">Departments and routing policies</summary>
    <p>Edit the current configuration as JSON, test it with a sample issue, then publish under a new version.</p>
    {settings.isFetching && <p role="status">Loading configuration...</p>}
    {settings.data && <>
      <label className="campus-field">Configuration JSON
        <textarea rows={14} className="font-mono" value={editor?.text ?? JSON.stringify(settings.data, null, 2)}
          onChange={(event) => { setEditor({ text: event.target.value, baseVersion: editor?.baseVersion ?? settings.data!.version }); preview.reset(); publish.reset(); }} />
      </label>
      <div className="obs-knowledge-search">
        <label className="campus-field">Sample issue type
          <select value={category} onChange={(event) => {setCategory(event.target.value); preview.reset();}}>
            <option value="">Choose category</option>
            {Object.entries(catalog?.categories ?? {}).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
        </label>
        <button type="button" className="campus-outline" disabled={!category || !location || preview.isPending || publish.isPending}
          onClick={() => preview.mutate()}>Test routing</button>
      </div>
      <label className="campus-field">Sample location
        <select value={location} onChange={(event) => {setLocation(event.target.value); preview.reset();}}>
          <option value="">Choose location</option>
          {catalog?.locations.map((entry) => <option key={entry.path.at(-1)} value={entry.path.at(-1)}>{entry.label}</option>)}
        </select>
      </label>
      {preview.data && <p role="status">{preview.data.recommended_department?.name ?? preview.data.outcome.replaceAll("_", " ")}. {preview.data.explanations[0]}</p>}
      <button type="button" className="campus-button" disabled={!editor || publish.isPending || preview.isPending}
        onClick={() => { if (window.confirm("Publish this campus routing configuration?")) publish.mutate(); }}>Publish configuration</button>
      {publish.data && <p role="status">Published version {publish.data.version}.</p>}
    </>}
    {(settings.error || publish.error || preview.error) &&
      <p role="alert">{(settings.error ?? publish.error ?? preview.error)?.message}</p>}
  </details>;
}
