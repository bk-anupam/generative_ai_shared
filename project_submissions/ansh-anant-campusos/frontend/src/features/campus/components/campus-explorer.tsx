"use client";

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { CampusConfiguration } from "@/features/campus/components/campus-configuration";
import { CampusKnowledge } from "@/features/campus/components/campus-knowledge";
import { campusApi } from "@/features/campus/api";
import { useHydrationSafeQuery } from "@/lib/hydration";

export function CampusExplorer({ path }: { path: string }) {
  const [location, setLocation] = useState("");
  const catalog = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "catalog"],
    queryFn: () => campusApi.catalog(path),
  }));
  const explorer = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "explorer", location],
    queryFn: () => campusApi.explorer(path, location),
  }));
  return <div className="space-y-5"><section className="campus-panel obs-explorer" aria-label="Campus location intelligence">
    <label className="campus-field">Browse campus locations
      <select value={location} onChange={(event) => setLocation(event.target.value)} disabled={catalog.isPending}>
        <option value="">Entire campus</option>
        {catalog.data?.locations.map((option) => (
          <option key={option.path.at(-1)} value={option.path.at(-1)}>{option.label}</option>
        ))}
      </select>
    </label>
    {(catalog.error || explorer.error) && <p role="alert">{(catalog.error ?? explorer.error)?.message}</p>}
    {explorer.isPending && <p role="status">Loading location activity...</p>}
    {explorer.data && <>
      <h2>{explorer.data.location_label}</h2>
      {!Object.keys(explorer.data.categories).length && <p>No incidents recorded for this location.</p>}
      <div className="obs-explorer-charts">
        {([
          ["Issue categories", explorer.data.categories],
          ["Current statuses", explorer.data.statuses],
        ] as const).map(([title, counts]) => {
          const entries = Object.entries(counts);
          const max = Math.max(1, ...entries.map(([, count]) => count));
          return <section key={String(title)} className="obs-assist">
            <h3>{String(title)}</h3>
            <ul>{entries.sort(([, a], [, b]) => b - a).map(([label, count]) => (
              <li key={label}><span>{label.replaceAll("_", " ")}</span>
                <meter min={0} max={max} value={count} aria-label={`Incidents for ${label}`} />
                <strong>{count}</strong>
              </li>
            ))}</ul>
          </section>;
        })}
      </div>
      <section className="obs-assist">
        <h3 className="font-semibold">Repeat reports in the last 30 days</h3>
        <p>Reports grouped by issue type and building for review.</p>
        {explorer.data.recurring_issues.length === 0 ? <p>No groups with two or more reports.</p> :
          <ul>{explorer.data.recurring_issues.map((item, index) => (
            <li className="obs-knowledge-version" key={index}>
              <span>{item.category} &middot; {item.building}</span>
              <span>{item.reports} reports &middot; {item.open_reports} open</span>
            </li>
          ))}</ul>}
      </section>
    </>}
  </section><CampusKnowledge path={path} /><CampusConfiguration path={path} catalog={catalog.data} /></div>;
}
