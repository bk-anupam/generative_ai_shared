"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";

import { campusApi } from "@/features/campus/api";
import { useHydrationSafeQuery } from "@/lib/hydration";

export function CampusKnowledge({ path }: { path: string }) {
  const [query, setQuery] = useState("");
  const [term, setTerm] = useState("");
  const history = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "knowledge-history"],
    queryFn: () => campusApi.knowledgeHistory(path),
  }));
  const results = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", path, "knowledge", term],
    queryFn: () => campusApi.knowledge(path, term),
    enabled: term.length >= 3,
  }));
  const publish = useMutation({
    mutationFn: (data: { title: string; body: string; source_url: string | null }) =>
      campusApi.publishKnowledge(path, data),
    onSuccess: () => { void history.refetch(); if (term) void results.refetch(); },
  });
  const retire = useMutation({
    mutationFn: (id: string) => campusApi.retireKnowledge(path, id),
    onSuccess: () => { void history.refetch(); if (term) void results.refetch(); },
  });
  return <section className="campus-panel obs-knowledge" aria-labelledby="knowledge-heading">
    <h2 id="knowledge-heading">Campus knowledge</h2>
    <form className="obs-knowledge-search" onSubmit={(event) => { event.preventDefault(); setTerm(query.trim()); }}>
      <label className="campus-field">Search published guidance
        <input value={query} onChange={(event) => setQuery(event.target.value)} maxLength={180} />
      </label>
      <button type="submit" className="campus-button" disabled={query.trim().length < 3}>Search</button>
    </form>
    {term && results.isFetching && <p role="status">Searching campus guidance...</p>}
    {term && results.data?.length === 0 && <p>No published sources match this search.</p>}
    {!!results.data?.length && <ul className="obs-knowledge-results">
      {results.data.map((source) => <li key={source.id} className="obs-assist">
        <strong>{source.title} &middot; v{source.version}</strong>
        <p>{source.excerpt}</p>
        {source.source_url && <a className="underline" href={source.source_url} target="_blank" rel="noreferrer">Open source</a>}
      </li>)}
    </ul>}
    <details className="obs-assist">
      <summary className="cursor-pointer font-semibold">Publish guidance</summary>
      <p>Publishing a matching title creates a new version and retires the previous one.</p>
      <form className="obs-knowledge" method="post" onSubmit={(event) => {
        event.preventDefault();
        const form = event.currentTarget;
        const fields = new FormData(form);
        publish.mutate({
          title: String(fields.get("title")), body: String(fields.get("body")),
          source_url: String(fields.get("source_url")).trim() || null,
        }, { onSuccess: () => form.reset() });
      }}>
        <label className="campus-field">Document title<input name="title" required minLength={3} maxLength={160} /></label>
        <label className="campus-field">Source URL (optional)<input name="source_url" type="url" maxLength={2048} /></label>
        <label className="campus-field">Approved text<textarea name="body" required minLength={20} maxLength={20000} rows={5} /></label>
        <button type="submit" className="campus-button" disabled={publish.isPending}>Publish document</button>
      </form>
    </details>
    {publish.isSuccess && <p role="status">Document published.</p>}
    {(results.error || history.error || publish.error || retire.error) &&
      <p role="alert">{(results.error ?? history.error ?? publish.error ?? retire.error)?.message}</p>}
    <h3>Version history</h3>
    {history.isPending && <p role="status">Loading documents...</p>}
    {history.data?.length === 0 && <p>No campus documents have been published.</p>}
    {!!history.data?.length && <ul className="obs-knowledge-results">
      {history.data.map((source) => <li key={source.id} className="obs-knowledge-version">
        <span>{source.title} &middot; v{source.version}</span>
        {source.active
          ? <button type="button" className="obs-chip" disabled={retire.isPending} onClick={() => retire.mutate(source.id)}>Retire version {source.version}</button>
          : <small>Archived</small>}
      </li>)}
    </ul>}
  </section>;
}
