"use client";

import { Bell, Command, LayoutDashboard, Map, List, LogOut, Moon, PanelLeftClose, Plus, Search, Sparkles, Sun } from "lucide-react";
import Link from "next/link";
import { Dialog } from "radix-ui";
import { useDeferredValue, useEffect, useState, type ReactNode } from "react";

import { useQuery } from "@tanstack/react-query";
import { useHydrationSafeQuery } from "@/lib/hydration";
import { campusApi, campusPath, rolePath, type Role } from "@/features/campus/api";

export type CampusView = "overview" | "report" | "requests" | "updates" | "incident" | "explorer";

export function workspaceLink(role: Role, campus: string, view: CampusView) {
  if (role === "admin" && view === "explorer") return `/admin/explorer?campus=${campus}`;
  return `${rolePath[role]}?campus=${campus}${view === "overview" ? "" : `&view=${view}`}`;
}

export function ObsidianShell({
  role, view, campus, title, person, dark, onTheme, onLogout, signingOut, studio, children,
}: {
  role: Role; view: CampusView; campus: string; title: string; person?: string;
  dark: boolean; onTheme: () => void; onLogout: () => void; signingOut: boolean;
  studio?: boolean; children: ReactNode;
}) {
  const [collapsed, setCollapsed] = useState(false);
  const [palette, setPalette] = useState(false);
  const [term, setTerm] = useState("");
  const searchTerm = useDeferredValue(term.trim());
  const incidents = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", campus, role, "search", searchTerm],
    queryFn: () => campusApi.searchIncidents(campusPath(campus), searchTerm),
    enabled: palette && Boolean(campus) && searchTerm.length >= 3,
  }));
  const [assetId, setAssetId] = useState<string | null>(null);
  const directory = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", campus, role, "directory-search", searchTerm],
    queryFn: () => campusApi.searchDirectory(campusPath(campus), searchTerm),
    enabled: palette && Boolean(campus) && searchTerm.length >= 3,
  }));
  const asset = useHydrationSafeQuery(useQuery({
    queryKey: ["campus", campus, role, "asset-history", assetId],
    queryFn: () => campusApi.assetHistory(campusPath(campus), assetId!),
    enabled: palette && Boolean(campus) && !!assetId,
  }));
  useEffect(() => {
    function shortcut(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        setPalette((value) => !value);
      }
    }
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, []);
  const routes = [
    { key: "overview", title: "Overview", icon: LayoutDashboard, href: workspaceLink(role, campus, "overview") },
    ...(role === "student" ? [{ key: "report", title: "New report", icon: Plus, href: workspaceLink(role, campus, "report") }] : []),
    { key: "requests", title: role === "staff" ? "Work orders" : role === "admin" ? "Campus incidents" : "My requests", icon: List, href: workspaceLink(role, campus, "requests") },
    { key: "updates", title: "Notifications", icon: Bell, href: workspaceLink(role, campus, "updates") },
    ...(role === "admin" ? [{ key: "explorer", title: "Campus Explorer", icon: Map, href: workspaceLink(role, campus, "explorer") }] : []),
    ...(role === "admin" ? [{ key: "studio", title: "Agent Studio", icon: Sparkles, href: `/studio/agents?campus=${campus}` }] : []),
  ];
  const active = studio ? "studio" : view === "incident" ? "requests" : view;
  return (
    <div className="obsidian campus-surface" data-theme={dark ? "dark" : "light"} data-collapsed={collapsed}>
      <aside className="obs-rail">
        <div className="obs-brand"><Link href={routes[0].href} className="obs-wordmark"><Command size={21} aria-hidden /><span>CampusOS<span className="obs-ai">AI</span></span></Link>
          <button className="obs-icon obs-collapse" type="button" aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"} onClick={() => setCollapsed(!collapsed)}><PanelLeftClose size={16} aria-hidden /></button>
        </div>
        <nav aria-label="Campus workspace">
          <p>Workspace</p>
          {routes.map(({ key, title, icon: Icon, href }) => <Link key={key} href={href} title={title} aria-label={title} aria-current={key === active ? "page" : undefined}>
            <Icon size={17} aria-hidden /><span>{title}</span>
          </Link>)}
        </nav>
        <div className="obs-rail-footer">
          <button className="obs-icon" type="button" aria-label={dark ? "Use light theme" : "Use dark theme"} onClick={onTheme}>
            {dark ? <Sun size={17} aria-hidden /> : <Moon size={17} aria-hidden />}
          </button>
          <button className="obs-icon" type="button" aria-label="Sign out" disabled={signingOut} onClick={onLogout}><LogOut size={17} aria-hidden /></button>
        </div>
      </aside>
      <div className="obs-body">
        <header className="obs-topbar">
          <div className="obs-crumb"><span>{title}</span><span aria-hidden>/</span><strong>{routes.find((item) => item.key === active)?.title ?? "Overview"}</strong></div>
          <div className="obs-top-actions">
            <button type="button" className="obs-search" aria-label="Open command palette" onClick={() => setPalette(true)}>
              <Search size={16} aria-hidden /><span>Quick navigation</span><kbd>⌘ K</kbd>
            </button>
            <Link className="obs-icon" href={workspaceLink(role, campus, "updates")} aria-label="Notifications"><Bell size={17} aria-hidden /></Link>
            {person && <span className="obs-avatar" title={person} aria-label={person}>{person.trim().slice(0, 1).toUpperCase()}</span>}
          </div>
        </header>
        <main className="obs-main">{children}</main>
      </div>
      <Dialog.Root open={palette} onOpenChange={(open) => { setPalette(open); if (!open) { setTerm(""); setAssetId(null); } }}>
        <Dialog.Portal>
          <Dialog.Overlay className="obs-overlay" />
          <Dialog.Content className="obs-palette" data-theme={dark ? "dark" : "light"}>
            <Dialog.Title className="sr-only">CampusOS quick navigation</Dialog.Title>
            <Dialog.Description className="sr-only">Find a page available to your role.</Dialog.Description>
            <input aria-label="Find a page" placeholder="Find a page…" maxLength={100} value={term} onChange={(event) => { setTerm(event.target.value); setAssetId(null); }} />
            <ul>{routes.filter((item) => item.title.toLowerCase().includes(term.toLowerCase())).map(({ key, title, icon: Icon, href }) =>
              <li key={key}><Dialog.Close asChild><Link href={href}><Icon size={17} aria-hidden />{title}</Link></Dialog.Close></li>
            )}</ul>
            {searchTerm.length >= 3 && campus && <section aria-label="Matching incidents">
              <h2 className="px-2 pt-2 text-sm font-semibold">Incidents</h2>
              {incidents.isFetching && <p role="status">Searching incidents...</p>}
              {incidents.error && <p role="alert">{incidents.error.message}</p>}
              {incidents.data?.length === 0 && <p>No matching incidents.</p>}
              <ul>{incidents.data?.map((item) => <li key={item.id}>
                <Dialog.Close asChild><Link href={`${workspaceLink(role, campus, "incident")}&incident=${item.id}`}>
                  <span><strong>{item.category}</strong><small className="block">{item.location_label}</small></span>
                </Link></Dialog.Close>
              </li>)}</ul>
            </section>}
            {!!directory.data?.length && <section aria-label="Campus directory results">
              <h2 className="px-2 pt-2 text-sm font-semibold">Campus directory</h2>
              <ul>{directory.data.map((item) => <li key={item.id} className="px-2 py-1">
                {item.kind === "asset" ? <button type="button" className="underline"
                  onClick={() => setAssetId(item.id)}>{item.title}</button> : <strong>{item.title}</strong>}
                <small className="block">{item.detail}</small>
              </li>)}</ul>
            </section>}
            {assetId && <section aria-label="Asset report history" className="campus-panel">
              {asset.isPending && <p role="status">Loading asset history...</p>}
              {asset.error && <p role="alert">{asset.error.message}</p>}
              {asset.data && <>
                <h2>{asset.data.name}</h2><p>{asset.data.location}</p>
                {asset.data.reports.length === 0 && <p>No reports in your workspace for this asset.</p>}
                <ul>{asset.data.reports.map((item) => <li key={item.id}>
                  <Dialog.Close asChild><Link href={`${workspaceLink(role, campus, "incident")}&incident=${item.id}`}>
                    {item.category} ({item.status.replaceAll("_", " ")})
                  </Link></Dialog.Close>
                </li>)}</ul>
              </>}
            </section>}
          </Dialog.Content>
        </Dialog.Portal>
      </Dialog.Root>
    </div>
  );
}
