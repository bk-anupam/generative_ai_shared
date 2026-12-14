"use client";

import { QueryClientProvider } from "@tanstack/react-query";
import { Suspense, useState, type ReactNode } from "react";

import { makeQueryClient } from "@/lib/query-client";
import type { Role } from "@/features/campus/api";
import { CampusWorkspace } from "@/features/campus/components/campus-workspace";

function PortalCache({ children }: { children: ReactNode }) {
  const [client] = useState(makeQueryClient);
  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}

export function CampusPage({ role, studio, explorer }: { role?: Role; studio?: boolean; explorer?: boolean }) {
  return (
    <Suspense fallback={<main className="campus-shell campus-surface" role="status">Loading CampusOS…</main>}>
      <PortalCache key={role ?? "entry"}>
        <CampusWorkspace role={role} studio={studio} explorer={explorer} />
      </PortalCache>
    </Suspense>
  );
}
