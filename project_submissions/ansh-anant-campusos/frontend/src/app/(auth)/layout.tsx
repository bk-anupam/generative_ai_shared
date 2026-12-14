import Image from "next/image";
﻿import { Building2 } from "lucide-react";
import Link from "next/link";
import type { ReactNode } from "react";

export default function AuthLayout({ children }: { children: ReactNode }) {
  return (
    <main className="campus-auth campus-surface obs-public">
      <section className="campus-auth-visual" aria-label="CampusOS AI">
        <Link href="/" className="campus-wordmark"><Building2 aria-hidden size={21} /> CampusOS AI</Link>
        <div className="campus-auth-story">
          <p className="campus-eyebrow">Campus operations</p>
          <h2>From reported<br />to resolved.</h2>
          <p>One place for students, department teams, and administrators.</p>
          <a className="obs-source-link" href="https://commons.wikimedia.org/wiki/File:BU_DRONE_IMAGE_-2.jpg">Bennett University, Greater Noida ? Photo credit</a>
        </div>
        <div className="campus-editorial" aria-hidden="true"><Image src="/obsidian/bennett-greater-noida.webp" alt="" fill sizes="(max-width: 760px) 100vw, 60vw" priority /></div>
      </section>
      <div className="campus-auth-content">{children}</div>
    </main>
  );
}
