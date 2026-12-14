// Copyright (c) 2026 Ansh Upadhyay for original CampusOS AI contributions.
import Image from "next/image";
﻿import Link from "next/link";
import { ArrowDown, ArrowRight, Building2, ClipboardCheck, Route } from "lucide-react";

export default function HomePage() {
  return (
    <div className="campus-landing campus-surface obs-public">
      <header className="campus-public-nav">
        <Link href="/" className="campus-wordmark"><Building2 aria-hidden size={21} /> CampusOS AI</Link>
        <nav aria-label="Platform" className="campus-public-links">
          <a href="#platform">Platform</a><a href="#intelligence">Intelligence</a><a href="#workflow">How it works</a>
        </nav>
        <Link href="/login" className="campus-outline">Sign in <ArrowRight aria-hidden size={16} /></Link>
      </header>
      <main>
        <section className="campus-hero">
          <div className="campus-hero-copy">
            <p className="campus-eyebrow">The Agentic AI Operating System for Universities</p>
            <h1>Your campus.<br /><span>Intelligently connected.</span></h1>
            <p className="campus-lead">Report campus problems, connect them to the right department, and track the work through to a verified resolution.</p>
            <div className="campus-hero-actions">
              <Link className="campus-button" href="/campus">Enter CampusOS <ArrowRight aria-hidden size={17} /></Link>
              <a className="campus-outline" href="#platform">Explore the platform <ArrowDown aria-hidden size={16} /></a>
            </div>
            <a className="obs-source-link" href="https://commons.wikimedia.org/wiki/File:BU_DRONE_IMAGE_-2.jpg">Bennett University, Greater Noida ? Photo credit</a>
          </div>
          <div className="campus-editorial" aria-hidden="true">
            <Image src="/obsidian/bennett-greater-noida.webp" alt="" fill sizes="(max-width: 760px) 100vw, 60vw" priority />
          </div>
        </section>
        <section id="platform" className="campus-platform">
          <div><p className="campus-eyebrow">One campus. Connected intelligence. Autonomous solutions.</p><h2>One place for campus operations.</h2></div>
          <div className="campus-platform-rows">
            <section><Building2 aria-hidden /><div><h3>Student portal</h3><p>Report an issue with a confirmed location, optional photos, and a timeline you can follow.</p></div></section>
            <section id="intelligence"><Route aria-hidden /><div><h3>Policy-based coordination</h3><p>Campus rules recommend a department. An administrator reviews issues that need manual assignment.</p></div></section>
            <section id="workflow"><ClipboardCheck aria-hidden /><div><h3>Department operations</h3><p>Staff process their assigned work. The reporter confirms the repair or asks the team to revisit it.</p></div></section>
          </div>
        </section>
      </main>
      <footer className="px-4 py-6 text-center text-sm text-muted-foreground">
        &copy; 2026 Ansh Upadhyay for original CampusOS AI contributions.
      </footer>
    </div>
  );
}
