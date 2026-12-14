import type { Metadata } from "next";
import { Suspense } from "react";
import Link from "next/link";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { LoginForm } from "@/features/authentication/components/login-form";

export const metadata: Metadata = { title: "Log in" };

export default function LoginPage() {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-2xl">
          <h1>Welcome back</h1>
        </CardTitle>
        <CardDescription>Choose the sign-in page for your role.</CardDescription>
      </CardHeader>
      <CardContent>
        {/* LoginForm reads ?next= from the URL, which must sit inside a Suspense boundary. */}
        {process.env.CIVIC_LEGACY_UI === "1" && <Suspense><LoginForm /></Suspense>}
        <nav aria-label="Sign-in portals" className="grid gap-3">
          <Link className="campus-outline justify-between" href="/login/student">Student sign-in</Link>
          <Link className="campus-outline justify-between" href="/login/department">Department sign-in</Link>
          <Link className="campus-outline justify-between" href="/login/admin">Administrator sign-in</Link>
        </nav>
      </CardContent>
    </Card>
  );
}
