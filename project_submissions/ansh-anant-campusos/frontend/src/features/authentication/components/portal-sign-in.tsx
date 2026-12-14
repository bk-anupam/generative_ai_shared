import Link from "next/link";
import { Suspense } from "react";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { LoginForm } from "@/features/authentication/components/login-form";

const titles = {
  student: ["Student sign in", "Sign in to report campus issues and track your incidents."],
  staff: ["Department sign in", "Access is restricted to approved members of a campus department."],
  admin: ["Administrator sign in", "Access is restricted to approved campus administrators."],
} as const;

export function PortalSignIn({ portal }: { portal: keyof typeof titles }) {
  const [title, description] = titles[portal];
  return (
    <Card>
      <CardHeader>
        <CardTitle><h1>{title}</h1></CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent>
        <Suspense><LoginForm portal={portal} /></Suspense>
        <Link href="/" className="mt-5 inline-block text-sm underline">Back to CampusOS</Link>
      </CardContent>
    </Card>
  );
}
