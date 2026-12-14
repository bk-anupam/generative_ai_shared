import { NextResponse, type NextRequest } from "next/server";

import { portalCookie, portalForPath } from "@/lib/portal-session";

/**
 * Optimistic route protection: if there is no session cookie at all, send the visitor to
 * /login before the page even loads.
 *
 * This is only a UX shortcut. It cannot tell a valid session from an expired one; the
 * backend checks that on every API call, and AppShell redirects if /auth/me returns 401.
 */
export function proxy(request: NextRequest) {
  const path = request.nextUrl.pathname;
  const isLegacy = /^\/(dashboard|report|complaints|settings)(\/|$)/.test(path);
  if (process.env.CIVIC_LEGACY_UI !== "1" && (isLegacy || path === "/department")) {
    return NextResponse.redirect(new URL(path === "/department" ? "/department/workspace" : "/campus", request.url));
  }
  if (request.cookies.has(portalCookie("cp_session", portalForPath(path)))) return NextResponse.next();

  const signIn = path.startsWith("/admin") || path.startsWith("/studio")
    ? "/login/admin"
    : path.startsWith("/department/workspace") ? "/login/department"
    : (path.startsWith("/student") || path === "/campus") ? "/login/student" : "/login";
  const loginUrl = new URL(signIn, request.url);
  loginUrl.searchParams.set("next", path + request.nextUrl.search);
  return NextResponse.redirect(loginUrl);
}

export const config = {
  // Only the authenticated app pages. API calls (/api/v1/...) are never touched here.
  matcher: ["/campus/:path*", "/student/:path*", "/admin/:path*", "/studio/:path*", "/department", "/department/workspace/:path*", "/dashboard/:path*", "/report/:path*", "/complaints/:path*", "/settings/:path*"],
};
