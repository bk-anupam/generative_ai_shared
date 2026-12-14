export type Portal = "student" | "staff" | "admin";

export function portalForPath(path: string): Portal | null {
  if (/^\/(admin|studio)(\/|$)/.test(path) || path === "/login/admin") return "admin";
  if (/^\/department(\/|$)/.test(path) || path === "/login/department") return "staff";
  if (/^\/(student|campus|register)(\/|$)/.test(path) || path === "/login/student") return "student";
  return null;
}

export function portalCookie(name: string, portal: Portal | null) {
  return portal ? `${name}_${portal}` : name;
}

export function portalApiPath(path: string, portal: Portal | null) {
  return portal ? `${path}${path.includes("?") ? "&" : "?"}campus_portal=${portal}` : path;
}
