import { expect, test, type Page } from "@playwright/test";
import path from "node:path";

const password = process.env.CAMPUS_E2E_PASSWORD;

async function login(page: Page, username: string) {
  if (!password) throw new Error("CAMPUS_E2E_PASSWORD is required.");
  await page.goto(username === "admin" ? "/login/admin" : username === "facilities" ? "/login/department" : "/login/student");
  await page.getByLabel("Email").fill(`${username}@campusos.example`);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Log in" }).click();
  const destination = username === "admin" ? "/admin" : username === "facilities" ? "/department/workspace" : "/student";
  await expect(page).toHaveURL((url) => url.pathname === destination);
}

test("student reports a chair, staff repair it, and the student confirms", async ({ browser, context, page: student, baseURL }, testInfo) => {
  const viewport = student.viewportSize() ?? undefined;
  const staff = await context.newPage();
  const stranger = await browser.newPage({ baseURL, viewport });
  const admin = await context.newPage();
  async function capture(page: Page, name: string, fullPage = true) {
    expect(await page.locator("body").evaluate((body) => body.scrollWidth <= window.innerWidth)).toBeTruthy();
    if (process.env.CAMPUS_SCREENSHOTS) {
      await page.screenshot({ path: path.join(process.env.CAMPUS_SCREENSHOTS, `${testInfo.project.name}-${name}.png`), fullPage });
    }
  }
  try {
    await student.goto("/");
    await expect(student.getByRole("heading", { name: /Your campus. Intelligently connected/ })).toBeVisible();
    await expect(student.getByText("CivicPulse AI")).toHaveCount(0);
    await capture(student, "landing");
    await student.goto("/login");
    await expect(student.getByRole("heading", { name: "Welcome back" })).toBeVisible();
    await capture(student, "login");
    await login(student, "student");
    await expect(student.getByRole("heading", { name: /^Welcome,/ })).toBeVisible();
    await expect(student.getByRole("heading", { name: "See a problem? Show us." })).toBeVisible();
    await expect(student.getByLabel("Campus incident counts")).toBeVisible();
    await expect.poll(() => student.locator(".obs-banner img").evaluate((img) => (img as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
    await capture(student, "student");
    await capture(student, "viewport", false);
    if (testInfo.project.name === "desktop") {
      for (const width of [1280, 1024, 768, 390]) {
        await student.setViewportSize({ width, height: width === 1280 ? 800 : width === 390 ? 844 : 900 });
        await capture(student, `student-${width}`, false);
      }
      if (viewport) await student.setViewportSize(viewport);
    }
    await student.keyboard.press("Control+k");
    await expect(student.getByRole("dialog", { name: "CampusOS quick navigation" })).toBeVisible();
    await student.getByRole("textbox", { name: "Find a page" }).fill("requests");
    await expect(student.getByRole("dialog").getByRole("link", { name: "My requests" })).toBeVisible();
    await student.keyboard.press("Escape");
    const description = `Broken chair in the hostel ${crypto.randomUUID()}`;
    await student.getByLabel("What happened?").fill(description);
    await student.locator('input[type="file"][multiple]').setInputFiles("e2e/fixtures/damaged-chair.jpg");
    await expect(student.getByRole("region", { name: "Report an issue" }).getByRole("alert")).toContainText("report manually");
    await capture(student, "analysis");
    await student.reload();
    await student.getByRole("button", { name: "Resume saved draft" }).click();
    await expect(student.getByLabel("What happened?")).toHaveValue(description);
    await expect(student.getByRole("button", { name: "Remove draft-photo-1.jpg" })).toBeVisible();
    await capture(student, "resumed-draft");
    await student.getByRole("combobox", { name: "Issue type" }).click();
    await student.getByRole("option", { name: "Furniture damage", exact: true }).click();
    await student.getByRole("button", { name: "Confirm location" }).click();
    await student.getByRole("combobox", { name: "Campus location" }).click();
    await student.getByRole("option", { name: "Demo Hostel / Demo Floor 1 / Demo Room 101", exact: true }).click();
    await student.getByRole("button", { name: "Review report" }).click();
    await expect(student.getByRole("status").getByText("Demo Facilities Management")).toBeVisible();
    await capture(student, "report");
    await student.getByRole("textbox", { name: "Complaint subject" }).fill("Repair request for hostel chair");
    await student.getByRole("button", { name: "Confirm & Send" }).click();
    await expect(student.getByRole("region", { name: "Approved complaint" })).toContainText("Repair request for hostel chair");
    await expect(student.getByRole("status").getByText("Report submitted.", { exact: true })).toBeVisible();

    const studentWorkspace = (await (await student.request.get("/api/v1/campus?campus_portal=student")).json())[0];
    const endpoint = `/api/v1/campus/${studentWorkspace.campus_id}/incidents`;
    const ticket = (await (await student.request.get(`${endpoint}?campus_portal=student`)).json())
      .find((item: { description: string }) => item.description === description);
    expect(ticket).toBeTruthy();

    await login(stranger, "south-student");
    expect((await stranger.request.get(`${endpoint}/${ticket.id}?campus_portal=student`)).status()).toBe(404);

    await login(staff, "facilities");
    await expect(staff.getByRole("heading", { name: "Department operations" })).toBeVisible();
    // Refreshing the list uses the same real queue API. Locate the newly created record by its detail.
    const queue = staff.getByRole("region", { name: "Campus incident queue" });
    const staffTickets = await (await staff.request.get(`${endpoint}?campus_portal=staff`)).json();
    const queueIndex = staffTickets.findIndex((item: { id: string }) => item.id === ticket.id);
    expect(queueIndex).toBeGreaterThanOrEqual(0);
    const incidentButtons = queue.getByRole("button", { name: /Furniture damage/ });
    const targetIndex = staffTickets.slice(0, queueIndex).filter(
      (item: { category: string }) => item.category === "furniture-damage",
    ).length;
    await incidentButtons.nth(targetIndex).click();
    await expect(staff.getByText(description, { exact: true })).toBeVisible();
    await capture(staff, "department");
    await staff.getByRole("button", { name: "Acknowledge work order" }).click();
    await staff.getByRole("button", { name: "Start work" }).click();
    await staff.locator('input[type="file"]').setInputFiles("e2e/fixtures/repaired-road.jpg");
    await expect(staff.getByRole("link", { name: /Completed work photo/ })).toBeVisible();
    await staff.getByLabel("Work or verification notes").fill("Seat replaced and fasteners checked.");
    await staff.getByRole("button", { name: "Request verification" }).click();
    await expect(staff.getByRole("article", { name: "Incident details" }).getByText("awaiting verification", { exact: true })).toBeVisible();

    await student.reload();
    await expect(student.getByText(description, { exact: true })).toBeVisible();
    await student.getByText(/Campus updates/).click();
    await student.getByRole("link", { name: "propose completion · awaiting verification" }).first().click();
    await expect(student).toHaveURL(/incident=/);
    await student.getByRole("button", { name: "Mark all read" }).click();
    await expect(student.getByText("Campus updates (0 unread shown)")).toBeVisible();
    await student.getByRole("button", { name: "Confirm repair" }).click();
    await expect(student.getByRole("article", { name: "Incident details" }).getByText("resolved", { exact: true })).toBeVisible();
    await student.getByText(/Campus updates/).click();
    await expect(student.getByRole("link", { name: "Reported issue photo 1" })).toBeVisible();
    await capture(student, "incident");
    await login(admin, "admin");
    await expect(admin.getByRole("heading", { name: "Command center" })).toBeVisible();
    await expect(admin.getByLabel("Campus incident counts")).toContainText("Resolved");
    await capture(admin, "admin");
    await admin.getByRole("link", { name: "Agent Studio" }).click();
    await expect(admin.getByRole("heading", { name: "Execution history" })).toBeVisible();
    await capture(admin, "studio");
    await admin.getByRole("link", { name: "Campus Explorer" }).click();
    await expect(admin.getByRole("heading", { name: "Campus Explorer" })).toBeVisible();
    await admin.getByLabel("Browse campus locations").selectOption({ label: "Demo Hostel / Demo Floor 1 / Demo Room 101" });
    await expect(admin.getByRole("meter", { name: "Incidents for Furniture damage" })).toBeVisible();
    await capture(admin, "explorer");
    const guidance = admin.getByRole("region", { name: "Campus knowledge" });
    await guidance.getByText("Publish guidance", { exact: true }).click();
    const title = `Synthetic demo guidance ${crypto.randomUUID()}`;
    await guidance.getByLabel("Document title").fill(title);
    await guidance.getByLabel("Approved text").fill("Synthetic demo: report damaged chairs to Facilities for inspection. Teakwood test guidance.");
    await guidance.getByRole("button", { name: "Publish document" }).click();
    await expect(guidance.getByRole("status").getByText("Document published.")).toBeVisible();
    await guidance.getByLabel("Search published guidance").fill(title);
    await guidance.getByRole("button", { name: "Search", exact: true }).click();
    await expect(guidance.getByText(/Teakwood test guidance/).first()).toBeVisible();
    await capture(admin, "knowledge");
    await staff.getByRole("button", { name: "Sign out" }).click();
    await expect(staff).toHaveURL(/login\/department/);
    await student.reload();
    await expect(student.getByText(description, { exact: true })).toBeVisible();
    await admin.reload();
    await expect(admin.getByRole("heading", { name: "Campus Explorer" })).toBeVisible();
  } finally {
    await Promise.all([staff.close(), stranger.close(), admin.close()]);
  }
});

test("an ordinary account gains demo student access but cannot sign into restricted portals", async ({ page }) => {
  const email = `portal-${crypto.randomUUID()}@campusos.example`;
  const password = "StudentDemo123";
  const registration = await page.request.post("/api/v1/auth/register?campus_portal=student", {
    data: { name: "Demo New Student", email, password },
  });
  expect(registration.ok()).toBeTruthy();
  await page.goto("/student");
  await expect(page.getByRole("heading", { name: "See a problem? Show us." })).toBeVisible();
  await page.goto("/admin");
  await expect(page).toHaveURL(/login\/admin/);
  await page.goto("/login/admin");
  await expect(page.getByRole("link", { name: "Create an account" })).toHaveCount(0);
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Log in" }).click();
  await expect(page.getByText("This account is not authorized for this portal.")).toBeVisible();
  await page.goto("/login/department");
  await expect(page.getByRole("link", { name: "Create an account" })).toHaveCount(0);
});
