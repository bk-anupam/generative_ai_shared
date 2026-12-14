import { defineConfig, devices } from "@playwright/test";

const baseURL = process.env.CAMPUS_E2E_URL;
if (!baseURL || new URL(baseURL).hostname !== "127.0.0.1") {
  throw new Error("Set CAMPUS_E2E_URL to the isolated loopback CampusOS frontend.");
}

export default defineConfig({
  testDir: "./e2e",
  testMatch: "campus.spec.ts",
  workers: 1,
  timeout: 60_000,
  expect: { timeout: 12_000 },
  use: { baseURL, channel: process.env.CAMPUS_E2E_BROWSER },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } } },
    { name: "mobile", use: { ...devices["Pixel 7"] } },
  ],
});
