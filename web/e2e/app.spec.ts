import { expect, test, type Page } from "@playwright/test";
import { existsSync, readFileSync } from "node:fs";

const fx = (name: string) => JSON.parse(readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), "utf-8"));
const hasFixture = (name: string) => existsSync(new URL(`./fixtures/${name}.json`, import.meta.url));
const run = fx("run");

async function mockApi(page: Page, opts: { evaluation?: boolean } = {}) {
  await page.route("**/api/**", async (route) => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (path === "/api/health") return route.fulfill({ json: fx("health") });
    if (path === "/api/dataset") return route.fulfill({ json: fx("dataset") });
    if (path === "/api/dataset/series") return route.fulfill({ json: fx("series_sensor_11") });
    if (path === "/api/documents") return route.fulfill({ json: fx("documents") });
    if (path === "/api/evaluation") {
      return opts.evaluation && hasFixture("evaluation")
        ? route.fulfill({ json: fx("evaluation") })
        : route.fulfill({ status: 404, json: { detail: "Not measured yet." } });
    }
    if (path === "/api/runs" && req.method() === "POST") return route.fulfill({ status: 202, json: { ...fx("runs")[0], id: run.id } });
    if (path === "/api/runs") return route.fulfill({ json: fx("runs") });
    if (path.endsWith("/events")) {
      const body =
        run.events.map((e: unknown) => `event: trace\ndata: ${JSON.stringify(e)}\n\n`).join("") +
        `event: status\ndata: ${JSON.stringify({ status: run.status, error: null, totals: run.totals })}\n\n`;
      return route.fulfill({ status: 200, headers: { "content-type": "text/event-stream" }, body });
    }
    if (path === `/api/runs/${run.id}`) return route.fulfill({ json: run });
    return route.fulfill({ status: 404, json: { detail: "Run not found." } });
  });
}

async function noSidewaysScroll(page: Page) {
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth))
    .toBeLessThanOrEqual(1);
}

test.beforeEach(async ({ page }) => {
  await mockApi(page);
});

test("ask page: examples fill the question and the run button unlocks", async ({ page }, info) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: /Every claim gets checked/ })).toBeVisible();
  await expect(page.locator('[aria-label^="Rise in"] li')).toHaveCount(20);
  const runButton = page.getByRole("button", { name: "Run analysis" });
  await expect(runButton).toBeDisabled();
  await page.getByRole("button", { name: "Which engines should we inspect first, and why?" }).click();
  await expect(page.getByLabel("Your question")).toHaveValue("Which engines should we inspect first, and why?");
  await expect(runButton).toBeEnabled();
  await noSidewaysScroll(page);
  await page.screenshot({ path: `e2e/screenshots/${info.project.name}-ask.png`, fullPage: true });
  await runButton.click();
  await expect(page).toHaveURL(new RegExp(`/runs/${run.id}$`));
});

test("run page: answer, review, trace and evidence", async ({ page }, info) => {
  await page.goto(`/runs/${run.id}`);
  await expect(page.getByRole("heading", { name: run.query })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Waiting for your review" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Show claim 1" }).first()).toBeVisible();

  const claims = run.verification.claims as { claim: string }[];
  const second = page.getByRole("button", { pressed: false }).filter({ hasText: claims[1]!.claim.slice(0, 40) }).filter({ visible: true }).first();
  await second.click();
  await expect(page.getByText(/^Claim 2 ·/)).toBeVisible();
  await expect(page.getByRole("tablist", { name: "Evidence" })).toBeVisible();

  // A rejected claim explains itself.
  const rejected = claims.findIndex((c: { claim: string; status?: string }) => (c as { status: string }).status !== "supported");
  await page.getByRole("button").filter({ hasText: claims[rejected]!.claim.slice(0, 40) }).filter({ visible: true }).first().click();
  await expect(page.getByText("Why the verifier rejected it")).toBeVisible();

  await noSidewaysScroll(page);
  await page.screenshot({ path: `e2e/screenshots/${info.project.name}-run.png`, fullPage: true });
});

test("fleet page shows every engine", async ({ page }, info) => {
  await page.goto("/fleet");
  await expect(page.getByRole("heading", { name: "The fleet", exact: true })).toBeVisible();
  await expect(page.locator("figure")).toHaveCount(20);
  await noSidewaysScroll(page);
  await page.screenshot({ path: `e2e/screenshots/${info.project.name}-fleet.png`, fullPage: true });
});

test("documents page and theme switch", async ({ page }) => {
  await page.goto("/documents");
  await expect(page.locator("main").getByRole("heading", { level: 2 })).toHaveCount(fx("documents").length);
  const toggle = page.getByRole("button", { name: /Switch to (dark|light) theme/ });
  const before = await page.evaluate(() => document.documentElement.dataset.theme ?? "light");
  await toggle.click();
  const after = await page.evaluate(() => document.documentElement.dataset.theme ?? "light");
  expect(after).not.toBe(before);
  await page.reload();
  expect(await page.evaluate(() => document.documentElement.dataset.theme ?? "light")).toBe(after);
});

test("an unknown run says so", async ({ page }) => {
  await page.goto("/runs/run-000000000000");
  await expect(page.getByRole("heading", { name: "This run doesn't exist" })).toBeVisible();
});

test("results page says plainly when nothing has been measured", async ({ page }) => {
  await page.goto("/results");
  await expect(page.getByRole("heading", { name: "Does the verifier help?" })).toBeVisible();
  await expect(page.getByText("Not measured yet")).toBeVisible();
  await expect(page.getByText("uv run python scripts/evaluate.py")).toBeVisible();
});

test("results page shows a recorded evaluation", async ({ page }, info) => {
  test.skip(!hasFixture("evaluation"), "no recorded evaluation fixture");
  await page.unroute("**/api/**");
  await mockApi(page, { evaluation: true });
  const ev = fx("evaluation");
  await page.goto("/results");
  await expect(page.getByRole("heading", { name: "Answer statements the evidence supports" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Question by question" })).toBeVisible();
  await expect(page.locator("tbody tr")).toHaveCount(ev.questions.length);
  await noSidewaysScroll(page);
  await page.screenshot({ path: `e2e/screenshots/${info.project.name}-results.png`, fullPage: true });
});
