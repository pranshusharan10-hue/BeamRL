import { test, expect } from "@playwright/test";
const errors: string[] = [];
test.beforeEach(({ page }) => {
  errors.length = 0;
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.location().url + " " + m.text());
  });
});
test.afterEach(({}, info) => {
  if (!info.title.includes("failure")) expect(errors).toEqual([]);
});
const capture = process.env.SHOTS;

test("landing and lab playback", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 930 });
  await page.goto("/");
  await expect(page.getByLabel("Timeline")).toHaveValue("144");
  await page.evaluate(() => document.fonts.ready);
  if (capture) await page.screenshot({ path: "../docs/overview.png" });
  await page.getByText("Open simulation lab").click();
  const line = page.getByLabel("Timeline");
  await expect(line).toHaveValue("0");
  await page.getByLabel("Playback speed").selectOption("1");
  await page.getByLabel("Play", { exact: true }).click();
  await expect(line).not.toHaveValue("0");
  await page.getByLabel("Pause").click();
  await line.fill("100");
  await expect(page.locator("output")).toHaveText("2.00 s");
  await expect(page.getByText("38 dB blockage")).toBeVisible();
  await page.getByLabel("Compare with").selectOption("candidate");
  await expect(line).toHaveValue("0");
  await line.fill("148");
  await expect(page.locator(".alt")).toContainText("candidate");
  if (capture)
    await page.screenshot({ path: "../docs/lab.png", fullPage: true });
  await page.getByLabel("Restart").click();
  await expect(line).toHaveValue("0");
  await page.getByLabel("Route").selectOption("ring");
  await page
    .getByRole("combobox", { name: "Policy", exact: true })
    .selectOption("dqn");
  await expect(page.locator(".strip").first()).toContainText("Ring road");
  await expect(page.locator(".strip").first()).toContainText("dqn");
});
test("explore benchmark, training and measurement evidence", async ({
  page,
}) => {
  await page.goto("/#benchmarks");
  await page.getByRole("button", { name: "Kalman" }).click();
  await expect(page.locator(".chosen")).toContainText("718.59");
  await expect(page.getByText("Kalman decisions")).toBeVisible();
  await page.getByLabel("Order by").selectOption("outage");
  await page.getByText("Research", { exact: true }).click();
  await page.getByLabel("Validation run").selectOption("ppo");
  await expect(page.locator(".chart")).toContainText("2.83");
  await page.getByText("DeepSense", { exact: true }).click();
  await expect(page.locator(".chosen")).toContainText("41.73%");
  await page.getByLabel("Evaluation").selectOption("followup");
  await expect(page.locator(".chosen")).toContainText("29.14%");
  await expect(page.getByText(/position–beam export/)).toHaveAttribute(
    "href",
    /a95188eb/,
  );
  await page.getByText("Methods", { exact: true }).click();
  await expect(page.getByText(/effective spectral efficiency/)).toBeVisible();
});
test("mobile navigation and widths", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("/");
  await expect(page.getByLabel("Timeline")).toBeVisible();
  if (capture) await page.screenshot({ path: "../artifacts/mobile.png" });
  for (const title of [
    "Simulation lab",
    "Benchmarks",
    "Research",
    "DeepSense",
    "Methods",
    "Overview",
  ]) {
    await page.getByLabel("Menu").click();
    await page.getByRole("link", { name: title, exact: true }).click();
    await expect(page.locator("nav [aria-current]")).toHaveText(title);
    if (title === "Simulation lab")
      await expect(page.getByLabel("Timeline")).toBeVisible();
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(375);
  }
});
test("failure loading report and recovery", async ({ page }) => {
  await page.route("**/report.json", (route) => route.fulfill({ json: {} }));
  await page.goto("/");
  await expect(page.locator("main [role=alert]")).toContainText(
    "Release data unavailable",
  );
  await page.unroute("**/report.json");
  await page.getByText("Reload").click();
  await expect(page.getByLabel("Timeline")).toBeVisible();
});
test("public playback without API", async ({ page }) => {
  const calls: string[] = [];
  page.on("request", (r) => {
    if (r.url().includes("/api/")) calls.push(r.url());
  });
  await page.goto("/#lab");
  await expect(page.getByLabel("Timeline")).toBeVisible();
  if (!process.env.NEXT_PUBLIC_API_URL)
    await expect(page.getByText(/Static replay mode/)).toBeVisible();
  expect(calls).toEqual([]);
});
test("connected execution", async ({ page }) => {
  test.skip(!process.env.NEXT_PUBLIC_API_URL);
  await page.goto("/#lab");
  await page
    .getByRole("combobox", { name: "Policy", exact: true })
    .selectOption("candidate");
  await page.getByLabel("Environment seed").fill("94311");
  const pending = page.waitForResponse("**/api/v1/simulate");
  await page.getByText("Run simulation").click();
  const { frames, mode, seed } = await (await pending).json();
  expect(mode).toBe("computed");
  expect(seed).toBe(94311);
  await expect(page.locator(".readings")).toContainText(
    frames[0][4].toFixed(2),
  );
  await expect(page.locator(".strip").first()).toContainText("New simulation");
});
test("backend failure restores replay", async ({ page }) => {
  test.skip(!process.env.NEXT_PUBLIC_API_URL);
  await page.route("**/api/v1/simulate", (r) => r.abort());
  await page.goto("/#lab");
  await page.getByText("Run simulation").click();
  await page.getByText("Return to replay").click();
  await expect(page.getByLabel("Timeline")).toHaveValue("0");
});

test("paired policy playback and study results", async ({ page }) => {
  await page.goto("/#lab");
  await page
    .getByRole("combobox", { name: "Policy", exact: true })
    .selectOption("paired1");
  await expect(page.locator(".strip").first()).toContainText("paired1");
  await page.getByLabel("Compare with").selectOption("paired6");
  await expect(page.locator(".alt")).toContainText("paired6");
  await page.getByLabel("Timeline").fill("100");
  await expect(page.locator("output")).toHaveText("2.00 s");
  await page.getByRole("link", { name: "Benchmarks", exact: true }).click();
  await expect(page.getByText("743.08", { exact: true })).toBeVisible();
  await page.getByLabel("Paired evaluation").selectOption("confirmation");
  await expect(page.getByText("733.82", { exact: true })).toBeVisible();
  await page.getByRole("link", { name: "DeepSense", exact: true }).click();
  await expect(page.getByText("93.22%", { exact: true })).toBeVisible();
});

test("connected paired recovery", async ({ page }) => {
  test.skip(!process.env.NEXT_PUBLIC_API_URL);
  await page.goto("/#lab");
  await page
    .getByRole("combobox", { name: "Policy", exact: true })
    .selectOption("paired_recovery");
  const pending = page.waitForResponse("**/api/v1/simulate");
  await page.getByText("Run simulation").click();
  const response = await pending;
  expect(response.ok()).toBeTruthy();
  expect((await response.json()).policy).toBe("paired_recovery");
  await expect(page.locator(".strip").first()).toContainText("New simulation");
});
