import { defineConfig } from "@playwright/test";
const local = "http://127.0.0.1:3000";
const live = !!process.env.NEXT_PUBLIC_API_URL;
export default defineConfig({
  testDir: "./tests",
  testMatch: "**/*.spec.ts",
  workers: 1,
  timeout: 40000,
  use: {
    baseURL: local,
    channel: process.platform === "win32" ? "chrome" : undefined,
  },
  webServer: process.env.USE_COMPOSE
    ? undefined
    : [
        {
          command: "npx serve out -l tcp://127.0.0.1:3000",
          url: local,
          timeout: 60000,
        },
        ...(live
          ? [
              {
                command: "python -m uvicorn beamrl.api.server:app --port 8765",
                cwd: "..",
                url: "http://127.0.0.1:8765/api/v1/health",
                timeout: 60000,
              },
            ]
          : []),
      ],
});
