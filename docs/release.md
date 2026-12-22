# Release and operation · 1.0.0-rc.1

The release is local. No public URL has been provisioned. The static site can run on its own. Computation is optional.

## Run on Windows

Use PowerShell at the repository root, with Node 24, npm, uv and CPython 3.12 available. The first install needs network access. For a static demo only, skip the Python commands and open http://127.0.0.1:3000 after the frontend starts.

```powershell
Set-Location frontend
npm.cmd ci
Set-Location ..
.\scripts\start-web.ps1
```

For connected mode stop that frontend, then start the following in separate PowerShell terminals at the root.

```powershell
uv sync --locked
.\scripts\start-api.ps1
```

```powershell
.\scripts\start-web.ps1 -Connected
```

The frontend uses the origin in `NEXT_PUBLIC_API_URL` at build time. Keep this unset or empty in public replay mode, including any `frontend/.env.local` file. The connected script targets `http://127.0.0.1:8765`. Scripts take environment variables from the shell. Examples in `.env.example` and `frontend/.env.example` contain no secrets. On systems with restricted PowerShell scripts, use the direct commands below with `npm.cmd` and set the environment variable in PowerShell.

## Unix and direct CLI

```sh
uv sync --locked
uv run --locked python -m uvicorn beamrl.api.server:app --host 127.0.0.1 --port 8765 --limit-concurrency 32 --no-access-log
```

In a second shell run `cd frontend && npm ci`. Use `npm run dev -- --hostname 127.0.0.1` for replay or `NEXT_PUBLIC_API_URL=http://127.0.0.1:8765 npm run dev -- --hostname 127.0.0.1` for computation. The default UI always loads precomputed traces until a user requests a simulation.

## Containers

Run from the root with ports 3000 and 8765 free. The same commands work in PowerShell.

```sh
docker compose config --quiet
docker compose up --build -d --wait
docker compose ps
docker compose down
```

Check the UI and health endpoint before stopping the containers. Both bind to loopback. The web image builds the static site using Node and serves it with unprivileged nginx. The API uses a non-root Python process, the locked dependency subset without training libraries and numeric synthetic weights. To build only the API use `docker build -t beamrl-api:rc1 .`. Its internal port is 8000. Compose defaults to the local connected URL, configurable at build time. Use `docker compose up --build -d --wait web` with an empty `NEXT_PUBLIC_API_URL` in the Compose environment for a static-only container.

## API contract

[OpenAPI](http://127.0.0.1:8765/docs) and [schema](http://127.0.0.1:8765/openapi.json) are available after startup. Use the prefix `/api/v1`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Process version and step cap |
| GET | `/scenarios`, `/policies` | Fixed route parameters and computed availability |
| GET | `/models`, `/artifacts` | Synthetic compatibility, seeds, hashes and trace inventory |
| GET | `/paired`, `/paired/artifacts`, `/paired/models` | Paired study results, additional trace manifest and validation-selected model metadata |
| GET | `/provenance`, `/recorded` | Source revision, sample counts and counterfactual replay aggregates |
| GET | `/benchmarks`, `/training`, `/ablations` | Synthetic trials and training diagnostics including historical controls |
| GET | `/traces`, `/traces/crossing/kalman` | Registered synthetic replay paths and a trace example |
| POST | `/simulate` | Fresh bounded episode prefix |
| POST | `/infer` | One synthetic primitive action from a normalized cold-start observation |

```powershell
$base = 'http://127.0.0.1:8765/api/v1'
Invoke-RestMethod "$base/health"
$body = @{scenario='crossing'; policy='candidate'; seed=94311; steps=120} | ConvertTo-Json
$run = Invoke-RestMethod "$base/simulate" -Method Post -ContentType 'application/json' -Body $body
$run.frames.Count
$one = @{scenario='ring'; policy='dqn'; observation=@(0.0) * 218} | ConvertTo-Json
Invoke-RestMethod "$base/infer" -Method Post -ContentType 'application/json' -Body $one
```

The zero vector illustrates input shape only. Use actual `BeamEnv` observations in the layout from `/models` for meaningful inference. Values must be finite and in [−1, 1]. State-dependent policies start at step zero for each inference request. Use `/simulate` for filter memory and multistep behavior. Seed range is 0 to 2,147,483,647. Diagnostics follow each action. Trace frame order is in [the manifest](../frontend/public/release/index.json) and [the Python schema](../src/beamrl/registry/trace.py). Frames use metres, zero-based beams, dB, estimated Mbps, bit/s/Hz, action IDs and seconds. Both modes label synthetic traces. The recorded endpoint never computes throughput.

Invalid input returns 422, excessive body 413, unregistered policy or trace 404, busy process 429, unavailable artifact/model 503 and simulation deadline 504. The API returns an `error` field. Default limits are 16,384 body bytes, 400 steps, 8 seconds and two concurrent computations per process. Integer settings `BEAMRL_BODY`, `BEAMRL_STEPS`, `BEAMRL_SECONDS` and `BEAMRL_WORKERS` are capped at 65,536, 400, 30 and 8. The deadline is cooperative at step boundaries. `BEAMRL_ORIGINS` is a comma-separated exact allowlist, defaulting to both localhost spellings at port 3000. CORS is not authentication. Before any Internet exposure provide TLS, ingress request timeouts, rate limiting and resource controls. Keep training offline.

Read assets relative to the repository root. If missing, restore `frontend/public/release` and `src/beamrl/registry` together from a trusted matching revision. Health, catalogue and classical policies do not require private training outputs. The oracle is replay only. Binary files contain fixed-shape little-endian numeric arrays with SHA-256 and observation contract checks. No uploaded models or client paths are accepted. Checksums detect drift, not malicious replacement of an entire trusted release. Only the separate offline research workflow opens SB3 checkpoints. Never load untrusted training archives.

## Owner deployment

1. Review [attributions](attribution.md), decide whether to grant a project license and confirm public sharing rights. Publish or authorize repository access separately when ready.
2. Import the authorized repository in Vercel, choose `frontend` as Root Directory, Node 24 and the Next.js preset. Set Install Command to `npm ci`, Build Command to `npm run build` and Output Directory to `out` for the [static export](https://nextjs.org/docs/app/guides/static-exports). Leave `NEXT_PUBLIC_API_URL` unset. Do not upload the research workspace.
3. Check the account's [Hobby eligibility and quotas](https://vercel.com/docs/plans/hobby) before deploying. The free tier is for personal non-commercial projects and has finite limits. The documented build allocation is 2 vCPUs and 8 GB RAM, with a 300-second function limit. No functions are needed here. No paid plan, trial or hosted Python capacity is assumed.
4. Inspect the preview, open `/#lab` and `/#measurements`, scrub a trace, download `/release/report.json` and verify no requests to localhost. Promote only after review. A local production build is separate from live verification.
5. For an optional backend on an existing compatible Linux host, run the API container behind an HTTPS reverse proxy. Configure `BEAMRL_ORIGINS` to the actual UI origin, forward to loopback port 8765, validate `/api/v1/health` and rebuild the frontend with the HTTPS API origin. Review [function constraints](https://vercel.com/docs/functions/limitations) and host-specific cost limits first. No third-party free compute is guaranteed.

## Release verification

Use an installed locked environment from the root. These commands are independent of private training data unless indicated.

```powershell
uv sync --locked
uv pip check --python .\.venv\Scripts\python.exe
$env:PATH = (Join-Path (Get-Location) '.venv\Scripts') + ';' + $env:PATH
ruff check .
ruff format --check .
python -m pytest -q
python scripts/verify_release.py
python -m beamrl.paired verify
python -m beamrl.paired demo
python -m beamrl.paired.public
python scripts/hygiene.py
python scripts/verify_scenarios.py
```

With original study outputs and local data, use `python scripts/verify_study.py` and `python -m beamrl.final.package --check`. The former regenerates the Phase 3 summary. See [full reproduction](final.md). The portable check is separate so CI never needs recorded data.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd audit --audit-level=high
npm.cmd run lint
npm.cmd run typecheck
npm.cmd test
$env:NEXT_PUBLIC_API_URL = ''
npm.cmd run build
npm.cmd run e2e
$env:NEXT_PUBLIC_API_URL = 'http://127.0.0.1:8765'
npm.cmd run build
npm.cmd run e2e
Set-Location ..
```

Use Chrome on Windows. On Linux install Playwright Chromium with `npx playwright install --with-deps chromium`. Tests start their own servers on 3000 and 8765 with the current Python on PATH. For already-running connected Compose services set `USE_COMPOSE=1` in addition to the connected URL. Set `SHOTS=1` only to refresh screenshots in a workspace with `artifacts` and `docs` directories. The CI workflow checks Python and public replay on Linux. The local connected test covers a real simulation and a failing backend.

The staged-source check used `git checkout-index --all --prefix=artifacts/rc-clean/` into a fresh empty directory, a separate locked virtual environment and `npm ci` there. No ignored models or data were copied. Dependency caches may be reused.
