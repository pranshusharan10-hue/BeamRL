# Local verification · 1.0.0-rc.1

Checked on Windows with PowerShell, Python 3.12.14, uv 0.12.5, CPU PyTorch, Node 24, Chrome and Docker Desktop using Linux containers. These are local results. The GitHub workflow and Vercel hosting have not run remotely.

| Check | Evidence |
|---|---|
| Locked Python environment | `uv sync --locked` and `uv pip check` passed |
| Python style | `ruff check .` and `ruff format --check .` passed |
| Full regression and integration | `python -m pytest -q` passed 140 tests, including the previous 101 and 32 new API cases |
| Original scenarios | `python scripts/verify_scenarios.py` matched 18 deterministic pairs |
| Phase 3 | `python scripts/verify_study.py` verified 248 synthetic traces, six selected models and 40,028 replay decisions |
| Final private records | `python -m beamrl.final.package --check` reproduced the published files from 136 trials and additional recorded decisions |
| Serving | `python -m beamrl.final.export` compared 400 actions per neural network against the original models. All 1,600 matched |
| Portable package | `python scripts/verify_release.py` checked 52 synthetic traces, 136 trial summaries, five data-only inference exports and the report |
| Frontend | `npm run lint`, `npm run typecheck`, three `npm test` tests and `npm run build` passed |
| Connected browser | Seven Playwright tests passed, including simulation, recovery from backend failure, playback, lab comparison and mobile navigation |
| Isolated staged checkout | Fresh Python environment passed 138 tests with two optional data checks skipped. Fresh npm install, static production build and type check passed. Five public browser tests passed without a Python server. Two connected-only tests skipped |
| Compose | Both production images built and both containers became healthy. Two browser checks passed against the running containers. The 120-step simulation and cold-start inference examples succeeded |
| Dependency review | npm audit and production-only audit each reported zero vulnerabilities. ESLint 9 emitted a tooling lifecycle warning. See [attributions](attribution.md) |
| Visual review | Inspected desktop overview and lab at 1,440 px and mobile overview at 375 px. Fixed the oversized plot icon and verified the corrected screenshot |

The clean checkout exercised the runtime and public assets. The final local suite also included stricter offline accounting and external checksum checks added during review. Local experiments used the Phase 3 base revision `a1ebfbe3727d8372ee36784e3939b0bd34ac10b9` with Phase 4 edits. The precise report digest is in the [manifest](../frontend/public/release/index.json).

See [the release runbook](release.md) for ordered commands and prerequisites. For the container browser check the test project was isolated under its own Compose name.

```powershell
docker compose -p beamrl-rc-check build
docker compose -p beamrl-rc-check up -d --no-build --wait --wait-timeout 85
docker compose -p beamrl-rc-check ps
Set-Location frontend
$env:USE_COMPOSE = '1'
$env:NEXT_PUBLIC_API_URL = 'http://127.0.0.1:8765'
npm.cmd run e2e -- --grep 'connected execution|public playback'
Set-Location ..
docker compose -p beamrl-rc-check down
```

The temporary test services were shut down. No private dataset is required for public playback or supported inference. Training and recorded decision verification require the separate local assets described in [the experiment protocol](final.md).
