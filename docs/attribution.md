# Attribution and release boundaries

## Project ownership

The owner has not selected a project license. No license grant is added by this release. Decide on terms and verify ownership and third-party obligations before public distribution. Dependency licenses apply to those dependencies.

## Measurement sources

Credit [DeepSense 6G, Alkhateeb et al.](https://arxiv.org/abs/2211.09769) and [Morais, Behboodi, Pezeshki and Alkhateeb, ICC 2023](https://doi.org/10.1109/ICC45041.2023.10279641). The [DeepSense citation instructions](https://www.deepsense6g.net/citations) and [pinned authors' repository](https://github.com/jmoraispk/Position-Beam-Prediction/tree/a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf) describe the source. The repository identifies the code package as CC BY-NC-SA 4.0. BeamRL references the source and downloads its arrays separately. No license to redistribute those arrays or recorded model weights is presumed. See [acquisition details](deepsense.md) and [the final sample split](final.md).

The public release includes statistical summaries and synthetic traces. Recorded GPS, raw matrices, per-row decisions, supervised and recorded DQN weights stay local. The AI inference buffers in Git were trained only in simulation. Preserve attribution and recheck source terms for any new use.

## Dependency review

- The browser bundle uses Next.js, React, React DOM and Zod under MIT terms. Lucide includes ISC and Feather MIT notices. Manrope by the Manrope Project Authors and IBM Plex Mono by IBM use SIL OFL 1.1. The build collects the direct runtime notices plus scheduler and styled-jsx in `/notices.txt` from the installed packages. Preserve the file with the static export.
- The npm lock also includes native platform packages with LGPL and mixed licenses. Build dependencies and native binaries are excluded from the static site. Inspect the actual package and platform licenses before redistributing tooling. ESLint 9.39.5 emitted an end-of-support warning during installation. Plan a compatible tooling upgrade. Both npm audits reported zero known vulnerabilities at verification time.
- The API depends on Python, NumPy, SciPy, Gymnasium, Pydantic, FastAPI and Uvicorn. Pydantic, FastAPI and Gymnasium use MIT terms. Uvicorn uses BSD-3-Clause. NumPy and SciPy wheels include additional component notices. Training adds Stable-Baselines3 (MIT), CPU PyTorch with bundled component licenses and Matplotlib under its own license. Keep installed package notices, including those for numerical libraries and OS/base images. Consult `uv.lock` and the installed distributions for exact versions. `uv pip check` checks dependency consistency only.
- No cloud credentials, payment details or project keys are required. `scripts/hygiene.py` checks tracked files for common token patterns, sensitive paths, oversized artifacts and private data extensions. This is a limited screening step. Review any future public history separately.
