$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$env:OPENBLAS_NUM_THREADS = '1'
uv run --locked python -m uvicorn beamrl.api.server:app --host 127.0.0.1 --port 8765 --limit-concurrency 32 --no-access-log
exit $LASTEXITCODE
