param([switch]$Connected)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '../frontend')
$env:NEXT_TELEMETRY_DISABLED = '1'
if ($Connected) { $env:NEXT_PUBLIC_API_URL = 'http://127.0.0.1:8765' }
if (-not (Test-Path -LiteralPath 'node_modules/next')) {
    npm.cmd ci
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
npm.cmd run dev -- --hostname 127.0.0.1
exit $LASTEXITCODE
