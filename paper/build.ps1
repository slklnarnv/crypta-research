# Build the CRYPTA paper with Tectonic.
# Usage:  .\build.ps1            (from paper/)
#         .\paper\build.ps1      (from repo root)
$ErrorActionPreference = "Stop"
$here = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
$tectonic = Join-Path $here "..\tools\tectonic.exe"
if (-not (Test-Path $tectonic)) { throw "tectonic.exe not found at $tectonic" }
Push-Location $here
try {
    & $tectonic main.tex @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
