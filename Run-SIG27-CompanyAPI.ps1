[CmdletBinding()]
param(
    [switch]$Smoke,
    [switch]$AllowPrivateHttp,
    [string]$DatasetZip,
    [string]$DatasetRoot,
    [string]$Output,
    [string]$OpenCodeConfig = (Join-Path $HOME '.config\opencode\opencode.jsonc'),
    [string]$Provider = 'myllm',
    [string]$Model = 'maas-glm-5.1-zhipu'
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $OpenCodeConfig -PathType Leaf)) { throw 'Local OpenCode config not found.' }
if ($DatasetZip -and $DatasetRoot) { throw 'Choose -DatasetZip or -DatasetRoot, not both.' }
if ($DatasetZip -and -not (Test-Path -LiteralPath $DatasetZip -PathType Leaf)) { throw 'Dataset ZIP not found.' }
if (-not $DatasetZip -and -not $DatasetRoot) { $DatasetRoot = Join-Path $PSScriptRoot 'DatasetNew' }
if ($DatasetRoot -and -not (Test-Path -LiteralPath $DatasetRoot -PathType Container)) { throw 'DatasetNew folder not found.' }
$venv = Join-Path $PSScriptRoot '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    & py -3 -m venv "$venv"
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python environment.' }
}
& $python -c "import sys, importlib.util as u; sys.exit(0 if all(u.find_spec(n) for n in ('numpy','pandas','sklearn','tqdm')) else 1)"
if ($LASTEXITCODE -ne 0) {
    & $python -m pip install --disable-pip-version-check -r (Join-Path $PSScriptRoot 'requirements-windows.txt')
    if ($LASTEXITCODE -ne 0) { throw 'Windows dependencies failed to install. Check the approved pip index.' }
}
$argsToPython = @('--opencode-config', $OpenCodeConfig, '--provider', $Provider, '--model', $Model)
if ($Smoke) { $argsToPython += '--smoke' }
if ($AllowPrivateHttp) { $argsToPython += '--allow-private-http' }
if ($DatasetZip) { $argsToPython += @('--dataset-zip', $DatasetZip) }
if ($DatasetRoot) { $argsToPython += @('--dataset-root', $DatasetRoot) }
if ($Output) { $argsToPython += @('--output', $Output) }
& $python -B (Join-Path $PSScriptRoot 'run_company_windows.py') @argsToPython
exit $LASTEXITCODE

