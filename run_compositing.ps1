param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Arguments)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Write-Error 'Local Python environment not found. See COMPOSITING.md for setup.'
    exit 1
}
& $python (Join-Path $PSScriptRoot 'src/compositing.py') @Arguments
exit $LASTEXITCODE
