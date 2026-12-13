param([switch]$Open)
Set-Location (Split-Path $PSScriptRoot -Parent)
$labArgs = @('-m','hall.cli','start')
if ($Open) {$labArgs += '--open'}
& .\.venv\Scripts\python.exe @labArgs
exit $LASTEXITCODE

