Set-Location (Split-Path $PSScriptRoot -Parent)
& .\.venv\Scripts\python.exe -m hall.cli stop
exit $LASTEXITCODE

