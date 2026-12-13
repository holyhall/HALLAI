param([ValidateSet("cpu","cu128")] [string]$Torch = "cpu")
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (!(Test-Path .venv/Scripts/python.exe)) {
    py -3.13 -m venv .venv
    if ($LASTEXITCODE) {throw "Требуется Python 3.13 x64"}
}
$pythonLab = (Resolve-Path .venv/Scripts/python.exe).Path
& $pythonLab -m pip install -r requirements.lock
if ($LASTEXITCODE) {throw "Не удалось установить базовые зависимости"}
& $pythonLab -m pip install "torch==2.10.0+$Torch" --index-url "https://download.pytorch.org/whl/$Torch"
if ($LASTEXITCODE) {throw "Не удалось установить PyTorch"}
Push-Location apps/web
try {
    pnpm.cmd install --frozen-lockfile
    if ($LASTEXITCODE) {throw "Ошибка pnpm install"}
    pnpm.cmd run build
    if ($LASTEXITCODE) {throw "Ошибка сборки интерфейса"}
} finally {Pop-Location}
& $pythonLab -m hall.cli doctor
exit $LASTEXITCODE

