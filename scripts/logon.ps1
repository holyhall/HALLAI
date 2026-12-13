param([ValidateSet("Status","Enable","Disable")][string]$Action = "Status")
$ErrorActionPreference = "Stop"
$projectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonWindowless = Join-Path $projectDir ".venv\Scripts\pythonw.exe"
$shortcutPath = Join-Path ([Environment]::GetFolderPath("Startup")) "HALL QUANT LAB.lnk"
$shellObject = New-Object -ComObject WScript.Shell
$exists = Test-Path -LiteralPath $shortcutPath
if ($exists) {
    $existing = $shellObject.CreateShortcut($shortcutPath)
    if ($existing.TargetPath -ne $pythonWindowless -or $existing.Arguments -ne "-m hall.cli start") {
        throw "Shortcut belongs to a different launcher: $shortcutPath"
    }
}
if ($Action -eq "Enable") {
    if (!(Test-Path -LiteralPath $pythonWindowless)) { throw "Run the project bootstrap first." }
    $link = $shellObject.CreateShortcut($shortcutPath)
    $link.TargetPath = $pythonWindowless
    $link.Arguments = "-m hall.cli start"
    $link.WorkingDirectory = $projectDir
    $link.Save()
}
if ($Action -eq "Disable" -and $exists) { Remove-Item -LiteralPath $shortcutPath }
if (Test-Path -LiteralPath $shortcutPath) { "Enabled: $shortcutPath" } else { "Disabled" }
