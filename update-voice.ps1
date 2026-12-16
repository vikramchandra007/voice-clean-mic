# Installs the freshly built Voice (target\release\voice.exe) into dist\Voice and restarts it
# hidden in the tray. Your settings are kept. The mic is unavailable for ~2 seconds.
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$src = Join-Path $root 'target\release\voice.exe'
$dst = Join-Path $root 'dist\Voice\Voice.exe'
if (-not (Test-Path $src)) { throw "Build not found: $src" }
New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
Get-Process voice -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Milliseconds 700
Copy-Item $src $dst -Force
Copy-Item (Join-Path $root 'README.md') (Join-Path $root 'dist\Voice\README.md') -Force
if (Test-Path (Join-Path $root 'RESEARCH.md')) {
    Copy-Item (Join-Path $root 'RESEARCH.md') (Join-Path $root 'dist\Voice\RESEARCH.md') -Force
}
if (Test-Path (Join-Path $root 'TRANSLATION_RESEARCH.md')) {
    Copy-Item (Join-Path $root 'TRANSLATION_RESEARCH.md') (Join-Path $root 'dist\Voice\TRANSLATION_RESEARCH.md') -Force
}
Start-Process -FilePath $dst -ArgumentList '--tray'
Write-Host "Voice updated and running in the tray."
