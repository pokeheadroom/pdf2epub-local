param(
    [string]$PythonExe = "python",
    [string]$Version = "2.1.1"
)
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DistDir = Join-Path $Root "dist"
$BuildDir = Join-Path $Root "build_setup"
$Spec = Join-Path $Root "packaging\setup_wizard.spec"

Write-Host "Building standalone pdf2epub-local Setup Wizard v$Version..."
& $PythonExe -m PyInstaller --noconfirm --clean --distpath $DistDir --workpath $BuildDir $Spec
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$SrcExe = Join-Path $DistDir "pdf2epub-local-Setup-win-x64.exe"
$DstExe = Join-Path $DistDir "pdf2epub-local-Setup-v$Version-win-x64.exe"
if (Test-Path $DstExe) { Remove-Item $DstExe -Force }
Move-Item $SrcExe $DstExe -Force

$Hash = (Get-FileHash $DstExe -Algorithm SHA256).Hash.ToLower()
Write-Host "Built Setup Wizard: $DstExe"
Write-Host "SHA256: $Hash"
