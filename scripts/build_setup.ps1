param(
    [string]$PythonExe = "python",
    [string]$Version = "2.2.1"
)
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DistDir = Join-Path $Root "dist"
$BuildDir = Join-Path $Root "build_setup"
$Spec = Join-Path $Root "packaging\setup_wizard.spec"

# Stamp -Version into package source so PyInstaller freezes the exact release version
$InitFile = Join-Path $Root "src\pdf2epub_local\__init__.py"
$PyProjectFile = Join-Path $Root "pyproject.toml"
$InitText = [System.IO.File]::ReadAllText($InitFile, [System.Text.Encoding]::UTF8)
$InitText = [regex]::Replace($InitText, '__version__\s*=\s*"[^"]+"', "__version__ = `"$Version`"")
[System.IO.File]::WriteAllText($InitFile, $InitText, (New-Object System.Text.UTF8Encoding($false)))
$PyProjText = [System.IO.File]::ReadAllText($PyProjectFile, [System.Text.Encoding]::UTF8)
$PyProjText = [regex]::Replace($PyProjText, '(?m)^version\s*=\s*"[^"]+"', "version = `"$Version`"")
[System.IO.File]::WriteAllText($PyProjectFile, $PyProjText, (New-Object System.Text.UTF8Encoding($false)))
Write-Host "Stamped __version__ and pyproject.toml version -> $Version"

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
