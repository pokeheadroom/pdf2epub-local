param(
    [string]$PythonExe = "python",
    [string]$Version = "2.0.0"
)
$ErrorActionPreference = "Stop"

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$DistDir = Join-Path $Root "dist"
$BuildDir = Join-Path $Root "build_exe"
$Spec = Join-Path $Root "packaging\pdf2epub_local.spec"

Write-Host "Building pdf2epub-local-gui v$Version (zero bundled ONNX/GGUF weights)..."
& $PythonExe -m PyInstaller --noconfirm --clean --distpath $DistDir --workpath $BuildDir $Spec
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$AppDir = Join-Path $DistDir "pdf2epub-local-win-x64"
Set-Content -Path (Join-Path $AppDir ".portable") -Value "portable" -Encoding ascii
Copy-Item (Join-Path $Root "LICENSE"), (Join-Path $Root "NOTICE.md"), (Join-Path $Root "README.md"), (Join-Path $Root "scripts\fetch_deps.bat") $AppDir -Force

# Sanity guard: verify zero .onnx or .gguf weights slipped into the frozen bundle
$WeightHits = Get-ChildItem $AppDir -Recurse -Include "*.onnx","*.gguf" -ErrorAction SilentlyContinue
if ($WeightHits) {
    Write-Error "Unexpected model weights found in bundle: $($WeightHits.FullName -join ', ')"
    exit 1
}

$ZipPath = Join-Path $DistDir "pdf2epub-local-v$Version-win-x64-portable.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
Compress-Archive -Path "$AppDir\*" -DestinationPath $ZipPath -CompressionLevel Optimal

$Hash = (Get-FileHash $ZipPath -Algorithm SHA256).Hash.ToLower()
Write-Host "Built portable zip: $ZipPath"
Write-Host "SHA256: $Hash"
