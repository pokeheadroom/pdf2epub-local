@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
set "EXIT_CODE=0"

echo ================================================================
echo   pdf2epub-local - Optimal Local Toolset ^& Dependency Fetcher
echo ================================================================
echo.

rem ---- Mode detection: Portable release vs Source checkout ----
if exist "%SCRIPT_DIR%.portable" goto :portable_mode
if exist "%SCRIPT_DIR%pdf2epub-local-gui.exe" goto :portable_mode

set "PROJ_DIR="
if exist "%SCRIPT_DIR%pyproject.toml" set "PROJ_DIR=%SCRIPT_DIR%"
if not defined PROJ_DIR if exist "%SCRIPT_DIR%..\pyproject.toml" (
    for %%I in ("%SCRIPT_DIR%..") do set "PROJ_DIR=%%~fI\"
)
if defined PROJ_DIR goto :source_mode

echo [ERROR] Could not locate either pdf2epub-local-gui.exe ^(portable mode^)
echo         or pyproject.toml ^(source checkout mode^).
set "EXIT_CODE=1"
goto :check_system_tools

:portable_mode
echo [Mode] Portable release detected.
if not exist "%SCRIPT_DIR%pdf2epub-local-gui.exe" (
    echo [ERROR] pdf2epub-local-gui.exe was not found next to this script.
    set "EXIT_CODE=1"
    goto :check_system_tools
)
echo Downloading/verifying optimal local ONNX models, tessdata_fast, and EPUBCheck...
echo.
"%SCRIPT_DIR%pdf2epub-local-gui.exe" --setup-download-all
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [WARN] Toolset setup exited with code %EXIT_CODE%. Check toolset_debug.jsonl for details.
)
goto :check_system_tools

:source_mode
echo [Mode] Source checkout detected at: %PROJ_DIR%
set "PY_CMD="
where python >nul 2>nul
if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY_CMD=python"
)
if not defined PY_CMD (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul
        if not errorlevel 1 set "PY_CMD=py -3"
    )
)
if not defined PY_CMD (
    echo [ERROR] Python 3.10+ ^(3.11+ recommended^) was not found on PATH.
    echo         Install from: https://www.python.org/downloads/
    set "EXIT_CODE=1"
    goto :check_system_tools
)

echo Using interpreter: %PY_CMD%
pushd "%PROJ_DIR%"
if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv virtual environment.
        popd
        set "EXIT_CODE=1"
        goto :check_system_tools
    )
)

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo [ERROR] Failed to activate .venv.
    popd
    set "EXIT_CODE=1"
    goto :check_system_tools
)

echo Installing/updating pdf2epub-local and optional extras...
python -m pip install --upgrade pip
if errorlevel 1 (
    echo [ERROR] pip upgrade failed.
    popd
    set "EXIT_CODE=1"
    goto :check_system_tools
)
python -m pip install -e ".[inspect,layout,neural-ocr,gui]"
if errorlevel 1 (
    echo [ERROR] Package installation failed.
    popd
    set "EXIT_CODE=1"
    goto :check_system_tools
)

echo.
echo Downloading/verifying optimal local ONNX models, tessdata_fast, and EPUBCheck...
python -m pdf2epub_local setup --download-all --verify
set "EXIT_CODE=%ERRORLEVEL%"
popd
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [WARN] Toolset setup exited with code %EXIT_CODE%. Check toolset_debug.jsonl for details.
)

:check_system_tools
echo.
echo ---- System Runtime Check ^(non-blocking^) ----
where tesseract >nul 2>nul
if errorlevel 1 (
    echo [MISSING] tesseract ^(Tesseract OCR 5^) not found on PATH.
    echo           Install: https://github.com/UB-Mannheim/tesseract/wiki
) else (
    echo [OK]      tesseract found on PATH.
)

where java >nul 2>nul
if errorlevel 1 (
    echo [MISSING] java ^(needed for W3C EPUBCheck 5.4.0 validation^) not found on PATH.
    echo           Install: https://adoptium.net/
) else (
    echo [OK]      java found on PATH.
)

echo.
if "%EXIT_CODE%"=="0" (
    echo [DONE] Dependency fetch and verification completed successfully.
) else (
    echo [DONE WITH WARNINGS/ERRORS] Exit code: %EXIT_CODE%
)
echo.
pause
exit /b %EXIT_CODE%
