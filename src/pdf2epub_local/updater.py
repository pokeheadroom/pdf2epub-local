"""Safe HTTPS GitHub Releases updater preserving toolset models, dictionaries & job progress.

Pure Python standard library module shared by the GUI, CLI, and standalone Setup Wizard.
Verifies HTTPS host allowlisting, redirect targets, SHA-256 against release `SHA256SUMS.txt`,
ZIP CRC integrity, and path-traversal safety before staging an atomic `.bak`-rollback swap.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

from .install_state import APP_UNINSTALL_KEY, get_data_root, is_portable_install

DEFAULT_REPO = "pokeheadroom/pdf2epub-local"
ALLOWED_UPDATE_HOSTS = frozenset({
    "api.github.com",
    "github.com",
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
})
ALLOWED_UPDATE_SUFFIXES = (".githubusercontent.com",)

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)(?:\.(\d+))?(?:[-+].*)?$")


def _is_allowed_host(host: str) -> bool:
    h = (host or "").lower().rstrip(".")
    return h in ALLOWED_UPDATE_HOSTS or any(h.endswith(s) for s in ALLOWED_UPDATE_SUFFIXES)


def _validate_https_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS update URL: {url}")
    if not _is_allowed_host(parsed.hostname or ""):
        raise ValueError(f"Update host not in allowlist: {parsed.hostname}")


class _UpdateRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        _validate_https_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def parse_semver(version: str) -> tuple[int, int, int]:
    m = _SEMVER_RE.match((version or "").strip())
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def is_newer_version(latest: str, current: str) -> bool:
    return parse_semver(latest) > parse_semver(current)


def parse_sha256sums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln in (text or "").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 2 and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
            fname = parts[1].lstrip("*").replace("\\", "/").rsplit("/", 1)[-1]
            out[fname] = parts[0].lower()
    return out


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _http_get_text(url: str, *, timeout: float = 15.0, user_agent: str | None = None) -> str:
    _validate_https_url(url)
    opener = urllib.request.build_opener(_UpdateRedirectHandler())
    from . import __version__ as _app_ver
    ua = user_agent or f"pdf2epub-local-updater/{_app_ver}"
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "application/vnd.github+json"})
    with opener.open(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def check_for_updates(
    current_version: str,
    *,
    repo: str = DEFAULT_REPO,
    timeout: float = 12.0,
) -> dict[str, Any]:
    """Query GitHub Releases latest metadata and locate the Windows portable zip + SHA-256."""
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    raw = _http_get_text(api_url, timeout=timeout, user_agent=f"pdf2epub-local/{current_version}")
    data = json.loads(raw)
    tag = str(data.get("tag_name") or "").strip()
    latest = tag.lstrip("v")
    assets = list(data.get("assets") or [])

    zip_asset = next(
        (a for a in assets if str(a.get("name", "")).endswith("-win-x64-portable.zip")),
        None,
    )
    sums_asset = next(
        (a for a in assets if str(a.get("name", "")).upper() == "SHA256SUMS.TXT"),
        None,
    )
    expected_sha = ""
    if sums_asset and sums_asset.get("browser_download_url"):
        try:
            sums_txt = _http_get_text(str(sums_asset["browser_download_url"]), timeout=timeout)
            parsed = parse_sha256sums(sums_txt)
            if zip_asset:
                expected_sha = parsed.get(str(zip_asset["name"]), "")
        except Exception:
            expected_sha = ""

    return {
        "ok": True,
        "current_version": current_version,
        "latest_version": latest,
        "tag_name": tag,
        "update_available": is_newer_version(latest, current_version),
        "release_url": str(data.get("html_url") or f"https://github.com/{repo}/releases/latest"),
        "published_at": str(data.get("published_at") or ""),
        "notes": str(data.get("body") or "")[:4000],
        "asset_name": str(zip_asset.get("name", "")) if zip_asset else "",
        "asset_url": str(zip_asset.get("browser_download_url", "")) if zip_asset else "",
        "asset_size": int(zip_asset.get("size") or 0) if zip_asset else 0,
        "expected_sha256": expected_sha,
    }


def verify_release_zip(zip_path: Path, *, expected_sha256: str = "", require_exe: bool = True) -> dict[str, Any]:
    """Validate SHA-256, ZIP CRC integrity, path-traversal safety, and executable presence."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Release archive not found: {zip_path.name}")
    actual_sha = _compute_sha256(zip_path)
    if expected_sha256 and actual_sha != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch (expected {expected_sha256[:12]}..., got {actual_sha[:12]}...).")
    if not zipfile.is_zipfile(zip_path):
        raise ValueError("Downloaded file is not a valid ZIP archive.")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt ZIP entry: {bad}")
        names = zf.namelist()
        for nm in names:
            norm = nm.replace("\\", "/")
            if norm.startswith("/") or ".." in norm.split("/") or (len(norm) >= 2 and norm[1] == ":"):
                raise ValueError(f"Refusing unsafe archive member path: {nm}")
        if require_exe and not any(n.replace("\\", "/").rsplit("/", 1)[-1].lower() == "pdf2epub-local-gui.exe" for n in names):
            raise ValueError("Archive does not contain pdf2epub-local-gui.exe.")
    return {"ok": True, "sha256": actual_sha, "entries": len(names)}


def safe_extract_release_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Safely extract a verified release archive into `dest_dir` (flattening single top folder if present)."""
    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member = (dest_root / info.filename).resolve()
            if not str(member).startswith(str(dest_root) + os.sep) and member != dest_root:
                raise ValueError(f"Refusing unsafe zip member path: {info.filename}")
        zf.extractall(dest_root)

    if (dest_root / "pdf2epub-local-gui.exe").is_file():
        return dest_root
    for child in dest_root.iterdir():
        if child.is_dir() and (child / "pdf2epub-local-gui.exe").is_file():
            return child
    return dest_root


def download_and_verify_update(
    update_info: dict[str, Any],
    *,
    dest_dir: Path | None = None,
    require_sha256: bool = True,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Download release zip from GitHub Releases and verify SHA-256 + archive integrity."""
    url = str(update_info.get("asset_url") or "")
    name = str(update_info.get("asset_name") or "")
    expected_sha = str(update_info.get("expected_sha256") or "").lower()
    if not url or not name:
        raise ValueError("Release metadata is missing downloadable Windows portable zip asset.")
    if require_sha256 and not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("Release is missing a valid SHA256SUMS.txt checksum — refusing unverified download.")
    _validate_https_url(url)

    out_dir = dest_dir or (get_data_root() / "updates")
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_name = name.replace("\\", "/").rsplit("/", 1)[-1]
    dest = out_dir / safe_name
    part = dest.with_suffix(dest.suffix + ".part")

    opener = urllib.request.build_opener(_UpdateRedirectHandler())
    from . import __version__ as _app_ver
    req = urllib.request.Request(url, headers={"User-Agent": f"pdf2epub-local-updater/{_app_ver}"})
    downloaded = 0
    try:
        with opener.open(req, timeout=120) as resp, part.open("wb") as fh:
            total = int(resp.headers.get("Content-Length") or update_info.get("asset_size") or 0)
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    progress_cb({
                        "stage": "downloading",
                        "label": f"Downloading {safe_name}",
                        "downloaded": downloaded,
                        "total": total,
                        "pct": round(100.0 * downloaded / total, 1) if total > 0 else 0.0,
                    })
        os.replace(part, dest)
        ver = verify_release_zip(dest, expected_sha256=expected_sha, require_exe=True)
        return {"ok": True, "zip_path": str(dest), "bytes": downloaded, **ver}
    except Exception:
        part.unlink(missing_ok=True)
        raise


def build_apply_update_ps1(
    *,
    staged_dir: Path,
    install_dir: Path,
    pid_to_wait: int,
    new_version: str,
    preserve_portable: bool,
    relaunch: bool,
) -> str:
    """Generate a safe PowerShell script that swaps ONLY app binaries with `.bak` rollback."""
    def _q(s: str) -> str:
        return "'" + s.replace("'", "''") + "'"

    relaunch_line = (
        f"""$exePath = Join-Path $dst 'pdf2epub-local-gui.exe'
  if (Test-Path $exePath) {{
    $proc = Start-Process -FilePath $exePath -ArgumentList @('--post-update', {_q(new_version)}) -WorkingDirectory $dst -PassThru
    Write-UpdLog "Relaunched $exePath (PID=$($proc.Id))"
  }} else {{
    Write-UpdLog "Relaunch skipped: $exePath not found"
  }}"""
        if relaunch
        else ""
    )
    rollback_relaunch = (
        """  $rbExe = Join-Path $dst 'pdf2epub-local-gui.exe'
  if (Test-Path $rbExe) {
    try { Start-Process -FilePath $rbExe -WorkingDirectory $dst | Out-Null; Write-UpdLog "Relaunched restored binary after rollback." } catch {}
  }"""
        if relaunch
        else ""
    )
    portable_keep = "$keep = @('toolset', 'data', '.portable')" if preserve_portable else "$keep = @()"
    reg_update = (
        ""
        if preserve_portable
        else f"""
try {{
  $rk = 'HKCU:\\{APP_UNINSTALL_KEY}'
  if (Test-Path $rk) {{ Set-ItemProperty -Path $rk -Name DisplayVersion -Value {_q(new_version)} }}
}} catch {{}}"""
    )
    return f"""$ErrorActionPreference = 'Stop'
$src = {_q(str(staged_dir))}
$dst = {_q(str(install_dir))}
$bak = $dst + '.bak'
$waitPid = {int(pid_to_wait)}
$logFile = Join-Path (Split-Path $MyInvocation.MyCommand.Path -Parent) 'apply_update.log'
function Write-UpdLog([string]$msg) {{
  try {{ "$(Get-Date -Format 'u') $msg" | Out-File -FilePath $logFile -Append -Encoding utf8 }} catch {{}}
}}
{portable_keep}

Write-UpdLog "Starting in-place update to {_q(new_version)} (waitPid=$waitPid, dst=$dst)"
if ($waitPid -gt 0) {{
  for ($i = 0; $i -lt 60; $i++) {{
    if (-not (Get-Process -Id $waitPid -ErrorAction SilentlyContinue)) {{ break }}
    Start-Sleep -Milliseconds 500
  }}
}}
# Also wait for any remaining pdf2epub-local-gui process launched from $dst
$dstNorm = [System.IO.Path]::GetFullPath($dst).TrimEnd([char]92).ToLowerInvariant()
for ($i = 0; $i -lt 30; $i++) {{
  $still = @(Get-Process -Name 'pdf2epub-local-gui' -ErrorAction SilentlyContinue | Where-Object {{
    try {{ $_.Path -and $_.Path.ToLowerInvariant().StartsWith($dstNorm) }} catch {{ $false }}
  }})
  if ($still.Count -eq 0) {{ break }}
  Start-Sleep -Milliseconds 500
}}
# Give Windows / WebView2 / Defender a moment to release file handles
Start-Sleep -Milliseconds 1500

try {{
  if (Test-Path $bak) {{ Remove-Item $bak -Recurse -Force }}
  New-Item -ItemType Directory -Force -Path $bak | Out-Null
  New-Item -ItemType Directory -Force -Path $dst | Out-Null

  # Move existing app files (NEVER persistent toolset/data/.portable) into backup (with brief lock retry)
  Get-ChildItem -Path $dst -Force | Where-Object {{ $keep -notcontains $_.Name }} | ForEach-Object {{
    $moved = $false
    for ($try = 0; $try -lt 12; $try++) {{
      try {{
        Move-Item -Path $_.FullName -Destination (Join-Path $bak $_.Name) -Force
        $moved = $true
        break
      }} catch {{
        if ($try -eq 11) {{ throw }}
        Start-Sleep -Milliseconds 500
      }}
    }}
  }}

  # Copy new release files (skipping .portable marker for managed installs)
  Get-ChildItem -Path $src -Force | Where-Object {{
    if ({' $true ' if preserve_portable else ' $_.Name -ne ".portable" '}) {{ $true }} else {{ $false }}
  }} | ForEach-Object {{
    Copy-Item -Path $_.FullName -Destination (Join-Path $dst $_.Name) -Recurse -Force
  }}
{reg_update}
  Remove-Item $bak -Recurse -Force -ErrorAction SilentlyContinue
  Write-UpdLog "Swap complete; relaunching app."
  {relaunch_line}
}} catch {{
  Write-UpdLog "Update failed: $($_.Exception.Message) — rolling back."
  # Roll back on any failure
  if (Test-Path $bak) {{
    Get-ChildItem -Path $dst -Force | Where-Object {{ $keep -notcontains $_.Name }} | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Get-ChildItem -Path $bak -Force | ForEach-Object {{
      Move-Item -Path $_.FullName -Destination (Join-Path $dst $_.Name) -Force
    }}
  }}
{rollback_relaunch}
  exit 1
}}
"""



def build_clean_subprocess_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build a sanitized environment for spawning/relaunching a frozen PyInstaller executable.

    Per PyInstaller 6.x official docs, setting `PYINSTALLER_RESET_ENVIRONMENT=1` and removing
    inherited `_MEIPASS*` / `_PYI_*` / `sys._MEIPASS` PATH entries prevents a relaunched frozen
    executable from crashing by inheriting the exiting parent's bootloader environment.
    """
    env = dict(os.environ if base_env is None else base_env)
    for key in list(env.keys()):
        ku = key.upper()
        if ku.startswith("_PYI_") or ku.startswith("_MEIPASS") or ku in {
            "TCL_LIBRARY",
            "TK_LIBRARY",
            "PYTHONPATH",
            "PYTHONHOME",
        }:
            env.pop(key, None)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp_norm = os.path.normcase(os.path.abspath(str(meipass)))
        for pkey in ("PATH", "Path"):
            if pkey in env:
                parts = [
                    seg
                    for seg in env[pkey].split(os.pathsep)
                    if seg and not os.path.normcase(os.path.abspath(seg)).startswith(mp_norm)
                ]
                env[pkey] = os.pathsep.join(parts)
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    return env


def build_apply_update_cmd(
    *,
    staged_dir: Path,
    install_dir: Path,
    pid_to_wait: int,
    new_version: str,
    preserve_portable: bool,
    relaunch: bool,
) -> str:
    """Generate a parenthesis-free Windows .cmd updater using robocopy + PID wait + clean PyInstaller relaunch."""
    src_s = str(staged_dir)
    dst_s = str(install_dir)
    ver_s = str(new_version or "")
    exclude_files = "" if preserve_portable else "/XF .portable"
    reg_line = (
        ""
        if preserve_portable
        else rf'reg add "HKCU\{APP_UNINSTALL_KEY}" /v DisplayVersion /t REG_SZ /d "{ver_s}" /f >nul 2>&1'
    )
    if relaunch:
        relaunch_lines = [
            'if not exist "%EXE%" goto no_exe',
            f'echo [%DATE% %TIME%] Relaunching "%EXE%" --post-update "{ver_s}" >> "%LOG%"',
            'set "PYINSTALLER_RESET_ENVIRONMENT=1"',
            'set "_MEIPASS2="',
            'set "_PYI_APPLICATION_HOME_DIR="',
            'set "_PYI_ARCHIVE_FILE="',
            'set "_PYI_PARENT_PROCESS_LEVEL="',
            f'start "" /D "%DST%" "%EXE%" --post-update "{ver_s}"',
            'if not errorlevel 1 goto relaunch_done',
            'echo [%DATE% %TIME%] start failed, falling back to explorer.exe >> "%LOG%"',
            'explorer.exe "%EXE%"',
            'goto relaunch_done',
            ':no_exe',
            'echo [%DATE% %TIME%] Relaunch skipped: "%EXE%" not found >> "%LOG%"',
            ':relaunch_done',
        ]
    else:
        relaunch_lines = ['echo [%DATE% %TIME%] Relaunch disabled. >> "%LOG%"']

    wait_lines = [
        'if "%WAIT_PID%"=="0" goto wait_done',
        'set /a TRIES=0',
        ':wait_loop',
        r'tasklist /FI "PID eq %WAIT_PID%" /FO CSV /NH 2>nul | findstr /C:"\"%WAIT_PID%\"" >nul',
        'if errorlevel 1 goto wait_done',
        'set /a TRIES+=1',
        'if %TRIES% GEQ 60 goto wait_done',
        'ping -n 2 127.0.0.1 >nul',
        'goto wait_loop',
        ':wait_done',
        'ping -n 3 127.0.0.1 >nul',
    ]

    lines = [
        "@echo off",
        "setlocal EnableExtensions",
        f'set "SRC={src_s}"',
        f'set "DST={dst_s}"',
        r'set "EXE=%DST%\pdf2epub-local-gui.exe"',
        f'set "WAIT_PID={int(pid_to_wait)}"',
        'set "LOG=%~dp0apply_update.log"',
        "",
        f'echo [%DATE% %TIME%] Starting in-place update to {ver_s} waitPid=%WAIT_PID% dst=%DST% >> "%LOG%"',
        "",
        "REM Wait up to 60s for the exiting GUI PID (uses ping because timeout fails with stdin=DEVNULL)",
        *wait_lines,
        "",
        'if not exist "%DST%" mkdir "%DST%"',
        f'robocopy "%SRC%" "%DST%" /E /R:15 /W:1 /XD toolset data {exclude_files} /NFL /NDL /NJH /NJS >> "%LOG%" 2>&1',
        "set RC=%ERRORLEVEL%",
        'echo [%DATE% %TIME%] robocopy finished with exit code %RC% >> "%LOG%"',
        'if %RC% GEQ 8 echo [%DATE% %TIME%] robocopy reported an error RC=%RC% - relaunching existing binary. >> "%LOG%"',
    ]
    if reg_line:
        lines.append(reg_line)
    lines.extend(relaunch_lines)
    lines.extend(["endlocal", "exit /b 0"])
    return "\r\n".join(lines) + "\r\n"


def stage_in_place_update(
    zip_path: Path,
    install_dir: Path,
    *,
    new_version: str = "",
    pid_to_wait: int | None = None,
    relaunch: bool = True,
    launch_helper: bool = True,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract verified update zip to staging and optionally spawn detached swap helper."""
    up_root = work_dir or (get_data_root() / "updates")
    staging_root = up_root / "staging"
    if staging_root.exists():
        import shutil

        shutil.rmtree(staging_root, ignore_errors=True)
    app_src = safe_extract_release_zip(zip_path, staging_root)
    preserve_portable = is_portable_install(install_dir)
    pid_val = os.getpid() if pid_to_wait is None else int(pid_to_wait)
    cmd_txt = build_apply_update_cmd(
        staged_dir=app_src,
        install_dir=install_dir,
        pid_to_wait=pid_val,
        new_version=new_version,
        preserve_portable=preserve_portable,
        relaunch=relaunch,
    )
    script_path = up_root / "apply_update.cmd"
    # Write raw bytes so Windows text mode never doubles `\r\n` into `\r\r\n`.
    script_path.write_bytes(cmd_txt.encode("utf-8"))

    if launch_helper and sys.platform == "win32":
        # Note: Windows CreateProcess forbids combining CREATE_NO_WINDOW with DETACHED_PROCESS (WinError 87).
        # Use cmd.exe + robocopy with PYINSTALLER_RESET_ENVIRONMENT=1 (per PyInstaller 6.x docs) and cwd outside $dst.
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        comspec = os.environ.get("COMSPEC") or "cmd.exe"
        runner_log = up_root / "apply_update_runner.log"
        with runner_log.open("wb") as rl_fh:
            subprocess.Popen(
                [comspec, "/d", "/c", str(script_path)],
                cwd=str(up_root),
                env=build_clean_subprocess_env(),
                creationflags=flags,
                close_fds=True,
                stdin=subprocess.DEVNULL,
                stdout=rl_fh,
                stderr=subprocess.STDOUT,
            )
    return {
        "ok": True,
        "staged_dir": str(app_src),
        "script_path": str(script_path),
        "preserve_portable": preserve_portable,
        "launched": bool(launch_helper and sys.platform == "win32"),
    }


def cleanup_old_updates(
    work_dir: Path | None = None,
    *,
    keep_latest_zips: int = 1,
) -> dict[str, Any]:
    """Remove extracted `updates/staging/` and older downloaded release zips, keeping logs."""
    import shutil

    up_root = work_dir or (get_data_root() / "updates")
    summary: dict[str, Any] = {
        "ok": True,
        "removed_staging": False,
        "removed_zips": [],
        "kept_zips": [],
        "freed_bytes": 0,
        "errors": [],
    }
    if not up_root.is_dir():
        return summary

    staging_root = up_root / "staging"
    if staging_root.exists():
        freed_stage = 0
        for item in staging_root.rglob("*"):
            try:
                if item.is_file():
                    freed_stage += item.stat().st_size
            except OSError:
                pass
        try:
            shutil.rmtree(staging_root)
            summary["removed_staging"] = True
            summary["freed_bytes"] += freed_stage
        except OSError as exc:
            summary["ok"] = False
            summary["errors"].append(f"staging: {exc}")

    keep_n = max(0, int(keep_latest_zips))
    zips = [p for p in up_root.glob("pdf2epub-local-*-win-x64-portable.zip") if p.is_file()]
    zips.sort(key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    for idx, zp in enumerate(zips):
        if idx < keep_n:
            summary["kept_zips"].append(zp.name)
            continue
        try:
            sz = zp.stat().st_size
            zp.unlink()
            summary["removed_zips"].append(zp.name)
            summary["freed_bytes"] += sz
        except OSError as exc:
            summary["ok"] = False
            summary["errors"].append(f"{zp.name}: {exc}")
    return summary
