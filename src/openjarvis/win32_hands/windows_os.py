"""Windows OS & Desktop Control tools: apps, volume/media, clipboard, file search/ops, and guarded PowerShell."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil
import pyperclip

from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

# Virtual-Key codes for Windows media & volume keys
_VK_MEDIA: dict[str, int] = {
    "play_pause": 0xB3,
    "next_track": 0xB0,
    "prev_track": 0xB1,
    "stop_media": 0xB2,
    "mute_toggle": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
}

_STACK_FD_PATH = Path(r"E:\jarvis-stack\bin\fd.exe")


def _find_fd_binary() -> str | None:
    """Locate `fd.exe` on `E:\\jarvis-stack\\bin` or `PATH`."""
    if _STACK_FD_PATH.exists():
        return str(_STACK_FD_PATH)
    return shutil.which("fd")


def _build_local_file_entry(fpath: Path) -> dict[str, Any] | None:
    try:
        st = fpath.stat()
        return {
            "path": str(fpath),
            "size_kb": round(st.st_size / 1024, 1),
            "modified": datetime.fromtimestamp(st.st_mtime).isoformat(
                timespec="minutes"
            ),
        }
    except OSError:
        return None


_KNOWN_APPS: dict[str, str] = {
    "brave": r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
    "chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "google chrome": r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "edge": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
    "paint": "mspaint.exe",
    "task manager": "taskmgr.exe",
    "settings": "ms-settings:",
    "vscode": "code",
    "code": "code",
}

_BLOCKED_CLI_TOOLS = {
    "taskkill",
    "taskkill.exe",
    "shutdown",
    "shutdown.exe",
    "logoff",
    "cmd",
    "cmd.exe",
    "powershell",
    "powershell.exe",
    "pwsh",
    "pwsh.exe",
    "wt",
    "wt.exe",
    "windowsterminal",
    "windowsterminal.exe",
    "conhost",
    "conhost.exe",
    "reg",
    "reg.exe",
    "regedit",
    "regedit.exe",
    "sc",
    "net",
    "netsh",
    "wmic",
    "diskpart",
    "format",
    "del",
    "erase",
    "rmdir",
}

_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "AppData",
    "$RECYCLE.BIN",
    "System Volume Information",
}


def _tap_vk(vk_code: int) -> None:
    user32 = ctypes.windll.user32
    user32.keybd_event(vk_code, 0, 0, 0)
    user32.keybd_event(vk_code, 0, 2, 0)


def _find_start_menu_shortcut(app_name: str) -> Path | None:
    needle = app_name.lower().strip()
    roots = [
        Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs",
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
        / r"Microsoft\Windows\Start Menu\Programs",
    ]
    best: Path | None = None
    for root in roots:
        if not root.exists():
            continue
        for lnk in root.rglob("*.lnk"):
            stem = lnk.stem.lower()
            if stem == needle:
                return lnk
            if needle in stem and best is None:
                best = lnk
    return best


def register_windows_tools(registry: ToolRegistry) -> None:
    """Register Windows desktop, media, brightness, power, clipboard, file, and guarded shell tools."""

    @registry.register(
        name="get_system_status",
        description="Get live Windows PC health: CPU usage, RAM usage, battery status, disk space, and active foreground window.",
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_READ,
    )
    def get_system_status() -> dict[str, Any]:
        vm = psutil.virtual_memory()
        batt = psutil.sensors_battery()
        active_win = ""
        try:
            import pygetwindow as gw

            win = gw.getActiveWindow()
            active_win = win.title if win else ""
        except Exception:
            active_win = ""

        disks: list[dict[str, Any]] = []
        for part in psutil.disk_partitions(all=False):
            if "cdrom" in part.opts.lower():
                continue
            try:
                u = psutil.disk_usage(part.mountpoint)
                disks.append(
                    {
                        "drive": part.mountpoint,
                        "free_gb": round(u.free / (1024**3), 1),
                        "total_gb": round(u.total / (1024**3), 1),
                        "percent_used": u.percent,
                    }
                )
            except Exception:
                continue

        return {
            "cpu_percent": psutil.cpu_percent(interval=0.2),
            "ram_used_gb": round(vm.used / (1024**3), 2),
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_percent": vm.percent,
            "battery": {
                "percent": round(batt.percent, 1),
                "plugged_in": bool(batt.power_plugged),
            }
            if batt
            else None,
            "disks": disks,
            "active_window": active_win,
        }

    @registry.register(
        name="open_application",
        description="Launch a Windows application, URI scheme (like ms-settings:), or Start Menu program by name.",
        parameters={
            "type": "object",
            "properties": {
                "app_name": {
                    "type": "string",
                    "description": "Application name (e.g., 'Brave', 'Notepad', 'Calculator', 'Spotify', 'VSCode', 'Settings').",
                },
                "arguments": {
                    "type": "string",
                    "description": "Optional file path or URL argument to open with the app.",
                },
            },
            "required": ["app_name"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def open_application(app_name: str, arguments: str = "") -> dict[str, Any]:
        key = app_name.strip().lower()
        if not key:
            return {"ok": False, "error": "app_name is required."}
        head = key.split()[0]
        if (
            key in _BLOCKED_CLI_TOOLS
            or head in _BLOCKED_CLI_TOOLS
            or Path(key).name in _BLOCKED_CLI_TOOLS
            or Path(head).name in _BLOCKED_CLI_TOOLS
        ):
            return {
                "ok": False,
                "error": f"'{app_name}' is a system/shell CLI utility and cannot be run via open_application. Use confirmation-gated `run_powershell` or `system_power_action`.",
            }
        target = _KNOWN_APPS.get(key)
        if key in ("chrome", "google chrome") and target and not Path(target).exists():
            local_chrome = os.path.expandvars(
                r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
            )
            if Path(local_chrome).exists():
                target = local_chrome

        if target and target.endswith(":"):
            os.startfile(target)  # noqa: S606
            return {"ok": True, "launched": target}

        profile_dir = os.getenv("CHROME_PROFILE_DIRECTORY", "").strip()

        def _launch_cmd(bin_path: str) -> list[str]:
            cmd = [bin_path]
            if (
                profile_dir
                and Path(bin_path).name.lower() == "chrome.exe"
                and "--profile-directory" not in (arguments or "").lower()
            ):
                cmd.append(f"--profile-directory={profile_dir}")
            if arguments:
                cmd.append(arguments)
            return cmd

        resolved_target = (
            target
            if target and Path(target).exists()
            else (shutil.which(target) if target else None)
        )
        if resolved_target:
            subprocess.Popen(_launch_cmd(resolved_target), shell=False)  # noqa: S603
            return {"ok": True, "launched": resolved_target, "arguments": arguments}

        resolved_key = shutil.which(key)
        if resolved_key:
            subprocess.Popen(_launch_cmd(resolved_key), shell=False)  # noqa: S603
            return {"ok": True, "launched": resolved_key, "arguments": arguments}

        shortcut = _find_start_menu_shortcut(app_name)
        if shortcut:
            os.startfile(str(shortcut))  # noqa: S606
            return {
                "ok": True,
                "launched": shortcut.name,
                "shortcut_path": str(shortcut),
            }

        return {
            "ok": False,
            "error": f"Could not locate application '{app_name}' in known apps, PATH, or Start Menu.",
        }

    @registry.register(
        name="control_volume_and_media",
        description="Set Windows master volume (0-100) or trigger media keys (play_pause, next_track, prev_track, mute_toggle).",
        parameters={
            "type": "object",
            "properties": {
                "volume_percent": {
                    "type": "integer",
                    "description": "Optional target master volume level from 0 to 100.",
                },
                "media_action": {
                    "type": "string",
                    "enum": [
                        "play_pause",
                        "next_track",
                        "prev_track",
                        "stop_media",
                        "mute_toggle",
                        "volume_up",
                        "volume_down",
                    ],
                    "description": "Optional media transport or mute action.",
                },
            },
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def control_volume_and_media(
        volume_percent: int | None = None,
        media_action: str | None = None,
    ) -> dict[str, Any]:
        actions_done: list[str] = []
        vol_error: str | None = None

        if volume_percent is not None:
            clamped = max(0, min(100, int(volume_percent)))
            try:
                import comtypes
                from pycaw.pycaw import AudioUtilities

                comtypes.CoInitialize()
                try:
                    device = AudioUtilities.GetSpeakers()
                    volume = device.EndpointVolume
                    volume.SetMasterVolumeLevelScalar(clamped / 100.0, None)
                    actions_done.append(f"Master volume set to {clamped}%")
                finally:
                    comtypes.CoUninitialize()
            except Exception as exc:
                vol_error = f"Failed to set master volume: {exc}"

        if media_action and media_action in _VK_MEDIA:
            _tap_vk(_VK_MEDIA[media_action])
            actions_done.append(f"Triggered {media_action}")

        if vol_error and not actions_done:
            return {"ok": False, "error": vol_error, "actions": actions_done}
        return {
            "ok": vol_error is None,
            "actions": actions_done,
            **({"error": vol_error} if vol_error else {}),
        }

    @registry.register(
        name="clipboard_tool",
        description="Read current text from the Windows clipboard or copy text into the clipboard.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "write"],
                    "description": "'read' returns clipboard text; 'write' copies `text` to clipboard.",
                },
                "text": {
                    "type": "string",
                    "description": "Text to copy when action='write'.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def clipboard_tool(action: str, text: str = "") -> dict[str, Any]:
        if action == "write":
            pyperclip.copy(text)
            return {"ok": True, "copied_chars": len(text)}
        content = pyperclip.paste()
        return {"ok": True, "clipboard_text": content[:4000]}

    @registry.register(
        name="search_local_files",
        description="Search for files by name/keyword inside user folders (Downloads, Documents, Desktop, or a specified path).",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Substring or filename pattern (e.g. 'invoice', '.pdf', 'report').",
                },
                "folder": {
                    "type": "string",
                    "description": "Optional directory name ('Downloads', 'Documents', 'Desktop') or full folder path.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum matching files to return (default 20).",
                },
            },
            "required": ["query"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    def search_local_files(
        query: str, folder: str = "", max_results: int = 20
    ) -> dict[str, Any]:
        home = Path.home()
        folder_clean = folder.strip()
        if not folder_clean:
            roots = [home / "Downloads", home / "Documents", home / "Desktop"]
        elif folder_clean.lower() in (
            "downloads",
            "documents",
            "desktop",
            "pictures",
            "music",
            "videos",
        ):
            roots = [home / folder_clean.capitalize()]
        else:
            roots = [Path(folder_clean).expanduser()]

        needle = query.lower().strip()
        matches: list[dict[str, Any]] = []
        limit = max(1, min(50, max_results))
        existing_roots = [r for r in roots if r.exists()]

        fd_bin = _find_fd_binary() if needle and existing_roots else None
        if fd_bin:
            try:
                cmd = [
                    fd_bin,
                    "--type",
                    "f",
                    "--ignore-case",
                    "--fixed-strings",
                    "--max-results",
                    str(limit),
                    "--exclude",
                    ".git",
                    "--exclude",
                    "node_modules",
                    "--exclude",
                    ".venv",
                    "--exclude",
                    "__pycache__",
                    "--",
                    needle,
                    *[str(r) for r in existing_roots],
                ]
                proc = subprocess.run(  # noqa: S603
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=8.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
                )
                if proc.returncode in (0, 1):
                    for line in (proc.stdout or "").splitlines():
                        p_str = line.strip()
                        if not p_str:
                            continue
                        entry = _build_local_file_entry(Path(p_str))
                        if entry is not None:
                            matches.append(entry)
                        if len(matches) >= limit:
                            break
                    return {"count": len(matches), "files": matches}
            except Exception:
                matches.clear()

        for root in existing_roots:
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
                for fname in filenames:
                    if needle in fname.lower():
                        entry = _build_local_file_entry(Path(dirpath) / fname)
                        if entry is not None:
                            matches.append(entry)
                        if len(matches) >= limit:
                            return {"count": len(matches), "files": matches}

        return {"count": len(matches), "files": matches}

    @registry.register(
        name="manage_file",
        description="Move, rename, copy, or delete (send to Recycle Bin) a local file. Requires user confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["move", "copy", "recycle"],
                    "description": "Operation to perform. 'recycle' safely sends the file to the Windows Recycle Bin.",
                },
                "source_path": {
                    "type": "string",
                    "description": "Full path of the source file.",
                },
                "destination_path": {
                    "type": "string",
                    "description": "Full destination path (required for move and copy).",
                },
            },
            "required": ["operation", "source_path"],
        },
        tier=PermissionTier.CONFIRM,
        summary_fn=lambda a: (
            f"Recycle file '{a.get('source_path')}'"
            if a.get("operation") == "recycle"
            else f"{str(a.get('operation', '')).capitalize()} '{a.get('source_path')}' -> '{a.get('destination_path')}'"
        ),
    )
    def manage_file(
        operation: str, source_path: str, destination_path: str = ""
    ) -> dict[str, Any]:
        src = Path(source_path).expanduser().resolve()
        if not src.exists():
            return {"ok": False, "error": f"Source path does not exist: {src}"}

        if operation == "recycle":
            vb_method = "DeleteDirectory" if src.is_dir() else "DeleteFile"
            escaped = str(src).replace("'", "''")
            ps_script = (
                "Add-Type -AssemblyName Microsoft.VisualBasic; "
                f"[Microsoft.VisualBasic.FileIO.FileSystem]::{vb_method}('{escaped}', "
                "'OnlyErrorDialogs', 'SendToRecycleBin')"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
            return {"ok": True, "action": "sent_to_recycle_bin", "path": str(src)}

        if not destination_path:
            return {"ok": False, "error": "destination_path is required for move/copy."}
        dst = Path(destination_path).expanduser().resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)

        if operation == "move":
            shutil.move(str(src), str(dst))
            return {"ok": True, "action": "moved", "from": str(src), "to": str(dst)}
        if operation == "copy":
            if src.is_dir():
                shutil.copytree(str(src), str(dst), dirs_exist_ok=True)
            else:
                shutil.copy2(str(src), str(dst))
            return {"ok": True, "action": "copied", "from": str(src), "to": str(dst)}

        return {"ok": False, "error": f"Unsupported operation: {operation}"}

    @registry.register(
        name="run_powershell",
        description="Execute a Windows PowerShell command and return stdout/stderr. Always gated by user confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Exact PowerShell command line to run.",
                },
            },
            "required": ["command"],
        },
        tier=PermissionTier.CONFIRM,
        summary_fn=lambda a: f"Run PowerShell: {a.get('command', '')}",
    )
    def run_powershell(command: str) -> dict[str, Any]:
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=no_win,
        )
        return {
            "ok": proc.returncode == 0,
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-3000:],
            "stderr": proc.stderr[-1500:],
        }

    @registry.register(
        name="set_screen_brightness",
        description="Set laptop screen brightness percentage from 0 to 100.",
        parameters={
            "type": "object",
            "properties": {
                "percent": {
                    "type": "integer",
                    "description": "Target display brightness percentage (0-100).",
                },
            },
            "required": ["percent"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def set_screen_brightness(percent: int) -> dict[str, Any]:
        clamped = max(0, min(100, int(percent)))
        ps_cmd = (
            "Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods "
            f"| Invoke-CimMethod -MethodName WmiSetBrightness -Arguments @{{Timeout=1; Brightness={clamped}}} | Out-Null"
        )
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=no_win,
        )
        if proc.returncode != 0:
            return {
                "ok": False,
                "error": proc.stderr.strip()
                or "Display does not support WMI brightness.",
            }
        return {"ok": True, "brightness_percent": clamped}

    @registry.register(
        name="lock_pc",
        description="Immediately lock the Windows workstation screen (Win+L).",
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_SAFE,
    )
    def lock_pc() -> dict[str, Any]:
        ok = bool(ctypes.windll.user32.LockWorkStation())
        return {"ok": ok, "action": "locked"}

    @registry.register(
        name="system_power_action",
        description="Put the Windows PC to sleep, restart it, or shut it down. Always requires user confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["sleep", "restart", "shutdown"],
                    "description": "System power state to trigger.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.CONFIRM,
        summary_fn=lambda a: (
            f"System Power Action: {str(a.get('action', '')).upper()} this PC"
        ),
    )
    def system_power_action(action: str) -> dict[str, Any]:
        act = action.strip().lower()
        no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if act == "sleep":
            ps_sleep = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "[System.Windows.Forms.Application]::SetSuspendState('Suspend', $false, $false) | Out-Null"
            )
            subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_sleep],
                shell=False,
                creationflags=no_win,
            )  # noqa: S603
            return {"ok": True, "action": "sleep"}
        if act == "restart":
            subprocess.run(
                ["shutdown", "/r", "/t", "5"],
                check=True,
                timeout=15,
                creationflags=no_win,
            )  # noqa: S603
            return {"ok": True, "action": "restart_in_5s"}
        if act == "shutdown":
            subprocess.run(
                ["shutdown", "/s", "/t", "5"],
                check=True,
                timeout=15,
                creationflags=no_win,
            )  # noqa: S603
            return {"ok": True, "action": "shutdown_in_5s"}
        return {"ok": False, "error": f"Unsupported power action: {action}"}

    @registry.register(
        name="manage_window",
        description="Focus, minimize, or maximize an open desktop window by title (or the active window).",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["focus", "minimize", "maximize"],
                    "description": "Window operation.",
                },
                "title_query": {
                    "type": "string",
                    "description": "Window title substring (leave empty to target the active window).",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def manage_window(action: str, title_query: str = "") -> dict[str, Any]:
        import pygetwindow as gw

        win = None
        if title_query.strip():
            matches = [
                w
                for w in gw.getAllWindows()
                if title_query.lower() in (w.title or "").lower()
            ]
            win = matches[0] if matches else None
        else:
            win = gw.getActiveWindow()

        if not win:
            return {"ok": False, "error": f"No open window matching '{title_query}'."}

        if action == "minimize":
            win.minimize()
        elif action == "maximize":
            win.maximize()
        else:
            if win.isMinimized:
                win.restore()
            hwnd = int(getattr(win, "_hWnd", 0) or 0)
            focused = False
            if hwnd:
                try:
                    from openjarvis.win32_hands.desktop_agent import force_focus_hwnd

                    focused = force_focus_hwnd(hwnd)
                except Exception:
                    focused = False
            if not focused:
                try:
                    win.activate()
                except Exception as exc:
                    return {
                        "ok": False,
                        "error": f"Failed to focus window '{win.title}': {exc}",
                    }
        return {"ok": True, "action": action, "window": win.title}
