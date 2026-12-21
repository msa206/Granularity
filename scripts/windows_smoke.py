"""Optional interactive audit for a finished distribution. Requires Windows and psutil."""
import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import subprocess
import tempfile
import time
from zipfile import ZipFile

import psutil
from release import ROOT, PACKAGES, isolated


def stop_window(process):
    """Ask only our own visible Granularity window to close normally."""
    user = ctypes.WinDLL("user32")
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    windows = []

    @callback
    def visit(hwnd, unused):
        pid = wintypes.DWORD()
        user.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        if pid.value == process.pid and user.IsWindowVisible(wintypes.HWND(hwnd)):
            title = ctypes.create_unicode_buffer(256)
            user.GetWindowTextW(wintypes.HWND(hwnd), title, len(title))
            if title.value.startswith("Granularity "):
                windows.append((hwnd, title.value))
        return True

    user.EnumWindows(visit, 0)
    for hwnd, title in windows:
        if "stopped" not in title:
            print("Opened", title)
            return bool(user.PostMessageW(wintypes.HWND(hwnd), 0x0010, 0, 0))
    return False


def inspect(command, env, cwd, window=False):
    modules = set()
    with subprocess.Popen(command, env=env, cwd=cwd, stdout=subprocess.DEVNULL) as child:
        proc = psutil.Process(child.pid)
        start = time.monotonic()
        try:
            while child.poll() is None:
                elapsed = time.monotonic() - start
                if elapsed > 30:
                    raise TimeoutError(command)
                try:
                    modules.update(Path(m.path).name.lower() for m in proc.memory_maps()
                                   if m.path.lower().endswith(".dll"))
                except psutil.NoSuchProcess:
                    break
                if window and elapsed > 2 and stop_window(child):
                    window = False
                time.sleep(.06)
            assert child.wait(timeout=5) == 0 and not window
        finally:
            if child.poll() is None:
                child.terminate()
    assert "nvcuda.dll" in modules, modules
    assert not any(m.startswith(("cudart", "nvrtc", "shaderc", "glslc", "alembic_sidefx")) for m in modules)
    return sorted(modules)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("distribution", type=Path)
    parser.add_argument("--drive", help="Optional unused drive letter to temporarily map to this test folder")
    args = parser.parse_args()
    base = Path(tempfile.mkdtemp(prefix="Windows check ", dir=ROOT / "build")).resolve()
    env = isolated(base)
    for name in PACKAGES[:2]:
        with ZipFile(args.distribution / name) as z:
            z.extractall(base / "Installer 砂")
    root = base
    if args.drive:
        if len(args.drive) != 1 or args.drive.upper() not in "DEFGHIJKLMNOPQRSTUVWXYZ":
            raise ValueError("Choose a single drive letter")
        drive = args.drive.upper() + ":"
        root = Path(drive + "\\")
        if root.exists():
            raise ValueError("Drive in use")
        subprocess.run(["subst", drive, base], check=True)
    try:
        where = root / "Installer 砂"
        viewer = where / "Granularity.exe"
        worker = where / "granularity/bin/sand-bake.exe"
        viewer_dlls = inspect([viewer], env, base, window=True)
        job = root / "grains.json"
        job.write_text(json.dumps(dict(version=1, preset=0, seed=7, particles=50000, start=1, end=90,
                                       fps=[24, 1], preroll=0)), encoding="utf8")
        worker_dlls = inspect([worker, "--job", job, "--output", root / "Cache 砂"], env, base)
        assert json.loads((root / "Cache 砂/manifest.json").read_bytes())["state"] == "complete"
        report = base / "modules.json"
        report.write_text(json.dumps(dict(viewer=viewer_dlls, worker=worker_dlls), indent=2), encoding="utf8")
        print("DLLs", len(viewer_dlls), len(worker_dlls), report)
    finally:
        if args.drive and root.samefile(base):
            subprocess.run(["subst", drive, "/D"], check=True)


if __name__ == "__main__":
    main()
