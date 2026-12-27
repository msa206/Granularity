"""Exercise the extracted Windows and Blender packages, never a user's profile."""
import hashlib
import json
from pathlib import Path
import sys
import site
import subprocess
from zipfile import ZipFile

from release import AMD_PACKAGES, PACKAGES, blender, isolated, run


def digest(folder):
    return {f.relative_to(folder).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in folder.rglob("*") if f.is_file() and f.suffix in {".ssp", ".blend", ".json"}}


def validate(build, output, versions, amd=False):
    base = build / ("validation AMD 砂" if amd else "validation 砂")
    env = isolated(base)
    windows, addon = [output / path for path in (AMD_PACKAGES if amd else PACKAGES[:2])]
    examples = output / PACKAGES[2]
    with ZipFile(windows) as zipfile:
        zipfile.extractall(base / "fresh")
    with ZipFile(addon) as zipfile:
        zipfile.extractall(base / "extracted")
    worker = base / "extracted/granularity/bin/sand-bake.exe"
    def probe(settings):
        return json.loads(subprocess.check_output([worker, "--probe"], env=settings, cwd=base, timeout=30))
    def refused(exe, settings, *problems):
        """Both programs explain that they need another graphics card."""
        problem = probe(settings)["problem"]
        assert problem.startswith(problems), problem
        failed = subprocess.run([exe, "--shot", base / "unexpected.png"], env=settings, cwd=base,
                                capture_output=True, timeout=30)
        assert failed.returncode != 0 and problem.encode() in failed.stderr, failed.stderr
    if amd and probe(env)["problem"]:
        refused(base / "fresh/Granularity.exe", env, "No AMD GPU found", "The AMD driver is missing")
        return {"gpu": None}
    with ZipFile(examples) as zipfile:
        zipfile.extractall(base / "gallery")
    for name in ("fresh", "Möved 砂"):
        if name != "fresh":
            (base / "fresh").rename(base / name)
        exe = base / name / "Granularity.exe"
        image = base / (name + ".png")
        run(exe, "--shot", image, "--seconds", ".25", "--size", "960x600", "--grains", "20000",
            cwd=base, env=env, timeout=60)
        assert image.read_bytes().startswith(b"\x89PNG")
    # Hide the card in a child process, without changing any driver or user settings.
    refused(exe, {**env, "HIP_VISIBLE_DEVICES" if amd else "CUDA_VISIBLE_DEVICES": "-1"},
            "No AMD GPU found" if amd else "No NVIDIA GPU found")
    gpu = probe(env)
    assert not gpu["problem"]
    run(sys.executable, "-m", "unittest", "discover", "-s", "tests/vfx", "-p", "test_cache.py",
        # The external test harness imports NumPy from the build interpreter.
        # Redirecting APPDATA otherwise changes Python's user package location.
        env=dict(env, PYTHONUSERBASE=site.getuserbase(), GRANULARITY_WORKER=str(worker)))
    results = {"viewer": "fresh and moved PNG renders", "gpu": gpu["gpu"], "sm": gpu["sm"],
               "hidden_gpu_errors": True, "Blender": []}
    image = base / "wall.png"
    log = subprocess.check_output([exe, "--shot", image, "--seconds", ".25", "--size", "960x600",
                                   "--grains", "250000", "--preset", "5"], env=env, cwd=base, timeout=120)
    assert b"2199956 wall bonds" in log and b", 0 invalid," in log
    assert image.read_bytes().startswith(b"\x89PNG")
    results["wall_bonds"] = 2199956
    if gpu["free"] >= 6 << 30:
        image = base / "five million.png"
        log = subprocess.check_output([exe, "--shot", image, "--seconds", ".4", "--size", "960x600",
                                       "--type", "5000000"], env=env, cwd=base, timeout=120)
        # Sand leaves out the grains that don't fill its top layer: 175 layers of 169 by 169.
        assert b"4998175 particles:" in log and b", 0 invalid," in log
        assert image.read_bytes().startswith(b"\x89PNG")
        results["large_scene"] = ("Entered 5,000,000 grains in the extracted app, confirmed that the 4,998,175 "
                                  "in whole layers loaded and rendered a frame.")
    else:
        results["large_scene"] = "Skipped the five-million-grain render with less than 6 GiB of free GPU memory."
    viewer = exe
    for i, exe in enumerate(versions):
        if not exe.is_file():
            if i == 0:
                raise FileNotFoundError(exe)
            results["Blender"].append("5.2 unavailable")
            continue
        profile = base / ("artist " + str(i))
        # Exercise the moved Windows ZIP and a factory Blender without the add-on.
        run(sys.executable, Path(__file__).resolve().parents[1] / "tests/vfx/standalone_export.py",
            viewer, exe, env=isolated(base / ("export " + str(i))), cwd=base, timeout=630)
        blender(exe, profile, "install", addon, factory=True)
        project = profile / "new project"
        blender(exe, profile, "blender_smoke", project, ui=True)
        log = (profile / "blender_smoke.log").read_text(errors="replace")
        assert (project / "passed.txt").is_file() and "Traceback (most recent call last)" not in log, log
        moved = profile / "Moved café 砂"
        project.rename(moved)
        prior = digest(moved)
        blender(exe, profile, "install", addon, factory=True, label="update")
        blender(exe, profile, "reopen", moved, base / "gallery")
        assert digest(moved) == prior
        results["Blender"].append(json.loads((profile / "receipt.json").read_bytes()))
    return results
