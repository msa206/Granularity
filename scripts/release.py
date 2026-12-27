"""Local release builder. Stage only named files from a new native build."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from shots import SHOTS
from source_bundle import PARTS, SOURCE, addon_sources, verify as verify_source

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("Granularity-Windows.zip", "Granularity-Blender.zip", "Granularity-Examples.zip")
AMD_PACKAGES = ("Granularity-Windows-AMD.zip", "Granularity-Blender-AMD.zip")
SMS = [75, 80, 86, 89, 90, 100, 120]
CHIPS = ["gfx" + chip for chip in ("1010 1011 1012 1030 1031 1032 1034 1035 1036 1100 1101 1102 1103 "
                                   "1150 1151 1152 1153 1200 1201").split()]


def run(*cmd, **kwargs):
    print("Running", *cmd, flush=True)
    return subprocess.run(cmd, check=True, **kwargs)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def text(path):
    return Path(path).read_text(encoding="utf8")


def notices(viewer, amd=False):
    third = ROOT / "third_party"
    result = {"GPL-3.0.txt": text(ROOT / "LICENSE"),
              "Granularity.txt": text(ROOT / "LICENSING.md"),
              "Microsoft-STL.txt": text(third / "notices/Microsoft-STL-17.14.txt"),
              "Dependencies.txt": text(ROOT / "THIRD_PARTY.txt")}
    if amd:
        result["AMD.txt"] = text(third / "notices/AMD-ROCm-10.2.txt")
    else:
        result["CCCL.txt"] = text(third / "notices/CCCL-3.2.0.txt")
    if viewer:
        mit = text(third / "imgui/LICENSE.txt")
        result.update({"GLFW.txt": text(third / "glfw/LICENSE.md"),
                       "SDL-mappings.txt": text(third / "glfw/src/mappings.h").split("const char*")[0],
                       "ImGui.txt": mit,
                       "ProggyClean.txt": mit.replace("2014-2025 Omar Cornut", "2004, 2005 Tristan Grimmer"),
                       "Vulkan-Headers.txt": mit.replace("2014-2025 Omar Cornut", "2015-2026 The Khronos Group Inc.")})
        for name in ("stb_image_write.h", "imgui/imstb_rectpack.h", "imgui/imstb_truetype.h", "imgui/imstb_textedit.h"):
            data = text(third / name)
            result[Path(name).stem + ".txt"] = data[data.index("This software is available under 2 licenses"):data.rindex("*/")]
    credits = sorted(set(re.findall(r"SPDX-FileCopyrightText: (.*)", text(third / "nlohmann/json.hpp"))))
    if not viewer:
        result.update({"Alembic.txt": text(third / "alembic/LICENSE.txt"),
                       "Alembic-third-party.txt": text(third / "alembic/THIRD-PARTY.txt"),
                       "Imath.txt": text(third / "imath/LICENSE.md")})
    result["json.txt"] = "\n".join(credits) + "\n\n" + text(third / "nlohmann/LICENSE.MIT")
    return {"notices/" + name: data.encode() for name, data in result.items()}


def archive(path, entries, *, addon=False):
    if not entries or len(set(k.casefold() for k in entries)) != len(entries):
        raise ValueError("Empty archive or duplicate Windows paths")
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=7) as out:
        # Blender looks for an explicit root directory to recognize an overwrite.
        # Without it the old module files and cached Python bytecode survive.
        if addon:
            out.writestr("granularity/", b"")
        for name, data in sorted(entries.items()):
            if (Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name
                    or Path(name).suffix not in {".exe", ".py", ".blend", ".txt", ".ssp", ".json", ".png"}):
                raise ValueError(name)
            folded = data.lower()
            if re.search(rb"[a-z]:[/\\]users[/\\]", folded):
                raise ValueError("Local Windows profile in " + name)
            if re.search(rb"granularity[-_](?:lab|private)", folded.replace(b"\0", b"")):
                raise ValueError("Private content in " + name)
            for value in (str(ROOT), str(ROOT).replace("\\", "/"), str(Path.home())):
                if any(value.lower().encode(enc) in folded for enc in ("utf8", "utf-16-le")):
                    raise ValueError("Local paths or private content in " + name)
            if not data:
                raise ValueError("Empty " + name)
            out.writestr(name, data)
    with ZipFile(path) as z:
        expected = set(entries) | ({"granularity/"} if addon else set())
        if z.testzip() or set(z.namelist()) != expected or any(z.read(k) != v for k, v in entries.items()):
            raise ValueError("Contents failed verification " + path.name)
    print("Verified", path, len(entries), "files")


def linked_libraries(path, role, amd=False):
    # MSVC maps attribute symbols to library:member.obj. Import tables alone
    # cannot show which static runtimes contributed code.
    members = re.findall(rb"(?im)\s([a-z0-9_.-]+):\S+\.obj\s*$", path.read_bytes())
    libraries = {name.decode("ascii").lower() for name in members}
    # AMD's runtime is a part of the graphics driver. delayimp loads it.
    expected = {"sim", "delayimp" if amd else "cudart_static", "libcmt", "libcpmt", "libucrt", "libvcruntime"}
    if role == "viewer":
        expected.update({"glfw3", "delayimp"})
    elif role == "worker":
        expected.update({"alembic", "imath-3_2"})
    if libraries != expected:
        raise ValueError(f"Review static libraries for {role}: {sorted(libraries ^ expected)} changed")
    return sorted(libraries)


def audit(build, version, amd=False):
    bins = build / "bin"
    imports = {}
    static_libraries = {}
    for role, exe in (("viewer", "sand-sim.exe"), ("worker", "sand-bake.exe")):
        static_libraries[role] = linked_libraries(build / Path(exe).with_suffix(".map"), role, amd)
        deps = re.findall(r"(?im)^\s*([\w.-]+\.dll)\s*$", text(build / (role + "-imports.txt")).lower())
        allowed = {"kernel32.dll", "user32.dll"}
        if role == "viewer":
            allowed.update(["vulkan-1.dll", "shell32.dll", "imm32.dll", "gdi32.dll", "comdlg32.dll", "comctl32.dll"])
        else:
            allowed.add("bcrypt.dll")
        if amd:
            allowed.update(["amdhip64_7.dll"] + ["dxgi.dll"] * (role == "viewer"))
        if not deps or set(deps) - allowed:
            raise ValueError(f"Review runtime imports for {exe}: {deps}")
        imports[role] = deps
        if amd:
            found = set(re.findall(rb"amdgcn-amd-amdhsa--(gfx[0-9a-f]+)", (bins / exe).read_bytes()))
            if sorted(chip.decode() for chip in found) != CHIPS:
                raise ValueError(f"Missing or unknown AMD chips in {exe}")
            continue
        for kind, expected in (("elf", SMS), ("ptx", [90, 120])):
            raw = subprocess.check_output([Path(os.environ["CUDA_PATH_V13_2"]) / "bin/cuobjdump.exe",
                                           "--list-" + kind, bins / exe])
            if sorted(set(map(int, re.findall(rb"\.sm_(\d+)\.", raw)))) != expected:
                raise ValueError(f"Missing architectures in {exe} {kind}")
    identity = json.loads(subprocess.check_output([bins / "sand-bake.exe", "--version"]))
    if identity["version"] != version or identity["protocol"] != 1:
        raise ValueError("Unexpected worker identity")
    code = dict(chips=CHIPS) if amd else dict(native=SMS, ptx=[90, 120])
    return dict(version=version, worker=identity, **code, imports=imports, static_libraries=static_libraries)


def binaries(build, output, version, amd=False):
    windows, addon = AMD_PACKAGES if amd else PACKAGES[:2]
    archive(output / windows, {"Granularity.exe": (build / "bin/sand-sim.exe").read_bytes(),
                               "Start here.txt": text(ROOT / "docs/WINDOWS.txt").encode(), **notices(True, amd)})
    files = addon_sources(ROOT, version)
    files["bin/sand-bake.exe"] = (build / "bin/sand-bake.exe").read_bytes()
    files.update(notices(False, amd))
    archive(output / addon, {"granularity/" + name: data for name, data in files.items()}, addon=True)


def samples(folder, output):
    files = {"Start here.txt": text(ROOT / "docs/EXAMPLES.txt").encode(),
             "CC0-1.0.txt": (ROOT / "examples/CC0-1.0.txt").read_bytes()}
    for key, (title, _, _) in SHOTS.items():
        category = "Experimental" if key in ("Break", "Jelly", "Cloth") else "Sand"
        for file in (title + ".blend", "Preview.png", "Read me.txt"):
            path = f"{category}/{title}/{file}"
            files[path] = (folder / path).read_bytes()
    for file in ["Pour.blend", "take/job.json", "take/manifest.json", *(f"take/{i}.ssp" for i in range(1, 49))]:
        path = "Ready to play/" + file
        files[path] = (folder / path).read_bytes()
    archive(output / PACKAGES[2], files)


def isolated(profile):
    profile = profile.resolve()
    if not profile.is_relative_to(ROOT / "build"):
        raise ValueError("Test profiles belong under build")
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("BLENDER", "CUDA", "HIP", "ROCM", "VK_", "VULKAN", "PYTHON", "CMAKE", "VS", "GRANULARITY", "SANDSIM"))}
    env["PATH"] = os.pathsep.join([os.environ["SystemRoot"] + r"\System32", os.environ["SystemRoot"]])
    for key, name in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
                      ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles"),
                      ("LOCALAPPDATA", "local"), ("APPDATA", "roaming"), ("TEMP", "temp"), ("TMP", "temp")):
        d = profile / name
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    return env


def blender(exe, profile, script, *args, factory=False, ui=False, label=None, env=None):
    log = profile / ((label or script) + ".log")
    settings = env or isolated(profile)
    start = subprocess.STARTUPINFO()
    start.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    start.wShowWindow = 0
    with log.open("wb") as stream:
        try:
            run(exe, *([] if ui else ["--background"]), *(["--factory-startup"] if factory else []),
                "--offline-mode", "--disable-autoexec", "--python-exit-code", "3",
                "--python", ROOT / ("scripts/" + script + ".py"), "--", *args, env=settings,
                cwd=profile, stdout=stream, stderr=subprocess.STDOUT, timeout=150, startupinfo=start)
        except Exception:
            print(log.read_bytes().decode("utf8", "replace")[-2400:])
            raise


def report(output, info):
    checks = info["validation"]
    lines = [f"# Granularity {info['version']} installation checks", "",
             f"Simulation device — {checks['gpu']} (SM {checks['sm']}).",
             "", "- Passed native tests, six reset cases, Python suites and package selection.",
             "- Verified the executable imports, CUDA image lists and ZIP contents.",
             "- Built from staged sources and verified their contents against Granularity-Source.tar.gz.",
             "- Rendered from fresh and moved extractions in paths containing spaces and Unicode.",
             f"- Rendered Wall shatter with {checks['wall_bonds']:,} bonds and zero invalid particles.",
             "- " + checks["large_scene"],
             "- Checked the hidden-GPU message in both programs and cache integrity with the extracted worker.",
             "- Baked and checked all eight example projects before saving their previews.", ""]
    for test in checks["Blender"]:
        if isinstance(test, str):
            lines.append(f"Blender {test}. No tests on this version.")
            continue
        lines.extend([f"## Blender {test['version']}", "",
                      "Imported a collider, ran an emitter and saved and reopened a standalone project. "
                      "Exported a still and animations, moved the files, checked particle motion and rendered "
                      "a frame without the add-on.", "",
                      "Installed the ZIP in a fresh Blender profile, enabled, disabled and re-enabled the add-on. "
                      "Ran the three-frame test, restarted, opened the sidebar and used an existing source mesh. "
                      "Added and reassigned a floor plane, checked landing, particle targets, viewport spheres, full playback and scene preservation. "
                      "Simulated the full count with no new take files, paused, resumed, reset, "
                      "restored an earlier bake and saved during a second live run. "
                      "Checked the material list against the worker, changed and restored roles in a multi-selection, "
                      "verified event recording before and after baking, cancelled a job, changed "
                      "the cache folder, previewed, baked and saved. Reimported Alembic grains and dust and "
                      "checked the particle counts, positions, radii and velocities. Moved the project, reinstalled the same ZIP, "
                      "reopened eight sources and checked the worker version mismatch path. "
                      "Rendered the relocated project and the bundled pour on the CPU with the worker removed. "
                      "Removed the add-on and confirmed unchanged project and cache hashes.", ""])
    if "amd" in info:
        gpu = checks["amd"]["gpu"]
        lines.extend(["## AMD version", "",
                      "Verified the executable imports, the chips it has code for and the ZIP contents. " +
                      (f"Rendered, simulated, baked and used the add-on in the same way on {gpu}." if gpu else
                       "This computer has no AMD GPU. Both programs started and said so, and nothing was simulated. "
                       "Test these ZIPs on an AMD GPU before publishing them."), ""])
    lines.extend(["## Scope", "", "These are automated checks on the build computer. They do not certify "
                  "other GPU models, physical drives, an earlier release upgrade, clean Windows, "
                  "a disconnected network, unsigned download prompts, or the time a first-time artist takes."])
    (output / "INSTALLATION-VALIDATION.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("build", type=Path)
    cli.add_argument("version")
    cli.add_argument("blender", type=Path)
    cli.add_argument("blender52", type=Path)
    cli.add_argument("--build-only", action="store_true")
    cli.add_argument("--no-amd", action="store_true", help="Leave out the AMD version, which is in BUILD/amd")
    args = cli.parse_args()
    build, version = args.build.resolve(), args.version
    if not __debug__:
        raise RuntimeError("Release checks need Python assertions")
    if not build.is_relative_to(ROOT / "build") or not re.fullmatch(r"\d+\.\d+\.\d+(-[a-zA-Z0-9.]+)?", version):
        raise ValueError("Invalid release arguments")
    output = build / "packages"
    output.mkdir()
    info = audit(build, version)
    packages = [*PACKAGES, SOURCE]
    if not args.no_amd:
        info["amd"] = audit(build / "amd", version, amd=True)
        packages[2:2] = AMD_PACKAGES
    run(sys.executable, "-m", "unittest", "discover", "-s", "tests/release")
    env = dict(os.environ, GRANULARITY_WORKER=str(build / "bin/sand-bake.exe"))
    run(sys.executable, "-m", "unittest", "discover", "-s", "tests/vfx", "-p", "test_package.py", env=env)
    binaries(build, output, version)
    if not args.no_amd:
        binaries(build / "amd", output, version, amd=True)
    verify_source(build, version)
    shutil.copyfile(build / SOURCE, output / SOURCE)
    if args.build_only:
        print("Build and ZIP checks only. GPU tests, examples and distribution skipped.")
        return
    run("ctest", "--test-dir", build, "-j", "1", "--output-on-failure")
    run(build / "bin/sand-bench.exe", "--check-reset", "250000")
    run(sys.executable, "-m", "unittest", "discover", "-s", "tests/vfx", "-p", "test_*.py", env=env)
    profile = build / "artist 砂"
    blender(args.blender, profile, "install", output / PACKAGES[1], factory=True)
    for key in SHOTS:
        blender(args.blender, profile, "examples", build / "examples", key, factory=True, label=key)
    samples(build / "examples", output)
    from validate import validate
    info["validation"] = validate(build, output, [args.blender, args.blender52])
    if not args.no_amd:
        info["validation"]["amd"] = validate(build, output, [args.blender, args.blender52], amd=True)
    info["licensing"] = {"first_party_code": "GPL-3.0-only", "example_assets": "CC0-1.0",
                         "native_linking_permission": "GPLv3 section 7, see LICENSING.md in the source archive",
                         "source": SOURCE}
    info["packages"] = {}
    for name in packages:
        data = (output / name).read_bytes()
        info["packages"][name] = {"bytes": len(data), "sha256": sha(data)}
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
    (output / "SHA256SUMS.txt").write_text("".join(
        f"{item['sha256']}  {name}\n" for name, item in info["packages"].items()), encoding="ascii")
    shutil.copyfile(ROOT / "THIRD_PARTY.txt", output / "THIRD_PARTY.txt")
    latest = text(ROOT / "CHANGELOG.md").split("\n# Granularity ", 1)[0]
    (output / "RELEASE-NOTES.md").write_text(
        "# Granularity " + version + "\n\n" + latest.split("\n", 1)[1].strip() + "\n",
        encoding="utf8")
    report(output, info)
    target = ROOT / "dist" / version
    target.parent.mkdir(exist_ok=True)
    output.rename(target)
    print("Local artifacts:", target)


if __name__ == "__main__":
    main()
