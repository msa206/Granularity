"""Freeze just the Windows build inputs, without private history or local files."""
import ast
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "Granularity-Source.tar.gz"
PARTS = ("__init__", "version", "cache", "cells", "effects", "installation", "live", "looks", "playback",
         "post", "sceneio", "shutter", "skins", "split", "surface", "ui", "upres")


def addon_sources(root, version):
    files = {p + ".py": (root / ("blender/granularity/" + p + ".py")).read_bytes() for p in PARTS}
    files["version.py"] = f'VERSION = "{version}"\n'.encode()
    number = tuple(map(int, version.split("-")[0].split(".")))
    files["__init__.py"] = re.sub(rb'"version": \([0-9, ]+\)', f'"version": {number}'.encode(), files["__init__.py"])
    metadata = ast.literal_eval(ast.parse(files["__init__.py"]).body[0].value)
    if metadata["version"] != number:
        raise ValueError("Incorrect add-on version")
    return files


def tracked(root, *paths):
    data = subprocess.check_output(["git", "-C", root, "ls-files", "-z", "--", *paths])
    return [root / name.decode("utf8") for name in data.split(b"\0") if name]


def inputs(version):
    paths = [ROOT / name for name in (
        "LICENSE", "LICENSING.md", "CMakeLists.txt", "build.bat", "scripts/native.bat", "scripts/build-amd.bat",
        "src/blender_export.py", "THIRD_PARTY.txt",
        "third_party/notices/CCCL-3.2.0.txt", "third_party/notices/AMD-ROCm-10.2.txt",
        "third_party/notices/Microsoft-STL-17.14.txt",
        "third_party/nlohmann/LICENSE.MIT", "third_party/nlohmann/json.hpp", "third_party/stb_image_write.h")]
    paths += tracked(ROOT, "src/*.cpp", "src/*.cu", "src/*.cuh", "src/*.h", "src/version.rc.in", "src/granularity.ico",
                     "shaders/*.glsl", "shaders/*.vert", "shaders/*.frag")
    paths += tracked(ROOT / "third_party/glfw", "CMakeLists.txt", "CMake", "include", "src", "LICENSE.md")
    paths += tracked(ROOT / "third_party/imath", "LICENSE.md", "CMakeLists.txt",
                     "cmake/cmake_uninstall.cmake.in", "config", "src/Imath")
    paths += tracked(ROOT / "third_party/alembic", "LICENSE.txt", "THIRD-PARTY.txt", "CMakeLists.txt",
                     "lib/CMakeLists.txt", "lib/Alembic", ":(exclude,glob)**/Tests/**")
    paths += tracked(ROOT / "third_party/imgui", "LICENSE.txt", "docs/FONTS.md", ":(top,glob)*.h",
                     "imgui.cpp", "imgui_draw.cpp", "imgui_tables.cpp", "imgui_widgets.cpp",
                     "backends/imgui_impl_glfw.*", "backends/imgui_impl_vulkan.*")
    files = {p.relative_to(ROOT).as_posix(): p.read_bytes() for p in paths}
    files["BUILD.txt"] = (ROOT / "docs/SOURCE.txt").read_bytes()
    files.update({"blender/granularity/" + k: v for k, v in addon_sources(ROOT, version).items()})
    return files


def prepare(build, version):
    if not build.resolve().is_relative_to(ROOT / "build") or not re.fullmatch(r"\d+\.\d+\.\d+(-[a-zA-Z0-9.]+)?", version):
        raise ValueError("Invalid source build path or version")
    build.mkdir(parents=True)
    stage = build / "source"
    with tarfile.open(build / SOURCE, "x:gz") as archive:
        for name, data in sorted(inputs(version).items()):
            path = stage / name
            if (not path.resolve().is_relative_to(stage.resolve()) or path.suffix.lower() in {".exe", ".dll"}
                    or re.search(rb"(?i)[a-z]:[/\\]users[/\\]|granularity[-_](?:lab|private)", data)):
                raise ValueError("Unexpected source entry " + name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            # Never store checkout timestamps, usernames or machine IDs.
            member = tarfile.TarInfo("Granularity/" + name)
            member.size = len(data)
            archive.addfile(member, BytesIO(data))


def verify(build, version):
    expected = inputs(version)
    with tarfile.open(build / SOURCE, "r:gz") as archive:
        for member in archive:
            name = member.name.removeprefix("Granularity/")
            if not member.isfile() or member.name != "Granularity/" + name or name not in expected:
                raise ValueError("Unexpected source archive entry " + member.name)
            data = expected.pop(name)
            if archive.extractfile(member).read() != data or (build / "source" / name).read_bytes() != data:
                raise ValueError("Source changed during the build: " + name)
    if expected:
        raise ValueError("Missing source files: " + ", ".join(expected))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), sys.argv[2])
