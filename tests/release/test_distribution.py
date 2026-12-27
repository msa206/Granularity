"""CPU-only checks for the release boundary."""
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import release
import source_bundle


class Distribution(unittest.TestCase):
    def test_link_map_requires_review_for_runtime_changes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "worker.map"
            for amd, runtime in ((False, "cudart_static"), (True, "delayimp")):
                names = ["sim", runtime, "libcmt", "libcpmt", "libucrt", "libvcruntime", "alembic", "imath-3_2"]
                data = "".join(f" 0001:00000010 symbol 0000000140001010 f {name.upper()}:file.obj\r\n"
                               for name in names)
                path.write_bytes((data + " symbol 0000000140001010 f worker.cpp.obj\r\n").encode())
                self.assertEqual(release.linked_libraries(path, "worker", amd), sorted(names))
                with self.assertRaisesRegex(ValueError, "Review static libraries"):
                    release.linked_libraries(path, "worker", not amd)
                for changed in ("", data + " symbol 0000000140001010 f extra:extra.obj\r\n"):
                    path.write_bytes(changed.encode())
                    with self.assertRaisesRegex(ValueError, "Review static libraries"):
                        release.linked_libraries(path, "worker", amd)

    def test_reject_unsafe_or_private_members(self):
        with TemporaryDirectory() as directory:
            for i, (name, data) in enumerate([
                ("../extra.txt", b"a"), ("driver.dll", b"x"), ("archive.zip", b"x"),
                ("project.blend", str(ROOT).encode("utf-16-le")),
                ("Preview.png", b"File\0C:\\Users\\artist\\Documents"),
                ("empty.txt", b"")]):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    release.archive(Path(directory) / f"{i}.zip", {name: data})

    def test_profile_is_isolated(self):
        with self.assertRaises(ValueError):
            release.isolated(ROOT)
        (ROOT / "build").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ROOT / "build") as directory:
            env = release.isolated(Path(directory))
            for key in ("APPDATA", "LOCALAPPDATA", "TMP", "TEMP", "BLENDER_USER_SCRIPTS",
                        "BLENDER_USER_CONFIG", "BLENDER_USER_EXTENSIONS"):
                self.assertTrue(Path(env[key]).is_dir())
                self.assertEqual(Path(directory).resolve(), Path(env[key]).resolve().parent)
            self.assertFalse(any(key.startswith(("CUDA", "HIP", "VULKAN")) for key in env))

    def test_binary_selection_and_version(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "bin").mkdir()
            for filename in ("sand-sim.exe", "sand-bake.exe", "sand-abc.exe", "local.dll"):
                (base / "bin" / filename).write_bytes(b"fixture")
            release.binaries(base, base, "1.2.3-alpha.4")
            release.binaries(base, base, "1.2.3-alpha.4", amd=True)
            for amd, packages in ((False, release.PACKAGES[:2]), (True, release.AMD_PACKAGES)):
                with self.subTest(packages=packages):
                    self.check_binaries(base, *packages, amd)

    def check_binaries(self, base, windows, blender, amd):
        with ZipFile(base / blender) as addon:
            self.assertTrue(addon.getinfo("granularity/").is_dir())
            self.assertNotIn("granularity/starter.py", addon.namelist())
            self.assertTrue(all(n.startswith("granularity/") for n in addon.namelist()))
            self.assertIn("granularity/bin/sand-bake.exe", addon.namelist())
            self.assertIn(b"(1, 2, 3)", addon.read("granularity/__init__.py"))
            self.assertIn(b"1.2.3-alpha.4", addon.read("granularity/version.py"))
            self.assertNotIn("granularity/bin/sand-abc.exe", addon.namelist())
            for name in ("Alembic", "Alembic-third-party", "Imath"):
                self.assertIn("granularity/notices/" + name + ".txt", addon.namelist())
            self.assertFalse(any(p.endswith((".zip", ".dll")) for p in addon.namelist()))
        with ZipFile(base / windows) as viewer:
            self.assertEqual(["Granularity.exe"], [n for n in viewer.namelist() if n.endswith(".exe")])
        for name, prefix in ((windows, ""), (blender, "granularity/")):
            with self.subTest(package=name), ZipFile(base / name) as archive:
                notices = prefix + "notices/"
                self.assertEqual(archive.read(notices + "GPL-3.0.txt"), (ROOT / "LICENSE").read_bytes())
                grant = archive.read(notices + "Granularity.txt")
                self.assertEqual(grant, (ROOT / "LICENSING.md").read_bytes())
                self.assertIn(b"SPDX-License-Identifier: GPL-3.0-only", grant)
                self.assertIn(b"Copyright (c) 2026 Granularity contributors", grant)
                self.assertIn(b"Additional permission under GNU GPL version 3 section 7", grant)
                for lib in (b"cudart_static", b"cudadevrt", b"libcmt", b"libcpmt", b"libvcruntime",
                            b"delayimp", b"libucrt"):
                    self.assertIn(lib + b".lib", grant)
                for lib in (b"amdhip64_6", b"amdhip64_7"):
                    self.assertIn(lib + b".dll", grant)
                self.assertIn(release.SOURCE.encode(), grant)
                self.assertEqual(notices + "CCCL.txt" in archive.namelist(), not amd)
                self.assertEqual(notices + "AMD.txt" in archive.namelist(), amd)
                self.assertEqual(archive.read(notices + "Microsoft-STL.txt"),
                                 (ROOT / "third_party/notices/Microsoft-STL-17.14.txt").read_bytes())

    def test_corresponding_source(self):
        version = "1.2.3-alpha.4"
        (ROOT / "build").mkdir(exist_ok=True)
        with TemporaryDirectory(dir=ROOT / "build") as directory:
            build = Path(directory) / "candidate"
            source_bundle.prepare(build, version)
            source_bundle.verify(build, version)
            with tarfile.open(build / release.SOURCE) as archive:
                paths = {m.name.removeprefix("Granularity/") for m in archive}
                self.assertTrue({"LICENSE", "LICENSING.md", "BUILD.txt", "build.bat", "scripts/native.bat",
                                 "scripts/build-amd.bat", "src/gpu_api.h", "src/amd_runtime.cpp",
                                 "third_party/notices/AMD-ROCm-10.2.txt",
                                 "third_party/notices/Microsoft-STL-17.14.txt",
                                 "CMakeLists.txt", "src/main.cpp", "src/sim.cu", "src/bake.cpp", "src/alembic.cpp",
                                 "third_party/alembic/lib/Alembic/AbcGeom/OPoints.cpp", "third_party/alembic/LICENSE.txt",
                                 "third_party/imath/src/Imath/half.h", "third_party/imath/LICENSE.md", "shaders/grain.vert",
                                 "third_party/glfw/src/window.c", "third_party/imgui/imgui.cpp",
                                 "third_party/imgui/backends/imgui_impl_vulkan.cpp"} <= paths)
                self.assertTrue(all(m.isfile() and not m.uname and not m.gname for m in archive))
                self.assertFalse(any(p.startswith((".", "build/", "dist/")) or p.endswith((".exe", ".dll", ".blend", ".abc"))
                                     for p in paths))
                self.assertEqual({p.split("/")[1] for p in paths if p.startswith("blender/")}, {"granularity"})
                self.assertFalse(paths & {"AGENTS.md", "PROJECT_STATUS.md", "ROADMAP.md", "ARCHITECTURE.md"})
                for name, data in source_bundle.addon_sources(ROOT, version).items():
                    self.assertEqual(archive.extractfile("Granularity/blender/granularity/" + name).read(), data)
            (build / "source/src/sim.cu").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Source changed"):
                source_bundle.verify(build, version)
