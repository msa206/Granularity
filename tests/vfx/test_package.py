"""Keep local reports, unrelated binaries and source files out of all public ZIPs."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import release


class PackageTests(unittest.TestCase):
    def test_only_distribution_files_reach_archives(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "output"
            output.mkdir()

            def put(name, data=b"fixture"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)

            for part in release.PARTS:
                path = f"blender/granularity/{part}.py"
                put(path, (ROOT / path).read_bytes())
            for name in ("WINDOWS.txt", "EXAMPLES.txt"):
                put("docs/" + name, (ROOT / "docs" / name).read_bytes())
            put("THIRD_PARTY.txt", (ROOT / "THIRD_PARTY.txt").read_bytes())
            cc0 = (ROOT / "examples/CC0-1.0.txt").read_bytes()
            put("examples/CC0-1.0.txt", cc0)
            for name in ("sand-sim.exe", "sand-bake.exe"):
                put("bin/" + name)
            for key, (title, _, _) in release.SHOTS.items():
                section = "Experimental" if key in ("Break", "Jelly", "Cloth") else "Sand"
                for name in (title + ".blend", "Preview.png", "Read me.txt"):
                    put(f"examples/{section}/{title}/{name}")
            for name in ("Pour.blend", "take/manifest.json", "take/job.json",
                         *(f"take/{i}.ssp" for i in range(1, 49))):
                put("examples/Ready to play/" + name)
            for name in ("notes.md", "bin/old.exe", "bin/sand-abc.exe", "bin/local.dll",
                         "docs/report.md", "blender/granularity/scratch.py", "blender/granularity/old.zip",
                         "examples/Ready to play/Pour.blend1", "examples/Ready to play/take/49.ssp",
                         "examples/Experimental/notes.txt", "examples/extra.blend"):
                put(name, b"scratch")

            # Supply just the public notice files without copying the vendor source tree.
            notices = {(viewer, amd): release.notices(viewer, amd) for viewer in (True, False) for amd in (True, False)}
            with patch.object(release, "ROOT", root), patch.object(
                    release, "notices", side_effect=lambda *which: notices[which]), redirect_stdout(StringIO()):
                release.binaries(root, output, "1.2.3")
                release.binaries(root, output, "1.2.3", amd=True)
                release.samples(root / "examples", output)
            self.assertEqual({p.name for p in output.iterdir()}, {*release.PACKAGES, *release.AMD_PACKAGES})
            for archive in output.iterdir():
                with self.subTest(package=archive.name), ZipFile(archive) as z:
                    self.assertIsNone(z.testzip())
                    self.assertFalse(any(z.read(p) == b"scratch" for p in z.namelist()))
                    self.assertFalse(any(p.endswith((".zip", ".dll", ".blend1")) for p in z.namelist()))
                    if archive.name == "Granularity-Examples.zip":
                        self.assertEqual(z.read("CC0-1.0.txt"), cc0)
                        self.assertIn(b"CC0 1.0 Universal", cc0)
                        self.assertIn(b"CC0-1.0", z.read("Start here.txt"))
                        self.assertFalse(any("GPL" in p for p in z.namelist()))
                        self.assertEqual(9, sum(p.endswith(".blend") for p in z.namelist()))
                        self.assertEqual(48, sum(p.endswith(".ssp") for p in z.namelist()))
                        self.assertFalse(any(p.endswith((".exe", ".py")) for p in z.namelist()))
                    else:
                        self.assertFalse(any(p.endswith("CC0-1.0.txt") for p in z.namelist()))
                        self.assertTrue(any(p.endswith("notices/Dependencies.txt") for p in z.namelist()))
                        self.assertTrue(any(p.endswith("notices/json.txt") for p in z.namelist()))
                        self.assertEqual(1, sum(p.endswith(".exe") for p in z.namelist()))
