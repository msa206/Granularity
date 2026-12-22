import os
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender"))
from granularity.cache import Take
from granularity import post

WORKER = Path(os.environ.get("GRANULARITY_WORKER", ROOT / "build/bin/sand-bake.exe"))


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "táké 砂"
        self.root.mkdir()

    def test_fixture(self):
        t = Take(ROOT / "examples/crossing")
        self.assertEqual(t.read(1)["id"].tolist(), [1, 2])
        self.assertEqual(t.read(2)["id"].tolist(), [2, 1])
        self.assertEqual(t.read(3)["id"].tolist(), [3, 1, 2])
        self.assertEqual(len(t.read(5)), 0)
        a = t.sample(2.5)
        self.assertEqual(a["id"].tolist(), [2, 1])
        np.testing.assert_array_equal(a["position"][:,0], 0)
        for i in t.samples:
            a = t.read(i, True)
            np.testing.assert_array_equal(a["id"], a["material"])
            np.testing.assert_allclose(a["radius"], a["id"] * .062)

    def test_invalid(self):
        copy = self.root / "renamed"
        shutil.copytree(ROOT / "examples/crossing", copy)
        t = Take(copy)
        raw = copy / "1.ssp"
        data = raw.read_bytes()
        raw.write_bytes(data[:50])
        with self.assertRaisesRegex(ValueError, "length"):
            t.read(1)
        raw.write_bytes(data[:-1] + b"\xff")
        with self.assertRaisesRegex(ValueError, "Checksum"):
            t.read(1)
        raw.unlink()
        with self.assertRaises(FileNotFoundError):
            t.read(1)
        for key, value in [("version", 10), ("state", "writing")]:
            (copy/"manifest.json").write_text(json.dumps(dict(t.meta, **{key:value})))
            with self.assertRaises(ValueError):
                Take(copy)

    def test_alembic_clipped_take(self):
        # Includes changing counts and a final empty sample.
        take = ROOT / "examples/crossing"
        dest = self.root / "short clip"
        result = post.convert(take, dest, "Alembic", worker=WORKER, start=2, end=5)
        self.assertEqual((result["start"], result["end"], result["fps"]), (2, 5, [24, 1]))
        self.assertEqual(json.loads((dest / "export.json").read_bytes()), result)
        self.assertTrue((dest / "take.abc").read_bytes().startswith(b"Ogawa\xff"))
        with self.assertRaisesRegex(ValueError, "within the take"):
            post.convert(take, self.root / "invalid", "Alembic", worker=WORKER, start=0)
        self.assertFalse((self.root / "invalid").exists())

    def test_failed_alembic_preserves_destination(self):
        copy = self.root / "source"
        shutil.copytree(ROOT / "examples/crossing", copy)
        dest = self.root / "previous.abc"
        dest.write_bytes(b"previous export")
        source = copy / "4.ssp"
        source.write_bytes(source.read_bytes()[:-1])
        take, name, frames = post.selection(copy, None, None, None)
        with self.assertRaisesRegex(ValueError, "Wrong length"):
            post.alembic(take, dest, frames, name, WORKER)
        self.assertEqual(dest.read_bytes(), b"previous export")
        with self.assertRaisesRegex(ValueError, "bundled worker"):
            post.convert(copy, self.root / "retry", "Alembic", worker=self.root / "missing.exe")
        self.assertEqual(set(self.root.iterdir()), {copy, dest})

    def test_alembic_rejects_changed_mesh_size(self):
        copy = self.root / "source"
        shutil.copytree(ROOT / "examples/crossing", copy)
        manifest = copy / "manifest.json"
        meta = json.loads(manifest.read_bytes())
        meta["objects"] = [dict(id=1, name="Ramp", role="collider")]
        manifest.write_text(json.dumps(meta))
        vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
        mesh = dict(id=1, role="collider", vertices=vertices, triangles=[[0, 1, 2]],
                    poses=[dict(q=[0, 0, 0, 1], p=[0, 0, 0])],
                    deformation=[vertices, vertices[:2]])
        (copy / "job.json").write_text(json.dumps(dict(geometry=[mesh])))
        dest = self.root / "export"
        with self.assertRaisesRegex(ValueError, "Ramp at frame 2"):
            post.convert(copy, dest, "Alembic", worker=WORKER)
        self.assertFalse(dest.exists())

    def run_job(self, tag, **options):
        job = dict(version=1, preset=0, particles=5000, seed=7, start=-8, end=-2,
                   fps=[24,1], preroll=1, objects=True)
        job.update(options)
        file = self.root / "接地.json"
        file.write_text(json.dumps(job))
        return [str(WORKER), "--job", str(file), "--output", str(self.root / tag)]

    def test_rates(self):
        # Probe both integer and fractional substep boundaries in free fall.
        for n, d in [(24,1), (25,1), (30,1), (60,1), (24000,1001)]:
            tag = str(n)
            cmd = self.run_job(tag, fps=[n,d])
            subprocess.run(cmd, check=True, capture_output=True)
            t = Take(self.root/tag)
            self.assertEqual(t.meta["steps_per_second"], 5760)
            for i,sample in t.samples.items():
                self.assertAlmostEqual(sample["time"], (i+8)*d/n)
                a = t.read(i, True)
                np.testing.assert_array_equal(a["id"], np.arange(1,len(a)+1))
                self.assertTrue((a["object"] == 1).all())
                if i == -8:
                    # A grain in free fall. Account for the solver's quantized acceleration.
                    v = a["velocity"][:,1]
                    self.assertAlmostEqual(float(np.median(v)), -9.81*d/n, delta=.001)
            approved = (self.root/tag/"manifest.json").read_bytes()
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(approved, (self.root/tag/"manifest.json").read_bytes())

    def test_disk_preflight(self):
        # Use a projected take larger than the free space. Never fill the drive.
        if shutil.disk_usage(self.root).free >= 100000*100000*40:
            self.skipTest("This volume has more space than the synthetic take")
        cmd=self.run_job("impossible",particles=100000,start=1,end=100000,preroll=0)
        first=subprocess.run(cmd[:3]+["--estimate"],capture_output=True,check=True)
        self.assertGreater(json.loads(first.stdout)["bytes"],shutil.disk_usage(self.root).free)
        p=subprocess.run(cmd,capture_output=True)
        self.assertNotEqual(p.returncode,0)
        self.assertIn(b"Insufficient disk space",p.stderr)
        self.assertFalse((self.root/"impossible").exists())

    def test_recording_disk_preflight(self):
        # A single output frame with a long settle period. Only the
        # recording estimate makes this too large for the test volume.
        estimates = []
        for enabled in (False, True):
            cmd = self.run_job("recording", particles=100000, start=1, end=1,
                               fps=[1, 1], preroll=100000, events=enabled)
            estimates.append(json.loads(subprocess.check_output(cmd[:3] + ["--estimate"])))
        off, on = estimates
        self.assertEqual(off["event_estimate"], 0)
        self.assertEqual(on["bytes"], off["bytes"])
        self.assertGreater(on["event_estimate"], 0)
        self.assertGreaterEqual(on["disk_estimate"], on["bytes"] + on["event_estimate"])
        free = shutil.disk_usage(self.root).free
        if off["disk_estimate"] < free < on["disk_estimate"]:
            p = subprocess.run(cmd, capture_output=True, timeout=10)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(b"Insufficient disk space", p.stderr)
            self.assertFalse((self.root / "recording").exists())

    def test_cancel(self):
        cmd = self.run_job("incomplete", particles=40000, end=500)
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
            self.assertEqual(json.loads(p.stdout.readline())["status"], "estimate")
            self.assertEqual(json.loads(p.stdout.readline())["status"], "sample")
            (self.root/"incomplete"/"cancel").touch()
            p.communicate(timeout=30)
            self.assertNotEqual(p.returncode, 0)
        self.assertEqual(json.loads((self.root/"incomplete"/"manifest.json").read_text())["state"],"cancelled")
        with self.assertRaises(ValueError):
            Take(self.root/"incomplete")


if __name__ == "__main__":
    unittest.main()
