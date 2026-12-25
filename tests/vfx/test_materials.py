"""Regression tests for repeatable takes and experimental physics."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from test_shot import Take, box, worker, root


def bake(path, name, job):
    data = path / (name + ".json")
    data.write_text(json.dumps(job), encoding="utf8")
    p = subprocess.run([worker, "--job", data, "--output", path / name],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr + p.stdout[-1000:])
    return Take(path / name)


def press(key, radius, depth=.05, frames=61, fps=24):
    obj = box(1, [-.05, 0, -.05], [.05, .1, .05], key, "solid" if key > 13 else "fill")
    platen = box(2, [-.16, 0, -.16], [.16, .03, .16], role="collider")
    platen["poses"] = [dict(p=[0, .11-depth*max(0., min(1., (i/fps)*2, (1.5-i/fps)*2)), 0],
                            q=[0, 0, 0, 1]) for i in range(frames)]
    return dict(version=1, start=1, end=frames, preroll=0, fps=[fps, 1], seed=7, particles=30000,
                radius=radius, voxel=radius*.5, floor=0, objects=True, geometry=[obj, platen], solver={"reproducible": True})


class MaterialTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.directory = Path(t.name)

    def test_fracture_replay(self):
        job = json.loads((root/"examples/wall.json").read_bytes())
        a = bake(self.directory, "wall", job)
        b = bake(self.directory, "wall2", job)
        c = bake(self.directory, "noevents", dict(job, events=False))
        self.assertTrue(a.meta["reproducible"])
        self.assertGreater(a.meta["events"]["count"], 0)
        self.assertEqual((a.root/"events.bin").read_bytes(), (b.root/"events.bin").read_bytes())
        for i in a.samples:
            original = (a.root/f"{i}.ssp").read_bytes()
            self.assertEqual(original, (b.root/f"{i}.ssp").read_bytes(), f"replay {i}")
            self.assertEqual(original, (c.root/f"{i}.ssp").read_bytes(), f"recording {i}")

    def test_advanced_materials(self):
        catalog = {m["key"]: m for m in json.loads(subprocess.check_output(
            [worker, "--catalog"]))}
        self.assertFalse(any(m["evidence"]["physically_validated"] for m in catalog.values()))
        # The stress of thicker mud, which gains as much from flowing faster as the mixture in the paper
        self.assertEqual(catalog[13]["law"]["yield_Pa"],400)
        self.assertAlmostEqual(catalog[13]["law"]["K_Pa_s_n"]/400,4.588/4.758,places=5)
        self.assertAlmostEqual(catalog[13]["law"]["n"],.396,places=5)
        self.assertEqual(catalog[13]["law"]["rho_kg_m3"],1554)
        self.assertEqual(catalog[14]["evidence"]["approximate"],["tau_s"])
        self.assertEqual(catalog[15]["evidence"]["fitted"],["unloading"])
        self.assertEqual(catalog[15]["evidence"]["reported"],["bulk_kg_m3"])
        self.assertAlmostEqual(catalog[15]["density"] * 1600 * np.pi/6, 57.9, places=4)
        self.assertAlmostEqual(catalog[13]["density"] * 1600, 1554, places=4)
        objects = []
        for i, key in enumerate((12, 13, 14, 15)):
            desc = catalog[key]
            self.assertTrue(desc["experimental"])
            self.assertIn("law", desc)
            objects.append(box(i+1, [i*.14, .03, 0], [i*.14+.1, .13, .1], key, desc["builder"]))
        job = press(12, .01, frames=16)
        job.update(geometry=objects, events=True, solver={"deep_contacts": True,"reproducible": True})
        a = bake(self.directory, "mixed", job)
        b = bake(self.directory, "again", dict(job, events=False))
        self.assertTrue(a.meta["reproducible"] and a.meta["deep_contacts"])
        for m in a.meta["materials"]:
            self.assertEqual(m["evidence"], catalog[m["key"]]["evidence"])
        for i in a.samples:
            p = a.read(i, True)
            self.assertEqual(set(p["material"]), {12, 13, 14, 15})
            np.testing.assert_array_equal(p["object"]+11, p["material"])
            np.testing.assert_array_equal(p, b.read(i, True))

    def test_platen(self):
        for key in (12, 15):
            t = bake(self.directory, str(key), press(key,.0075,.06))
            first, low, end = [t.read(i, True) for i in (1, 20, 61)]
            def top(a):
                return float(np.max(a["position"][:,1]+a["radius"]))
            self.assertLess(top(low), .055)
            if key == 12:
                self.assertLess(end["radius"].min(), first["radius"].min())
                self.assertTrue(np.all(end["radius"] <= low["radius"]))
                self.assertGreaterEqual(float(np.min(end["radius"]/first["radius"])), .797)
            else:
                self.assertGreater(top(end), .90*top(first))
                np.testing.assert_array_equal(first["radius"], end["radius"])

    def test_reaction_observer(self):
        job = press(15, .01, .06, frames=25)
        a = bake(self.directory, "passive", job)
        b = bake(self.directory, "loads", dict(job, load_reference_kg_m3=1600))
        for i in a.samples:
            np.testing.assert_array_equal(a.read(i), b.read(i))
        values = np.loadtxt(b.root/"loads.csv", delimiter=",", skiprows=1)
        self.assertEqual(values.shape, (60, 6))
        self.assertEqual(values[-1,1], b.meta["steps_per_second"])
        self.assertTrue((values[:,2] == 2).all() and values[:,4].max() > 0)
        self.assertFalse((a.root/"loads.csv").exists())

    def test_scale_against_known_weight(self):
        # One complete cubic foam cell resting on a horizontal plate.
        # Use only the published bulk density and geometric volume to
        # predict the force, independently of the solver's sphere masses.
        for r in (.01, .005, .0025):
            job = press(15, r, frames=4, fps=25)
            job["floor"] = 0
            job["solver"]["sleeping"] = False
            job["load_reference_kg_m3"] = 1600
            cell = box(1, [-r, .02, -r], [r, .02+2*r, r], 15, "solid")
            plate = box(2, [-.03, 0, -.03], [.03, .02, .03], role="collider")
            plate["poses"] = [dict(p=[0, 0, 0], q=[0, 0, 0, 1])]
            job["geometry"] = [cell, plate]
            t = bake(self.directory, f"scale-{r}", job)
            self.assertEqual(len(t.read(1)), 1)
            data = np.loadtxt(t.root/"loads.csv", delimiter=",", skiprows=1)
            self.assertEqual(data[-1,1], np.ceil(.12*t.meta["steps_per_second"]))
            expected = -57.9 * (2*r)**3 * 9.81
            np.testing.assert_allclose(data[:, 4], expected, rtol=.02, atol=0)
            np.testing.assert_allclose(data[:, [3,5]], 0, atol=abs(expected)*1e-4)
