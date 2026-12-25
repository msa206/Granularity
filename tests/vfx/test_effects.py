"""Rebuild effects from known events without Blender or a GPU."""
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender"))
from granularity.cache import Take, atomic_json, crc
from granularity.effects import EVENT, EmptyEffect, generate


class EffectsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.take = self.root / "take"
        shutil.copytree(ROOT / "examples/crossing", self.take)

    def record(self, events, shapes=(), ground=False):
        events.tofile(self.take / "events.bin")
        meta = Take(self.take).meta
        meta.update(objects=list(shapes), ground=ground, bounds=[[-1, 0, -1], [1, 1, 1]],
                    steps_per_second=720, events=dict(recorded=True, count=len(events), dropped=0,
                    file="events.bin", crc32=crc(memoryview(events)),
                    types=["impact", "fracture", "slide", "detach", "surface"]))
        atomic_json(self.take / "manifest.json", meta)
        atomic_json(self.take / "job.json", dict(geometry=list(shapes)))

    def test_mixed_materials(self):
        events = np.zeros(8, EVENT)
        events["type"] = [4, 4, 4, 2, 1, 5, 1, 5]
        events["material"] = [6, 13, 1, 4, 7, 7, 1, 1]
        events["speed"] = 1
        self.record(events)
        for kind, expected in [("droplets", {1, 2}), ("chips", {4, 5, 6})]:
            dest = self.root / kind
            generate(self.take, dest, kind=kind)
            self.assertEqual(set(Take(dest).read(1, True)["event"]), expected)

    def test_droplets_of_torn_flesh_are_blood(self):
        events = np.zeros(4, EVENT)
        events["type"] = [2, 4, 2, 4]
        events["material"] = [16, 13, 4, 16]
        events["speed"] = 5
        for part, expected in ((events, [("Droplets", {2}), ("Blood", {1})]), (events[:1], [("Blood", {1})])):
            self.record(part)
            dest = self.root / f"droplets-{len(part)}"
            take = Take(dest) if generate(self.take, dest, kind="droplets") else None
            drops = take.read(1, True)
            self.assertEqual([(m["name"], set(drops["event"][drops["material"] == m["key"]])) for m in take.meta["materials"]],
                             expected)

    def test_empty_effect_does_not_write(self):
        events = np.zeros(1, EVENT)
        events["type"], events["speed"] = 1, 1
        self.record(events)
        dest = self.root / "dust"
        for controls in (dict(threshold=100), dict(amount=0), dict(kind="chips")):
            with self.assertRaises(EmptyEffect):
                generate(self.take, dest, **controls)
            self.assertFalse(dest.exists())

    def test_finite_effect_floor(self):
        # A moving triangle with downward winding and an open half. The
        # surface contact starts inside the plane before projection.
        poses = [dict(p=[2, .2 + i*.001, 0], q=[0, 0, 0, 1]) for i in range(5)]
        floor = dict(id=9, role="collider", name="Floor", poses=poses,
                     vertices=[[-1, 0, -1], [1, 0, -1], [1, 0, 1]], triangles=[[0, 1, 2]])
        events = np.zeros(4, EVENT)
        events["type"], events["material"], events["speed"] = 5, 1, .05
        events["b"] = [9, 9, 9, 10]
        events["normal"] = [0, 1, 0]
        events["position"] = [[2.4, .195, -.4], [1.6, .21, .4], [4, .21, 0], [2.4, -.2, -.4]]
        self.record(events, [floor])
        dest = self.root / "fines"
        generate(self.take, dest, "fines", amount=20, threshold=0)
        take = Take(dest)
        for i in take.samples:
            a = take.read(i, True)
            top = a[a["event"] == 1]
            self.assertGreater(len(top), 0)
            self.assertTrue(np.all(top["position"][:, 1]-top["radius"] >= poses[i-1]["p"][1]-1e-6))
        self.assertEqual(set(a["event"]), {1, 2, 3, 4})
        self.assertTrue(np.all(a["position"][a["event"] != 1, 1] < .15))
        self.assertTrue(np.all(a["position"][a["event"] == 4, 1] < -.2))

    def test_legacy_ground_and_no_implicit_floor(self):
        events = np.zeros(1, EVENT)
        events["type"], events["speed"] = 1, .1
        for ground in (False, True):
            self.record(events, ground=ground)
            dest = self.root / str(ground)
            generate(self.take, dest, "fines", threshold=0, amount=20)
            a = Take(dest).read(5, True)
            self.assertGreater(len(a), 0)
            self.assertEqual(bool(np.all(a["position"][:, 1] >= a["radius"])), ground)
