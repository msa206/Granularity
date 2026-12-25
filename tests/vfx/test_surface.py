"""Surfaces of small takes, and grips that pull on what they hold."""
import json
import mmap
from pathlib import Path
import struct
import subprocess
import tempfile
import threading
import unittest
import uuid

import numpy as np
from test_materials import bake
from test_shot import box, plane, worker
from granularity.surface import Surface


def wrap(take, **settings):
    args = [worker, "--surface", take.root]
    if settings:
        args.append(take.root.with_name(take.root.name + "-surface.json"))
        args[-1].write_text(json.dumps(settings), encoding="utf8")
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr + p.stdout[-1000:])
    return Surface(take)


def ball(i, center, radius, material, sides=24):
    """A closed mesh with small faces."""
    up = np.linspace(0, np.pi, sides // 2 + 1)[1:-1, None]
    around = np.linspace(0, 2 * np.pi, sides, endpoint=False)[None]
    rows = np.stack(np.broadcast_arrays(np.sin(up) * np.cos(around), np.cos(up), np.sin(up) * np.sin(around)), 2)
    vertices = np.concatenate((rows.reshape(-1, 3), [[0, 1, 0], [0, -1, 0]])) * radius + center
    last, faces = len(rows) - 1, []
    for k in range(sides):
        n = (k + 1) % sides
        faces += [[len(vertices) - 2, n, k], [len(vertices) - 1, last * sides + k, last * sides + n]]
        for r in range(last):
            a, b = r * sides + k, r * sides + n
            faces += [[a, b, b + sides], [a, b + sides, a + sides]]
    return dict(id=i, name="Ball", role="solid", material=material, vertices=vertices.tolist(), triangles=faces)


def sheet(i, lo, hi, sides, **more):
    """A flat grid at the height of `lo`."""
    x, z = (np.linspace(lo[a], hi[a], sides) for a in (0, 2))
    vertices = [[a, lo[1], b] for b in z for a in x]
    faces = []
    for b in range(sides - 1):
        for a in range(sides - 1):
            k = b * sides + a
            faces += [[k, k + sides, k + 1], [k + 1, k + sides, k + sides + 1]]
    return dict(id=i, name="Sheet", role="cloth", material=3, vertices=vertices, triangles=faces, **more)


def grip(i, lo, hi, ways):
    """A box that is moved by each of the `ways` from one frame to the next."""
    return dict(box(i, lo, hi, role="grip"), name=f"Grip {i}", poses=[dict(p=list(map(float, p)), q=[0, 0, 0, 1]) for p in ways])


def turned(geometry, turn, about):
    """The same object, lying in another way."""
    at = (np.array(geometry["vertices"]) - about) @ turn.T + about
    return dict(geometry, vertices=at.tolist())


def open_edges(faces):
    """Every edge has to be used as often in one direction as in the other."""
    a, b = faces.ravel().astype(np.int64), faces[:, [1, 2, 3, 0]].ravel().astype(np.int64)
    keep = a != b
    a, b = a[keep], b[keep]
    _, edge = np.unique(np.minimum(a, b) << 32 | np.maximum(a, b), return_inverse=True)
    return np.count_nonzero(np.bincount(edge.ravel(), np.where(a < b, 1, -1)))


def volume(at, faces):
    a, b, c, d = at[faces.astype(np.int64)].astype(np.float64).transpose(1, 0, 2)
    return (np.einsum("ij,ij", a, np.cross(b, c)) + np.einsum("ij,ij", a, np.cross(c, d))) / 6


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.job = dict(version=1, start=1, end=16, preroll=0, seed=7, fps=[30, 1], particles=60000, radius=.008,
                        voxel=.004, events=False, objects=True, solver={"reproducible": True})

    def bake(self, name, geometry, **more):
        return bake(self.dir, name, dict(self.job, geometry=geometry, **more))

    def test_every_kind(self):
        block = dict(box(1, [-.5, .1, -.1], [-.3, .3, .1], 10, "solid"), velocity=[0, -12, 0])
        take = self.bake("mixed", [
            block, ball(2, [0, .15, 0], .1, 2), box(3, [.3, .02, -.1], [.5, .22, .1], 13),
            sheet(4, [-.12, .3, -.12], [.12, .3, .12], 13), box(5, [.7, .02, -.1], [.8, .12, 0], 1), plane(6, 2)])
        skin = wrap(take, objects=[1, 2, 3, 4])
        parts = {p.get("object", (p.get("objects") or [0])[0]): i for i, p in enumerate(skin.parts)}
        self.assertEqual({o: skin.parts[i]["kind"] for o, i in parts.items()},
                         {1: "pieces", 2: "shell", 3: "fluid", 4: "shell"})
        for frame in take.samples:
            grains, shown = take.read(frame), skin.read(frame)
            for o, index in parts.items():
                part, own = shown[index], grains[grains["object"] == o]
                at = part["position"]
                self.assertTrue(np.isfinite(at).all() and np.isfinite(part["velocity"]).all())
                self.assertGreater(len(at), 8)
                self.assertTrue((at > own["position"].min(0) - .03).all() and (at < own["position"].max(0) + .03).all(), (o, frame))
                if "faces" in part:
                    self.assertEqual(open_edges(part["faces"]), 0, (o, frame))
        first, last = skin.read(1)[parts[1]], skin.read(16)[parts[1]]
        np.testing.assert_allclose(first["position"], first["rest"], atol=1e-5)
        self.assertAlmostEqual(volume(first["position"], first["faces"]), .2 ** 3, places=5)
        self.assertFalse((first["source"] < 0).any())
        self.assertGreater((last["source"] < 0).sum(), 50)          # it broke when it hit the floor
        cloth = grains[grains["object"] == 4]
        np.testing.assert_allclose(shown[parts[4]]["position"], cloth["position"][np.argsort(cloth["id"])], atol=1e-6)

        # The same again, bit for bit
        files = {f.name: f.read_bytes() for f in (take.root / "surface").iterdir()}
        wrap(take, objects=[1, 2, 3, 4])
        for name, data in files.items():
            if name != "index.json":
                self.assertEqual((take.root / "surface" / name).read_bytes(), data, name)

        # Also while a frame of the old one is being read
        with (take.root / "surface" / "3.skin").open("rb") as shown:
            proc = subprocess.Popen([worker, "--surface", take.root], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            while json.loads(proc.stdout.readline())["completed"] < 15:
                pass
            threading.Timer(1, shown.close).start()
            out = proc.communicate()[0]
        self.assertEqual(proc.returncode, 0, out)
        self.assertEqual([p["kind"] for p in Surface(take).parts].count("fluid"), 1)
        self.assertEqual(sorted(p.name for p in take.root.iterdir() if p.name.startswith("surface")), ["surface"])
        skin = wrap(take, objects=[1, 2, 3, 4])

        # Neither damage nor another bake goes unnoticed
        file = take.root / "surface" / skin.samples[3]["file"]
        data = bytearray(file.read_bytes())
        data[len(data) // 2] ^= 1
        file.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "Damaged surface at frame 3"):
            Surface(take).read(3)
        other = self.bake("other", [box(1, [0, .1, 0], [.1, .2, .1], 10, "solid")])
        (take.root / "surface").rename(other.root / "surface")
        with self.assertRaisesRegex(ValueError, "belong to another bake"):
            Surface(other)

    def meat(self, *, end=48, apart=.35):
        """A slab that two grips pull apart."""
        ways = [[apart * max(0, (f - 4) / (end - 5)), 0, 0] for f in range(end)]
        slab = [box(1, [-.3, .5, -.12], [.3, .57, .12], 16, "solid"),
                grip(2, [-.32, .48, -.14], [-.24, .59, .14], [[-p[0], 0, 0] for p in ways]),
                grip(3, [.24, .48, -.14], [.32, .59, .14], ways)]
        return slab, ways

    def test_flesh_tears(self):
        geometry, ways = self.meat()
        take = self.bake("meat", geometry, end=48)
        first, last = take.read(1), take.read(48)
        for side, sign in ((first["position"][:, 0] < -.24, -1), (first["position"][:, 0] > .24, 1)):
            self.assertGreater(side.sum(), 100)
            for frame in (12, 30, 48):
                moved = take.read(frame)["position"][side] - first["position"][side]
                np.testing.assert_allclose(moved, np.broadcast_to([sign * ways[frame - 1][0], 0, 0], moved.shape), atol=2e-5)
        self.assertGreater(np.ptp(last["position"][:, 0]), 1.2)
        self.assertGreater((take.root / "breaks.bin").stat().st_size, 1000)
        skin = wrap(take)
        self.assertEqual([p["kind"] for p in skin.parts], ["pieces"])
        self.assertEqual(len(skin.parts[0]["fibers"]), 12)
        torn = []
        for frame in take.samples:
            part, = skin.read(frame)
            self.assertEqual(open_edges(part["faces"]), 0, frame)
            torn.append(int((part["source"] < 0).sum()))
        self.assertEqual(torn[0], 0)
        self.assertGreater(torn[-1], 1000)
        self.assertTrue(all(b >= a for a, b in zip(torn, torn[1:])), torn)       # nothing heals
        # Skin on top, which is the first layer, and bare muscle below
        whole, = skin.read(1)
        layer, up = whole["paint"].view(np.uint8).reshape(-1, 4)[:, 2] / 255 * 4, whole["rest"][:, 1]
        self.assertLess(layer[up > .565].mean() + 2, layer[up < .505].mean())

    def test_flesh_lies_along_its_fibers(self):
        """Its grains and links are the same however it is turned."""
        geometry, _ = self.meat(end=2)
        about = np.array([0, .535, 0])
        a, b = .5, -.4
        turn = (np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @
                np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]))
        flat = self.bake("flat", geometry[:1], end=1)
        tilted = self.bake("tilted", [turned(geometry[0], turn, about)], end=1)
        p, q = flat.read(1)["position"], (tilted.read(1)["position"] - about) @ turn + about
        self.assertEqual(len(p), len(q))
        nearest = np.array([np.linalg.norm(p - x, axis=1).min() for x in q])
        self.assertLess(nearest.max(), 1e-4)
        skins = [wrap(take).read(1)[0] for take in (flat, tilted)]
        self.assertEqual(*(len(skin["faces"]) for skin in skins))
        self.assertAlmostEqual(*(volume(skin["position"], skin["faces"]) for skin in skins), places=6)

    def test_grip_holds_cloth(self):
        cloth, zone = sheet(1, [-.2, .5, -.2], [.2, .5, .2], 21), ([-.22, .48, -.22], [-.15, .52, .22])
        held = np.array(cloth["vertices"])[:, 0] < -.15
        # A grip that stays where it is does the same as pins
        pinned = self.bake("pinned", [dict(cloth, pins=held.astype(float).tolist())])
        still = self.bake("still", [cloth, grip(2, *zone, [[0, 0, 0]] * 16)])
        for frame in pinned.samples:
            np.testing.assert_array_equal(pinned.read(frame)["position"], still.read(frame)["position"])
        self.assertLess(pinned.read(8)["position"][:, 1].min(), .3)
        up = self.bake("up", [cloth, grip(2, *zone, [[0, .2 * f / 15, 0] for f in range(16)])])
        moved = up.read(16)["position"] - up.read(1)["position"]
        np.testing.assert_allclose(moved[held], np.broadcast_to([0, .2, 0], (held.sum(), 3)), atol=2e-5)

    def test_live_matches_bake(self):
        geometry, _ = self.meat(end=20)
        options = dict(self.job, geometry=geometry, end=20)
        take = bake(self.dir, "reference", options)
        data = json.dumps(dict(options, live_scale=1)).encode()
        tag = "Local\\Granularity-" + uuid.uuid4().hex
        with mmap.mmap(-1, 8 + 4000000 * 16, tagname=tag) as memory:
            memory[:len(data)] = data
            proc = subprocess.run([worker.resolve(), "--live", tag, str(len(data))], cwd=self.dir,
                                  input=b"N" * 19, capture_output=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            frame, count = struct.unpack_from("<iI", memory)
            last = take.read(20)
            self.assertEqual((frame, count), (20, len(last)))
            xyz = np.frombuffer(memory, "<f4", count * 3, 8).copy().reshape(-1, 3)
        np.testing.assert_allclose(xyz, last["position"][:, [0, 2, 1]] * [1, -1, 1], atol=1e-6)

    def test_bad_grips(self):
        still = [[0, 0, 0]] * 16
        solid = box(1, [-.1, .1, -.1], [.1, .3, .1], 2, "solid")
        ends = grip(2, [-.12, .08, -.12], [-.05, .32, .12], still)
        bend = dict(ends, deformation=[ends["vertices"]] * 16)
        for name, geometry, text in (
                ("empty", [solid, grip(2, [1, 1, 1], [1.1, 1.1, 1.1], still)], "Grip 2 doesn't hold anything"),
                ("sand", [dict(solid, role="fill", material=1), ends], "Grip 2 doesn't hold anything"),
                ("many", [solid, *(dict(ends, id=i, name=f"Grip {i}") for i in range(2, 11))], "At most 8 grips"),
                ("fast", [solid, dict(ends, poses=[dict(p=[60. * f, 0, 0], q=[0, 0, 0, 1]) for f in range(16)])], "Moves too fast"),
                ("bent", [solid, bend], "A grip can only move and turn")):
            with self.subTest(name), self.assertRaisesRegex(RuntimeError, text):
                self.bake(name, geometry)


if __name__ == "__main__":
    unittest.main()
