"""The room that small grains fill, without Blender or a GPU."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender"))
from granularity import cells

GRAIN = np.dtype([("id", "<u4"), ("position", "<f4", 3), ("radius", "<f4"), ("material", "<u4"), ("object", "<u4")])


def rotation(seed):
    q = np.random.default_rng(seed).normal(size=4)
    return q / np.linalg.norm(q)


def rotated(q, v):
    cross = np.cross(q[:3], v)
    return v + 2 * (q[3] * cross + np.cross(q[:3], cross))


def grains(points, material=2):
    a = np.zeros(len(points), GRAIN)
    a["id"], a["position"], a["radius"], a["material"] = np.arange(len(points)), points, 1, material
    return a


class CellsTests(unittest.TestCase):
    def take(self, *geometry, ground=False, materials=()):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        (Path(folder.name) / "job.json").write_text(json.dumps({"geometry": geometry}), encoding="utf8")
        objects = [dict(id=g["id"], name=g["role"], role=g["role"], first_id=0, count=len(g["vertices"])) for g in geometry]
        return SimpleNamespace(root=Path(folder.name), start=1,
                               meta=dict(ground=ground, objects=objects, materials=list(materials)))

    def test_turn(self):
        points = np.random.default_rng(1).normal(size=(50, 3))
        for seed in range(5):
            q = rotation(seed)
            np.testing.assert_allclose(cells.turn(q, points), rotated(q, points), atol=1e-12)
            np.testing.assert_allclose(cells.turn(q * (-1, -1, -1, 1), cells.turn(q, points)), points, atol=1e-12)

    def test_pile(self):
        half = 14
        points = np.r_[cells.fill(1, half), [(0, 40, 0)]]
        nothing = np.full(len(points), np.inf), np.tile([0., 1, 0], (len(points), 1))
        up, top, loose, whole = cells.room(points, (nothing, nothing))
        x, y, z = points.T
        at_top = (np.maximum(abs(x), abs(z)) < 7) & (y > half - 2) & (y < half)
        self.assertGreater(at_top.sum(), 30)
        self.assertGreater(up[at_top, 1].min(), .8)
        self.assertLess(abs(top[at_top] - (half - y[at_top])).max(), 1.2)
        self.assertLess(loose[at_top].max(), .3)
        middle = abs(points).max(1) < 2
        self.assertTrue(whole[middle].all() and not whole[at_top].any())
        self.assertEqual((loose[-1], whole[-1]), (1, False))        # one that is on its own
        # A collider stands for more of the pile, so it seems to go on there
        points, nothing = points[:-1], (nothing[0][:-1], nothing[1][:-1])
        across = abs(points[:, 0])
        side = (across > half - 1) & (abs(points[:, 1:]).max(1) < 7)
        away = np.zeros_like(points)
        away[:, 0] = -np.sign(points[:, 0])
        held = cells.room(points, ((half + 1 - across, away), nothing))
        self.assertLess(held[2][side].max(), .3)
        self.assertGreater(np.median(held[1][side] - top[:-1][side]), .5)

    def test_nothing_there(self):
        none = np.empty(0), np.empty((0, 3))
        self.assertEqual([len(part) for part in cells.room(np.empty((0, 3)), (none, none))], [0, 0, 0, 0])

    def test_as_much_sand_as_before(self):
        for each in (2, 20, 200):
            expected = each * cells.FILL / (4 / 3 * np.pi)              # for a cube with sides of 1
            points, left = cells.cube(each)
            self.assertAlmostEqual((left ** 3).sum() / (8 * expected), 1, delta=.3 if each == 2 else .1)
            points, out, ranks = cells.ball(each)
            self.assertAlmostEqual(len(points) / (4 / 3 * np.pi * cells.BALL ** 3 * expected), 1, delta=.3 if each == 2 else .1)
            self.assertLess(np.linalg.norm(points, axis=1).max(), cells.BALL)
            self.assertTrue(np.isfinite(out).all() and (ranks >= 0).all() and (ranks < 1).all())
            far = np.linalg.norm(points[:, None] - points, axis=2) + 9 * np.eye(len(points))
            self.assertGreater(far.min(), 1.7 * cells.small(each))      # they hardly overlap

    def test_cubes_of_solids(self):
        side = np.arange(5.) * 2
        rest = np.stack(np.meshgrid(side, side, side, indexing="ij"), -1).reshape(-1, 3)
        q = rotation(3)
        for limit in (0, .05):
            take = self.take(materials=[dict(key=2, builder="solid", **({"break": limit} if limit else {})), dict(key=1)])
            solids = cells.Solids(take, grains(rest), 1.)
            moved = grains(rotated(q, rest) + (3, 1, -2))[::-1]          # the order of grains can change
            own, sides = solids.cubes(moved, 1.)
            self.assertEqual(sorted(own), list(range(len(rest))))
            # Along the edges of the block, wherever it turns to
            back = np.sort(abs(rotated(q * (-1, -1, -1, 1), sides.reshape(-1, 3))), axis=1)
            np.testing.assert_allclose(back, np.tile([0, 0, 1], (len(back), 1)), atol=1e-5)
            np.testing.assert_allclose(abs(np.linalg.det(sides)), 1, atol=1e-5)
            # Where it breaks, the cubes don't stretch across
            apart = rest + np.where(rest[:, :1] > 5, 10, 0)
            own, sides = solids.cubes(grains(apart), 1.)
            self.assertEqual(len(own), len(rest))
            longest = np.linalg.norm(sides, axis=2).max()
            if limit:
                self.assertAlmostEqual(longest, 1, places=5)
            else:
                self.assertGreater(longest, 2)
            # A grain that lost all others is like any loose one
            lost = rest.copy()
            lost[7] += 50
            self.assertEqual(7 in solids.cubes(grains(lost), 1.)[0], not limit)
        self.assertEqual(len(cells.Solids(take, grains(rest, material=1), 1.).ids), 0)

    def test_colliders(self):
        half, q, place = np.array([.5, .2, .3]), rotation(8), np.array([.1, 1, -.2])
        corner = np.array([(x, y, z) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) * half
        faces = [f for a, b, c, d in [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
                 for f in ([a, b, c], [a, c, d])]
        box = dict(id=1, role="collider", vertices=corner.tolist(), triangles=faces)
        poses = [dict(p=(place + shift).tolist(), q=q.tolist()) for shift in (0, .2)]
        walls = cells.Walls(self.take(dict(box, poses=poses)))
        local = np.random.default_rng(5).uniform(-.8, .8, (400, 3))
        outside = np.linalg.norm(np.maximum(abs(local) - half, 0), axis=1)
        inside = (half - abs(local)).min(1)
        expected = np.where(outside > 0, outside, inside)
        for frame, shift in ((1, 0), (1.5, .1), (2, .2), (9, .2)):
            points = rotated(q, local) + place + shift
            far, away = walls.closest(frame, points, .4)
            close = expected < .4
            np.testing.assert_allclose(far[close], expected[close], atol=1e-6)
            self.assertTrue(np.isinf(far[~close]).all())
            on_it = rotated(q * (-1, -1, -1, 1), (points - place - shift)[close] - far[close, None] * away[close])
            np.testing.assert_allclose((abs(on_it) - half).max(1), 0, atol=1e-5)

        # Between the ground and the side of a box
        straight = dict(box, poses=[dict(p=[0, .2, 0], q=[0, 0, 0, 1])])
        walls = cells.Walls(self.take(straight, ground=True))
        points = np.array([[.6, .05, 0], [.53, .1, 0], [2, .05, 0]])
        far, away = walls.closest(1, points, .4)
        np.testing.assert_allclose(far, [.05, .03, .05], atol=1e-6)
        far, away = walls.beside(1, points, away, .4)
        np.testing.assert_allclose(far, [.1, .1, np.inf], atol=1e-6)
        np.testing.assert_allclose(away[:2], [(1, 0, 0), (0, 1, 0)], atol=1e-6)

    def test_cloth_faces_its_own_way(self):
        side, n = np.linspace(-1, 1, 6), 6
        flat = np.array([(x, 0, z) for z in side for x in side])
        faces = [f for k in range(n * n) if k % n < n - 1 and k < n * (n - 1)
                 for f in ([k, k + n, k + 1], [k + 1, k + n, k + n + 1])]
        walls = cells.Walls(self.take(dict(id=1, role="cloth", vertices=flat.tolist(), triangles=faces)))
        q = rotation(2)
        a = grains(np.r_[rotated(q, flat), [(5, 5, 5)]], material=3)
        facing = walls.facing(a)
        np.testing.assert_allclose(abs(facing[:-1] @ rotated(q, np.array([0, 1, 0]))), 1, atol=1e-5)
        self.assertFalse(facing[-1].any())                              # a grain of something else


if __name__ == "__main__":
    unittest.main()
