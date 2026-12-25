"""The space around each baked grain, which small ones fill while a frame is shown. Only NumPy, no Blender.

Nothing here is stored or simulated. It follows from where the grains of a frame are, so finished bakes work as well.
Lengths are in radii of a baked grain, with y up like in the cache.
"""
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np

from .cache import geometry

FILL = .6              # how much of a pile is grains, the rest is air
CORE = 1.6             # hardly any place inside a pile is further away from the closest grain than this
BALL = 2.              # but at its surface some are
REACH = 4.             # a grain looks this far for others
SPREAD = 1.5, 4.       # how far small grains scatter in loose sand, and from a grain that lies or flies on its own
FLAT = 1.2, 4.         # they lie on a collider if theirs is as close as the first, and are free of it from the second on
CORNER = 2.2           # colliders any further away than this don't cut off any of the room
FREE = 100.            # stands for a collider that is too far away to matter
FULL_CELL = 5          # of about 9 grains
DEEP = 9.              # stands for a surface that is too far away to matter
TILE = 2048
THREADS = 4            # more hardly help

# How far a flat surface is above a grain, by how far away the middle of its neighbors is.
# Measured on cuts in random directions through a settled pile
LOPSIDED = np.array([.08, .12, .15, .23, .37, .51, .63, .75, .88, .99, 1.6])
ABOVE = np.array([3.85, 2.95, 2.65, 2.35, 2.05, 1.75, 1.45, 1.15, .85, .55, -.85])
# The weight of all neighbors in such a pile, by how far the surface is above a grain
BELOW = np.array([-1, -.25, .25, .75, 1.25, 1.75, 2.5, 3.5, 5])
SETTLED = np.array([1.3, 2.3, 3.3, 4.7, 6.1, 7.6, 9.1, 10.1, 10.5])

SEAM = .25             # small grains of solids shrink near the border of their cube, over this many of their radii to each side
LOWER = .4             # smoothing that surface out also lifts it by this much, compared to how much sand is under it

_packed = None


def smooth(value, low, high):
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


# Which grains are close to each other

def sort(points, size):
    """Put points in order of the cells of a grid. Returns the order, and the key, first point and count of each cell."""
    cell = np.floor(points / size).astype(np.int64)
    limit = 1 << 20
    cell = np.clip(cell - np.median(cell, axis=0).astype(np.int64), 1 - limit, limit - 2) + limit
    key = (cell[:, 0] << 42) + (cell[:, 1] << 21) + cell[:, 2]
    order = np.argsort(key, kind="stable")
    key = key[order]
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.empty(0, np.int64)
    return order, key[first], first, np.diff(np.r_[first, len(key)])


STEPS = [(x << 42) + (y << 21) + z for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
AFTER = [step for step in STEPS if step > 0]        # half of the cells around one. The others see it from their side


def at(cells, step):
    """Where the cells one step away are, and whether there are any."""
    where = np.minimum(np.searchsorted(cells, cells + step), len(cells) - 1)
    return where, cells[where] == cells + step


def inside(cells, mask):
    """The cells whose neighbors are all in the mask too."""
    result = mask.copy()
    for step in STEPS:
        where, there = at(cells, step)
        result &= there & mask[where]
    return result


def pairs(points, cells, first, count, reach):
    """Batches of all pairs of sorted points that are closer than reach, each pair once."""
    which = np.repeat(np.arange(len(cells)), count)
    here = np.arange(len(points))

    def batch(step):
        if step:
            where, there = at(cells, step)
            many = np.where(there, count[where], 0)[which]
            start = first[where][which]
        else:
            start = here + 1
            many = (first + count)[which] - start
        a = np.repeat(here, many)
        if not len(a):
            return None
        b = np.arange(len(a)) + np.repeat(start - np.cumsum(many) + many, many)
        way = np.take(points, b, 0) - np.take(points, a, 0)
        far = np.einsum("ij,ij->i", way, way)
        near = np.flatnonzero(far < reach * reach)
        return np.take(a, near), np.take(b, near), np.take(way, near, 0), np.take(far, near)

    with ThreadPoolExecutor(THREADS) as pool:
        return [found for found in pool.map(batch, [0, *AFTER]) if found]


class Near:
    """Sums over the neighbors of each grain."""

    def __init__(self, points, cells, first, count):
        self.size = len(points)
        self.batches = []
        found = pairs(points, cells, first, count, REACH)
        for i in range(min(THREADS, len(found))):
            a, b, way, far = (np.concatenate(parts) for parts in zip(*found[i::THREADS]))
            part = far * np.sqrt(far) / np.float32(REACH**3)
            self.batches.append((a, b, way, (1 - part) ** 2))

    def total(self, work):
        """Add up what work(a, b, way, weight) gives: rows for the grains at a, and rows for those at b."""
        def one(batch):
            both = work(*batch)
            return np.stack([np.bincount(batch[0], x, self.size) + np.bincount(batch[1], y, self.size) for x, y in zip(*both)])

        with ThreadPoolExecutor(THREADS) as pool:
            sums = list(pool.map(one, self.batches))
        return sum(sums[1:], sums[0]) if sums else None

    def keep(self, mask):
        """Forget the pairs without any of these."""
        self.batches = [tuple(np.compress(used, part, 0) for part in batch)
                        for batch in self.batches for used in [mask[batch[0]] | mask[batch[1]]]]


# What is around a grain

def beyond():
    """What a wall counts for at some distance, as if it was full of grains: their weight, and that times their distance."""
    steps = 400
    far = (np.arange(steps) + .5) * REACH / steps
    ring = (1 - (far / REACH) ** 3) ** 2 * 2 * math.pi * far * REACH / steps
    disc = np.cumsum(ring[::-1])[::-1] * REACH / steps * .131       # as many grains as there are in a settled pile
    distance = far - .3
    return distance, np.cumsum(disc[::-1])[::-1], np.cumsum((disc * far)[::-1])[::-1]


WALL = beyond()


def room(points, walls):
    """What the small grains of each grain may fill, from the grains around it and the colliders next to it.
    Each of those is the distance to it and the way from there to the grain.

    up, top: the closest surface of the pile is this far away in this direction. Below 0 if the grain sticks out.
    loose: from 0 for a grain that is packed between others to 1 for one without any.
    whole: so deep inside that nobody sees it. Such a grain doesn't have to be split.
    """
    n = len(points)
    up, top = np.tile(np.float32([0, 1, 0]), (n, 1)), np.full(n, DEEP, np.float32)
    loose, whole = np.zeros(n, np.float32), np.logical_and.reduce([gap > REACH for gap, away in walls])
    if not n:
        return up, top, loose, whole
    order, cells, first, count = sort(points, REACH)
    deep = inside(cells, count >= FULL_CELL)
    used = np.repeat(~inside(cells, deep), count)
    order, deep = order[used], np.repeat(deep, count)[used]
    x = np.ascontiguousarray(points[order] - points[order].mean(0), np.float32)
    again, cells, first, count = sort(points[order], REACH)       # stays in the same order
    near = Near(x, cells, first, count)

    sums = near.total(lambda a, b, way, w: ((w, *(w * way.T)), (w, *(-w * way.T))))
    if sums is None:
        sums = np.zeros((4, len(x)))
    others, middle = sums[0], sums[1:].T
    weight = others.copy()
    for gap, away in walls:
        weight += np.interp(gap[order], WALL[0], WALL[1], right=0)
        middle -= away[order] * np.interp(gap[order], WALL[0], WALL[2], right=0)[:, None]
    middle /= (weight + 1)[:, None]
    far = np.linalg.norm(middle, axis=1)
    normal = (-middle / np.maximum(far, 1e-9)[:, None]).astype(np.float32)
    height = np.interp(far, LOPSIDED, ABOVE).astype(np.float32)
    height[deep] = DEEP

    # Each grain is one sample of a surface that they all share. So go by the guesses of all grains close to it
    sure = (smooth(height, 2.6, 1.6) * smooth(weight, 0, 3)).astype(np.float32)
    near.keep(sure > 0)
    total = sure
    for _ in range(4):
        def share(a, b, way, w):
            to_a, to_b = w * np.take(sure, b), w * np.take(sure, a)
            na, nb = np.take(normal, a, 0), np.take(normal, b, 0)
            above_a = np.take(height, b) + np.einsum("ij,ij->i", way, nb)
            above_b = np.take(height, a) - np.einsum("ij,ij->i", way, na)
            return (to_a, to_a * above_a, *(to_a * nb.T)), (to_b, to_b * above_b, *(to_b * na.T))

        sums = near.total(share)
        if sums is None:
            break
        total = sums[0] + sure
        mean = (sums[2:] + sure * normal.T).T
        length = np.linalg.norm(mean, axis=1)
        known = (total > .05) & (length > 1e-6)
        height = np.where(known, (sums[1] + sure * height) / np.maximum(total, 1e-9), DEEP).astype(np.float32)
        normal = np.where(known[:, None], mean / np.maximum(length, 1e-9)[:, None], normal).astype(np.float32)

    # Sand in the air is further apart than in a pile. A collider holds a grain, but it's no company
    packed = smooth(weight / np.interp(height, BELOW, SETTLED), .4, .85) * smooth(others, .5, 3.5)
    packed[deep] = 1
    up[order], top[order], loose[order] = normal, height - LOWER, 1 - packed
    whole[order] &= (total <= .05) & (packed >= 1)
    return up, top, loose, whole


def spread(loose, lying, ids):
    """How far the small grains of a loose one scatter around it, different for each. On a collider they need more space."""
    low, high = SPREAD
    wide = (low + (high - low) * loose ** 2) * (1 + .5 * loose * lying)
    chance = (ids.astype(np.uint32) * np.uint32(2654435761)) / 2**32
    return (wide * np.exp((1.2 * chance - .6) * loose)).astype(np.float32)


def rests(gap, away):
    """From 0 to 1 for a grain that lies on a collider, but not if it only touches its side."""
    return (smooth(gap, FLAT[1], FLAT[0]) * smooth(away[:, 1], .2, .6)).astype(np.float32)


# Colliders

def on_triangles(points, corners):
    """The closest point on any of a few triangles."""
    best, where = np.full(len(points), np.inf), np.zeros_like(points)
    for a, b, c in corners:
        ab, ac, ap = b - a, c - a, points - a
        d00, d01, d11 = ab @ ab, ab @ ac, ac @ ac
        d20, d21 = ap @ ab, ap @ ac
        whole = d00 * d11 - d01 * d01
        found = []
        if whole > 0:
            v, w = (d11 * d20 - d01 * d21) / whole, (d00 * d21 - d01 * d20) / whole
            within = (v >= 0) & (w >= 0) & (v + w <= 1)
            found.append(np.where(within[:, None], a + v[:, None] * ab + w[:, None] * ac, np.inf))
        for p, q in ((a, b), (b, c), (c, a)):
            way = q - p
            t = np.clip((points - p) @ way / max(way @ way, 1e-30), 0, 1)
            found.append(p + t[:, None] * way)
        for place in found:
            far = np.linalg.norm(points - place, axis=1)
            closer = far < best
            best[closer], where[closer] = far[closer], place[closer]
    return best, where


def through_triangles(points, ways, corners):
    """How far it is from each point to the first of a few triangles in some direction, and which way that one faces."""
    best, facing = np.full(len(points), np.inf), np.zeros_like(points)
    for a, b, c in corners:
        normal = np.cross(b - a, c - a)
        size = np.linalg.norm(normal)
        if not size:
            continue
        slope = ways @ normal
        ahead = np.flatnonzero(np.abs(slope) > 1e-9 * size)
        far = (a - points[ahead]) @ normal / slope[ahead]
        at = points[ahead] + far[:, None] * ways[ahead]
        inner = [np.cross(q - p, at - p) @ normal >= 0 for p, q in ((a, b), (b, c), (c, a))]
        closer = (far >= 0) & (far < best[ahead]) & np.logical_and.reduce(inner)
        best[ahead[closer]], facing[ahead[closer]] = far[closer], normal / size
    return best, facing


def turn(q, v):
    x, y, z, w = q
    return v @ np.array([(1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)),
                         (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)),
                         (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))])


def around(points, corners, reach):
    """Which points are this close to the box around some triangles."""
    return np.flatnonzero(((points > corners.min((0, 1)) - reach) & (points < corners.max((0, 1)) + reach)).all(1))


def along(away):
    """Four directions at right angles to each of these, and to each other."""
    side = np.cross(away, np.where(np.abs(away[:, :1]) < .7, [[1, 0, 0]], [[0, 1, 0]]))
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    across = np.cross(away, side)
    return np.stack((side, -side, across, -across))


def longest(vertices, faces):
    """The length of the longest side of each triangle."""
    return np.linalg.norm(vertices[faces] - vertices[np.roll(faces, 1, 1)], axis=2).max(1)


class Walls:
    """The colliders and cloths of a take, as they were in the simulation."""

    def __init__(self, take):
        self.start, self.ground = take.start, bool(take.meta.get("ground"))
        shapes = geometry(take)
        self.shapes = [(ref["deformation"], vertices.astype(np.float64), faces, poses)
                       for ref, vertices, faces, poses in shapes if ref["role"] == "collider"]
        self.cloths = [(ref["first_id"], len(vertices), faces, longest(vertices, faces))
                       for ref, vertices, faces, poses in shapes if ref["role"] == "cloth"]
        self.trees = {}

    def facing(self, grains):
        """Which way the cloth of each grain faces there, or 0 for all other grains."""
        result = np.zeros((len(grains), 3))
        for first, count, faces, rest in self.cloths:
            own = np.flatnonzero((grains["id"] >= first) & (grains["id"] < first + count))
            if len(own) != count:
                continue
            own = own[np.argsort(grains["id"][own])]
            points = grains["position"][own].astype(np.float64)
            whole = faces[longest(points, faces) < 2 * rest]          # and not torn
            a, b, c = points[whole].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            total = np.stack([np.bincount(whole.ravel(), np.repeat(side, 3), count) for side in normal.T], 1)
            result[own] = total / np.maximum(np.linalg.norm(total, axis=1), 1e-30)[:, None]
        return result

    def placed(self, frame):
        """Each collider at some time: a search tree if it has many faces, its triangles, and how it is turned and moved."""
        i, part = divmod(max(0, frame - self.start), 1)
        i = int(i)
        for number, (deformation, vertices, faces, poses) in enumerate(self.shapes):
            now, then = (poses[min(k, len(poses) - 1)] for k in (i, i + 1))
            q, end = np.array(now["q"], np.float64), np.array(then["q"], np.float64)
            q = q + (end * (1 if q @ end >= 0 else -1) - q) * part
            place = np.array(now["p"]) * (1 - part) + np.array(then["p"]) * part
            if deformation:
                a, b = (np.asarray(deformation[min(k, len(deformation) - 1)], np.float64) for k in (i, i + 1))
                vertices = a + (b - a) * part
            tree = self.tree(number, frame if deformation else None, vertices, faces)
            yield tree, vertices[faces], q / np.linalg.norm(q), place

    def tree(self, number, shape, vertices, faces):
        """Blender has a fast search for the triangles of a mesh. Elsewhere all of them have to do, like for simple ones."""
        if len(faces) <= 12:
            return None
        try:
            from mathutils.bvhtree import BVHTree
        except ImportError:
            return None
        if number not in self.trees or self.trees[number][0] != shape:
            self.trees[number] = shape, BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
        return self.trees[number][1]

    def closest(self, frame, points, reach):
        """How far the closest collider is from each point, and the way from there to the point."""
        distance = np.full(len(points), np.inf)
        away = np.tile(np.float32([0, 1, 0]), (len(points), 1))
        if self.ground:
            distance = np.abs(points[:, 1])
            away[points[:, 1] < 0] = 0, -1, 0
        for tree, corners, q, place in self.placed(frame):
            local = turn(q * (-1, -1, -1, 1), points - place)
            close = around(local, corners, reach)
            if not len(close):
                continue
            local = local[close]
            if tree:
                found = [tree.find_nearest(p, reach) for p in local.tolist()]
                far = np.array([np.inf if f[3] is None else f[3] for f in found])
                where = np.array([(0, 0, 0) if f[0] is None else f[0][:] for f in found])
            else:
                far, where = on_triangles(local, corners)
            closer = np.flatnonzero((far < reach) & (far < distance[close]))
            way = turn(q, local[closer] - where[closer])
            distance[close[closer]] = far[closer]
            away[close[closer]] = way / np.maximum(far[closer], 1e-12)[:, None]
        return distance, away

    def beside(self, frame, points, away, reach):
        """The same for a second collider at an angle to the closest one, like in a corner. Anything up to reach counts."""
        ways = along(away)
        far, facing = np.full(ways.shape[:2], np.inf), np.zeros_like(ways)
        if self.ground:
            side, point = np.nonzero((ways[:, :, 1] < 0) & (points[:, 1] > 0))
            far[side, point], facing[side, point] = points[point, 1] / -ways[side, point, 1], (0, 1, 0)
        for tree, corners, q, place in self.placed(frame):
            back = q * (-1, -1, -1, 1)
            local = turn(back, points - place)
            close = around(local, corners, reach)
            if not len(close):
                continue
            start, way = np.tile(local[close], (4, 1)), turn(back, ways[:, close]).reshape(-1, 3)
            if tree:
                found = [tree.ray_cast(p, w, reach) for p, w in zip(start.tolist(), way.tolist())]
                hit = np.array([np.inf if f[3] is None else f[3] for f in found])
                normal = np.array([(0, 0, 0) if f[1] is None else f[1][:] for f in found]).reshape(-1, 3)
            else:
                hit, normal = through_triangles(start, way, corners)
            hit, normal = hit.reshape(4, -1), turn(q, normal).reshape(4, -1, 3)
            side, point = np.nonzero(hit < far[:, close])
            far[side, close[point]], facing[side, close[point]] = hit[side, point], normal[side, point]
        slant = np.einsum("kij,kij->ki", facing, ways)
        facing = np.where(slant[:, :, None] > 0, -facing, facing)
        other = (far <= reach) & (np.abs(np.einsum("kij,ij->ki", facing, away)) < .7)
        plane = np.where(other, np.where(other, far, 0) * np.abs(slant), np.inf)
        best = plane.argmin(0), np.arange(len(away))
        return plane[best], np.where(np.isfinite(plane[best])[:, None], facing[best], [[0, 1, 0]])

    def bend(self, frame, points, distance, away, step):
        """How much the closest collider curves away from its tangent plane, for the square of the distance along that."""
        far, _ = self.closest(frame, (points + along(away) * step).reshape(-1, 3), 4 * step)
        far = far.reshape(4, -1)
        # Near an edge or a corner, some of these places are closer to another face
        far = np.sort(np.where(np.isfinite(far), far, distance), axis=0)[1:3].mean(0)
        return (far - distance) / step**2


# Solids

class Solids:
    """The grains of solids start out in a cubic lattice, two radii apart. So each of them stands for a cube,
    which moves, turns and stretches with the neighbors that it still has."""

    def __init__(self, take, grains, size):
        """grains: at the start of the take."""
        breaks = {item["key"]: item.get("break", 0) for item in take.meta["materials"] if item.get("builder") == "solid"}
        own = np.flatnonzero(np.isin(grains["material"], list(breaks)))
        own = own[np.argsort(grains["id"][own])]
        self.ids = grains["id"][own]
        if not len(own):
            return
        points = grains["position"][own].astype(np.float64) / size
        order, cells, first, count = sort(points, 2.5)
        found = pairs(points[order], cells, first, count, 2.5)
        a, b = (order[np.concatenate([batch[k] for batch in found])] if found else np.empty(0, np.int64) for k in (0, 1))
        body = grains["object" if "object" in grains.dtype.names else "material"][own]
        a, b = a[body[a] == body[b]], b[body[a] == body[b]]
        a, b = np.r_[a, b], np.r_[b, a]
        order = np.argsort(a, kind="stable")
        a, b = a[order], b[order]
        way = points[b] - points[a]
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        # The directions of the lattice at each grain: to one neighbor, to the one most to the side of that, and the third
        x, y = np.tile([1., 0, 0], (len(own), 1)), np.tile([0., 1, 0], (len(own), 1))
        some, first = np.unique(a, return_index=True)
        x[some] = way[first]
        y[some] = way[np.lexsort((np.abs(np.einsum("ij,ij->i", way, x[a])), a))[first]]
        y -= x * np.einsum("ij,ij->i", x, y)[:, None]
        length = np.linalg.norm(y, axis=1, keepdims=True)
        y = np.where(length > .5, y / np.maximum(length, .5), along(x)[0])
        slant = np.einsum("ijk,ik->ij", np.stack((x, y, np.cross(x, y)), 1)[a], way)
        axis = np.abs(slant).argmax(1)
        self.a, self.b, self.slot = a, b, 3 * a + axis
        self.sign = np.sign(slant[np.arange(len(a)), axis])[:, None]
        # Links that never break can still get longer. Others are gone soon after that
        limits = np.array([2.1 + 3 * breaks[key] if breaks[key] else np.inf for key in grains["material"][own].tolist()])
        self.limit = limits[a]

    def cubes(self, grains, size):
        """The grains that have at least two neighbors at right angles, and the ways from there to three sides of their cube."""
        order = np.argsort(grains["id"])
        there = np.searchsorted(grains["id"], self.ids, sorter=order) if len(order) else order
        where = order[np.minimum(there, len(order) - 1)] if len(order) else order
        if not len(where) or not np.array_equal(grains["id"][where], self.ids):
            return np.empty(0, np.int64), np.empty((0, 3, 3))
        points = grains["position"][where].astype(np.float64) / size
        way = points[self.b] - points[self.a]
        held = np.linalg.norm(way, axis=1) < self.limit
        slot, way = self.slot[held], (way * self.sign)[held]
        many = np.bincount(slot, minlength=3 * len(where))
        sides = np.stack([np.bincount(slot, part, len(many)) for part in way.T], 1) / np.maximum(2 * many, 1)[:, None]
        sides, known = sides.reshape(-1, 3, 3), many.reshape(-1, 3) > 0
        for k in range(3):
            lost = np.flatnonzero(~known[:, k] & (known.sum(1) == 2))
            side = np.cross(sides[lost, k - 2], sides[lost, k - 1])
            sides[lost, k] = side / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        good = np.flatnonzero(known.sum(1) >= 2)
        # All cubes have the same small grains in them. Turn and mirror them, or it shows
        chance = self.ids[good] * np.uint32(2654435761) >> np.uint32(16)
        order = np.array([(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0)])[chance % 6]
        mirror = 1 - 2. * (chance[:, None] // 6 >> np.arange(3, dtype=np.uint32) & 1)
        return where[good], sides[good[:, None], order] * mirror[:, :, None]


# The small grains

def packing():
    """Points in a cube that repeats in all directions, none closer to another than two grains in a pile can be."""
    global _packed
    if _packed is not None:
        return _packed
    apart = 2 * (FILL * 3 / (4 * math.pi * TILE)) ** (1 / 3) * .985
    points = np.random.default_rng(4).random((TILE, 3))
    shifts = np.array([(x, y, z) for x in (0, -1, 1) for y in (0, -1, 1) for z in (0, -1, 1)], np.float64)
    for _ in range(90):
        # Copies of what is at one side of the cube close to the other one
        around, owner = [], []
        for shift in shifts:
            moved = points + shift
            close = np.flatnonzero(((moved > -apart) & (moved < 1 + apart)).all(1))
            around.append(moved[close])
            owner.append(close)
        around, owner = np.concatenate(around), np.concatenate(owner)
        order, cells, first, count = sort(around, apart)
        push = np.zeros_like(points)
        for a, b, way, far in pairs(around[order], cells, first, count, apart):
            a, b = order[a], order[b]
            far = np.sqrt(far)
            move = way * ((apart - far) / np.maximum(far, 1e-9) * .55)[:, None]
            for grain, sign in ((a, -1), (b, 1)):
                own = grain < TILE
                for k in range(3):
                    push[:, k] += np.bincount(owner[grain[own]], sign * move[own, k], TILE)
        points = (points + push) % 1
    _packed = points
    return points


def small(each):
    """The radius of one of this many grains that take up as much space as a baked one."""
    return each ** (-1 / 3)


def fill(each, reach):
    """Small grains in a cube around a baked one."""
    side = small(each) / (FILL * 3 / (4 * math.pi * TILE)) ** (1 / 3)
    n = math.ceil(reach / side)
    shifts = np.stack(np.meshgrid(*[np.arange(-n, n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    points = ((packing()[:, None] + shifts) * side).reshape(-1, 3)
    return points[(np.abs(points) < reach).all(1)]


def cube(each):
    """The small grains of one that is part of a solid, and how large they are. Smaller ones close the gaps to the next cube."""
    seam = SEAM * small(each)
    points = fill(each, 1 + seam)
    left = 1 - smooth(np.abs(points).max(1), 1 - seam, 1 + seam)
    return points[left > .3].astype(np.float32), left[left > .3].astype(np.float32)


def ball(each):
    """The small grains around a baked one, before any others are there. In loose sand the core is `out` times as large.
    The numbers from 0 to 1 at the end are evenly spread, no matter which of the grains someone picks."""
    points = fill(each, BALL)
    far = np.linalg.norm(points, axis=1)
    points, far = points[far < BALL], np.maximum(far[far < BALL], 1e-6)
    out = np.sqrt(-2 * np.log(np.clip(1 - (far / CORE) ** 3, .003, 1))) / far        # like a normal distribution
    count = np.arange(len(points)) + .5
    ranks = np.stack([count * k % 1 for k in (.5698402910, .7548776662)], 1)
    return points.astype(np.float32), out.astype(np.float32), ranks.astype(np.float32)
