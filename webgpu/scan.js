// A scan of the real surroundings, and the ground for a scene that is cut out of it. From metal/scan.cpp. Knows nothing
// of WebXR. Everything in here is in meters of the real world, with y up
const AROUND = 0.5, ABOVE = 0.5, BELOW = 1;            // what is cut out around a place
export const SCALE = 2.5;                  // a grain would be 2 cm wide. The scene is this much larger than the world, so it looks like gravel
export { AROUND };
const CELL = 0.025, GAP = 8, SURE = 3;              // of the map of heights, and the samples that make one of its cells count

// How high the ground is, from a depth camera whose every picture is noisy and a bit off
export class Heights {
    cells = new Map();
    key(i, k) { return (i + 32768) * 65536 + k + 32768; }
    add([x, y, z]) {
        const i = Math.round(x / CELL), k = Math.round(z / CELL), key = this.key(i, k), c = this.cells.get(key);
        if (!c) { this.cells.set(key, { i, k, y, sure: 1 }); return; }
        if (Math.abs(y - c.y) < 0.05) { c.y += (y - c.y) / Math.min(c.sure + 1, 30); c.sure = Math.min(c.sure + 1, 30); return; }
        // Something else is above or below. Sand lands on the upper one, so that counts for more
        c.sure -= y > c.y ? 2 : 0.25;
        if (c.sure <= 0) { c.y = y; c.sure = 1; }
    }
    get size() { return this.cells.size; }
    // What is known, with narrow gaps closed: sand would fall through places that something else hides from the camera
    closed() {
        const known = new Map(), more = new Map();
        for (const [key, c] of this.cells) if (c.sure >= SURE) known.set(key, c);
        for (const { i, k, y } of known.values()) for (const [di, dk] of [[1, 0], [0, 1]]) {
            let n = 1, end;
            while (n <= GAP && !(end = known.get(this.key(i + n * di, k + n * dk)))) n++;
            if (!end) continue;
            for (let m = 1; m < n; m++) {  // beside a step, the lower side goes on
                const a = i + m * di, b = k + m * dk, key = this.key(a, b), height = Math.abs(end.y - y) < 0.05 ? y + (end.y - y) * m / n : Math.min(y, end.y), have = more.get(key);
                if (!have || have.y < height) more.set(key, { i: a, k: b, y: height });
            }
        }
        return [...known, ...more];
    }
    patch() {                              // a face between every four cells
        const points = [], faces = [], now = new Map(), at = (i, k) => now.get(this.key(i, k)), cells = this.closed();
        for (const [key, c] of cells) { now.set(key, points.length); points.push([c.i * CELL, c.y, c.k * CELL]); }
        for (const [, { i, k }] of cells) {
            const a = at(i, k), b = at(i + 1, k), c = at(i, k + 1), d = at(i + 1, k + 1);
            if (b !== undefined && c !== undefined) { faces.push([a, c, b]); if (d !== undefined) faces.push([b, c, d]); }
        }
        return { points, faces };
    }
}

// The part of a convex polygon where sign * (p[axis] - limit) <= 0
function clip(polygon, axis, limit, sign) {
    const out = [];
    polygon.forEach((p, n) => {
        const q = polygon[(n + 1) % polygon.length], a = sign * (p[axis] - limit), b = sign * (q[axis] - limit);
        if (a <= 0) out.push(p);
        if (a < 0 && b > 0 || a > 0 && b < 0) { const t = a / (a - b), r = p.map((v, k) => v + (q[k] - v) * t); r[axis] = limit; out.push(r); }
    });
    return out;
}

export class Scan {
    heights = new Heights();
    meshes = new Map(); planes = new Map();            // patches: { points, faces }
    // The best there is: meshes of the surroundings, or what the depth camera saw, or else level planes
    patches() {
        if (this.meshes.size) return [...this.meshes.values()];
        if (this.heights.size > 50) return [this.heights.patch()];
        return [...this.planes.values()];
    }
    // Where a ray meets one of these patches, or null
    static hit(patches, [ox, oy, oz], [dx, dy, dz]) {
        let far = 20;
        for (const { points, faces } of patches) for (const f of faces) {
            const a = points[f[0]], b = points[f[1]], c = points[f[2]], ex = b[0] - a[0], ey = b[1] - a[1], ez = b[2] - a[2], gx = c[0] - a[0], gy = c[1] - a[1], gz = c[2] - a[2];
            const px = dy * gz - dz * gy, py = dz * gx - dx * gz, pz = dx * gy - dy * gx, det = ex * px + ey * py + ez * pz;
            if (Math.abs(det) < 1e-14) continue;
            const sx = ox - a[0], sy = oy - a[1], sz = oz - a[2], qx = sy * ez - sz * ey, qy = sz * ex - sx * ez, qz = sx * ey - sy * ex;
            const u = (sx * px + sy * py + sz * pz) / det, v = (dx * qx + dy * qy + dz * qz) / det, t = (gx * qx + gy * qy + gz * qz) / det;
            if (u >= 0 && v >= 0 && u + v <= 1 && t > 0.05 && t < far) far = t;
        }
        return far < 20 ? [ox + dx * far, oy + dy * far, oz + dz * far] : null;
    }
    // The ground around a place: a mesh for build() in model.js, its size there, and where the middle of its floor is in the world
    static cut(patches, at) {
        const ids = new Map(), points = [], faces = [], lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
        const point = p => {
            const key = p.map(v => Math.round(v * 1e5)).join();
            if (!ids.has(key)) {
                ids.set(key, points.length);
                points.push(p);
                p.forEach((v, k) => { lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v); });
            }
            return ids.get(key);
        };
        const box = [[0, at[0] - AROUND, -1], [0, at[0] + AROUND, 1], [2, at[2] - AROUND, -1], [2, at[2] + AROUND, 1], [1, at[1] - BELOW, -1], [1, at[1] + ABOVE, 1]];
        for (const patch of patches) for (const f of patch.faces) {
            let polygon = f.map(k => patch.points[k]);
            for (const [axis, limit, sign] of box) if (polygon.length) polygon = clip(polygon, axis, limit, sign);
            if (polygon.length < 3) continue;
            const all = polygon.map(point);
            for (let k = 1; k + 1 < all.length; k++) if (new Set([all[0], all[k], all[k + 1]]).size === 3) faces.push([all[0], all[k], all[k + 1]]);
        }
        if (!faces.length) throw new Error('Nothing has been scanned here yet.');
        const middle = lo.map((v, k) => (v + hi[k]) / 2);
        return { mesh: { name: 'Scan', points: points.map(p => p.map((v, k) => v - middle[k])), faces, closed: false, flat: hi[1] - lo[1] < 1e-4 }, size: SCALE, origin: [middle[0], lo[1], middle[2]] };
    }
    // To show it: three corners for each face, as from build()
    static corners(patches, at, far, packWay) {
        const out = [];
        for (const { points, faces } of patches) for (const f of faces) {
            const [a, b, c] = f.map(k => points[k]);
            if (Math.min(...[a, b, c].map(p => Math.hypot(p[0] - at[0], p[1] - at[1], p[2] - at[2]))) > far && faces.length > 100) continue;
            const e = b.map((v, k) => v - a[k]), g = c.map((v, k) => v - a[k]), n = [e[1] * g[2] - e[2] * g[1], e[2] * g[0] - e[0] * g[2], e[0] * g[1] - e[1] * g[0]];
            out.push(a, b, c, packWay(n));
        }
        const v = new Float32Array(3 * out.length), w = new Uint32Array(v.buffer);
        for (let i = 0, to = 0; i < out.length; i += 4) for (let k = 0; k < 3; k++, to += 4) { v.set(out[i + k].map(x => x * SCALE), to); w[to + 3] = out[i + 3]; }
        return v;
    }
}
