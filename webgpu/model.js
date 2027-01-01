// Solids made from OBJ and STL files, which keep grains out. From src/mesh.cpp and metal/model.cpp.
// Also runs as a worker, see obstacle()
const MOST_FACES = 250000, MOST_VERTICES = 750000;
const check = (ok, reason) => { if (!ok) throw new Error(reason); };
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const dominant = n => { const m = Math.max(...n.map(Math.abs)); return n.map(v => Math.abs(v) === m ? v / m : 0); };

// ---------------------------------------------------------------- files
// Geometry only. Never follows references to materials, textures or other files
class Reader {
    points = []; faces = [];
    welded = new Map();                    // STL has no shared vertices. Some OBJ exporters also split seams
    point(...p) {
        check(p.every(v => Number.isFinite(v) && Math.abs(v) < 1e12), 'Invalid coordinates. Check the scale of the mesh.');
        p = p.map(Math.fround);
        const key = p.join();
        let id = this.welded.get(key);
        if (id === undefined) { this.welded.set(key, id = this.points.length); this.points.push(p); }
        return id;
    }
    triangle(a, b, c) {
        check(a !== b && b !== c && c !== a, 'A face has repeated vertices. Clean up the mesh and export again.');
        check(this.faces.length < MOST_FACES, 'Use a simpler mesh with at most 250,000 triangles.');
        this.faces.push([a, b, c]);
    }
    // Clips ears as seen along the largest part of the normal, so faces with notches don't fill them
    polygon(ids) {
        if (ids.length > 3 && ids[0] === ids.at(-1)) ids.pop();
        check(ids.length >= 3, 'A face needs at least three vertices.');
        const v = this.points;
        if (ids.length > 3) {
            let n = [0, 0, 0];
            for (let i = 1; i + 1 < ids.length; i++) n = cross(sub(v[ids[i]], v[ids[0]]), sub(v[ids[i + 1]], v[ids[0]])).map((a, k) => a + n[k]);
            check(n.some(a => a), 'A face has no area. Triangulate the mesh before exporting.');
            n = dominant(n);
            const side = (a, b, c) => dot(n, cross(sub(v[b], v[a]), sub(v[c], v[a])));
            while (ids.length > 3) {
                const ear = ids.findIndex((b, i) => {
                    const a = ids.at(i - 1), c = ids[(i + 1) % ids.length];
                    return side(a, b, c) > 0 && ids.every(p => p === a || p === b || p === c || side(a, b, p) < 0 || side(b, c, p) < 0 || side(c, a, p) < 0);
                });
                check(ear >= 0, 'Cannot triangulate this face. Export a triangulated OBJ.');
                this.triangle(ids.at(ear - 1), ids[ear], ids[(ear + 1) % ids.length]);
                ids.splice(ear, 1);
            }
        }
        this.triangle(...ids);
    }
    obj(text) {
        const ids = [];
        text.replace(/^\ufeff/, '').split('\n').forEach((line, row) => {
            const [tag, ...words] = line.split('#')[0].trim().split(/\s+/);
            try {
                if (tag === 'v') {
                    check(words.length >= 3, 'Invalid vertex.');
                    check(ids.length < MOST_VERTICES, 'Too many vertices. Simplify the mesh.');
                    ids.push(this.point(...words.slice(0, 3).map(Number)));
                } else if (tag === 'f') {
                    check(words.length < 512, 'Triangulate large faces before exporting.');
                    this.polygon(words.map(word => {
                        const id = Number(word.split('/')[0]), at = id > 0 ? id - 1 : ids.length + id;
                        check(Number.isInteger(id) && id, 'Invalid face index.');
                        check(at >= 0 && at < ids.length, 'Face references a missing vertex.');
                        return ids[at];
                    }));
                }
            } catch (e) { throw new Error(`OBJ line ${row + 1}. ${e.message}`); }
        });
    }
    stl(bytes) {                           // z is up in there
        const view = new DataView(bytes), count = bytes.byteLength >= 84 ? view.getUint32(80, true) : 0;
        if (bytes.byteLength === 84 + 50 * count) {        // the binary kind can start with "solid", too
            check(count <= MOST_FACES, 'Use a simpler STL with at most 250,000 triangles.');
            for (let i = 0; i < count; i++) this.triangle(...[0, 1, 2].map(j => {
                const [x, y, z] = [0, 4, 8].map(k => view.getFloat32(84 + 50 * i + 12 + 12 * j + k, true));
                return this.point(x, z, -y);
            }));
            return;
        }
        let face = null;
        for (const line of new TextDecoder().decode(bytes).split('\n')) {
            check(!line.includes('\0'), 'Damaged binary STL. Export the file again.');
            const [tag, ...words] = line.trim().split(/\s+/);
            if (tag === 'facet') { check(!face, 'Incomplete STL triangle.'); face = []; }
            else if (tag === 'vertex') {
                check(face && face.length < 3 && words.length >= 3, 'Invalid STL vertex.');
                const [x, y, z] = words.map(Number);
                face.push(this.point(x, z, -y));
            } else if (tag === 'endfacet') { check(face?.length === 3, 'Incomplete STL triangle.'); this.triangle(...face); face = null; }
        }
        check(!face, 'Incomplete STL triangle.');
    }
    finish() {
        check(this.faces.length, 'No faces found. Export a mesh with triangles or polygons.');
        const now = new Map(), points = [], edges = new Map();     // without stray vertices
        for (const f of this.faces) {
            f.forEach((id, k) => {
                if (!now.has(id)) { now.set(id, points.length); points.push(this.points[id]); }
                f[k] = now.get(id);
            });
            for (let k = 0; k < 3; k++) { const a = f[k], b = f[(k + 1) % 3], key = Math.min(a, b) * MOST_VERTICES + Math.max(a, b); edges.set(key, (edges.get(key) ?? 0) + 1); }
        }
        const [lo, hi] = ends(points), span = Math.max(...sub(hi, lo));
        check(span > 1e-12, 'This mesh is too small. Check its scale.');
        const v = points.map(p => p.map((a, k) => (a - (lo[k] + hi[k]) / 2) / span));
        let normal = [0, 0, 0];
        for (const [a, b, c] of this.faces) {
            const n = cross(sub(v[b], v[a]), sub(v[c], v[a]));
            check(dot(n, n) > 1e-24, 'A triangle has no area. Clean up the mesh and export again.');
            if (dot(n, n) > dot(normal, normal)) normal = n;
        }
        const origin = v[this.faces[0][0]], size = Math.sqrt(dot(normal, normal));
        return { points: v, faces: this.faces, closed: [...edges.values()].every(n => n === 2), flat: v.every(p => Math.abs(dot(sub(p, origin), normal)) < 1e-6 * size) };
    }
}
function ends(points) {
    const lo = [Infinity, Infinity, Infinity], hi = lo.map(v => -v);
    for (const p of points) for (let k = 0; k < 3; k++) { if (p[k] < lo[k]) lo[k] = p[k]; if (p[k] > hi[k]) hi[k] = p[k]; }
    return [lo, hi];
}
// points: y is up, centered, and the longest side is 1. closed: has an inside. flat: all in one plane
export function readMesh(name, bytes) {
    const kind = name.toLowerCase().split('.').pop(), reader = new Reader();
    check(kind === 'obj' || kind === 'stl', 'Choose a Wavefront OBJ or STL file.');
    check(bytes.byteLength && bytes.byteLength <= 64 << 20, 'Choose a mesh that is not empty and has up to 64 MB.');
    if (kind === 'obj') reader.obj(new TextDecoder().decode(bytes)); else reader.stl(bytes);
    return { name, ...reader.finish() };
}

// ---------------------------------------------------------------- distances
// The exact distance in a band around the faces. Where lines along x cross them tells the inside, whichever way the
// faces are wound. Open meshes have no inside: they are `wall` thick on both sides
function voxelize(v, faces, h, r, closed, wall) {
    const [lo, hi] = ends(v), pad = 3 * r + 2 * h, band = Math.ceil(pad / h), origin = lo.map(a => a - pad);
    const [nx, ny, nz] = lo.map((a, k) => Math.ceil((hi[k] - a + 2 * pad) / h) + 1);
    check(nx * ny * nz <= 1 << 26, 'This model is too large.');
    const distance = new Float32Array(nx * ny * nz).fill(pad), rows = new Map();
    const reach = (a, b, c, k, n) => [Math.max(0, Math.trunc((Math.min(a[k], b[k], c[k]) - origin[k]) / h) - band), Math.min(n - 1, Math.trunc((Math.max(a[k], b[k], c[k]) - origin[k]) / h) + band)];
    for (const f of faces) {
        const a = v[f[0]], b = v[f[1]], c = v[f[2]], ab = sub(b, a), bc = sub(c, b), ca = sub(a, c);
        let [nX, nY, nZ] = cross(ab, sub(c, a));
        const size = Math.hypot(nX, nY, nZ);
        nX /= size; nY /= size; nZ /= size;
        // Of each edge: where it starts, its way, one over its length squared, and the way out of the face
        const edges = [[a, ab], [b, bc], [c, ca]].map(([p, e]) => [...p, ...e, 1 / dot(e, e), ...cross(e, [nX, nY, nZ])]);
        const [x0, x1] = reach(a, b, c, 0, nx), [y0, y1] = reach(a, b, c, 1, ny), [z0, z1] = reach(a, b, c, 2, nz);
        const u = b[1] - a[1], w = b[2] - a[2], s = c[1] - a[1], t = c[2] - a[2], det = u * t - w * s;
        for (let z = z0; z <= z1; z++) for (let y = y0; y <= y1; y++) {
            const qy = origin[1] + h * y, qz = origin[2] + h * z, row = (z * ny + y) * nx;
            if (closed && Math.abs(det) > 1e-16) {
                // A tiny bit off, so that the line doesn't run through an edge between two faces
                const py = qy - a[1] + h * .000103, pz = qz - a[2] + h * .000237, k = (py * t - pz * s) / det, l = (u * pz - w * py) / det;
                if (k >= 0 && l >= 0 && k + l <= 1) {
                    if (!rows.has(row)) rows.set(row, []);
                    rows.get(row).push(a[0] + k * (b[0] - a[0]) + l * (c[0] - a[0]));
                }
            }
            for (let x = x0; x <= x1; x++) {
                const qx = origin[0] + x * h, off = Math.abs(nX * (qx - a[0]) + nY * (qy - a[1]) + nZ * (qz - a[2])), had = distance[row + x];
                if (off >= had) continue;
                let above = true, best = Infinity;
                for (const [ax, ay, az, ex, ey, ez, per, ox, oy, oz] of edges) {
                    const dx = qx - ax, dy = qy - ay, dz = qz - az;
                    if (dx * ox + dy * oy + dz * oz > 0) above = false;
                    const k = Math.min(Math.max((dx * ex + dy * ey + dz * ez) * per, 0), 1), gx = dx - k * ex, gy = dy - k * ey, gz = dz - k * ez;
                    best = Math.min(best, gx * gx + gy * gy + gz * gz);
                }
                const d = above ? off : Math.sqrt(best);
                if (d < had) distance[row + x] = d;
            }
        }
    }
    if (!closed) for (let i = 0; i < distance.length; i++) distance[i] -= wall;
    for (const [row, hits] of rows) {
        hits.sort((a, b) => a - b);
        for (let x = 0, k = 0; x < nx; x++) {
            while (k < hits.length && hits[k] < origin[0] + x * h) k++;
            if (k & 1) distance[row + x] *= -1;
        }
    }
    return { origin, nx, ny, nz, voxel: h, distance };
}
export function packWay(n) {                      // octahedral, as in skin.wgsl
    const size = Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]) || 1;
    let x = n[0] / size, z = n[2] / size;
    if (n[1] < 0) [x, z] = [(1 - Math.abs(z)) * (x >= 0 ? 1 : -1), (1 - Math.abs(x)) * (z >= 0 ? 1 : -1)];
    const q = a => Math.round(Math.min(Math.max(a, -1), 1) * 32767) & 0xffff;
    return (q(x) | q(z) << 16) >>> 0;
}
// Three corners for each face, with their normals in the fourth word. Smooth across edges that bend by less than 35 degrees
function shade(v, faces) {
    const around = Array.from(v, () => []), out = new Float32Array(12 * faces.length), words = new Uint32Array(out.buffer);
    const flat = faces.map((f, i) => {
        const n = cross(sub(v[f[1]], v[f[0]]), sub(v[f[2]], v[f[0]])), size = Math.hypot(...n);
        f.forEach((at, k) => {
            const a = sub(v[f[(k + 1) % 3]], v[at]), b = sub(v[f[(k + 2) % 3]], v[at]);
            around[at].push([i, Math.atan2(Math.hypot(...cross(a, b)), dot(a, b))]);
        });
        return n.map(a => a / size);
    });
    faces.forEach((f, i) => f.forEach((at, k) => {
        const sum = [0, 0, 0];
        for (const [j, angle] of around[at]) if (dot(flat[i], flat[j]) > 0.819) for (let e = 0; e < 3; e++) sum[e] += flat[j][e] * angle;
        out.set(v[at], 12 * i + 4 * k);
        words[12 * i + 4 * k + 3] = packWay(dot(sum, sum) > 0 ? sum : flat[i]);
    }));
    return out;
}

export const SMALLEST = 0.4, LARGEST = 2.5;
export const upright = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
export const tipped = axis => axis.map(([x, y, z]) => [x, -z, y]);         // onto its front, a quarter turn
export const turned = axis => axis.map(([x, y, z]) => [z, y, -x]);         // around the vertical axis, likewise
// mesh: from readMesh(). size: of its longest side, in meters. axis: the way it stands. radius: of the largest grain.
// Returns what the solver needs (shape), what to draw (corners), and the half of its box
export function build({ mesh, size = 1.6, axis = upright }, radius) {
    const v = mesh.points.map(p => [0, 1, 2].map(k => (axis[0][k] * p[0] + axis[1][k] * p[1] + axis[2][k] * p[2]) * size)), [lo, hi] = ends(v), half = lo.map((a, k) => (hi[k] - a) / 2);
    // The ones that are too small for an area in these units don't hold anything
    const faces = mesh.faces.filter(([a, b, c]) => Math.hypot(...cross(sub(v[b], v[a]), sub(v[c], v[a]))) > 1e-14);
    check(faces.length, 'This mesh has no faces of any size.');
    const shape = { friction: 0.55, bound: v.reduce((m, p) => Math.max(m, Math.hypot(...p)), 0) + 3 * radius, start: { center: [0, half[1], 0], rotation: [0, 0, 0, 1] } };
    if (mesh.flat && faces.length <= 1024) {
        let most = 0;
        for (const [a, b, c] of faces) {
            const n = cross(sub(v[b], v[a]), sub(v[c], v[a])), size = Math.hypot(...n);
            if (size > most) { most = size; shape.normal = n.map(a => a / size); }
        }
        Object.assign(shape, { origin: v[faces[0][0]], nx: 0, ny: 0, nz: 0, voxel: 1, distance: new Float32Array(0), vertices: v, faces });
    } else Object.assign(shape, voxelize(v, faces, radius, radius, mesh.closed, 0.5 * radius));
    return { mesh, size, axis, shape, corners: shade(v, faces), half };
}

// ---------------------------------------------------------------- questions about a model in its place
export function turnedBy([x, y, z, w], v, back) {
    const t = cross([x, y, z], v).map(a => 2 * a), u = cross([x, y, z], t);
    return v.map((a, k) => a + t[k] * (back ? -w : w) + u[k]);
}
// To its surface, negative inside. Large if it's far away
export function distanceTo({ shape: g }, at, p) {
    if (!g.distance.length) return 1e6;
    const u = turnedBy(at.rotation, sub(p, at.center), true).map((a, k) => (a - g.origin[k]) / g.voxel), [x, y, z] = u.map(Math.floor);
    if (!(x >= 0 && y >= 0 && z >= 0 && x < g.nx - 1 && y < g.ny - 1 && z < g.nz - 1)) return 1e6;
    const [a, b, c] = [u[0] - x, u[1] - y, u[2] - z];
    let d = 0;
    for (let k = 0; k < 8; k++) d += (k & 1 ? a : 1 - a) * (k & 2 ? b : 1 - b) * (k & 4 ? c : 1 - c) * g.distance[((z + (k >> 2)) * g.ny + y + (k >> 1 & 1)) * g.nx + x + (k & 1)];
    return d;
}
// How far a ray goes until it hits a model, or `far`
export function hitModel({ corners: v }, at, from, dir, far) {
    const [ox, oy, oz] = turnedBy(at.rotation, sub(from, at.center), true), [dx, dy, dz] = turnedBy(at.rotation, dir, true);
    for (let i = 0; i < v.length; i += 12) {
        const ax = v[i], ay = v[i + 1], az = v[i + 2], ex = v[i + 4] - ax, ey = v[i + 5] - ay, ez = v[i + 6] - az, fx = v[i + 8] - ax, fy = v[i + 9] - ay, fz = v[i + 10] - az;
        const px = dy * fz - dz * fy, py = dz * fx - dx * fz, pz = dx * fy - dy * fx, det = ex * px + ey * py + ez * pz;
        if (Math.abs(det) < 1e-14) continue;
        const sx = ox - ax, sy = oy - ay, sz = oz - az, qx = sy * ez - sz * ey, qy = sz * ex - sx * ez, qz = sx * ey - sy * ex;
        const u = (sx * px + sy * py + sz * pz) / det, w = (dx * qx + dy * qy + dz * qz) / det, t = (fx * qx + fy * qy + fz * qz) / det;
        if (u >= 0 && w >= 0 && u + w <= 1 && t > 0 && t < far) far = t;
    }
    return far;
}

// ---------------------------------------------------------------- in the background
let worker, asked = 0;
const waiting = new Map();
// from: { name, bytes } of a file, or { mesh, size, axis }. Resolves to what build() returns, and leaves the page alive meanwhile
export function obstacle(from, radius) {
    if (!worker) {
        worker = new Worker(new URL('model.js?worker', import.meta.url), { type: 'module' });
        worker.onmessage = ({ data: { id, made, error } }) => {
            const { resolve, reject } = waiting.get(id);
            waiting.delete(id);
            if (error) reject(new Error(error)); else resolve(made);
        };
        worker.onerror = e => { for (const { reject } of waiting.values()) reject(new Error(e.message || 'The model could not be read.')); waiting.clear(); worker = null; };
    }
    return new Promise((resolve, reject) => { waiting.set(++asked, { resolve, reject }); worker.postMessage({ id: asked, from, radius }); });
}
if (import.meta.url.endsWith('?worker')) self.onmessage = ({ data: { id, from, radius } }) => {
    try {
        const made = build(from.bytes ? { ...from, mesh: readMesh(from.name, from.bytes) } : from, radius);
        self.postMessage({ id, made }, [made.shape.distance.buffer, made.corners.buffer]);
    } catch (e) { self.postMessage({ id, error: e.message }); }
};
