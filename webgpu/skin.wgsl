// Smooth surfaces around solids, in place of their grains. From metal/skin.metal, which has it from src/solids.cuh and src/lattice.cuh.
//
// Every grain of a solid fills one cell of the grid it started in. A face between two cells opens up as soon as no
// links hold them together there. Corners of the grid belong to up to eight cells. The ones that still hold together
// share a vertex there, and each other part of them gets its own. So the skin is closed, however the solid breaks.
// LINK and LINKS_OF come from skin.js
@group(0) @binding(1) var<storage, read_write> X: array<vec4u>;           // those of the solver
@group(0) @binding(2) var<storage, read_write> W: array<u32>;
@group(0) @binding(3) var<storage, read_write> L: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> S: array<u32>;
@group(0) @binding(5) var<storage, read_write> N: array<atomic<u32>>;     // links of each cell, and sums of normals
@group(0) @binding(6) var<storage, read_write> V: array<vec4u>;           // places, cells and vertices, as bits
struct Lattice {                           // the grid that the grains of a solid started in
    first: u32, sy: u32, sz: u32,          // its cells, which have a border of empty ones around them, and from one to the next along y and z
    nx: u32, ny: u32, nz: u32,
    pitch: f32, pattern: f32, thick: f32,  // size of a cell, of one in units of the pattern, and its height in cells
    color: u32, paint: u32, painted: u32,  // rgb8 and the look, plus 128 for flat faces. Proportions of a solid block, or whether each cell has its own
    axis: array<vec4f, 3>,                 // the way it lies at the start
}
@group(0) @binding(7) var<uniform> G: array<Lattice, 64>;

const NONE = 0xffffffffu;
// Links go to 18 neighbors. These are the first nine, the other nine are the way back
const STEP = array<vec3i, 9>(vec3i(1,0,0), vec3i(0,1,0), vec3i(0,0,1), vec3i(1,1,0), vec3i(1,-1,0), vec3i(1,0,1), vec3i(1,0,-1), vec3i(0,1,1), vec3i(0,1,-1));

fn latticeOf(cell: u32) -> u32 {
    var lo = 0u;
    var hi = A.solids;
    while (hi - lo > 1u) {
        let mid = (lo + hi) / 2u;
        if (G[mid].first <= cell) { lo = mid; } else { hi = mid; }
    }
    return lo;
}
fn along(s: u32, axis: u32) -> u32 { return select(select(G[s].sz, G[s].sy, axis == 1u), 1u, axis == 0u); }
// The eight cells around a corner, or the eight corners of a cell: one bit for each axis
fn slotOf(s: u32, i: u32) -> u32 { return (i & 1u) + ((i >> 1u) & 1u) * G[s].sy + (i >> 2u) * G[s].sz; }
fn isCorner(s: u32, q: u32) -> bool {
    let r = q - G[s].first;
    let layer = r % G[s].sy;
    return r / G[s].sy <= G[s].ny && layer / G[s].sz <= G[s].nz && layer % G[s].sz <= G[s].nx;
}

@compute @workgroup_size(64) fn skinClear(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    S[A.place + id.x] = NONE;
    atomicStore(&N[A.joined + id.x], 0u);
}
// Where the grain of each cell is now, and which links its cell still has
@compute @workgroup_size(64) fn skinWhere(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    let who = W[A.identity + id.x];
    if (who >= A.numbered) { return; }
    let c = S[A.cellOf + who];
    if (c != NONE) { S[A.place + c] = id.x; }
}
@compute @workgroup_size(64) fn skinJoin(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    let l = L[id.x];
    if (bitcast<f32>(l.z) <= 0.0) { return; }
    let who = W[A.identity + l.x];
    let to = W[A.identity + l.y];
    if (who >= A.numbered || to >= A.numbered) { return; }
    let x = S[A.cellOf + who];
    let y = S[A.cellOf + to];
    if (x == NONE || y == NONE) { return; }
    let s = latticeOf(x);
    let d = i32(y - x);
    for (var k = 0u; k < 9u; k++) {
        let step = STEP[k].x + STEP[k].y * i32(G[s].sy) + STEP[k].z * i32(G[s].sz);
        if (d != step && d != -step) { continue; }
        atomicOr(&N[A.joined + x], 1u << select(9u + k, k, d == step));
        atomicOr(&N[A.joined + y], 1u << select(k, 9u + k, d == step));
        return;
    }
}

// Which of the cells around a corner hold together, directly or through others. Three bits for each cell tell its
// part. The corner is the one between the cell with its index and the next ones
fn partOf(parts: u32, slot: u32) -> u32 { return (parts >> (3u * slot)) & 7u; }
fn separate(all: u32, beside: array<u32, 8>) -> u32 {
    var near = beside;
    var there = all;
    var parts = 0u;
    for (var part = 0u; there != 0u; part++) {
        var group = there & (0u - there);
        for (var before = 0u; before != group;) {
            before = group;
            for (var i = 0u; i < 8u; i++) { if (((before >> i) & 1u) != 0u) { group |= near[i]; } }
        }
        for (var i = 0u; i < 8u; i++) { if (((group >> i) & 1u) != 0u) { parts |= part << (3u * i); } }
        there &= ~group;
    }
    return parts;
}
@compute @workgroup_size(64) fn skinParts(@builtin(global_invocation_id) id: vec3u) {
    let q = id.x;
    if (q >= A.count) { return; }
    S[A.parts + q] = 0u;
    let s = latticeOf(q);
    if (!isCorner(s, q)) { return; }
    var there = 0u;
    var beside: array<u32, 8>;
    var whole = true;
    for (var i = 0u; i < 8u; i++) {
        let c = q + slotOf(s, i);
        if (S[A.place + c] == NONE) { whole = false; continue; }
        there |= 1u << i;
        let links = atomicLoad(&N[A.joined + c]);
        whole = whole && (links & LINKS_OF[i]) == LINKS_OF[i];
        for (var j = 0u; j < 8u; j++) {
            let k = LINK[8u * i + j];
            if (k >= 0 && ((links >> u32(k)) & 1u) != 0u) { beside[i] |= 1u << j; }
        }
    }
    if (!whole) { S[A.parts + q] = separate(there, beside); }
}
// Two cells that hold together at one corner of the face between them do so at all four. Otherwise stretched solids
// would get pits along their edges, where few others are around to connect them
fn faceSlot(k: u32, e: u32) -> u32 { return ((k & 1u) << ((e + 1u) % 3u)) | ((k >> 1u) << ((e + 2u) % 3u)); }
@compute @workgroup_size(64) fn skinHeld(@builtin(global_invocation_id) id: vec3u) {
    let c = id.x;
    if (c >= A.count) { return; }
    var held = 0u;
    if (S[A.place + c] != NONE) {
        let s = latticeOf(c);
        for (var e = 0u; e < 3u; e++) {
            if (S[A.place + c + along(s, e)] == NONE) { continue; }
            for (var k = 0u; k < 4u; k++) {
                let slot = faceSlot(k, e);
                let p = S[A.parts + c - slotOf(s, slot)];
                if (partOf(p, slot) == partOf(p, slot | (1u << e))) { held |= 1u << e; break; }
            }
        }
    }
    S[A.open + c] = held;
}
@compute @workgroup_size(64) fn skinMerge(@builtin(global_invocation_id) id: vec3u) {
    let q = id.x;
    if (q >= A.count) { return; }
    let parts = S[A.parts + q];
    if (parts == 0u) { return; }
    let s = latticeOf(q);
    var there = 0u;
    var beside: array<u32, 8>;
    for (var i = 0u; i < 8u; i++) { if (S[A.place + q + slotOf(s, i)] != NONE) { there |= 1u << i; } }
    for (var i = 0u; i < 8u; i++) {
        if (((there >> i) & 1u) == 0u) { continue; }
        for (var j = 0u; j < 8u; j++) { if (((there >> j) & 1u) != 0u && partOf(parts, i) == partOf(parts, j)) { beside[i] |= 1u << j; } }
        let faces = S[A.open + q + slotOf(s, i)];
        for (var e = 0u; e < 3u; e++) {
            if (((i >> e) & 1u) == 0u && ((faces >> e) & 1u) != 0u) {
                let o = i | (1u << e);
                beside[i] |= 1u << o;
                beside[o] |= 1u << i;
            }
        }
    }
    S[A.parts + q] = separate(there, beside);
}
// Which of the faces of a cell toward the next one along x, y and z are open
@compute @workgroup_size(64) fn skinOpen(@builtin(global_invocation_id) id: vec3u) {
    let c = id.x;
    if (c >= A.count) { return; }
    S[A.firstQuad + c] = 0u;
    if (c == A.cells) { return; }
    S[A.open + c] = 0u;
    let s = latticeOf(c);
    if ((c - G[s].first) / G[s].sy > G[s].ny) { return; }
    let here = S[A.place + c] != NONE;
    var faces = 0u;
    var quads = 0u;
    for (var e = 0u; e < 3u; e++) {
        let next = S[A.place + c + along(s, e)] != NONE;
        if (!here && !next) { continue; }
        var closed = here && next;
        for (var k = 0u; k < 4u && closed; k++) {
            let slot = faceSlot(k, e);
            let p = S[A.parts + c - slotOf(s, slot)];
            closed = partOf(p, slot) == partOf(p, slot | (1u << e));
        }
        if (closed) { continue; }
        faces |= 1u << e;
        quads += u32(here) + u32(next);
    }
    S[A.open + c] = faces;
    S[A.firstQuad + c] = quads;
}
// A part of a corner gets a vertex if one of its faces is open. The high byte tells which ones do
@compute @workgroup_size(64) fn skinCorners(@builtin(global_invocation_id) id: vec3u) {
    let q = id.x;
    if (q >= A.count) { return; }
    S[A.firstVertex + q] = 0u;
    if (q == A.cells) { return; }
    let s = latticeOf(q);
    if (!isCorner(s, q)) { return; }
    var used = 0u;
    let parts = S[A.parts + q];
    for (var i = 0u; i < 8u; i++) {
        let c = q + slotOf(s, i);
        let faces = S[A.open + c];
        for (var e = 0u; e < 3u; e++) {
            if (((i >> e) & 1u) != 0u || ((faces >> e) & 1u) == 0u) { continue; }
            if (S[A.place + c] != NONE) { used |= 1u << partOf(parts, i); }
            if (S[A.place + c + along(s, e)] != NONE) { used |= 1u << partOf(parts, i | (1u << e)); }
        }
    }
    S[A.parts + q] = parts | (used << 24u);
    S[A.firstVertex + q] = countOneBits(used);
}
@compute @workgroup_size(64) fn skinNear(@builtin(global_invocation_id) id: vec3u) {
    let c = id.x;
    if (c >= A.count) { return; }
    S[A.outer + c] = 0u;
    if (c == A.cells || S[A.place + c] == NONE) { return; }
    let s = latticeOf(c);
    for (var i = 0u; i < 8u; i++) {
        let p = S[A.parts + c - slotOf(s, i)];
        if (((p >> (24u + partOf(p, i))) & 1u) != 0u) { S[A.outer + c] = 1u; return; }
    }
}
// After the sums: how much there is to do and to draw. Counts of vertices, smoothed ones and quads, groups for each of
// them and for flesh, then what drawIndirect() takes
@compute @workgroup_size(1) fn skinCounts() {
    var nv = S[A.firstVertex + A.cells];
    var nq = S[A.firstQuad + A.cells];
    if (nv > A.maxVertices || nq > A.maxQuads) { nv = 0u; nq = 0u; }
    let ns = min(S[A.firstVertex + A.smoothCells], nv);
    let many = vec4u(nv, ns, nq, min(S[A.firstVertex + A.fleshCells], nv));
    for (var k = 0u; k < 4u; k++) {
        S[A.counts + k] = many[k];
        S[A.counts + 4u + 3u * k] = (many[k] + 63u) / 64u;
        S[A.counts + 5u + 3u * k] = 1u;
        S[A.counts + 6u + 3u * k] = 1u;
    }
    S[A.counts + 16u] = 6u * nq;
    S[A.counts + 17u] = 1u;
    S[A.counts + 18u] = 0u;
    S[A.counts + 19u] = 0u;
}

fn bits3(v: vec3f) -> vec4u { return vec4u(bitcast<vec3u>(v), 0u); }
fn read3(i: u32) -> vec3f { return bitcast<vec3f>(V[i].xyz); }
fn placeOf(i: u32) -> vec3f { return bitcast<vec3f>(X[A.pos + i].xyz); }
// How the solid around a grain is turned and stretched, from the neighbors it still holds on to. Six numbers of three
// for each cell: its center now, the way to the next cell along each axis, and where x and y point
@compute @workgroup_size(64) fn skinDeform(@builtin(global_invocation_id) id: vec3u) {
    let c = id.x;
    if (c >= A.count || S[A.outer + c + 1u] == S[A.outer + c]) { return; }
    let s = latticeOf(c);
    let x = placeOf(S[A.place + c]);
    var m: array<vec3f, 3>;
    var b: array<vec3f, 3>;
    for (var left = atomicLoad(&N[A.joined + c]); left != 0u; left &= left - 1u) {
        let k = countTrailingZeros(left);
        let d = STEP[k % 9u] * select(-1, 1, k < 9u);
        let n = S[A.place + u32(i32(c) + d.x + d.y * i32(G[s].sy) + d.z * i32(G[s].sz))];
        if (n == NONE) { continue; }
        let to = placeOf(n) - x;
        let g = vec3f(d);
        for (var i = 0u; i < 3u; i++) {
            m[i] += to * g[i];
            b[i] += g * g[i];
        }
    }
    // The turn that fits best. Few neighbors can leave it open, then it's the smallest one
    var r = array<vec3f, 3>(G[s].axis[0].xyz, G[s].axis[1].xyz, G[s].axis[2].xyz);
    for (var step = 0; step < 12; step++) {
        let v = cross(r[0], m[0]) + cross(r[1], m[1]) + cross(r[2], m[2]);
        let t = dot(r[0], m[0]) + dot(r[1], m[1]) + dot(r[2], m[2]);
        let l = length(v);
        if (l <= 1e-4 * abs(t) && t >= 0.0) { break; }
        var axis = vec3f(0.0, 1.0, 0.0);
        var angle = 3.14159265;
        if (l > 1e-9) { axis = v / l; angle = atan2(l, t); }
        let cs = cos(angle);
        let sn = sin(angle);
        for (var i = 0; i < 3; i++) { r[i] = r[i] * cs + cross(axis, r[i]) * sn + axis * (dot(axis, r[i]) * (1.0 - cs)); }
    }
    // The stretch along the directions that have neighbors, and none along the others
    const firm = 0.4;
    for (var i = 0; i < 3; i++) { m[i] += r[i] * (firm * G[s].pitch); b[i][i] += firm; }
    let c00 = b[1][1] * b[2][2] - b[1][2] * b[1][2];
    let c01 = b[0][2] * b[1][2] - b[0][1] * b[2][2];
    let c02 = b[0][1] * b[1][2] - b[0][2] * b[1][1];
    let c11 = b[0][0] * b[2][2] - b[0][2] * b[0][2];
    let c12 = b[0][1] * b[0][2] - b[0][0] * b[1][2];
    let c22 = b[0][0] * b[1][1] - b[0][1] * b[0][1];
    let inv = 1.0 / (b[0][0] * c00 + b[0][1] * c01 + b[0][2] * c02);
    let o = A.cell + 6u * S[A.outer + c];
    V[o] = bits3(x);
    V[o + 1u] = bits3((m[0] * c00 + m[1] * c01 + m[2] * c02) * inv);
    V[o + 2u] = bits3((m[0] * c01 + m[1] * c11 + m[2] * c12) * inv);
    V[o + 3u] = bits3((m[0] * c02 + m[1] * c12 + m[2] * c22) * inv);
    V[o + 4u] = bits3(r[0]);
    V[o + 5u] = bits3(r[1]);
}

fn packWay(way: vec3f) -> u32 {            // octahedral, of any length but zero
    let n = way / (abs(way.x) + abs(way.y) + abs(way.z));
    if (n.y >= 0.0) { return pack2x16snorm(n.xz); }
    return pack2x16snorm((1.0 - abs(n.zx)) * select(vec2f(-1.0), vec2f(1.0), n.xz >= vec2f(0.0)));
}
fn vertexOf(parts: u32, first: u32, slot: u32) -> u32 { return first + countOneBits((parts >> 24u) & ((1u << partOf(parts, slot)) - 1u)); }
// The vertices of each corner. `beside` are the ones they have an edge to, along -x, +x, -y, +y, -z and +z
@compute @workgroup_size(64) fn skinPlace(@builtin(global_invocation_id) id: vec3u) {
    let q = id.x;
    if (q >= A.count) { return; }
    var v = S[A.firstVertex + q];
    let end = S[A.firstVertex + q + 1u];
    if (end == v || end > A.maxVertices) { return; }
    let s = latticeOf(q);
    let r = q - G[s].first;
    let layer = r % G[s].sy;
    let parts = S[A.parts + q];
    var off = vec3f(0.0);
    if (A.shifted != 0u) { off = read3(A.shift + q); }
    let rest = (vec3f(vec3u(layer % G[s].sz, r / G[s].sy, layer / G[s].sz)) - 0.5 * vec3f(vec3u(G[s].nx, G[s].ny, G[s].nz)) + off) * G[s].pattern;
    let smoothed = q < A.smoothCells;
    for (var left = parts >> 24u; left != 0u; left &= left - 1u) {
        let part = countTrailingZeros(left);
        var sum = vec3f(0.0);
        var turnedX = vec3f(0.0);
        var turnedY = vec3f(0.0);
        var shades = vec3f(0.0);
        var count = 0.0;
        var faces = 0.0;
        var cracks = 0.0;
        var to = array<u32, 6>(NONE, NONE, NONE, NONE, NONE, NONE);
        for (var i = 0u; i < 8u; i++) {
            let c = q + slotOf(s, i);
            if (S[A.place + c] == NONE || partOf(parts, i) != part) { continue; }
            let g = A.cell + 6u * S[A.outer + c];
            let half = select(vec3f(0.5), vec3f(-0.5), (vec3u(i) & vec3u(1u, 2u, 4u)) != vec3u(0u));
            let at = off + half;
            sum += read3(g) + read3(g + 1u) * at.x + read3(g + 2u) * (at.y * G[s].thick) + read3(g + 3u) * at.z;
            turnedX += read3(g + 4u);
            turnedY += read3(g + 5u);
            count += 1.0;
            if (G[s].painted != 0u) { shades += vec3f((vec3u(S[A.paint + c]) >> vec3u(0u, 8u, 16u)) & vec3u(255u)); }
            for (var e = 0u; e < 3u; e++) {
                let side = (i >> e) & 1u;
                if (((S[A.open + c - side * along(s, e)] >> e) & 1u) == 0u) { continue; }
                faces += 1.0;
                cracks += f32(S[A.place + q + slotOf(s, i ^ (1u << e))] != NONE);
                // This face has an edge along each of the other two axes
                for (var o = 0u; o < 3u && smoothed; o++) {
                    if (o == e) { continue; }
                    let up = (i >> o) & 1u;
                    let k = 2u * o + up;
                    if (to[k] != NONE) { continue; }
                    let n = select(q - along(s, o), q + along(s, o), up != 0u);
                    to[k] = vertexOf(S[A.parts + n], S[A.firstVertex + n], i ^ (1u << o));
                }
            }
        }
        V[A.at + v] = bits3(sum / count);
        if (smoothed) { for (var k = 0u; k < 6u; k++) { S[A.beside + 6u * v + k] = to[k]; } }
        for (var k = 0u; k < 3u; k++) { atomicStore(&N[A.slope + 3u * v + k], 0u); }
        let shade = vec3u(shades / count + 0.5);
        let paint = select(G[s].paint, shade.x | (shade.y << 8u) | (shade.z << 16u), G[s].painted != 0u) | (u32(255.0 * cracks / max(faces, 1.0) + 0.5) << 24u);
        let o = A.vertices + 3u * v;       // the normal goes into the first place later. `rest` counts in sizes of the solid
        V[o] = vec4u(0u, G[s].color, paint, bitcast<u32>(G[s].pattern / G[s].pitch));
        V[o + 1u] = bits3(rest);
        V[o + 2u] = vec4u(packWay(select(turnedX, G[s].axis[0].xyz, all(turnedX == vec3f(0.0)))), packWay(select(turnedY, G[s].axis[1].xyz, all(turnedY == vec3f(0.0)))), 0u, 0u);
        v++;
    }
}
@compute @workgroup_size(64) fn skinQuads(@builtin(global_invocation_id) id: vec3u) {
    let c = id.x;
    if (c >= A.count) { return; }
    let first = S[A.firstQuad + c];
    let end = S[A.firstQuad + c + 1u];
    if (end == first || end > A.maxQuads) { return; }
    let s = latticeOf(c);
    var to = A.quad + 4u * first;
    for (var e = 0u; e < 3u; e++) {
        if (((S[A.open + c] >> e) & 1u) == 0u) { continue; }
        let u = (e + 1u) % 3u;
        let w = (e + 2u) % 3u;
        for (var side = 0u; side < 2u; side++) {
            if (S[A.place + c + side * along(s, e)] == NONE) { continue; }
            for (var k = 0u; k < 4u; k++) {  // counterclockwise from outside
                let turn = select(k, 3u - k, side != 0u);
                let slot = (select(1u, 0u, turn == 1u || turn == 2u) << u) | (select(1u, 0u, turn >= 2u) << w);
                let q = c - slotOf(s, slot);
                S[to + k] = vertexOf(S[A.parts + q], S[A.firstVertex + q], slot | (side << e));
            }
            to += 4u;
        }
    }
}
// Moves every vertex toward the middle of the ones around it, or away from it
@compute @workgroup_size(64) fn skinSmooth(@builtin(global_invocation_id) id: vec3u) {
    let v = id.x;
    if (v >= S[A.counts + 1u]) { return; }
    let x = read3(A.readAt + v);
    var sum = vec3f(0.0);
    var count = 0.0;
    for (var k = 0u; k < 6u; k++) {
        let o = S[A.beside + 6u * v + k];
        if (o != NONE) { sum += read3(A.readAt + o) - x; count += 1.0; }
    }
    V[A.writeAt + v] = bits3(x + sum * (A.part / max(count, 1.0)));
}
// Normals with the weights of Max (1999), which are exact wherever the skin is part of a ball. Whole numbers can be
// added in any order, so equal grains always give equal normals. The shorter diagonal is always from the first corner to the third
@compute @workgroup_size(64) fn skinFaces(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= S[A.counts + 2u]) { return; }
    var v: array<u32, 4>;
    var p: array<vec3f, 4>;
    var side: array<vec3f, 4>;             // from each corner to the next one
    var across: array<f32, 4>;
    for (var k = 0u; k < 4u; k++) { v[k] = S[A.quad + 4u * i + k]; p[k] = read3(A.at + v[k]); }
    for (var k = 0u; k < 4u; k++) {
        side[k] = (p[(k + 1u) & 3u] - p[k]) * A.scale;
        across[k] = dot(side[k], side[k]) + 0.15;      // tiny faces point anywhere
    }
    for (var k = 0u; k < 4u; k++) {
        let before = (k + 3u) & 3u;
        let up = cross(side[before], side[k]) * (65536.0 / (across[before] * across[k]));
        let more = vec3i(clamp(up, vec3f(-1e8), vec3f(1e8)));
        for (var j = 0u; j < 3u; j++) { atomicAdd(&N[A.slope + 3u * v[k] + j], bitcast<u32>(more[j])); }
    }
    let x = p[2] - p[0];
    let y = p[3] - p[1];
    if (dot(x, x) <= dot(y, y)) { return; }
    for (var k = 0u; k < 4u; k++) { S[A.quad + 4u * i + k] = v[(k + 1u) & 3u]; }
}
@compute @workgroup_size(64) fn skinFinish(@builtin(global_invocation_id) id: vec3u) {
    let v = id.x;
    if (v >= S[A.counts]) { return; }
    var n: vec3f;
    for (var k = 0u; k < 3u; k++) { n[k] = f32(bitcast<i32>(atomicLoad(&N[A.slope + 3u * v + k]))); }
    if (all(n == vec3f(0.0))) { n.y = 1.0; }
    V[A.vertices + 3u * v].x = packWay(n);
}
