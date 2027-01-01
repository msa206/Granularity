// A smooth surface around grains, wherever they are. Ported from metal/fluid.metal.
//
// Every grain adds its volume to a grid, which is then blurred. That gives the part of space that is filled, and the
// surface runs where it drops below a fixed share of packed grains. The grid only exists in blocks close to grains, so
// it doesn't matter how far they spread. Groups have at most 256 threads here, so each takes care of two samples of a block
@group(0) @binding(1) var<storage, read_write> X: array<vec4u>;         // of the solver
@group(0) @binding(2) var<storage, read_write> S: array<u32>;
@group(0) @binding(3) var<storage, read_write> N: array<atomic<u32>>;   // the table of blocks, found, crowded, and the samples of `volumes`
@group(0) @binding(4) var<storage, read_write> V: array<vec4u>;
const NONE = 0xffffffffu;
const FIXED = 1048576.0;                   // volumes are added as whole numbers, in any order
const LEVEL = 0.4 * 0.6;                   // the surface runs where this much is filled: 0.4 of what settled grains fill
const BLOCK = 512u;                        // samples of a block, 8 in each direction
// Of a block: cells with a vertex, samples with a face to the next one along x, y and z, and the vertices before each word
const MARKS = 80u;
// In S at A.counts, as in fluid.js
const BLOCKS = 0u;
const WANT_VERTICES = 1u;
const WANT_QUADS = 2u;
const VERTICES = 3u;
const QUADS = 4u;

fn keyOf(b: vec3i) -> u32 { return u32(b.x + 1024) | (u32(b.z + 1024) << 11u) | (u32(b.y + 512) << 22u); }
fn blockOf(key: u32) -> vec3i { return vec3i(i32(key & 2047u) - 1024, i32(key >> 22u) - 512, i32((key >> 11u) & 2047u) - 1024); }
fn hashOf(key: u32) -> u32 {
    var k = key;
    k ^= k >> 16u; k *= 0x85ebca6bu;
    k ^= k >> 13u; k *= 0xc2b2ae35u;
    return k ^ (k >> 16u);
}
fn findBlock(b: vec3i) -> u32 {
    let key = keyOf(b);
    let first = hashOf(key);
    for (var tries = 0u; tries < 256u; tries++) {
        let s = (first + tries) & (A.slots - 1u);
        let k = atomicLoad(&N[A.keys + s]);
        if (k == key) { return S[A.blocks + s]; }
        if (k == NONE) { return NONE; }
    }
    return NONE;
}
// Where a grain is in the grid, and whether it belongs to the surface
struct Member { at: vec3f, r: f32, yes: bool }
fn member(i: u32) -> Member {
    let x = X[A.pos + i];
    let at = (bitcast<vec3f>(x.xyz) - vec3f(0.0, A.originY, 0.0)) * A.invH;
    return Member(at, f32(x.w & 255u) / 255.0, ((A.materials >> ((x.w >> 8u) & 7u)) & 1u) != 0u && all(abs(at) < vec3f(8000.0, 4000.0, 8000.0)));
}
fn blockCount() -> u32 { return S[A.counts + BLOCKS]; }
fn onFloor(b: u32) -> bool { return A.onFloor != 0u && blockOf(S[A.list + b]).y == 0; }

@compute @workgroup_size(64) fn fluidClear(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    atomicStore(&N[A.keys + id.x], NONE);
    if (id.x == 0u) { atomicStore(&N[A.found], 0u); atomicStore(&N[A.found + 1u], 0u); }
}
// Finds the blocks that grains reach
@compute @workgroup_size(64) fn fluidMark(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    let m = member(id.x);
    if (!m.yes) { return; }
    let c = vec3i(floor(m.at));
    let reach = i32(A.reach);
    var lo = c - reach;
    var hi = c + 1 + reach;
    if (A.onFloor != 0u) { lo.y = max(lo.y, 0); hi.y = max(hi.y, 0); }
    lo = lo >> vec3u(3u);
    hi = hi >> vec3u(3u);
    for (var y = lo.y; y <= hi.y; y++) { for (var z = lo.z; z <= hi.z; z++) { for (var x = lo.x; x <= hi.x; x++) {
        let key = keyOf(vec3i(x, y, z));
        let first = hashOf(key);
        for (var tries = 0u; ; tries++) {
            if (tries == 256u) { atomicStore(&N[A.found + 1u], 1u); break; }       // the table is far too small
            let s = (first + tries) & (A.slots - 1u);
            var there = atomicLoad(&N[A.keys + s]);
            var mine = false;
            while (there == NONE && !mine) {
                let r = atomicCompareExchangeWeak(&N[A.keys + s], NONE, key);
                mine = r.exchanged;
                there = r.old_value;
            }
            if (mine) {
                let b = atomicAdd(&N[A.found], 1u);
                S[A.blocks + s] = select(NONE, b, b < A.room);
                if (b < A.room) { S[A.list + b] = key; }
                break;
            }
            if (there == key) { break; }
        }
    } } }
}
fn groups(at: u32, n: u32) { S[A.counts + at] = n; S[A.counts + at + 1u] = 1u; S[A.counts + at + 2u] = 1u; }
@compute @workgroup_size(64) fn fluidBlocks(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    S[A.firstVertex + id.x] = 0u;
    S[A.firstQuad + id.x] = 0u;
    if (id.x != 0u) { return; }
    let found = atomicLoad(&N[A.found]);
    let n = min(found, A.room);
    S[A.counts + BLOCKS] = n;
    S[A.counts + 5u] = found;
    S[A.counts + 6u] = atomicLoad(&N[A.found + 1u]);
    groups(7u, n);
    groups(10u, 2u * n);
    groups(13u, (27u * n + 63u) / 64u);
}
@compute @workgroup_size(64) fn fluidNeighbors(@builtin(global_invocation_id) id: vec3u) {
    let b = id.x / 27u;
    let k = vec3i(i32(id.x % 27u));
    if (b < blockCount()) { S[A.around + id.x] = findBlock(blockOf(S[A.list + b]) + vec3i(k.x % 3, k.x / 9, k.x / 3 % 3) - 1); }
}
@compute @workgroup_size(256) fn fluidEmpty(@builtin(global_invocation_id) id: vec3u) { atomicStore(&N[A.volumes + id.x], 0u); }

fn indexOf(c: vec3i) -> u32 { return u32((c.y & 7) * 64 + (c.z & 7) * 8 + (c.x & 7)); }
// Where a sample close to a block is, or NONE. `mirror` for a block that stands on the floor
fn sampleOf(b: u32, at: vec3i, mirror: bool) -> u32 {
    var c = at;
    if (mirror && c.y < 1) { c.y = 1 - c.y; }
    let g = (c >> vec3u(3u)) + 1;
    let n = S[A.around + b * 27u + u32(g.x + 3 * g.z + 9 * g.y)];
    return select(n * BLOCK + indexOf(c), NONE, n == NONE);
}
fn filledAt(b: u32, at: vec3i, mirror: bool) -> f32 {
    let s = sampleOf(b, at, mirror);
    if (s == NONE) { return 0.0; }
    return bitcast<f32>(S[A.filled + s]);
}

fn own(t: f32) -> f32 { return A.blur0 * (1.0 - 2.0 * t * (1.0 - t)) + A.blur1 * 2.0 * t * (1.0 - t); }
// Adds the volume of the grains to the samples around them. In the second pass, grains with too little around them
// count for more
@compute @workgroup_size(64) fn fluidSplat(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    let m = member(id.x);
    if (!m.yes) { return; }
    let c = vec3i(floor(m.at));
    let f = m.at - vec3f(c);
    var to: array<u32, 8>;
    var part: array<f32, 8>;
    var there = 0.0;
    var last = vec3i(1 << 30u, 0, 0);
    var b = NONE;
    for (var k = 0u; k < 8u; k++) {
        let side = vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u);
        var s = c + vec3i(side);
        let w = select(1.0 - f, f, side == vec3u(1u));
        part[k] = w.x * w.y * w.z;
        if (A.onFloor != 0u && s.y < 1) { s.y = 1 - s.y; }
        let block = s >> vec3u(3u);
        if (any(block != last)) { b = findBlock(block); last = block; }
        if (b == NONE) { part[k] = 0.0; continue; }
        to[k] = b * BLOCK + indexOf(s);
        if (A.again != 0u) { there += part[k] * bitcast<f32>(S[A.filled + to[k]]); }
    }
    var v = A.volume * m.r * m.r * m.r;
    if (A.again != 0u) {
        // What the grain itself has added comes out flatter and wider between samples than on one. Counting half of the
        // difference keeps the size of a lone drop the same on its way
        there += 0.5 * v * (A.blur0 * A.blur0 * A.blur0 - own(f.x) * own(f.y) * own(f.z));
        v *= max(A.drop / max(there, 1e-6), 1.0);
    }
    for (var k = 0u; k < 8u; k++) {
        let more = u32(v * part[k] * FIXED + 0.5);
        if (more != 0u) { atomicAdd(&N[A.volumes + to[k]], more); }
    }
}

// One direction of the blur, one group of threads for each block
var<workgroup> line: array<f32, 1536>;
fn lineOf(v: u32, axis: u32) -> u32 {
    let c = vec3u(v & 7u, v >> 6u, (v >> 3u) & 7u);
    return 24u * array(v >> 3u, v & 63u, c.x + 8u * c.y)[axis] + c[axis] + 8u;
}
fn loadLines(b: u32, l: u32, axis: u32) {
    if (b >= blockCount()) { return; }
    let mirror = axis == 1u && onFloor(b);
    for (var v = l; v < BLOCK; v += 256u) {
        for (var s = -8; s <= 8; s += 8) {
            var c = vec3i(i32(v & 7u), i32(v >> 6u), i32((v >> 3u) & 7u));
            c[axis] += s;
            let at = sampleOf(b, c, mirror);
            var value = 0.0;
            if (at != NONE) {
                if (axis == 2u) { value = bitcast<f32>(S[A.filled + at]); } else {
                    let bits = atomicLoad(&N[A.volumes + at]);
                    value = select(bitcast<f32>(bits), f32(bits) / FIXED, axis == 0u);
                }
            }
            line[u32(i32(lineOf(v, axis)) + s)] = value;
        }
    }
}
fn blurLines(b: u32, l: u32, axis: u32) {
    if (b >= blockCount()) { return; }
    var weight = array(A.blur0, A.blur1, A.blur2, A.blur3, A.blur4, A.blur5, A.blur6);
    for (var v = l; v < BLOCK; v += 256u) {
        let at = lineOf(v, axis);
        var sum = weight[0] * line[at];
        for (var k = 1u; k <= A.reach; k++) { sum += weight[k] * (line[at - k] + line[at + k]); }
        if (axis == 2u) { atomicStore(&N[A.volumes + b * BLOCK + v], bitcast<u32>(sum)); } else { S[A.filled + b * BLOCK + v] = bitcast<u32>(sum); }
    }
}
@compute @workgroup_size(256) fn fluidBlurX(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) { loadLines(g.x, l, 0u); workgroupBarrier(); blurLines(g.x, l, 0u); }
@compute @workgroup_size(256) fn fluidBlurZ(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) { loadLines(g.x, l, 2u); workgroupBarrier(); blurLines(g.x, l, 2u); }
@compute @workgroup_size(256) fn fluidBlurY(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) { loadLines(g.x, l, 1u); workgroupBarrier(); blurLines(g.x, l, 1u); }

// The surface has one vertex in every cell between eight samples that it passes through, and a quad for every pair of
// neighboring samples on different sides of it, between the four cells around them
var<workgroup> inside: array<u32, 729>;    // y, z, x
var<workgroup> word: array<atomic<u32>, 64>;       // as in the marks: cells, then edges along x, y and z
fn isIn(b: u32, c: vec3i, mirror: bool) -> bool { return !(A.closed != 0u && mirror && c.y == 0) && filledAt(b, c, mirror) > LEVEL; }
@compute @workgroup_size(256) fn fluidClassify(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
    let b = g.x;
    let used = b < blockCount();
    var mirror = false;
    if (used) {
        mirror = onFloor(b);
        for (var v = l; v < BLOCK; v += 256u) {
            for (var y = v >> 6u; y <= 8u; y += 8u) { for (var z = (v >> 3u) & 7u; z <= 8u; z += 8u) { for (var x = v & 7u; x <= 8u; x += 8u) {
                inside[81u * y + 9u * z + x] = select(0u, 1u, isIn(b, vec3i(vec3u(x, y, z)), mirror));
            } } }
        }
    }
    workgroupBarrier();
    if (used) {
        for (var v = l; v < BLOCK; v += 256u) {
            let at = 81u * (v >> 6u) + 9u * ((v >> 3u) & 7u) + (v & 7u);
            let bit = 1u << (v & 31u);
            let w = v >> 5u;
            let here = inside[at];
            var sum = 0u;
            for (var k = 0u; k < 8u; k++) { sum += inside[at + 81u * ((k >> 1u) & 1u) + 9u * (k >> 2u) + (k & 1u)]; }
            let below = mirror && v < 64u;
            if (sum != 0u && sum < 8u) { atomicOr(&word[w], bit); }
            if (here != inside[at + 1u] && !below) { atomicOr(&word[16u + w], bit); }
            if (here != inside[at + 81u]) { atomicOr(&word[32u + w], bit); }
            if (here != inside[at + 9u] && !below) { atomicOr(&word[48u + w], bit); }
        }
    }
    workgroupBarrier();
    if (!used || l > 64u) { return; }
    if (l < 64u) { S[A.marks + b * MARKS + l] = atomicLoad(&word[l]); return; }
    var vertices = 0u;
    var quads = 0u;
    for (var k = 0u; k < 64u; k++) {
        let n = countOneBits(atomicLoad(&word[k]));
        if (k < 16u) { S[A.marks + b * MARKS + 64u + k] = vertices; vertices += n; } else { quads += n; }
    }
    S[A.firstVertex + b] = vertices;
    S[A.firstQuad + b] = quads;
}
@compute @workgroup_size(1) fn fluidSizes() {
    let vertices = S[A.firstVertex + A.room];
    let quads = S[A.firstQuad + A.room];
    let drawn = min(quads, A.maxQuads);
    S[A.counts + WANT_VERTICES] = vertices;
    S[A.counts + WANT_QUADS] = quads;
    S[A.counts + VERTICES] = min(vertices, A.maxVertices);
    S[A.counts + QUADS] = drawn;
    groups(16u, 6u * drawn);               // for the picture
    S[A.counts + 18u] = 0u;
    S[A.counts + 19u] = 0u;
    groups(20u, (drawn + 255u) / 256u);
}
fn isCell(b: u32, v: u32) -> bool { return ((S[A.marks + b * MARKS + (v >> 5u)] >> (v & 31u)) & 1u) != 0u; }
fn vertexIn(b: u32, v: u32) -> u32 {
    let m = A.marks + b * MARKS + (v >> 5u);
    return S[A.firstVertex + b] + S[m + 64u] + countOneBits(S[m] & ((1u << (v & 31u)) - 1u));
}
fn packWay(way: vec3f) -> u32 {            // octahedral, of any length but zero
    let n = way / (abs(way.x) + abs(way.y) + abs(way.z));
    if (n.y >= 0.0) { return pack2x16snorm(n.xz); }
    return pack2x16snorm((1.0 - abs(n.zx)) * select(vec2f(-1.0), vec2f(1.0), n.xz >= vec2f(0.0)));
}
// The slope and the value inside of a cell, from those at its corners
fn blend(q: ptr<function, array<vec4f, 8>>, f: vec3f) -> vec4f {
    return mix(mix(mix((*q)[0], (*q)[1], f.x), mix((*q)[4], (*q)[5], f.x), f.z), mix(mix((*q)[2], (*q)[3], f.x), mix((*q)[6], (*q)[7], f.x), f.z), f.y);
}
@compute @workgroup_size(256) fn fluidVertices(@builtin(global_invocation_id) id: vec3u) {
    let b = id.x / BLOCK;
    let v = id.x % BLOCK;
    if (b >= blockCount() || !isCell(b, v)) { return; }
    let to = vertexIn(b, v);
    if (to >= A.maxVertices) { return; }
    let block = blockOf(S[A.list + b]);
    let mirror = A.onFloor != 0u && block.y == 0;
    let cell = vec3i(vec3u(v & 7u, v >> 6u, (v >> 3u) & 7u));
    var q: array<vec4f, 8>;                // the slope at the corners blends evenly from cell to cell
    for (var k = 0; k < 8; k++) {
        let c = cell + vec3i(k & 1, (k >> 1u) & 1, k >> 2u);
        let x = vec3i(1, 0, 0);
        q[k] = vec4f(0.5 * (filledAt(b, c + x, mirror) - filledAt(b, c - x, mirror)), 0.5 * (filledAt(b, c + x.yxy, mirror) - filledAt(b, c - x.yxy, mirror)),
                     0.5 * (filledAt(b, c + x.yyx, mirror) - filledAt(b, c - x.yyx, mirror)), filledAt(b, c, mirror) - LEVEL);
    }
    // Start in the middle of where the edges of the cell cross the surface
    var p = vec3f(0.0);
    var crossings = 0.0;
    for (var k = 0u; k < 8u; k++) { for (var e = 0u; e < 3u; e++) {
        let o = k | (1u << e);
        let here = q[k].w;
        if (o == k || (here > 0.0) == (q[o].w > 0.0)) { continue; }
        var s = vec3f(vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u));
        s[e] = here / (here - q[o].w);
        p += s;
        crossings += 1.0;
    } }
    var n = vec3f(0.0, -1.0, 0.0);
    if (crossings > 0.0) {
        p /= crossings;
        var slope = vec3f(0.0);
        for (var step = 0; step < 3; step++) {
            let s = blend(&q, p);
            slope = s.xyz;
            let size = dot(slope, slope);
            if (step == 2 || size < 1e-12) { break; }
            p = clamp(p - slope * (s.w / size), vec3f(0.0), vec3f(1.0));       // onto the surface
        }
        n = select(vec3f(0.0, 1.0, 0.0), -slope, dot(slope, slope) > 1e-24);
    } else { p = vec3f(0.5); }             // a bottom cell in the middle of the floor has no crossings of its own
    if (mirror && cell.y == 0) { p.y = 0.25; }     // a bit below the floor
    let at = vec3f(0.0, A.originY, 0.0) + (vec3f(block * 8 + cell) + p) * A.h;
    V[A.at + to] = vec4u(bitcast<vec3u>(at), 0u);
    // As the vertices of skin.wgsl
    V[A.vertices + 3u * to] = vec4u(packWay(n), A.color, 0u, bitcast<u32>(1.0));
    V[A.vertices + 3u * to + 1u] = vec4u(bitcast<vec3u>(at), 0u);
    V[A.vertices + 3u * to + 2u] = vec4u(packWay(vec3f(1.0, 0.0, 0.0)), packWay(vec3f(0.0, 1.0, 0.0)), 0u, 0u);
}
@compute @workgroup_size(256) fn fluidQuads(@builtin(global_invocation_id) id: vec3u) {
    let b = id.x / BLOCK;
    let v = id.x % BLOCK;
    if (b >= blockCount() || S[A.firstQuad + b + 1u] == S[A.firstQuad + b]) { return; }
    let c = vec3i(vec3u(v & 7u, v >> 6u, (v >> 3u) & 7u));
    var first = S[A.firstQuad + b];
    for (var e = 0u; e < 3u; e++) {
        let edges = A.marks + b * MARKS + 16u + 16u * e;
        let bits = S[edges + (v >> 5u)];
        if (((bits >> (v & 31u)) & 1u) != 0u) {
            var q = first + countOneBits(bits & ((1u << (v & 31u)) - 1u));
            for (var k = 0u; k < (v >> 5u); k++) { q += countOneBits(S[edges + k]); }
            // The four cells around the edge, counterclockwise seen from its far end
            var around: array<u32, 4>;
            var whole = true;
            for (var k = 0u; k < 4u; k++) {
                var cell = c;
                if (k == 0u || k == 3u) { cell[(e + 1u) % 3u] -= 1; }
                if (k < 2u) { cell[(e + 2u) % 3u] -= 1; }
                let s = sampleOf(b, cell, false);
                around[k] = NONE;
                if (s != NONE) { around[k] = vertexIn(s / BLOCK, s % BLOCK); }
                whole = whole && around[k] < A.maxVertices;
            }
            let here = isIn(b, c, onFloor(b));
            if (q < A.maxQuads) { for (var k = 0u; k < 4u; k++) { S[A.quad + 4u * q + k] = select(0u, around[select(3u - k, k, here)], whole); } }
        }
        for (var k = 0u; k < 16u; k++) { first += countOneBits(S[edges + k]); }
    }
}
// Turns each quad so that it's drawn with its shorter diagonal, which follows the bends of the surface better
@compute @workgroup_size(256) fn fluidTurn(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= S[A.counts + QUADS]) { return; }
    let at = A.quad + 4u * id.x;
    let q = vec4u(S[at], S[at + 1u], S[at + 2u], S[at + 3u]);
    let x = bitcast<vec3f>(V[A.at + q.z].xyz) - bitcast<vec3f>(V[A.at + q.x].xyz);
    let y = bitcast<vec3f>(V[A.at + q.w].xyz) - bitcast<vec3f>(V[A.at + q.y].xyz);
    if (dot(x, x) <= dot(y, y)) { return; }
    for (var k = 0u; k < 4u; k++) { S[at + k] = q[(k + 1u) & 3u]; }
}
