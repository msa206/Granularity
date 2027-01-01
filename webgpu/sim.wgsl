// The sand solver of src/sim.cu in WGSL. The struct A with the settings and offsets comes from sim.js, which puts it in
// front of this file. Everything per grain lives in a few large buffers, since WebGPU only promises eight of them per
// shader. Two buffers swap by swapping their offsets.
const NEAR = 24u;
const ALL_SLOTS = (1u << NEAR) - 1u;
const PINNED = 1u << 11u;
const GRABBED = 1u << 12u;
const ASLEEP = 1u << 13u;
const NOSPIN = 1u << 14u;                  // part of an object, whose links would not turn it along
const SLACK = 0.14;
const CROWD_SCALE = 4096.0;
const SPIN_GAIN = 2.5;
const MAX_TRAVEL = 1.5;
const WOKEN = 2u;

@group(0) @binding(0) var<uniform> A: Args;
@group(0) @binding(1) var<storage, read_write> X: array<vec4u>;           // positions, as bits. w: size, material, flags, crowd
@group(0) @binding(2) var<storage, read_write> M: array<vec2u>;           // packed displacements and spins
@group(0) @binding(3) var<storage, read_write> R: array<u32>;             // neighbor rows
@group(0) @binding(4) var<storage, read_write> W: array<u32>;             // one word per grain each
@group(0) @binding(5) var<storage, read_write> C: array<atomic<u32>>;     // cells, sums, statistics
@group(0) @binding(6) var<storage, read_write> L: array<vec4u>;           // links: two grains, their distance as bits (negative: broken), material and how much weaker it is

override DRY_SAND: bool = false;
override REMAP: bool = false;
override SOLID: bool = false;             // there are colliders
override SPECIAL: bool = false;           // some material has a law of its own

fn at3(v: vec4u) -> vec3f { return bitcast<vec3f>(v.xyz); }
fn put3(x: vec3f, w: u32) -> vec4u { return vec4u(bitcast<vec3u>(x), w); }
fn dot3(a: vec3f, b: vec3f) -> f32 { return fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)); }
fn len3(a: vec3f) -> f32 { return sqrt(dot3(a, a)); }
fn less3(a: vec3f, b: vec3f, s: f32) -> vec3f { return fma(-b, vec3f(s), a); }      // a - b * s
fn clampLength(v: vec3f, m: f32) -> vec3f {
    let l2 = dot3(v, v);
    if (l2 > m * m) { return v * (m * inverseSqrt(l2)); }
    return v;
}
fn crowdOf(w: u32) -> f32 { return f32(w >> 16u) * (1.0 / CROWD_SCALE); }
fn materialOf(w: u32) -> u32 { return (w >> 8u) & 7u; }
fn radiusOf(w: u32) -> f32 { return f32(w & 0xffu) * (A.rRef * (1.0 / 255.0)); }
fn scramble(x: u32) -> u32 {
    var v = (x ^ 61u) ^ (x >> 16u);
    v *= 9u;
    v ^= v >> 4u;
    v *= 0x27d4eb2du;
    return v ^ (v >> 15u);
}

// ---------------------------------------------------------------- packed displacements
// Three signed 20-bit numbers sharing a 4-bit exponent, see src/sim.cu. WGSL has no 64-bit integers, so y is split
fn powerOfTwo(e: i32) -> f32 { return bitcast<f32>(u32(e + 127) << 23u); }
fn packMove(m: vec3f, rounding: vec3f) -> vec2u {
    let d = m * A.invUnit;
    let big = max(abs(d.x), max(abs(d.y), abs(d.z)));
    let e = clamp(18 - (i32(bitcast<u32>(big) >> 23u) - 127), 0, 15);
    let q = vec3u(vec3i(floor(clamp(d * powerOfTwo(e), vec3f(-524287.0), vec3f(524287.0)) + rounding))) & vec3u(0xfffffu);
    return vec2u(q.x | (q.y << 20u), (q.y >> 12u) | (q.z << 8u) | (u32(e) << 28u));
}
fn unpackMove(m: vec2u) -> vec3f {
    let q = vec3i(vec3u(m.x << 12u, ((m.x >> 20u) | (m.y << 12u)) << 12u, m.y << 4u)) >> vec3u(12u);
    return vec3f(q) * (A.unit * powerOfTwo(-i32(m.y >> 28u)));
}
fn roundingPart(rate: vec3u) -> vec3f { return 1.0 / 1024.0 + vec3f((A.seed * rate) >> vec3u(8u)) * (511.0 / 512.0 / 16777216.0); }
fn roundingMove() -> vec3f { return roundingPart(vec3u(0xe60e2b72u, 0xcebd76dau, 0xb9c9aa3au)); }
fn roundingSpin() -> vec3f { return roundingPart(vec3u(0xa6f5777fu, 0x9609c71fu, 0x86d516e5u)); }
// Real movement per substep: the stored displacement already contains gravity
fn motionOf(w: u32, moved: vec3f) -> vec3f {
    if ((w & PINNED) != 0u) { return moved; }
    if ((w & ASLEEP) != 0u) { return vec3f(0.0); }
    if ((w & GRABBED) != 0u) { return moved; }
    return moved + vec3f(0.0, A.gdt2, 0.0);
}

// ---------------------------------------------------------------- friction memory
fn packSlip(slip: vec3f, scale: f32, seed: u32, second: bool) -> u32 {
    let sgn = select(1, -1, second);
    let s = slip * (scale * f32(sgn));
    let big = max(abs(s.x), max(abs(s.y), abs(s.z)));
    if (big < 1e-5) { return 0u; }
    let biased = clamp(i32(bitcast<u32>(big * (256.0 / 254.0)) >> 23u) - 111, 0, 31);
    let steps = 255.0 * bitcast<f32>(u32(142 - biased) << 23u);
    let noise = vec3f((vec3u(seed) >> vec3u(0u, 10u, 20u)) & vec3u(0x3ffu)) * (1.0 / 1024.0);
    let q = vec3u(sgn * vec3i(floor(clamp(s * steps + noise, vec3f(-255.0), vec3f(255.0))))) & vec3u(0x1ffu);
    return q.x | (q.y << 9u) | (q.z << 18u) | (u32(biased) << 27u);
}
fn unpackSlip(h: u32, invScale: f32) -> vec3f {
    let step = (invScale * (1.0 / 255.0)) * bitcast<f32>(((h >> 27u) + 112u) << 23u);
    return vec3f(vec3i(vec3u(h) << vec3u(23u, 14u, 5u)) >> vec3u(23u)) * step;
}
fn oppositeSlip(h: u32) -> u32 {
    return ((0u - h) & 0x1ffu) | (((0u - (h >> 9u)) & 0x1ffu) << 9u) | (((0u - (h >> 18u)) & 0x1ffu) << 18u) | (h & 0xf8000000u);
}

// ---------------------------------------------------------------- grid
fn cellIndex(x: vec3f) -> u32 {
    let c = vec3u(vec3i(floor(x * A.invCell)));
    return (c.x + A.strideY * c.y + A.strideZ * c.z + A.bias) & A.mask;
}
fn invMassOf(w: u32) -> f32 {
    if ((w & PINNED) != 0u) { return 0.0; }
    let q = 255.0 / f32(w & 0xffu);
    return q * q * q / A.mat[select(materialOf(w), 0u, DRY_SAND)].density;
}

// ---------------------------------------------------------------- laws of src/constitutive.h
const SNOW = 1u;
const MUD = 2u;
const SLIME = 3u;
const FLESH = 5u;
const SUCTION = 30.0;
const MUD_LOSS = 0.2;
const CALM = 0.1;
const SAND_DENSITY = 1600.0;
const FLESH_CORE = 0.6;
const TEAR_STRESS = 0.34;
fn compacted(permanent: f32, squeeze: f32) -> f32 {
    return min(0.20, permanent + 4.0 * A.dt * max(0.0, squeeze - 0.025 - 0.24 * permanent));
}
fn shearStress(rate: f32, strength: f32) -> f32 { return strength * (1.0 + 4.588 / 4.758 * pow(abs(rate), 0.396)); }
// Most that a stress on the contact between two grains can change their relative motion in one step, per Pa
fn contactMove(ri: f32, rj: f32, density: f32) -> f32 {
    let r = min(ri, rj);
    return 0.075 * r * r * (0.75 / density) * (1.0 / (ri * ri * ri) + 1.0 / (rj * rj * rj)) * A.dt * A.dt;
}
fn fleshStrain(e: f32, most: f32) -> f32 { return e * (0.3 + 0.7 * min(max(e, 0.0) / most, 1.0)); }
// Compaction closes pore space, it doesn't remove the mass of a snow grain
fn contactMass(i: u32, w: u32) -> f32 {
    if (SPECIAL && u32(A.mat[materialOf(w)].model) == SNOW) { return invMassOf((w & ~255u) | W[A.initialSize + W[A.identity + i]]); }
    return invMassOf(w);
}

// ---------------------------------------------------------------- links
// Adjusts the displacements of two linked grains. The links of one color never share a grain, and the colors run one
// after another. u0: first link of the color
@compute @workgroup_size(64) fn solveLinks(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    let l = L[A.u0 + id.x];
    let rest = bitcast<f32>(l.z);
    if (rest <= 0.0) { return; }
    let material = l.w & 7u;
    let xa = X[A.pos + l.x];
    let xb = X[A.pos + l.y];
    let wa = select(invMassOf(xa.w), 0.0, (xa.w & ASLEEP) != 0u);
    let wb = select(invMassOf(xb.w), 0.0, (xb.w & ASLEEP) != 0u);
    let w = wa + wb;
    if (w == 0.0) { return; }
    let ma = unpackMove(M[A.moved + l.x]);
    let mb = unpackMove(M[A.moved + l.y]);
    let d = (at3(xa) - at3(xb)) + (ma - mb);
    let len = len3(d);
    if (len < 1e-9) { return; }
    let most = A.mat[material].linkBreak * (1.0 - f32(l.w >> 16u) * (1.0 / 65536.0));
    var pull = len - rest;
    var snapped = most > 0.0 && pull > most * rest;
    if (SPECIAL) {
        let model = u32(A.mat[material].model);
        if (model == FLESH) { pull = fleshStrain(pull / rest, select(1.0, most, most > 0.0)) * rest; }
        if (model == SLIME) {
            let e = pull / rest;
            var memory = bitcast<f32>(L[A.linkMemory + A.u0 + id.x].x);
            memory += (e - memory) * A.slimeRate;
            L[A.linkMemory + A.u0 + id.x] = vec4u(bitcast<u32>(memory), 0u, 0u, 0u);
            let stress = e - 0.82 * memory;
            snapped = snapped || (stress > TEAR_STRESS && e > 0.0);
            pull = stress * rest;
        }
    }
    if (snapped) {
        L[A.u0 + id.x].z = bitcast<u32>(-rest);
        atomicAdd(&C[A.stats + 16u], 1u);
        return;
    }
    let nrm = d * (1.0 / len);
    var lambda = -pull / (w + A.mat[material].linkAlpha);
    lambda -= A.mat[material].linkDamp * (dot3(ma - mb, nrm) + lambda * w) / w;
    if (wa > 0.0) { M[A.moved + l.x] = packMove(ma + nrm * (lambda * wa), vec3f(0.5)); }
    if (wb > 0.0) { M[A.moved + l.y] = packMove(mb - nrm * (lambda * wb), vec3f(0.5)); }
}
@compute @workgroup_size(64) fn remapLinks(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    let l = L[id.x];
    L[id.x] = vec4u(W[A.inv + l.x], W[A.inv + l.y], l.zw);
}

// Held grains go exactly where their grip takes them. To the rest of the solver they are pinned grains that move. Two
// entries for each: where it is now and its grip, and its place seen from the grip. Grips: how they're turned, and their centers
@compute @workgroup_size(64) fn hold(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    let h = L[A.heldAt + 2u * id.x];
    let v = bitcast<vec3f>(L[A.heldAt + 2u * id.x + 1u].xyz);
    let x = X[A.pos + h.x];
    let q = A.grips[2u * h.y];
    let t = 2.0 * cross(q.xyz, v);
    let to = A.grips[2u * h.y + 1u].xyz + v + q.w * t + cross(q.xyz, t);
    X[A.pos2 + h.x] = put3(to, x.w);
    let m = packMove(to - at3(x), vec3f(0.5));
    M[A.moved + h.x] = m;
    M[A.moved2 + h.x] = m;
}
@compute @workgroup_size(64) fn remapHeld(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    let at = A.heldAt + 2u * id.x;
    let h = L[at];
    L[at] = vec4u(W[A.inv + h.x], h.yzw);
}

// ---------------------------------------------------------------- contacts
struct Motion { moved: vec3f, spin: vec3f }
fn rollFriction(slip: vec3f, turn: vec3f, spin: vec3f, nrm: vec3f, grip: f32) -> vec3f {
    return clampLength((slip - cross(turn + spin, nrm)) * (1.0 / (1.0 + SPIN_GAIN)), grip);
}
// carry, turn: how the wall itself moves and turns, the latter times the radius of the grain
fn wall(m: Motion, carry: vec3f, turn: vec3f, nrm: vec3f, depth: f32, mu: f32, rolling: f32, spins: bool) -> Motion {
    if (depth <= 0.0) { return m; }
    var o = m;
    o.moved += nrm * depth;
    var slip = o.moved - carry;
    slip = less3(slip, nrm, dot3(slip, nrm));
    let grip = mu * depth;
    if (!spins) { o.moved -= clampLength(slip, grip); return o; }
    let brake = SPIN_GAIN * rolling * depth;
    let drag = clampLength(slip - cross(turn, nrm), grip);
    var spin = m.spin - turn;
    let left = spin + cross(nrm, drag) * SPIN_GAIN;
    if (dot3(left, left) <= brake * brake) { o.moved -= drag; o.spin = turn; return o; }
    spin -= clampLength(spin + cross(nrm, rollFriction(slip, turn, spin, nrm, grip)) * SPIN_GAIN, brake);
    let pull = rollFriction(slip, turn, spin, nrm, grip);
    o.moved -= pull;
    o.spin = turn + spin + cross(nrm, pull) * SPIN_GAIN;
    return o;
}

// Colliders, see src/colliders.cuh. Each has four entries: its origin and the size of a voxel, how many there are and how
// many faces (none: it has a field), the normal of a flat one and a sphere around it, and its friction and where the rest is
struct Grid { origin: vec3f, voxel: f32, size: vec3i, faces: u32, normal: vec3f, bound: f32, friction: f32, field: u32, vertices: u32, triangles: u32 }
fn gridOf(k: u32) -> Grid {
    let a = L[A.grids + 4u * k];
    let b = L[A.grids + 4u * k + 1u];
    let c = L[A.grids + 4u * k + 2u];
    let d = L[A.grids + 4u * k + 3u];
    return Grid(at3(a), bitcast<f32>(a.w), vec3i(b.xyz), b.w, at3(c), bitcast<f32>(c.w), bitcast<f32>(d.x), d.y, d.z, d.w);
}
fn turnedBy(q: vec4f, x: vec3f, back: bool) -> vec3f {
    let t = 2.0 * cross(q.xyz, x);
    return x + t * select(q.w, -q.w, back) + cross(q.xyz, t);
}
fn turnBetween(a: vec4f, b: vec4f) -> vec3f {              // as a rotation vector, for the small angle of one substep
    let w = a.w * b.w + dot3(a.xyz, b.xyz);
    return (b.xyz * a.w - a.xyz * b.w - cross(b.xyz, a.xyz)) * select(2.0, -2.0, w < 0.0);
}
fn inGrid(g: Grid, turn: vec4f, at: vec3f, point: vec3f, margin: f32) -> bool {
    let d = point - at;
    let bound = g.bound + margin;
    if (dot3(d, d) > bound * bound) { return false; }
    if (g.faces != 0u) { return true; }
    let s = turnedBy(turn, d, true) - g.origin;
    return all(s >= vec3f(-margin)) && all(s <= vec3f(g.size) * g.voxel + margin);
}
fn fieldAt(g: Grid, k: i32) -> f32 { return bitcast<f32>(L[g.field + (u32(k) >> 2u)][u32(k) & 3u]); }
struct Touch { depth: f32, normal: vec3f }
const AWAY = Touch(0.0, vec3f(0.0));
// Trilinear interpolation with the gradient of the interpolant
fn inField(g: Grid, local: vec3f, radius: f32) -> Touch {
    let u = (local - g.origin) / g.voxel;
    if (any(u < vec3f(0.0)) || any(u >= vec3f(g.size) - 1.0)) { return AWAY; }
    let c = vec3i(u);
    let row = g.size.x;
    let plane = row * g.size.y;
    let f = u - vec3f(c);
    let s = c.x + c.y * row + c.z * plane;
    let lo = vec4f(fieldAt(g, s), fieldAt(g, s + row), fieldAt(g, s + plane), fieldAt(g, s + plane + row));
    let hi = vec4f(fieldAt(g, s + 1), fieldAt(g, s + row + 1), fieldAt(g, s + plane + 1), fieldAt(g, s + plane + row + 1));
    let x = mix(lo, hi, f.x);
    let dx = hi - lo;
    let y = mix(x.xz, x.yw, f.y);
    let depth = radius - mix(y.x, y.y, f.z);
    if (depth <= 0.0) { return AWAY; }
    let a = mix(dx.xz, dx.yw, f.y);
    let n = vec3f(mix(a.x, a.y, f.z), mix(x.y - x.x, x.w - x.z, f.z), y.y - y.x);
    let n2 = dot3(n, n);
    if (n2 < 1e-18) { return AWAY; }
    return Touch(depth, n * inverseSqrt(n2));
}
// A flat mesh has no inside, so what counts is the side that the grain came from
fn onFlat(g: Grid, x: vec3f, start: vec3f, radius: f32) -> Touch {
    var normal = g.normal;
    var d = dot3(x - g.origin, normal);
    if (dot3(start - g.origin, normal) < 0.0) { normal = -normal; d = -d; }
    if (d >= radius) { return AWAY; }
    var best = 4.0 * radius * radius;
    var closest = vec3f(0.0);
    var found = false;
    for (var k = 0u; k < g.faces; k++) {
        let t = L[g.triangles + k];
        let a = at3(L[g.vertices + t.x]);
        let ab = at3(L[g.vertices + t.y]) - a;
        let ac = at3(L[g.vertices + t.z]) - a;
        let n = cross(ab, ac);
        let p = x - a;
        let n2 = dot3(n, n);
        if (n2 < 1e-24) { continue; }
        let u = dot3(n, cross(p, ac)) / n2;
        let v = dot3(n, cross(ab, p)) / n2;
        if (u >= 0.0 && v >= 0.0 && u + v <= 1.0) { return Touch(radius - d, normal); }
        let bc = ac - ab;
        var e = array(ab * saturate(dot3(p, ab) / dot3(ab, ab)), ac * saturate(dot3(p, ac) / dot3(ac, ac)), ab + bc * saturate(dot3(p - ab, bc) / dot3(bc, bc)));
        for (var i = 0; i < 3; i++) {
            let off = p - e[i];
            if (dot3(off, off) >= best) { continue; }
            best = dot3(off, off);
            closest = a + e[i];
            found = true;
        }
    }
    // Beside all faces only the round side of a grain can still touch the rim
    let dist = sqrt(best);
    if (!found || dist >= radius) { return AWAY; }
    return Touch(radius - dist, select(normal, (x - closest) / max(dist, 1e-9), dist > 1e-8));
}
// places: how each one is turned and where it is, before and after this substep
fn colliders(pi: vec3f, ri: f32, motion: Motion, rolling: f32, spins: bool) -> Motion {
    var m = motion;
    for (var k = 0u; k < A.gridCount; k++) {
        let g = gridOf(k);
        let turn0 = A.places[4u * k];
        let at0 = A.places[4u * k + 1u].xyz;
        let turn1 = A.places[4u * k + 2u];
        let at1 = A.places[4u * k + 3u].xyz;
        let go = pi + m.moved;
        if (!inGrid(g, turn1, at1, go, 0.0)) { continue; }
        let x = turnedBy(turn1, go - at1, true);
        var t: Touch;
        if (g.faces != 0u) { t = onFlat(g, x, turnedBy(turn0, pi - at0, true), ri); } else { t = inField(g, x, ri); }
        if (t.depth <= 0.0) { continue; }
        let touch = x - t.normal * (ri - t.depth);
        let carry = (at1 - at0) + turnedBy(turn1, touch, false) - turnedBy(turn0, touch, false);
        m = wall(m, carry, turnBetween(turn0, turn1) * ri, turnedBy(turn1, t.normal, false), t.depth, g.friction, rolling, spins);
    }
    return m;
}
// Grains at rest have to get out of the way of one that moves. One that stands still lets them sleep
@compute @workgroup_size(64) fn wakeAround(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    let x = X[A.pos + id.x];
    for (var k = 0u; k < A.gridCount; k++) {
        if (((A.gridMoves >> k) & 1u) == 0u || !inGrid(gridOf(k), A.places[4u * k], A.places[4u * k + 1u].xyz, at3(x), A.rRef * (1.1 + 0.5 * A.window))) { continue; }
        if ((x.w & ASLEEP) != 0u) { W[A.wake + id.x] = 1u; }
        W[A.calm + id.x] = 0u;
    }
}

@compute @workgroup_size(64) fn contacts(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    var i = id.x;
    if (A.compacted != 0u) {
        if (i >= W[A.activeCount]) { return; }
        i = W[A.active0 + i];
    }
    let xi = X[A.pos + i];
    let wi = xi.w;
    if ((wi & ASLEEP) != 0u) { return; }
    let pi = at3(xi);
    let mi = unpackMove(M[A.moved + i]);
    let spins = DRY_SAND || (wi & NOSPIN) == 0u;
    var si = vec3f(0.0);
    if (spins) { si = unpackMove(M[A.spin + i]); }
    let ri = radiusOf(wi);
    let massi = contactMass(i, wi);
    let mati = A.mat[select(materialOf(wi), 0u, DRY_SAND)];
    let model = select(0u, u32(mati.model), SPECIAL);
    let crowd = crowdOf(wi);
    let crowdi = max(crowd, 4.0);
    let slipScale = 1024.0 / A.rRef;
    let slipUnscale = A.rRef * (1.0 / 1024.0);
    let had = W[A.known + i];

    var delta = vec3f(0.0);
    var twist = vec3f(0.0);
    var overlapSum = 0.0;
    var has = 0u;
    var touching = 0u;
    var held = 0u;
    for (var slots = W[A.used0 + i]; slots != 0u; slots &= slots - 1u) {
        let t = countTrailingZeros(slots);
        let row = t * A.cap + i;
        let j = R[A.list + row];
        let xj = X[A.pos + j];
        let wj = xj.w;
        let now = mi - unpackMove(M[A.moved + j]);
        let d = (pi - at3(xj)) + now;
        let d2 = dot3(d, d);
        let rj = radiusOf(wj);
        let sum = ri + rj;
        let same = SPECIAL && materialOf(wi) == materialOf(wj);
        let mud = same && model == MUD;
        // Links carry the load inside a piece of flesh, which gets thinner where it's pulled
        let rs = select(sum, sum * FLESH_CORE, same && model == FLESH);
        let matj = A.mat[select(materialOf(wj), 0u, DRY_SAND)];
        let remembered = ((had >> t) & 1u) != 0u;
        let stick = select(min(mati.stick, matj.stick), 0.0, DRY_SAND);
        let tear = select(min(mati.stickBreak, matj.stickBreak), 0.0, DRY_SAND);
        let stiff = min(mati.stiff, matj.stiff);
        let spring = A.contactK * stiff * stiff;
        let rest = 1.0 / stiff - 1.0;
        if (d2 >= rs * rs && !(remembered && stick > 0.0 && d2 < rs * rs * (1.0 + tear) * (1.0 + tear))) { continue; }
        if (d2 < 1e-16) { continue; }

        let inv = inverseSqrt(d2);
        let dist = d2 * inv;
        let overlap = rs - dist;
        let nrm = d * inv;
        let share = massi / (massi + contactMass(j, wj));
        let soft = 1.0 / max(crowdi, crowdOf(wj));
        let closing = dot3(now, nrm);
        var sj = vec3f(0.0);
        if ((wj & (ASLEEP | NOSPIN)) == 0u) { sj = unpackMove(M[A.spin + j]); }
        let arm = dist / sum;
        let slide = less3(less3(now, nrm, closing), cross(si + sj, nrm), arm);
        let touches = overlap > 0.0;
        var push = soft * (select(A.contactK * stick, spring, touches) * overlap -
                           (A.contactDamp * stiff + select(0.0, spring * rest, touches)) * closing);
        var most = 0.0;
        if (mud) {
            let perPa = contactMove(ri, rj, mati.density * SAND_DENSITY);
            most = perPa * shearStress(len3(slide) / (A.dt * sum), mati.strength);
            if (overlap < 0.0) { push = max(soft * (spring * overlap - A.contactDamp * stiff * closing), -perPa * SUCTION * mati.strength); }
        }
        push = min(push, max(A.partMove - closing, 0.0));
        if (stick == 0.0) { push = max(push, 0.0); }
        let hold = soft * A.contactK * stick * tear * rs;
        let grip = select(0.5 * (mati.friction + matj.friction) * (max(push, 0.0) + hold), most, mud);
        let kt = A.frictionK * stiff * stiff * soft;

        var slid = 0u;
        var rolled = 0u;
        let rolls = DRY_SAND || (wi & wj & NOSPIN) == 0u;
        // Not inside a linked object: its links already hold neighbors in place, and when it turns or flexes the
        // remembered slip would pump energy into them until it bursts
        let inside = !DRY_SAND && mati.bonded > 0.0 && materialOf(wi) == materialOf(wj);
        if (remembered && !inside) { slid = R[A.hist + row]; }
        if (remembered && rolls) { rolled = R[A.roll + row]; }
        var slip = slide + unpackSlip(slid, slipUnscale);
        slip = clampLength(less3(slip, nrm, dot3(slip, nrm)), grip / kt);
        let noise = scramble(((min(i, j) * 0x85ebca6bu) ^ scramble(max(i, j))) + A.seed * 0x9e3779b9u);
        R[A.hist + row] = packSlip(slip, slipScale, noise, i > j);
        has |= 1u << t;

        let damp = A.frictionDamp * stiff * soft + kt * rest;
        let drag = clampLength(slip * kt + slide * damp, grip);
        if (mud && dot3(drag, drag) < 0.9 * most * most) { held += 1u; }       // not flowing
        delta += (nrm * push - drag) * share;
        if (rolls) {
            let lever = rj / sum;
            let rolling = si * lever - sj * (1.0 - lever);
            let brake = max(mati.rolling, matj.rolling) * (max(push, 0.0) + hold);
            let lag = clampLength(rolling + unpackSlip(rolled, slipUnscale), brake / kt);
            R[A.roll + row] = packSlip(lag, slipScale, noise * 0x9e3779b1u, i > j);
            let resist = clampLength(lag * kt + rolling * damp, brake);
            twist += (cross(nrm, drag) * arm - resist * lever) * share;
        }
        overlapSum += max(overlap, 0.0);
        touching += 1u;
    }
    if (has != had) { W[A.known + i] = has; }

    var m = Motion(mi + clampLength(delta, 0.3 * ri), si + clampLength(twist, 0.3 * ri) * SPIN_GAIN);
    if (model == MUD && touching >= 4u) {
        m.moved *= 1.0 - min(MUD_LOSS * f32(held) / f32(touching) * len3(delta) / (len3(m.moved) + CALM * A.dt), 0.5);
    }
    if (SOLID) { m = colliders(pi, ri, m, mati.rolling, spins); }
    if (A.ground != 0u) { m = wall(m, vec3f(0.0), vec3f(0.0), vec3f(0.0, 1.0, 0.0), A.floor0 + ri - (pi.y + m.moved.y), A.wallMu, mati.rolling, spins); }
    if (A.ballRadius > 0.0) {
        let d = pi + m.moved - vec3f(A.ballX, A.ballY, A.ballZ);
        let l = len3(d);
        if (l < A.ballRadius + ri && l > 1e-6) {
            m = wall(m, vec3f(A.ballGoX, A.ballGoY, A.ballGoZ), vec3f(0.0), d * (1.0 / l), A.ballRadius + ri - l, 0.4, mati.rolling, spins);
        }
    }
    let go = clampLength(m.moved, MAX_TRAVEL * ri);
    let squeeze = overlapSum / (2.0 * ri * f32(max(touching, 1u)));
    let rebound = clamp((squeeze - 0.03) * 14.0, 0.0, 1.0) * min(len3(go) * A.invFast, 1.0);
    let keep = A.drag * (1.0 - A.squeezeDrag * rebound);
    var next = go * keep;
    if ((wi & GRABBED) == 0u) { next.y -= A.gdt2; }
    let n = f32(touching);
    let cr = crowd + (n - crowd) * select(1.0 / 64.0, 0.25, n > crowd);
    var wo = (wi & 0xffffu) | (min(u32(cr * CROWD_SCALE + 0.5), 0xffffu) << 16u);
    if (model == SNOW && touching != 0u) {
        let key = W[A.identity + i];
        let strain = compacted(bitcast<f32>(W[A.compaction + key]), squeeze);
        W[A.compaction + key] = bitcast<u32>(strain);
        wo = (wo & ~255u) | max(1u, u32(f32(W[A.initialSize + key]) * (1.0 - strain) + 0.5));
    }
    X[A.pos2 + i] = put3(pi + go, wo);
    M[A.moved2 + i] = packMove(next, roundingMove());
    if (spins) { M[A.spin2 + i] = packMove(clampLength(m.spin, MAX_TRAVEL * ri) * keep, roundingSpin()); }
    if (A.last0 != 0u) { W[A.pressure + i] = bitcast<u32>(squeeze); }
}

@compute @workgroup_size(64) fn grab(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= A.count) { return; }
    let x = X[A.pos + i];
    if ((x.w & (GRABBED | ASLEEP)) != GRABBED) { return; }
    let m = unpackMove(M[A.moved + i]);
    let want = (vec3f(A.aX, A.aY, A.aZ) + at3(X[A.grabOff + i]) - at3(x)) * (15.0 * A.dt);
    M[A.moved + i] = packMove(m + (want - m) * A.grabRate, roundingMove());
}

// ---------------------------------------------------------------- sleeping
fn motion2(w: u32, i: u32) -> f32 {
    let m = motionOf(w, unpackMove(M[A.moved + i]));
    if ((w & (ASLEEP | NOSPIN)) != 0u) { return dot3(m, m); }
    let s = unpackMove(M[A.spin + i]);
    return dot3(m, m) + dot3(s, s) * (1.0 / SPIN_GAIN);
}
@compute @workgroup_size(64) fn wakeNeighbors(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= A.count) { return; }
    var i = id.x;
    if (A.compacted != 0u) {
        if (i >= W[A.activeCount]) { return; }
        i = W[A.active0 + i];
    }
    if (W[A.flag + i] == 0u) { return; }
    let w = X[A.pos + i].w;
    if ((w & ASLEEP) != 0u || motion2(w, i) < 6.0 * A.calmMove * A.calmMove) { return; }
    for (var slots = W[A.used0 + i]; slots != 0u; slots &= slots - 1u) {
        let j = R[A.list + countTrailingZeros(slots) * A.cap + i];
        if ((X[A.pos + j].w & ASLEEP) != 0u) { W[A.wake + j] = 1u; }
    }
}
@compute @workgroup_size(64) fn sleepAndCount(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= A.count) { return; }
    let x = X[A.pos + i];
    var w = x.w;
    var mv = M[A.moved + i];
    if ((w & PINNED) != 0u) {
        W[A.wake + i] = 0u;
    } else if ((w & ASLEEP) != 0u) {
        var up = A.wakeAll != 0u || W[A.wake + i] != 0u || (w & GRABBED) != 0u;
        if (A.ballRadius > 0.0) {
            let d = at3(x) - vec3f(A.ballX, A.ballY, A.ballZ);
            let r = A.ballRadius + 8.0 * A.rRef;
            up = up || dot3(d, d) < r * r;
        }
        if (up) {
            w &= ~ASLEEP;
            X[A.pos + i].w = w;
            mv = packMove(vec3f(0.0, -A.gdt2, 0.0), vec3f(0.5));
            M[A.moved + i] = mv;
            M[A.spin + i] = vec2u(0u);
            W[A.calm + i] = 0u;
        }
        W[A.wake + i] = select(0u, WOKEN, up);
    } else {
        if (i < A.u1) {
            W[A.calm + i] = select(0u, min(W[A.calm + i] + A.calmAdd, 255u), motion2(w, i) < A.calmMove * A.calmMove);
        }
        if (W[A.calm + i] >= A.calmLimit && (w & GRABBED) == 0u) {
            w |= ASLEEP;
            X[A.pos + i].w = w;
            X[A.pos2 + i] = vec4u(x.xyz, w);
            mv = vec2u(0u);
            M[A.moved + i] = mv;
            M[A.moved2 + i] = mv;
        }
    }
    if (A.compacted != 0u && A.reordered == 0u) { W[A.flag + i] = select(0u, 1u, (w & ASLEEP) == 0u); }
    let h = cellIndex(at3(x) + unpackMove(mv));
    W[A.cell + i] = h;
    W[A.slot + i] = atomicAdd(&C[A.cellStart + h], 1u);
}

// ---------------------------------------------------------------- prefix sum, in blocks of 1024
// u0: how many, from and to: where in C. u2: the numbers are in W instead. u1: add what scanUp left for the block
var<workgroup> part: array<u32, 256>;
var<workgroup> total: atomic<u32>;
fn number(i: u32) -> u32 {
    if (i >= A.u0) { return 0u; }
    if (A.u2 != 0u) { return W[A.src + i]; }
    return atomicLoad(&C[A.src + i]);
}
@compute @workgroup_size(256) fn scanUp(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
    let first = g.x * 1024u + l * 4u;
    atomicAdd(&total, number(first) + number(first + 1u) + number(first + 2u) + number(first + 3u));
    workgroupBarrier();
    if (l == 0u) { atomicStore(&C[A.dst + g.x], atomicLoad(&total)); }
}
@compute @workgroup_size(256) fn scanDown(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
    let first = g.x * 1024u + l * 4u;
    let v = vec4u(number(first), number(first + 1u), number(first + 2u), number(first + 3u));
    part[l] = v.x + v.y + v.z + v.w;
    workgroupBarrier();
    for (var half = 1u; half < 256u; half *= 2u) {        // the upper half of each pair adds the end of the lower one
        if ((l & half) != 0u) { part[l] += part[(l & ~(2u * half - 1u)) + half - 1u]; }
        workgroupBarrier();
    }
    var before = part[l] - (v.x + v.y + v.z + v.w);
    if (A.u1 != 0u) { before += atomicLoad(&C[A.dst + g.x]); }
    for (var k = 0u; k < 4u; k++) {
        if (first + k < A.u0) {
            if (A.u2 != 0u) { W[A.src + first + k] = before; } else { atomicStore(&C[A.src + first + k], before); }
        }
        before += v[k];
    }
}
@compute @workgroup_size(256) fn clearCells(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < A.count) { atomicStore(&C[A.dst + id.x], 0u); }
}
@compute @workgroup_size(256) fn clearWake(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < A.count) { W[A.wake + id.x] = 0u; }
}

// ---------------------------------------------------------------- sorting
@compute @workgroup_size(64) fn sortGrains(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= A.count) { return; }
    let s = atomicLoad(&C[A.cellStart + W[A.cell + i]]) + W[A.slot + i];
    let x = X[A.pos + i];
    let mv = M[A.moved + i];
    X[A.sorted + s] = put3(at3(x) + unpackMove(mv), x.w);
    W[A.order + s] = i;
    if (A.reordered == 0u) { return; }
    W[A.inv + i] = s;
    X[A.pos2 + s] = x;
    M[A.moved2 + s] = mv;
    M[A.spin2 + s] = M[A.spin + i];
    W[A.phase2 + s] = W[A.phase + i];
    W[A.pressure2 + s] = W[A.pressure + i];
    W[A.calm2 + s] = W[A.calm + i];
    W[A.identity2 + s] = W[A.identity + i];
    if (A.compacted != 0u) { W[A.flag + s] = select(0u, 1u, (x.w & ASLEEP) == 0u); }
}
@compute @workgroup_size(64) fn flagsToWords(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i < A.n) { W[A.slot + i] = W[A.flag + i]; } else if (i == A.n) { W[A.slot + i] = 0u; }
}
@compute @workgroup_size(64) fn compactActive(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i == A.n) { W[A.activeCount] = W[A.slot + i]; }
    if (i < A.n && W[A.flag + i] != 0u) { W[A.active0 + W[A.slot + i]] = i; }
}
@compute @workgroup_size(64) fn permuteWake(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < A.count) { W[A.wake2 + id.x] = W[A.wake + W[A.order + id.x]]; }
}
@compute @workgroup_size(64) fn carryRoll(@builtin(global_invocation_id) id: vec3u) {
    let s = id.x;
    if (s >= A.count) { return; }
    let i = W[A.order + s];
    var row = 0u;
    var slots = W[A.used2 + i];
    for (var kept = W[A.known + s]; kept != 0u; kept >>= 1u) {
        if ((kept & 1u) != 0u) { R[A.list2 + row * A.cap + s] = R[A.roll + countTrailingZeros(slots) * A.cap + i]; }
        slots &= slots - 1u;
        row++;
    }
}

// ---------------------------------------------------------------- neighbor lists
// After a reorder (REMAP) the offsets with a 2 are those of the rows in the old order
fn carrySleeper(s: u32, xi: vec4u) {       // its row goes along, without holes
    X[A.pos2 + s] = xi;
    M[A.moved2 + s] = vec2u(0u);
    let i = W[A.order + s];
    let k = W[A.known2 + i];
    var m = 0u;
    var kept = 0u;
    for (var slots = W[A.used2 + i]; slots != 0u; slots &= slots - 1u) {
        let t = countTrailingZeros(slots);
        R[A.list + m * A.cap + s] = W[A.inv + R[A.list2 + t * A.cap + i]];
        if (((k >> t) & 1u) != 0u) { R[A.hist + m * A.cap + s] = R[A.hist2 + t * A.cap + i]; kept |= 1u << m; }
        m++;
    }
    W[A.used0 + s] = (1u << m) - 1u;
    W[A.known + s] = kept;
}
@compute @workgroup_size(64) fn build(@builtin(global_invocation_id) id: vec3u) {
    let me = id.x;
    if (me >= A.count) { return; }
    let xi = X[A.sorted + me];
    let wi = xi.w;
    if ((wi & ASLEEP) != 0u) {
        if (REMAP) { carrySleeper(me, xi); }
        return;
    }
    let own = W[A.order + me];
    let i = select(own, me, REMAP);
    let src = own;                         // where its row was
    var canWake = false;
    let x = at3(xi);
    let mi = unpackMove(M[A.moved + i]);
    let ri = radiusOf(wi);
    let sticks = A.mat[materialOf(wi)].stickBreak;
    let had = W[select(A.used0, A.used2, REMAP) + src];
    let reserved = select(had, (1u << countOneBits(had)) - 1u, REMAP);
    let ids = select(A.list, A.list2, REMAP);
    var prev: array<u32, NEAR>;
    for (var slots = had; slots != 0u; slots &= slots - 1u) {
        let t = countTrailingZeros(slots);
        prev[t] = R[ids + t * A.cap + src];
    }
    var keep = 0u;
    var fresh = 0u;
    let limit = (ri + A.rRef) * A.reach;
    let center = cellIndex(x);
    for (var around = 0u; around < 9u; around++) {
        let row = (center + (around / 3u - 1u) * A.strideY + (around % 3u - 1u) * A.strideZ - 1u) & A.mask;
        // Three buckets in a row, which can wrap around the end of the table
        let start = atomicLoad(&C[A.cellStart + row]);
        let stop = atomicLoad(&C[A.cellStart + ((row + 3u) & A.mask)]) + select(0u, A.n, row + 3u > A.mask);
        for (var at = start; at < stop; at++) {
            let s = select(at - A.n, at, at < A.n);
            let q = X[A.sorted + s];
            let d = x - at3(q);
            let d2 = dot3(d, d);
            if (d2 >= limit * limit || s == me) { continue; }
            let wj = q.w;
            let was = W[A.order + s];
            let j = select(was, s, REMAP);
            let rs = ri + radiusOf(wj);
            let close = rs * (1.0 + SLACK + min(sticks, A.mat[materialOf(wj)].stickBreak));
            if (d2 > close * close) {      // listed only if it can get here before the next rebuild
                if (d2 >= rs * rs * A.reach * A.reach) { continue; }
                let coming = -dot3(mi - unpackMove(M[A.moved + j]), d);
                if (coming <= 0.0) { continue; }
                let dist = sqrt(d2);
                if (dist - coming / dist * A.window > close) { continue; }
            }
            canWake = canWake || (wj & ASLEEP) != 0u;
            var bit = 0u;
            for (var left = had & ~keep; left != 0u; left &= left - 1u) {
                if (prev[countTrailingZeros(left)] == was) { bit = left & (0u - left); break; }
            }
            if (bit != 0u) {
                keep |= bit;
                if (REMAP) { R[A.list + countOneBits(had & (bit - 1u)) * A.cap + i] = j; }
                continue;
            }
            let open = ~(reserved | fresh) & ALL_SLOTS;
            if (open == 0u) { continue; }  // full, only happens when grains are badly crushed
            R[A.list + countTrailingZeros(open) * A.cap + i] = j;
            fresh |= open & (0u - open);
        }
    }
    W[A.flag + i] = select(0u, 1u, canWake);
    if (REMAP) {
        let remembered = W[A.known2 + src];
        var keptHistory = 0u;
        var stayed = 0u;
        for (var left = keep; left != 0u; left &= left - 1u) {
            let t = countTrailingZeros(left);
            let row = countOneBits(had & ((1u << t) - 1u));
            stayed |= 1u << row;
            if (((remembered >> t) & 1u) != 0u) { R[A.hist + row * A.cap + i] = R[A.hist2 + t * A.cap + src]; keptHistory |= 1u << row; }
        }
        W[A.known + i] = keptHistory;
        W[A.used0 + i] = fresh | stayed;
        return;
    }
    let now = keep | fresh;
    if (now == had) { return; }
    W[A.used0 + i] = now;
    W[A.known + i] &= keep;
}

// Friction memory of a sleeper stood still while its neighbors went on. Match the two copies when it wakes
@compute @workgroup_size(64) fn matchSlip(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= A.count || W[A.wake + i] != WOKEN) { return; }
    var drop = 0u;
    var gain = 0u;
    for (var slots = W[A.used0 + i]; slots != 0u; slots &= slots - 1u) {
        let t = countTrailingZeros(slots);
        let j = R[A.list + t * A.cap + i];
        if ((X[A.pos + j].w & ASLEEP) != 0u || (W[A.wake + j] == WOKEN && i > j)) { continue; }
        drop |= 1u << t;
        for (var other = W[A.used0 + j]; other != 0u; other &= other - 1u) {
            let u = countTrailingZeros(other);
            if (R[A.list + u * A.cap + j] != i) { continue; }
            if (((W[A.known + j] >> u) & 1u) != 0u) {
                R[A.hist + t * A.cap + i] = oppositeSlip(R[A.hist + u * A.cap + j]);
                R[A.roll + t * A.cap + i] = oppositeSlip(R[A.roll + u * A.cap + j]);
                gain |= 1u << t;
            }
            break;
        }
    }
    if (drop != 0u) { W[A.known + i] = (W[A.known + i] & ~drop) | gain; }
}
// Contacts with friction memory into the lowest slots, so the threads of a SIMD group do the same work together
@compute @workgroup_size(64) fn orderSlots(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= A.count) { return; }
    let u = W[A.used0 + i];
    let k = W[A.known + i] & u;
    if ((u & (u + 1u)) == 0u && (k & (k + 1u)) == 0u) { return; }
    var row: array<vec3u, NEAR>;
    for (var s = u; s != 0u; s &= s - 1u) {
        let t = countTrailingZeros(s);
        let at = t * A.cap + i;
        row[t] = vec3u(R[A.list + at], R[A.hist + at], R[A.roll + at]);
    }
    var to = 0u;
    for (var s = k; s != 0u; s &= s - 1u) {
        let t = countTrailingZeros(s);
        let at = to * A.cap + i;
        R[A.list + at] = row[t].x;
        R[A.hist + at] = row[t].y;
        R[A.roll + at] = row[t].z;
        to++;
    }
    let kept = to;
    for (var s = u & ~k; s != 0u; s &= s - 1u) {
        R[A.list + to * A.cap + i] = row[countTrailingZeros(s)].x;
        to++;
    }
    W[A.used0 + i] = (1u << to) - 1u;
    W[A.known + i] = (1u << kept) - 1u;
}

// Keeps speeds the same when the substep length or gravity changes. aX: ratio of the lengths, aY: gravity before
@compute @workgroup_size(64) fn rescale(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= A.count || (X[A.pos + i].w & (ASLEEP | PINNED)) != 0u) { return; }
    var m = unpackMove(M[A.moved + i]);
    m.y += A.aY;
    m *= A.aX;
    m.y -= A.gdt2;
    M[A.moved + i] = packMove(m, vec3f(0.5));
    M[A.spin + i] = packMove(unpackMove(M[A.spin + i]) * A.aX, vec3f(0.5));
}

// ---------------------------------------------------------------- statistics and mouse
struct Sums { speed: f32, fastest: f32, top: f32, awake: u32, bad: u32, reach: vec4f }
var<workgroup> sums: array<Sums, 256>;
@compute @workgroup_size(256) fn collectStats(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) l: u32) {
    let i = id.x;
    var s = Sums();
    if (i < A.count) {
        let x = X[A.pos + i];
        let p = at3(x);
        s.awake = select(0u, 1u, (x.w & ASLEEP) == 0u);
        if (all(abs(p) < vec3f(1e3))) {
            s.speed = len3(motionOf(x.w, unpackMove(M[A.moved + i]))) * A.invDt;
            s.fastest = s.speed;
            s.top = p.y - A.floor0;
            s.reach = max(vec4f(-p.x, p.x, -p.z, p.z), vec4f(0.0));
        } else { s.bad = 1u; }
    }
    sums[l] = s;
    workgroupBarrier();
    if (l != 0u) { return; }
    for (var k = 1u; k < 256u; k++) {
        let o = sums[k];
        s.speed += o.speed;
        s.fastest = max(s.fastest, o.fastest);
        s.top = max(s.top, o.top);
        s.awake += o.awake;
        s.bad += o.bad;
        s.reach = max(s.reach, o.reach);
    }
    atomicMax(&C[A.stats], bitcast<u32>(max(s.top, 0.0)));
    atomicMax(&C[A.stats + 1u], bitcast<u32>(s.fastest));
    atomicAdd(&C[A.stats + 2u], u32(s.speed * (4096.0 / 256.0) + 0.5));     // there are no atomic floats
    atomicAdd(&C[A.stats + 3u], s.awake);
    atomicAdd(&C[A.stats + 4u], s.bad);
    for (var k = 0u; k < 4u; k++) { atomicMax(&C[A.stats + 5u + k], bitcast<u32>(s.reach[k])); }
}
// a: start of the ray, b: its direction, widen: of the grains
@compute @workgroup_size(64) fn pick(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= A.count) { return; }
    let x = X[A.pos + i];
    let d = at3(x) - vec3f(A.aX, A.aY, A.aZ);
    let dir = vec3f(A.bX, A.bY, A.bZ);
    let t = dot3(d, dir);
    let off = d - dir * t;
    if (t <= 0.0) { return; }
    for (var k = 0u; k < 2u; k++) {
        let r = radiusOf(x.w) * select(1.2, 4.0, k == 1u);
        if (dot3(off, off) < r * r) { atomicMin(&C[A.dst + k], bitcast<u32>(t)); }
    }
}
@compute @workgroup_size(64) fn tagGrains(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= A.count) { return; }
    let x = X[A.pos + i];
    let d = at3(x) - vec3f(A.aX, A.aY, A.aZ);
    if (dot3(d, d) >= A.bX * A.bX) { return; }
    X[A.pos + i].w = x.w | GRABBED;
    X[A.grabOff + i] = put3(d, 0u);
}
@compute @workgroup_size(64) fn untagGrains(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < A.count) { X[A.pos + id.x].w &= ~GRABBED; }
}
