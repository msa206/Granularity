// What the surfaces look like. From metal/skin.metal and metal/light.h, which have it from shaders/skin.* and noise.glsl.
// This goes after render.wgsl
@group(0) @binding(4) var<storage, read> S: array<u32>;       // the buffers of skin.wgsl
@group(0) @binding(5) var<storage, read> V: array<vec4u>;

// What a shiny surface mirrors: a bright sky with a large soft lamp in it, and the dark floor
fn studio(d: vec3f, rough: f32) -> vec3f {
    let soft = 0.05 + 0.6 * rough;
    let sky = mix(SKY, 2.0 * SKY, saturate(d.y));
    let lamp = smoothstep(0.80 - soft, 0.80 + soft, dot(d, normalize(vec3f(-0.50, 0.72, -0.48))));
    return mix(vec3f(0.05, 0.048, 0.045), sky, smoothstep(-soft, soft, d.y)) + vec3f(1.3, 1.4, 1.5) * lamp;
}
// Highlight of the sun and the mirrored surroundings. rough: 0 to 1, f0: part reflected head-on
fn gloss(n: vec3f, toEye: vec3f, rough: f32, f0: f32, shadow: f32) -> vec3f {
    let l = F.toLight.xyz;
    let h = normalize(l + toEye);
    let a = rough * rough;
    let a2 = a * a;
    let nl = max(dot(n, l), 0.0);
    let nv = max(dot(n, toEye), 1e-3);
    let nh = max(dot(n, h), 0.0);
    let d = nh * nh * (a2 - 1.0) + 1.0;
    let spread = a2 / (3.14159265 * d * d);
    let seen = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-4);
    let rim = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, l), 0.0), 5.0);
    let edge = f0 + (max(1.0 - rough, f0) - f0) * pow(1.0 - max(nv, 0.1), 5.0);    // single pixels at a rim would sparkle
    return vec3f(2.3, 2.15, 1.9) * 3.14159265 * spread * seen * rim * nl * shadow + studio(reflect(-toEye, n), rough) * edge;
}

// Smooth random patterns, from 0 to 1
fn hash(p: vec3i) -> f32 {
    let q = vec3u(p) * vec3u(1597334673u, 3812015801u, 2798796415u);
    var h = q.x ^ q.y ^ q.z;
    h = (h ^ (h >> 15u)) * 2246822519u;
    return f32((h ^ (h >> 13u)) >> 8u) * (1.0 / 16777216.0);
}
fn noise(p: vec3f) -> f32 {
    let c = floor(p);
    var t = p - c;
    let i = vec3i(c);
    t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let a = vec4f(hash(i), hash(i + vec3i(0, 1, 0)), hash(i + vec3i(0, 0, 1)), hash(i + vec3i(0, 1, 1)));
    let b = vec4f(hash(i + vec3i(1, 0, 0)), hash(i + vec3i(1, 1, 0)), hash(i + vec3i(1, 0, 1)), hash(i + vec3i(1, 1, 1)));
    let m = mix(a, b, t.x);
    let y = mix(m.xz, m.yw, t.y);
    return mix(y.x, y.y, t.z);
}
// Turned from one size to the next, which hides the grid it's made from
fn clouds(at: vec3f) -> f32 {
    let turn = mat3x3f(vec3f(0.0, 0.8, 0.6), vec3f(-0.8, 0.36, -0.48), vec3f(-0.6, -0.48, 0.64));
    var p = turn * at;
    var sum = 0.5 * noise(p);
    p = turn * p * 2.03;
    sum += 0.3 * noise(p);
    p = turn * p * 2.01;
    return sum + 0.2 * noise(p);
}
// How much of a pattern can be seen: none once a pixel is as wide as one of its waves
fn visible(p: vec3f) -> f32 {
    let w = fwidth(p);
    return 1.0 - smoothstep(0.35, 1.0, max(w.x, max(w.y, w.z)));
}
// The normal of a surface with this height on top of it, in meters
fn bumped(p: vec3f, n: vec3f, height: f32) -> vec3f {
    let x = dpdx(p);
    let y = dpdy(p);
    let a = cross(y, n);
    let b = cross(n, x);
    let area = dot(x, a);
    return normalize(abs(area) * n - sign(area) * (dpdx(height) * a + dpdy(height) * b));
}
fn wayOf(bits: u32) -> vec3f {             // as packed by packWay()
    let o = unpack2x16snorm(bits);
    let n = vec3f(o.x, 1.0 - abs(o.x) - abs(o.y), o.y);
    if (n.y >= 0.0) { return n; }
    let q = (1.0 - abs(n.zx)) * select(vec2f(1.0), vec2f(-1.0), n.xz < vec2f(0.0));
    return vec3f(q.x, n.y, q.y);
}

struct Skin {
    @builtin(position) at: vec4f,
    @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) body: vec3f, @location(3) turnedX: vec3f, @location(4) turnedY: vec3f,
    @location(5) @interpolate(flat) albedo: vec3f, @location(6) @interpolate(flat) perMeter: f32, @location(7) @interpolate(flat) look: u32,
    @location(8) paint: vec4f,
}
fn skinCorner(id: u32) -> u32 { return S[F.skinQuad + 4u * (id / 6u) + array(0u, 1u, 2u, 0u, 2u, 3u)[id % 6u]]; }
@vertex fn skinVertex(@builtin(vertex_index) id: u32) -> Skin {
    let v = skinCorner(id);
    let a = V[F.skinVertex + 3u * v];
    let b = V[F.skinVertex + 3u * v + 1u];
    let c = V[F.skinVertex + 3u * v + 2u];
    var o: Skin;
    o.world = bitcast<vec3f>(V[F.skinAt + v].xyz);
    o.normal = wayOf(a.x);
    o.turnedX = normalize(wayOf(c.x));
    o.turnedY = normalize(wayOf(c.y));
    o.body = bitcast<vec3f>(b.xyz);
    o.perMeter = bitcast<f32>(a.w);
    o.albedo = pow(unpack4x8unorm(a.y).rgb, vec3f(2.2));
    o.look = a.y >> 24u;
    o.paint = unpack4x8unorm(a.z);
    o.at = F.viewProj * vec4f(o.world, 1.0);
    return o;
}
@vertex fn skinShadow(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    return vec4f(shadowPlace(bitcast<vec3f>(V[F.skinAt + skinCorner(id)].xyz)).at, 1.0);
}

struct Lit { color: vec3f, n: vec3f }
// Raw meat, with fibers along x. paint: how light the bundle of fibers is, how far it is to the next one, the layer
// (skin, fat, then muscle), and whether it's torn open here
fn flesh(in: Skin, front: bool, normal: vec3f, toEye: vec3f) -> Lit {
    let grain = F.boxMin.w;
    let body = in.body;
    let threads = body * vec3f(0.7, 7.0, 7.0);
    let hairs = body * vec3f(1.8, 21.0, 21.0);
    let dots = body * 11.0;
    let pores = body * 34.0;
    let clear = visible(threads);
    let fine = visible(hairs);
    let near = visible(dots);
    let close = visible(pores);
    let strand = mix(0.5, noise(threads), clear);
    let hair = mix(0.5, noise(hairs), fine);
    let speck = mix(0.5, noise(dots), near);
    let pore = mix(0.5, noise(pores), close);
    let cloud = clouds(body * vec3f(0.5, 1.1, 1.1) + 7.0);
    let patches = clouds(body * vec3f(1.6, 2.6, 2.6) + 31.0);
    let torn = smoothstep(0.35, 0.8, in.paint.a);
    let layer = 4.0 * in.paint.b + 0.5 * (patches - 0.5) + 0.12 * (speck - 0.5);

    let muscle = smoothstep(1.92, 2.05, layer);
    let skin = 1.0 - smoothstep(0.92, 1.0, 4.0 * in.paint.b + 0.10 * (speck - 0.5));
    let line = in.paint.g + 0.30 * (patches - 0.5) + 0.14 * (strand - 0.5);
    let white = (1.0 - smoothstep(0.02, 0.05 + 0.45 * max(cloud - 0.42, 0.0), line)) * mix(0.75, 0.30 * strand, torn);

    var red = in.albedo * mix(0.55, 1.0, in.paint.r) * mix(0.55, 1.15, strand) * mix(0.75, 1.15, hair);
    red = mix(red, 0.08 + in.albedo, 0.4 * smoothstep(0.55, 0.95, strand * 0.6 + hair * 0.5) * (1.0 - 0.7 * torn));
    let film = mix(vec3f(0.42, 0.22, 0.18), vec3f(0.55, 0.38, 0.31), speck);
    let fat = mix(vec3f(0.50, 0.28, 0.16), vec3f(0.60, 0.44, 0.28), patches) * mix(0.80, 1.05, speck);
    let hide = mix(vec3f(0.42, 0.155, 0.10), vec3f(0.52, 0.275, 0.185), smoothstep(0.25, 0.75, 0.7 * cloud + 0.3 * patches))
        * mix(0.82, 1.08, 0.4 * speck + 0.6 * pore);
    var c = mix(mix(fat, mix(red, film, white), muscle), hide, skin);
    // Blood gets everywhere it has torn, most of it into the streaks of the fat
    let blood = torn * mix(1.0, 0.5, muscle) * (1.0 - 0.6 * skin) * smoothstep(0.35, 0.62, 0.55 * cloud + 0.25 * patches + 0.2 * strand);
    c = mix(c, 0.5 * in.albedo + 0.75 * c * sqrt(in.albedo), blood);

    var relief = muscle * (0.30 * clear * strand + 0.10 * fine * hair - 0.45 * white) + (1.0 - muscle) * (1.0 - skin) * 0.5 * (patches + 0.25 * speck);
    relief += skin * (0.10 * near * speck + 0.05 * close * pore + 0.25 * patches);
    let n = bumped(in.world, normal, relief * 0.55 * grain * mix(1.0, 1.6, torn));

    // Light goes some way into it, red the furthest, and comes out around the edges of shadows
    let shadow = shadowAt(in.world + n * grain * 0.6);
    let sun = dot(n, F.toLight.xyz);
    let deep = vec3f(0.42, 0.13, 0.10);
    var lit = saturate((sun + deep) / (1.0 + deep));
    lit *= mix(pow(vec3f(shadow), vec3f(0.6, 1.0, 1.1)), vec3f(shadow), 0.4);
    let sky = mix(vec3f(0.17, 0.11, 0.09), vec3f(0.40, 0.39, 0.44), n.y * 0.5 + 0.5);
    let matt = c * (vec3f(2.3, 2.15, 1.9) * lit + sky);
    if (!front) { return Lit(0.5 * matt, n); }         // the inside of a part that is folded into itself
    let wet = mix(mix(0.24, 0.34, patches), 0.20, torn) + 0.20 * skin;
    return Lit(matt + gloss(n, toEye, wet, 0.04, shadow) * mix(1.0, 0.5, skin) * mix(0.5, 1.0, shadow), n);
}
// Lets light through, less of it the longer its way is. In a block that way ends at the other sides, whose edges
// show. How it is turned comes from the grains around: that of single triangles flickers where they get squashed.
// Any other shape counts as a ball
fn jelly(in: Skin, n: vec3f, toEye: vec3f) -> vec3f {
    let shadow = shadowAt(in.world + n * F.boxMin.w * 0.6);
    let ray = refract(-toEye, n, 1.0 / 1.35);
    var deep = -dot(ray, n);
    if (in.paint.r > 0.0) {
        let x = normalize(in.turnedX);
        let z = normalize(cross(x, in.turnedY));
        let to = mix(n * dot(ray, n), ray, in.perMeter);       // only along the skin in sizes of the solid
        let way = normalize(vec3f(dot(to, x), dot(to, cross(z, x)), dot(to, z)));
        let ends = (0.5 * in.paint.rgb - in.body * sign(way)) / max(abs(way), vec3f(1e-4));
        deep = min(ends.x, min(ends.y, ends.z));
    }
    let clear = pow(in.albedo, vec3f(0.12 + 0.75 * clamp(deep, 0.0, 1.5)));
    let sun = dot(n, F.toLight.xyz);
    let beyond = 0.5 + 0.5 * dot(ray, F.toLight.xyz);
    let light = studio(ray, 0.6) + vec3f(2.3, 2.15, 1.9) * (0.12 + 0.18 * max(sun, 0.0) + 0.22 * beyond * beyond) * mix(0.4, 1.0, shadow);
    return clear * light + gloss(n, toEye, 0.09, 0.04, shadow);
}
// Fired clay: grainy, and lighter where it's freshly broken
fn brick(in: Skin, normal: vec3f) -> Lit {
    let grain = F.boxMin.w;
    let torn = smoothstep(0.3, 0.9, in.paint.a);
    let at = in.body * 60.0;
    let coarse = clouds(at * 0.35);
    let fine = mix(0.5, clouds(at * 2.3), visible(at * 2.3));
    let sandy = mix(0.5, noise(at * 5.0), visible(at * 5.0));
    let n = bumped(in.world, normal, (0.5 * coarse + 0.35 * fine + 0.10 * sandy) * grain * mix(0.12, 0.6, torn));
    let c = mix(vec3f(dot(in.albedo, vec3f(0.3, 0.6, 0.1))), in.albedo, 0.80) * mix(0.70, 1.10, coarse) * mix(0.82, 1.12, fine) * mix(0.90, 1.10, sandy);
    return Lit(shade(c * mix(0.85, 1.05, torn), n, shadowAt(in.world + n * grain * 0.6)), n);
}
// Threads over and under each other, and a soft shine at the edges
fn cloth(in: Skin, normal: vec3f, toEye: vec3f) -> Lit {
    let grain = F.boxMin.w;
    let t = in.body.xz * 520.0;
    let wide = fwidth(t);
    let seen = 1.0 - smoothstep(0.25, 0.7, max(wide.x, wide.y));
    let w = abs(fract(t) - 0.5) * 2.0;
    let over = ((i32(floor(t.x)) + i32(floor(t.y))) & 1) == 0;
    let strand = 1.0 - select(w.x * w.x, w.y * w.y, over);
    let n = bumped(in.world, normal, seen * strand * 0.06 * grain);
    let c = mix(vec3f(dot(in.albedo, vec3f(0.3, 0.6, 0.1))), in.albedo, 0.85) * 0.8 * mix(1.0, mix(0.62, 1.15, strand), seen)
        * mix(0.90, 1.08, noise(in.body * vec3f(40.0, 40.0, 7.0)));
    let shadow = shadowAt(in.world + n * grain * 0.6);
    let edge = pow(1.0 - max(dot(n, toEye), 0.0), 3.0);
    return Lit(shade(c, n, shadow) + 0.35 * edge * mix(c, vec3f(0.5), 0.3) * (0.4 + shadow), n);
}
@fragment fn skinFragment(in: Skin, @builtin(front_facing) front: bool) -> Picture {
    let kind = in.look & 127u;             // LOOKS in skin.js
    let sharp = (in.look & 128u) != 0u;
    let toEye = normalize(F.camPos.xyz - in.world);
    var n = normalize(in.normal);
    if (sharp) { n = normalize(cross(dpdy(in.world), dpdx(in.world))); } else if (!front) { n = -n; }
    if (dot(n, toEye) < 0.0) { n = normalize(n - toEye * dot(n, toEye) * select(1.02, 2.0, sharp)); }   // an edge seen past its rim
    var o = Lit(vec3f(0.0), n);
    switch (kind) {
        case 3u: { o = flesh(in, front, n, toEye); }
        case 5u: { o.color = jelly(in, n, toEye); }
        case 6u: { o = brick(in, n); }
        case 7u: { o = cloth(in, n, toEye); }
        default: {
            let shadow = shadowAt(in.world + n * F.boxMin.w * 0.6);
            o.color = shade(in.albedo, n, shadow);
            if (kind == 2u) { o.color = o.color * 0.75 + gloss(n, toEye, 0.30, 0.04, shadow); }
            if (kind == 4u) { o.color = o.color * 0.45 + gloss(n, toEye, 0.34, 0.40, shadow) * mix(vec3f(1.0), in.albedo * 2.0, 0.5); }
        }
    }
    return Picture(vec4f(o.color, 1.0), vec4f(o.n * 0.5 + 0.5, 1.0));
}

// ---------------------------------------------------------------- a collider, in the color that it has in the original
struct Solid { @builtin(position) at: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f }
fn turnedBy(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn solidCorner(id: u32) -> Solid {
    let v = V[id];
    let world = F.modelAt.xyz + turnedBy(F.modelTurn, bitcast<vec3f>(v.xyz));
    return Solid(F.viewProj * vec4f(world, 1.0), world, turnedBy(F.modelTurn, wayOf(v.w)));
}
@vertex fn modelVertex(@builtin(vertex_index) id: u32) -> Solid { return solidCorner(id); }
@fragment fn modelFragment(in: Solid) -> Picture {
    let toEye = normalize(F.camPos.xyz - in.world);
    var face = normalize(cross(dpdy(in.world), dpdx(in.world)));
    var n = normalize(in.normal);
    if (dot(face, toEye) < 0.0) { face = -face; }
    if (dot(n, face) < 0.0) { n = -n; }    // files don't always say which side is the outside
    let lit = shadowAt(in.world + face * 0.3 * F.boxMin.w);
    return Picture(vec4f(shade(vec3f(0.045, 0.235, 0.265), n, lit) + gloss(n, toEye, 0.45, 0.04, lit), 1.0), vec4f(n * 0.5 + 0.5, 1.0));
}
@vertex fn modelShadow(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    return vec4f(shadowPlace(F.modelAt.xyz + turnedBy(F.modelTurn, bitcast<vec3f>(V[id].xyz))).at, 1.0);
}

// ---------------------------------------------------------------- real surroundings
// They hide what is behind them, and darken where grains keep the light away. The rest of the camera's picture stays
struct Real { @builtin(position) at: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) corner: vec3f }
@vertex fn realVertex(@builtin(vertex_index) id: u32) -> Real {
    let s = solidCorner(id);
    let k = id % 3u;
    return Real(s.at, s.world, s.normal, vec3f(vec3u(k) == vec3u(0u, 1u, 2u)));
}
// Nothing real is in the shadow map, so sand on a table would also darken the floor below. What is this far up doesn't count
fn nearShadow(p: vec3f) -> f32 {
    let at = shadowPlace(p).at;
    let size = vec2f(textureDimensions(shadowMap));
    let px = vec2i((vec2f(at.x, -at.y) * 0.5 + 0.5) * size);
    var first = 1.0;
    for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) { first = min(first, textureLoad(shadowMap, clamp(px + vec2i(x, y), vec2i(0), vec2i(size) - 1), 0)); } }
    return max(shadowAt(p), smoothstep(0.9, 1.2, (at.z - first) / F.lightTexel.z));
}
@fragment fn realFragment(in: Real) -> Picture {
    let w = in.corner / fwidth(in.corner);
    let toEye = F.camPos.xyz - in.world;
    var n = normalize(in.normal);
    if (dot(n, toEye) < 0.0) { n = -n; }
    let lit = nearShadow(in.world + n * 0.3 * F.boxMin.w);
    let off = abs(in.world - F.aim.xyz);
    let chosen = F.aim.w > 0.0 && max(off.x, off.z) < F.aim.w && off.y < 2.0 * F.aim.w;
    var net = 0.0;
    if (F.net != 0u) { net = select(0.08, 0.25, chosen) + 0.5 * (1.0 - saturate(min(w.x, min(w.y, w.z)) - 0.5)); }
    let color = select(vec3f(0.05, 0.6, 1.0), vec3f(0.1, 1.0, 0.1), chosen);
    let normal = vec4f(n * 0.5 + 0.5, 1.0);
    if (F.real == 2u) { return Picture(vec4f(mix(shade(vec3f(0.30), n, lit), color, net), 1.0), normal); }
    let dark = 0.7 * (1.0 - lit) * saturate(3.0 * dot(n, F.toLight.xyz));
    let a = net + (1.0 - net) * dark;
    return Picture(vec4f(color * net / max(a, 1e-4), a), normal);
}
