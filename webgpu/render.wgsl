// Draws the grains straight from the solver's buffers. Ported from shaders/, with the colors worked out in the vertex
// shader, so nothing is copied between the simulation and the picture. The struct Frame comes from render.js
const PINNED = 1u << 11u;
const GRABBED = 1u << 12u;
const ASLEEP = 1u << 13u;
const SKY = vec3f(0.11, 0.13, 0.16);
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> X: array<vec4u>;
@group(0) @binding(2) var<storage, read> M: array<vec2u>;
@group(0) @binding(3) var<storage, read> W: array<u32>;
@group(1) @binding(0) var shadowMap: texture_depth_2d;
@group(1) @binding(1) var shadowSampler: sampler_comparison;
@group(2) @binding(0) var depthMap: texture_depth_2d;
@group(2) @binding(1) var normalMap: texture_2d<f32>;
@group(2) @binding(2) var colorMap: texture_2d<f32>;
@group(3) @binding(0) var cornerMap: texture_2d<f32>;

fn corner(id: u32) -> vec2f { return array(vec2f(0.0, 2.0), vec2f(-1.7320508, -1.0), vec2f(1.7320508, -1.0))[id % 3u]; }
fn ramp(at: f32) -> vec3f {
    let t = saturate(at) * 3.0;
    let k = array(vec3f(0.10, 0.16, 0.42), vec3f(0.10, 0.62, 0.62), vec3f(0.96, 0.80, 0.28), vec3f(0.88, 0.20, 0.14));
    let a = min(u32(t), 2u);
    return mix(k[a], k[a + 1u], t - f32(a));
}
fn speedOf(i: u32, w: u32) -> f32 {
    if ((w & (PINNED | ASLEEP)) != 0u) { return 0.0; }
    let m = M[F.moved + i];
    let q = vec3i(vec3u(m.x << 12u, ((m.x >> 20u) | (m.y << 12u)) << 12u, m.y << 4u)) >> vec3u(12u);
    return length(vec3f(q) * (F.unit * bitcast<f32>((127u - (m.y >> 28u)) << 23u)) + vec3f(0.0, F.gdt2, 0.0)) * F.invDt;
}

// ---------------------------------------------------------------- light
struct Place { at: vec3f, texel: vec2f }
fn shadowPlace(p: vec3f) -> Place {        // evenly sharp in the scene box, squeezed in outside
    let s = (F.lightView * vec4f(p, 1.0)).xyz;
    let a = max(abs(s.xy), vec2f(1.0));
    let root = sqrt(a);
    return Place(vec3f(s.xy / a * (3.0 - 2.0 / root) * F.lightFit.xy + F.lightFit.zw, s.z), F.lightTexel.xy * a * root);
}
fn shadowAt(p: vec3f) -> f32 {
    let s = shadowPlace(p);
    let uv = vec2f(s.at.x, -s.at.y) * 0.5 + 0.5;
    let px = 1.3 / vec2f(textureDimensions(shadowMap));
    let z = min(s.at.z - 0.35 * max(s.texel.x, s.texel.y) * F.lightTexel.z, 1.0);
    if (any(abs(uv - 0.5) > 0.5 - 2.0 * px)) { return 1.0; }
    var sum = 0.0;
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
        sum += textureSampleCompareLevel(shadowMap, shadowSampler, uv + vec2f(f32(x), f32(y)) * px, z);
    } }
    return sum / 9.0;
}
fn shade(albedo: vec3f, n: vec3f, shadow: f32) -> vec3f {
    let sun = max(dot(n, F.toLight.xyz), 0.0) * shadow;
    let sky = mix(vec3f(0.12, 0.10, 0.09), vec3f(0.34, 0.39, 0.47), n.y * 0.5 + 0.5);
    return albedo * (vec3f(2.3, 2.15, 1.9) * sun + sky);
}

// ---------------------------------------------------------------- grains
struct Grain { @builtin(position) at: vec4f, @location(0) world: vec3f, @location(1) @interpolate(flat) sphere: vec4f, @location(2) @interpolate(flat) albedo: vec3f }
struct Picture { @location(0) color: vec4f, @location(1) normal: vec4f }
struct DeepPicture { @location(0) color: vec4f, @location(1) normal: vec4f, @builtin(frag_depth) depth: f32 }

// One camera-facing triangle per grain, at the front of its sphere. Instance 1 is the mouse ball
@vertex fn grainVertex(@builtin(vertex_index) id: u32, @builtin(instance_index) instance: u32) -> Grain {
    var o: Grain;
    var center = F.ball.xyz;
    var r = F.ball.w;
    var col = vec3f(0.45, 0.50, 0.56);
    if (instance == 0u) {
        let i = F.n - 1u - id / 3u;        // upper grains first, so they hide the others early
        let x = X[F.pos + i];
        let w = x.w;
        if (((F.hidden >> ((w >> 8u) & 7u)) & 1u) != 0u) { o.at = vec4f(0.0, 0.0, -1.0, 1.0); return o; }     // it has a surface
        center = bitcast<vec3f>(x.xyz);
        r = f32(w & 255u) * F.rRef / 255.0;
        switch (F.mode) {
            case 1u: { col = ramp(sqrt(speedOf(i, w) / 5.0)); }
            case 2u: { col = ramp(bitcast<f32>(W[F.pressure + i]) * 25.0); }
            case 3u: { col = select(vec3f(0.96, 0.62, 0.20), vec3f(0.16, 0.22, 0.34), (w & ASLEEP) != 0u); }
            default: { col = F.color[(w >> 8u) & 7u].rgb * mix(0.78, 1.12, f32(W[F.phase + i] >> 16u) / 65535.0); }
        }
        if ((w & GRABBED) != 0u) { col = mix(col, vec3f(1.0), 0.35); }
    }
    let d = center - F.camPos.xyz;
    let dist = length(d);
    o.sphere = vec4f(center, r);
    o.albedo = pow(saturate(col), vec3f(2.2));
    o.world = center;
    if (dist <= r * 1.01) { o.at = vec4f(0.0, 0.0, -1.0, 1.0); return o; }
    let w = d / dist;
    let u = normalize(cross(w, select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(w.y) < 0.99)));
    let v = cross(u, w);
    let q = corner(id) * (dist - r) * r / sqrt(dist * dist - r * r);
    o.world = F.camPos.xyz + w * (dist - r) + u * q.x + v * q.y;
    o.at = F.viewProj * vec4f(o.world, 1.0);
    return o;
}
@fragment fn grainFragment(in: Grain) -> DeepPicture {
    let dir = normalize(in.world - F.camPos.xyz);
    let oc = in.sphere.xyz - F.camPos.xyz;
    let b = dot(oc, dir);
    let r = in.sphere.w;
    let off = oc - dir * b;
    let h = r * r - dot(off, off);
    if (h < 0.0) { discard; }
    let p = F.camPos.xyz + dir * (b - sqrt(max(h, 0.0)));
    let n = (p - in.sphere.xyz) / r;
    return DeepPicture(vec4f(shade(in.albedo, n, shadowAt(p + n * r * 0.3)), 1.0), vec4f(n * 0.5 + 0.5, 1.0), F.camPos.w / dot(p - F.camPos.xyz, F.camFwd.xyz));
}

struct Shade { @builtin(position) at: vec4f, @location(0) uv: vec2f }
@vertex fn shadowVertex(@builtin(vertex_index) id: u32, @builtin(instance_index) instance: u32) -> Shade {
    var center = F.ball.xyz;
    var r = F.ball.w;
    if (instance == 0u) {
        let x = X[F.pos + id / 3u];
        if (((F.hidden >> ((x.w >> 8u) & 7u)) & 1u) != 0u) { return Shade(vec4f(0.0, 0.0, -1.0, 1.0), vec2f(0.0)); }
        center = bitcast<vec3f>(x.xyz);
        r = f32(x.w & 255u) * F.rRef / 255.0;
    }
    let u = normalize(cross(F.toLight.xyz, vec3f(0.0, 0.0, 1.0)));
    let v = cross(u, F.toLight.xyz);
    let uv = corner(id);
    return Shade(vec4f(shadowPlace(center + (u * uv.x + v * uv.y) * r).at, 1.0), uv);
}
@fragment fn shadowFragment(in: Shade) { if (dot(in.uv, in.uv) > 1.0) { discard; } }

struct Floor { @builtin(position) at: vec4f, @location(0) world: vec3f }
@vertex fn floorVertex(@builtin(vertex_index) id: u32) -> Floor {
    let q = array(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0))[id];
    let p = 0.5 * (F.boxMin.xz + F.boxMax.xz) + q * 6.0 * (F.boxMax.x - F.boxMin.x);
    let world = vec3f(p.x, F.boxMin.y, p.y);
    return Floor(F.viewProj * vec4f(world, 1.0), world);
}
@fragment fn floorFragment(in: Floor) -> Picture {
    let c = 0.5 * (F.boxMin.xz + F.boxMax.xz);
    let at = in.world.xz / 0.25;           // 25 cm grid
    let w = F.boxMax.x - F.boxMin.x;
    let g = abs(fract(at - 0.5) - 0.5) / fwidth(at);
    let line = 1.0 - saturate(min(g.x, g.y));
    let col = shade(vec3f(0.085 + 0.03 * line), vec3f(0.0, 1.0, 0.0), shadowAt(in.world));
    return Picture(vec4f(mix(col, SKY, smoothstep(0.7 * w, 3.0 * w, distance(in.world.xz, c))), 1.0), vec4f(0.5, 1.0, 0.5, 1.0));
}

// ---------------------------------------------------------------- darker corners
@vertex fn fullVertex(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    return vec4f(select(-1.0, 3.0, id == 1u), select(-1.0, 3.0, id == 2u), 0.0, 1.0);
}
fn positionAt(px: vec2f, depth: f32) -> vec3f {
    let ndc = (px + 0.5) * F.viewSize.zw * 2.0 - 1.0;
    return (F.camMid.xyz + F.camRight.xyz * (ndc.x * F.camRight.w) - F.camUp.xyz * (ndc.y * F.camUp.w)) * (F.camPos.w / depth);
}
@fragment fn aoFragment(@builtin(position) at: vec4f) -> @location(0) vec2f {
    let last = vec2i(F.viewSize.xy) - 1;
    let px = min(2 * vec2i(at.xy), last);
    let depth = textureLoad(depthMap, px, 0);
    if (depth <= 0.0) { return vec2f(1.0, 0.0); }
    let n = textureLoad(normalMap, px, 0).xyz * 2.0 - 1.0;
    let p = positionAt(vec2f(px), depth);
    let z = F.camPos.w / depth;
    let radius = 5.0 * F.rRef;
    let reach = min(radius / z / F.camUp.w * 0.5 * F.viewSize.y, 120.0);
    if (reach < 1.5) { return vec2f(1.0, z); }
    let spin = 6.2831853 * fract(52.9829189 * fract(dot(floor(at.xy) + 0.5, vec2f(0.06711056, 0.00583715))));
    var occ = 0.0;
    const N = 14;
    for (var i = 0; i < N; i++) {          // evenly spread over a disk
        let a = spin + 2.4 * f32(i);
        let q = clamp(px + vec2i(vec2f(cos(a), sin(a)) * reach * sqrt((f32(i) + 0.5) / f32(N))), vec2i(0), last);
        let dq = textureLoad(depthMap, q, 0);
        if (dq <= 0.0) { continue; }
        let v = positionAt(vec2f(q), dq) - p;
        let d2 = dot(v, v);
        occ += max(dot(v, n) - 0.0005, 0.0) / (d2 + 1e-6) * radius * 0.35 * max(0.0, 1.0 - d2 / (radius * radius));
    }
    return vec2f(saturate(1.0 - occ / f32(N) * 2.0), z);
}
// They come in half the size. The average hides the noise, and leaves out what lies at another depth
fn cornersAt(px: vec2i) -> f32 {
    let depth = textureLoad(depthMap, px, 0);
    if (depth <= 0.0) { return 1.0; }
    let most = vec2i(textureDimensions(cornerMap)) - 1;
    let z = F.camPos.w / depth;
    let sharp = 1.0 / (0.6 * F.rRef + 0.01 * z);
    let mid = (px + 1) / 2;
    var sum = 1e-4;
    var all = 1e-4;
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
        let q = clamp(mid + vec2i(x, y), vec2i(0), most);
        let t = textureLoad(cornerMap, q, 0).xy;
        let d = abs(vec2f(2 * q - px)) / 3.5;
        let w = max(1.0 - d.x, 0.0) * max(1.0 - d.y, 0.0) * max(1.0 - abs(t.y - z) * sharp, 0.0);
        sum += w * t.x;
        all += w;
    } }
    return sum / all;
}
@fragment fn compositeFragment(@builtin(position) at: vec4f) -> @location(0) vec4f {
    let px = vec2i(at.xy);
    let drawn = textureLoad(colorMap, px, 0);
    let light = cornersAt(px);
    let c = drawn.rgb * light * 0.8;
    // Over the picture of a camera, corners between grains and real things get dark, too
    let a = select(1.0, 1.0 - (1.0 - drawn.a) * mix(1.0, light, 0.5), F.real == 1u);
    return vec4f(pow(saturate(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14)), vec3f(1.0 / 2.2)) * a, a);
}
