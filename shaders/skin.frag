#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "lighting.glsl"
#include "noise.glsl"
layout(location = 0) in vec3 world;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 albedo;
layout(location = 3) in vec3 body;
layout(location = 4) flat in uint look;
layout(location = 5) in vec4 paint;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outNormal;

// Must match Look in sim.h
const uint kPlain = 1, kMud = 2, kFlesh = 3, kMetal = 4, kJelly = 5, kBrick = 6, kCloth = 7, kFlat = 128;

// Raw meat, with fibers along x. paint: how light the bundle of fibers is, how far it is to the next one,
// the layer (skin, fat, then muscle), and whether it's torn open here.
vec3 flesh(inout vec3 n, vec3 toEye) {
    float grain = f.boxMin.w;
    vec3 threads = body * vec3(0.7, 7.0, 7.0), hairs = body * vec3(1.8, 21.0, 21.0), dots = body * 11.0, pores = body * 34.0;
    float clear = visible(threads), fine = visible(hairs), near = visible(dots), close = visible(pores);
    float thread = mix(0.5, noise(threads), clear), hair = mix(0.5, noise(hairs), fine);
    float speck = mix(0.5, noise(dots), near), pore = mix(0.5, noise(pores), close);
    float cloud = clouds(body * vec3(0.5, 1.1, 1.1) + 7.0), patches = clouds(body * vec3(1.6, 2.6, 2.6) + 31.0);
    float torn = smoothstep(0.35, 0.8, paint.a), layer = 4.0 * paint.b + 0.5 * (patches - 0.5) + 0.12 * (speck - 0.5);

    float muscle = smoothstep(1.92, 2.05, layer), skin = 1.0 - smoothstep(0.92, 1.0, 4.0 * paint.b + 0.10 * (speck - 0.5));
    float line = paint.g + 0.30 * (patches - 0.5) + 0.14 * (thread - 0.5);
    float white = (1.0 - smoothstep(0.02, 0.05 + 0.45 * max(cloud - 0.42, 0.0), line)) * mix(0.75, 0.30 * thread, torn);

    vec3 red = albedo * mix(0.55, 1.0, paint.r) * mix(0.55, 1.15, thread) * mix(0.75, 1.15, hair);
    red = mix(red, 0.08 + albedo, 0.4 * smoothstep(0.55, 0.95, thread * 0.6 + hair * 0.5) * (1.0 - 0.7 * torn));
    vec3 film = mix(vec3(0.42, 0.22, 0.18), vec3(0.55, 0.38, 0.31), speck);
    vec3 fat = mix(vec3(0.50, 0.28, 0.16), vec3(0.60, 0.44, 0.28), patches) * mix(0.80, 1.05, speck);
    vec3 hide = mix(vec3(0.42, 0.155, 0.10), vec3(0.52, 0.275, 0.185), smoothstep(0.25, 0.75, 0.7 * cloud + 0.3 * patches)) * mix(0.82, 1.08, 0.4 * speck + 0.6 * pore);
    vec3 c = mix(mix(fat, mix(red, film, white), muscle), hide, skin);
    // Blood gets everywhere it has torn, most of it into the streaks of the fat
    float blood = torn * mix(1.0, 0.5, muscle) * (1.0 - 0.6 * skin) * smoothstep(0.35, 0.62, 0.55 * cloud + 0.25 * patches + 0.2 * thread);
    c = mix(c, 0.5 * albedo + 0.75 * c * sqrt(albedo), blood);

    float relief = muscle * (0.30 * clear * thread + 0.10 * fine * hair - 0.45 * white) + (1.0 - muscle) * (1.0 - skin) * 0.5 * (patches + 0.25 * speck);
    relief += skin * (0.10 * near * speck + 0.05 * close * pore + 0.25 * patches);
    n = bumped(world, n, relief * 0.55 * grain * mix(1.0, 1.6, torn));

    // Light goes some way into it, red the furthest, and comes out around the edges of shadows
    float shadow = shadowAt(world + n * grain * 0.6), sun = dot(n, f.toLight.xyz);
    vec3 deep = vec3(0.42, 0.13, 0.10), lit = clamp((sun + deep) / (1.0 + deep), 0.0, 1.0);
    lit *= mix(pow(vec3(shadow), vec3(0.6, 1.0, 1.1)), vec3(shadow), 0.4);
    vec3 sky = mix(vec3(0.17, 0.11, 0.09), vec3(0.40, 0.39, 0.44), n.y * 0.5 + 0.5);
    vec3 matt = c * (vec3(2.3, 2.15, 1.9) * lit + sky);
    if (!gl_FrontFacing) return 0.5 * matt;   // the inside of a part that is folded into itself
    float wet = mix(mix(0.24, 0.34, patches), 0.20, torn) + 0.20 * skin;
    return matt + gloss(n, toEye, wet, 0.04, shadow) * mix(1.0, 0.5, skin) * mix(0.5, 1.0, shadow);
}

// Lets light through, less of it the longer its way is. In a block that way ends at the other sides, whose
// edges show. The derivatives tell how it has been turned. Any other shape counts as a ball.
vec3 jelly(vec3 n, vec3 toEye) {
    float shadow = shadowAt(world + n * f.boxMin.w * 0.6);
    vec3 ray = refract(-toEye, n, 1.0 / 1.35);
    float deep = -dot(ray, n);
    if (paint.r > 0.0) {
        vec3 a = dFdx(world), b = dFdy(world), A = dFdx(body), B = dFdy(body), c = cross(a, b), C = cross(A, B);
        vec3 way = normalize((A * dot(ray, cross(b, c)) + B * dot(ray, cross(c, a))) / max(dot(c, c), 1e-20) + normalize(C) * dot(ray, normalize(c)));
        vec3 ends = (0.5 * paint.rgb - body * sign(way)) / max(abs(way), 1e-4);
        deep = min(ends.x, min(ends.y, ends.z));
    }
    vec3 clear = pow(albedo, vec3(0.12 + 0.75 * clamp(deep, 0.0, 1.5)));
    float sun = dot(n, f.toLight.xyz), beyond = 0.5 + 0.5 * dot(ray, f.toLight.xyz);
    vec3 light = studio(ray, 0.6) + vec3(2.3, 2.15, 1.9) * (0.12 + 0.18 * max(sun, 0.0) + 0.22 * beyond * beyond) * mix(0.4, 1.0, shadow);
    return clear * light + gloss(n, toEye, 0.09, 0.04, shadow);
}
// Fired clay: grainy, and lighter where it's freshly broken
vec3 brick(inout vec3 n) {
    float grain = f.boxMin.w, torn = smoothstep(0.3, 0.9, paint.a);
    vec3 at = body * 60.0;
    float coarse = clouds(at * 0.35), fine = mix(0.5, clouds(at * 2.3), visible(at * 2.3)), sandy = mix(0.5, noise(at * 5.0), visible(at * 5.0));
    n = bumped(world, n, (0.5 * coarse + 0.35 * fine + 0.10 * sandy) * grain * mix(0.12, 0.6, torn));
    vec3 c = mix(vec3(dot(albedo, vec3(0.3, 0.6, 0.1))), albedo, 0.80) * mix(0.70, 1.10, coarse) * mix(0.82, 1.12, fine) * mix(0.90, 1.10, sandy);
    return shade(c * mix(0.85, 1.05, torn), n, shadowAt(world + n * grain * 0.6));
}
// Threads over and under each other, and a soft shine at the edges
vec3 cloth(inout vec3 n, vec3 toEye) {
    float grain = f.boxMin.w;
    vec2 t = body.xz * 520.0;
    float seen = 1.0 - smoothstep(0.25, 0.7, max(fwidth(t.x), fwidth(t.y)));
    vec2 w = abs(fract(t) - 0.5) * 2.0;
    bool over = (int(floor(t.x)) + int(floor(t.y)) & 1) == 0;
    float thread = 1.0 - (over ? w.y * w.y : w.x * w.x);
    n = bumped(world, n, seen * thread * 0.06 * grain);
    vec3 c = mix(vec3(dot(albedo, vec3(0.3, 0.6, 0.1))), albedo, 0.85) * 0.8 * mix(1.0, mix(0.62, 1.15, thread), seen) * mix(0.90, 1.08, noise(body * vec3(40.0, 40.0, 7.0)));
    float shadow = shadowAt(world + n * grain * 0.6), edge = pow(1.0 - max(dot(n, toEye), 0.0), 3.0);
    return shade(c, n, shadow) + 0.35 * edge * mix(c, vec3(0.5), 0.3) * (0.4 + shadow);
}

void main() {
    vec3 toEye = normalize(f.camPos.xyz - world), n = normalize(normal), c;
    uint kind = look & 127u;
    bool sharp = (look & kFlat) != 0u;
    if (sharp) n = normalize(cross(dFdy(world), dFdx(world)));
    else if (!gl_FrontFacing) n = -n;
    if (dot(n, toEye) < 0.0) n = normalize(n - toEye * dot(n, toEye) * (sharp ? 2.0 : 1.02));   // an edge seen past its rim
    if (kind == kFlesh) c = flesh(n, toEye);
    else if (kind == kJelly) c = jelly(n, toEye);
    else if (kind == kBrick) c = brick(n);
    else if (kind == kCloth) c = cloth(n, toEye);
    else {
        float shadow = shadowAt(world + n * f.boxMin.w * 0.6);
        c = shade(albedo, n, shadow);
        if (kind == kMud) c = c * 0.75 + gloss(n, toEye, 0.30, 0.04, shadow);
        if (kind == kMetal) c = c * 0.45 + gloss(n, toEye, 0.34, 0.40, shadow) * mix(vec3(1.0), albedo * 2.0, 0.5);
    }
    outColor = vec4(c, 1.0);
    outNormal = vec4(n, 0.0);
}
