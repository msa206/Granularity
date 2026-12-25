layout(set = 0, binding = 2) uniform sampler2DShadow shadowMap;

float shadowAt(vec3 p) {
    vec2 texel;
    vec3 s = shadowPlace(p, texel);
    vec2 uv = s.xy * 0.5 + 0.5, px = 1.3 / vec2(textureSize(shadowMap, 0));
    if (any(greaterThan(abs(uv - 0.5), 0.5 - 2.0 * px)) || s.z >= 1.0) return 1.0;   // nothing is that far out
    s.z -= 0.35 * max(texel.x, texel.y) * f.lightTexel.z;   // keeps sand as bright where the map is coarse
    float sum = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) sum += texture(shadowMap, vec3(uv + vec2(x, y) * px, s.z));
    return sum / 9.0;
}
vec3 shade(vec3 albedo, vec3 n, float shadow) {
    float sun = max(dot(n, f.toLight.xyz), 0.0) * shadow;
    vec3 sky = mix(vec3(0.12, 0.10, 0.09), vec3(0.34, 0.39, 0.47), n.y * 0.5 + 0.5);
    return albedo * (vec3(2.3, 2.15, 1.9) * sun + sky);
}

// What a shiny surface mirrors: a bright sky with a large soft lamp in it, and the dark floor
vec3 studio(vec3 d, float rough) {
    float soft = 0.05 + 0.6 * rough;
    vec3 sky = mix(kSky, 2.0 * kSky, clamp(d.y, 0.0, 1.0));
    float lamp = smoothstep(0.80 - soft, 0.80 + soft, dot(d, normalize(vec3(-0.50, 0.72, -0.48))));
    return mix(vec3(0.05, 0.048, 0.045), sky, smoothstep(-soft, soft, d.y)) + vec3(1.3, 1.4, 1.5) * lamp;
}
// Highlight of the sun and the mirrored surroundings. rough: 0 to 1, f0: part reflected head-on
vec3 gloss(vec3 n, vec3 toEye, float rough, float f0, float shadow) {
    vec3 l = f.toLight.xyz, h = normalize(l + toEye);
    float a = rough * rough, a2 = a * a;
    float nl = max(dot(n, l), 0.0), nv = max(dot(n, toEye), 1e-3), nh = max(dot(n, h), 0.0);
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float spread = a2 / (3.14159265 * d * d);
    float seen = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-4);
    float rim = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, l), 0.0), 5.0);
    float edge = f0 + (max(1.0 - rough, f0) - f0) * pow(1.0 - max(nv, 0.1), 5.0);   // single pixels at a rim would sparkle
    return vec3(2.3, 2.15, 1.9) * 3.14159265 * spread * seen * rim * nl * shadow + studio(reflect(-toEye, n), rough) * edge;
}
