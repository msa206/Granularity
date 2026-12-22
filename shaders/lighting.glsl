layout(set = 0, binding = 2) uniform sampler2DShadow shadowMap;

float shadowAt(vec3 p) {
    vec3 s = (f.lightViewProj * vec4(p, 1.0)).xyz;
    vec2 uv = s.xy * 0.5 + 0.5;
    vec2 inside = min(uv, 1.0 - uv);
    float edge = min(inside.x, inside.y);
    if (edge <= 0.0 || s.z >= 1.0) return 1.0;
    vec2 px = 1.3 / vec2(textureSize(shadowMap, 0));
    float sum = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) sum += texture(shadowMap, vec3(uv + vec2(x, y) * px, s.z));
    return mix(1.0, sum / 9.0, smoothstep(0.0, 0.025, edge));   // no hard line where the map ends
}
vec3 shade(vec3 albedo, vec3 n, float shadow) {
    float sun = max(dot(n, f.toLight.xyz), 0.0) * shadow;
    vec3 sky = mix(vec3(0.12, 0.10, 0.09), vec3(0.34, 0.39, 0.47), n.y * 0.5 + 0.5);
    return albedo * (vec3(2.3, 2.15, 1.9) * sun + sky);
}
