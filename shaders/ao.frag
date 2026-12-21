#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(set = 0, binding = 4) uniform sampler2D depthTex;
layout(set = 0, binding = 5) uniform sampler2D normalTex;
layout(location = 0) out float outAo;

vec3 positionAt(ivec2 px, float depth) {
    vec2 ndc = (vec2(px) + 0.5) * f.viewSize.zw * 2.0 - 1.0;
    float z = f.camPos.w / depth;
    return (f.camFwd.xyz + f.camRight.xyz * (ndc.x * f.camRight.w) - f.camUp.xyz * (ndc.y * f.camUp.w)) * z;
}
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    float depth = texelFetch(depthTex, px, 0).r;
    if (depth <= 0.0) { outAo = 1.0; return; }
    vec3 p = positionAt(px, depth), n = texelFetch(normalTex, px, 0).xyz;
    float radius = 5.0 * f.boxMin.w;
    float pxRadius = min(radius / (f.camPos.w / depth) / f.camUp.w * 0.5 * f.viewSize.y, 120.0);
    if (pxRadius < 1.5) { outAo = 1.0; return; }
    float spin = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float occ = 0.0;
    const int N = 14;
    for (int i = 0; i < N; ++i) {
        float a = spin + float(i) * 2.3999632, r = sqrt((float(i) + 0.5) / float(N)) * pxRadius;
        ivec2 q = clamp(px + ivec2(vec2(cos(a), sin(a)) * r), ivec2(0), ivec2(f.viewSize.xy) - 1);
        float dq = texelFetch(depthTex, q, 0).r;
        if (dq <= 0.0) continue;
        vec3 v = positionAt(q, dq) - p;
        float d2 = dot(v, v);
        occ += max(dot(v, n) - 0.0005, 0.0) / (d2 + 1e-6) * radius * 0.35 * max(0.0, 1.0 - d2 / (radius * radius));
    }
    outAo = clamp(1.0 - f.toLight.w * occ / float(N) * 2.0, 0.0, 1.0);
}
