#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "lighting.glsl"
layout(location = 0) in vec3 world;
layout(location = 1) flat in vec4 sphere;
layout(location = 2) flat in vec3 albedo;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outNormal;
layout(depth_less) out float gl_FragDepth;

void main() {
    vec3 dir = normalize(world - f.camPos.xyz);
    vec3 oc = sphere.xyz - f.camPos.xyz;
    float b = dot(oc, dir);
    vec3 off = oc - dir * b;
    float h = sphere.w * sphere.w - dot(off, off);
    if (h < 0.0) discard;
    vec3 p = f.camPos.xyz + dir * (b - sqrt(h));
    vec3 n = (p - sphere.xyz) / sphere.w;
    gl_FragDepth = f.camPos.w / dot(p - f.camPos.xyz, f.camFwd.xyz);
    outColor = vec4(shade(albedo, n, shadowAt(p + n * sphere.w * 0.3)), 1.0);
    outNormal = vec4(n, 0.0);
}
