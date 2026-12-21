#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "lighting.glsl"
layout(location = 0) in vec3 world;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outNormal;
void main() {
    vec3 n = normalize(cross(dFdy(world), dFdx(world)));
    if (dot(n, f.camPos.xyz - world) < 0) n = -n;
    outColor = vec4(shade(vec3(0.045, 0.235, 0.265), n, shadowAt(world + 0.002*n)), 1);
    outNormal = vec4(n, 0);
}
