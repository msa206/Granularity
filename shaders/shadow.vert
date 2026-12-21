#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "grains.glsl"
layout(location = 0) out vec2 uv;
void main() {
    Grain g = grains[gl_VertexIndex / 3];
    float r = unpackUnorm4x8(g.color).a * f.boxMin.w;
    if (gl_InstanceIndex == 1) { g.p = f.ball.xyz; r = f.ball.w; }
    vec3 w = f.toLight.xyz;
    vec3 u = normalize(cross(w, vec3(0, 0, 1)));
    vec3 v = cross(u, w);
    uv = kCorner[gl_VertexIndex % 3];
    gl_Position = f.lightViewProj * vec4(g.p + (u * uv.x + v * uv.y) * r, 1.0);
}
