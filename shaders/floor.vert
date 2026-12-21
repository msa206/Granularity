#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(location = 0) out vec3 world;
const vec2 q[6] = vec2[](vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, -1), vec2(1, 1), vec2(-1, 1));
void main() {
    vec2 c = 0.5 * (f.boxMin.xz + f.boxMax.xz);
    vec2 p = c + q[gl_VertexIndex] * 6.0 * (f.boxMax.x - f.boxMin.x);
    world = vec3(p.x, f.boxMin.y, p.y);
    gl_Position = f.viewProj * vec4(world, 1.0);
}
