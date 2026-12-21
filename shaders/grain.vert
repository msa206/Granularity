#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "grains.glsl"
layout(location = 0) out vec3 world;
layout(location = 1) flat out vec4 sphere;
layout(location = 2) flat out vec3 albedo;

// One camera-facing triangle per grain, placed at the front of the sphere so the
// GPU can reject hidden pixels before running the fragment shader.
// Instance 1 is the mouse ball, drawn the same way.
void main() {
    Grain g = grains[gl_VertexIndex / 3];
    vec4 c = unpackUnorm4x8(g.color);
    float r = c.a * f.boxMin.w;
    if (gl_InstanceIndex == 1) { g.p = f.ball.xyz; r = f.ball.w; c.rgb = vec3(0.45, 0.50, 0.56); }
    vec3 d = g.p - f.camPos.xyz;
    float dist = length(d);
    sphere = vec4(g.p, r);
    albedo = pow(c.rgb, vec3(2.2));
    if (dist <= r * 1.01) { world = g.p; gl_Position = vec4(0, 0, -1, 1); return; }
    vec3 w = d / dist;
    vec3 u = normalize(cross(w, abs(w.y) < 0.99 ? vec3(0, 1, 0) : vec3(1, 0, 0)));
    vec3 v = cross(u, w);
    vec2 q = kCorner[gl_VertexIndex % 3] * (dist - r) * r / sqrt(dist * dist - r * r);
    world = f.camPos.xyz + w * (dist - r) + u * q.x + v * q.y;
    gl_Position = f.viewProj * vec4(world, 1.0);
}
