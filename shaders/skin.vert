#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(location = 0) in vec3 position;
layout(location = 1) in vec2 octahedral;
layout(location = 2) in vec4 color;        // rgb, then the look
layout(location = 3) in vec3 rest;
layout(location = 4) in vec4 paint;
layout(location = 0) out vec3 world;
layout(location = 1) out vec3 normal;
layout(location = 2) out vec3 albedo;
layout(location = 3) out vec3 body;
layout(location = 4) flat out uint look;
layout(location = 5) out vec4 painted;
void main() {
    vec3 n = vec3(octahedral.x, 1.0 - abs(octahedral.x) - abs(octahedral.y), octahedral.y);
    if (n.y < 0.0) n.xz = (1.0 - abs(n.zx)) * vec2(n.x < 0.0 ? -1.0 : 1.0, n.z < 0.0 ? -1.0 : 1.0);
    world = position;
    normal = n;
    albedo = pow(color.rgb, vec3(2.2));
    body = rest;
    painted = paint;
    look = uint(color.a * 255.0 + 0.5);
    gl_Position = f.viewProj * vec4(position, 1.0);
}
