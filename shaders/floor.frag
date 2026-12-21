#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "lighting.glsl"
layout(location = 0) in vec3 world;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outNormal;
void main() {
    vec2 c = 0.5 * (f.boxMin.xz + f.boxMax.xz);
    float w = f.boxMax.x - f.boxMin.x;
    vec2 g = abs(fract(world.xz / 0.25 - 0.5) - 0.5) / fwidth(world.xz / 0.25);   // 25 cm grid
    float line = 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);
    vec3 col = shade(vec3(0.085) + 0.03 * line, vec3(0, 1, 0), shadowAt(world));
    float fade = smoothstep(0.7 * w, 3.0 * w, distance(world.xz, c));
    outColor = vec4(mix(col, kSky, fade), 1.0);
    outNormal = vec4(0, 1, 0, 0);
}
