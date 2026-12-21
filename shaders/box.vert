#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
// 12 edges of the box as a line list
void main() {
    int e = gl_VertexIndex / 2, axis = e / 4, k = e % 4, end = gl_VertexIndex & 1;
    ivec3 c;
    c[axis] = end;
    c[(axis + 1) % 3] = k & 1;
    c[(axis + 2) % 3] = k >> 1;
    gl_Position = f.viewProj * vec4(mix(f.boxMin.xyz, f.boxMax.xyz, vec3(c)), 1.0);
}
