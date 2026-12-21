#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(location = 0) in vec3 position;
void main() {
    gl_Position = f.lightViewProj * vec4(position, 1);
}
