#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(location = 0) in vec3 position;
void main() {
    gl_Position = vec4(shadowPlace(position), 1);
}
