#version 460
layout(location = 0) in vec2 uv;
void main() { if (dot(uv, uv) > 1.0) discard; }
