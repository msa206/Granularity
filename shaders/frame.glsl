// Shared by every shader. Must match FrameUbo in renderer.cpp.
layout(set = 0, binding = 0, std140) uniform Frame {
    mat4 viewProj;
    mat4 lightViewProj;
    vec4 camPos;     // w = near plane
    vec4 camRight;   // w = tan(half horizontal fov)
    vec4 camUp;      // w = tan(half vertical fov)
    vec4 camFwd;
    vec4 toLight;    // w = AO strength
    vec4 boxMin;     // w = largest grain radius
    vec4 boxMax;
    vec4 viewSize;   // width, height, 1/width, 1/height
    vec4 ball;       // mouse ball: center, radius
} f;
const vec3 kSky = vec3(0.11, 0.13, 0.16);
