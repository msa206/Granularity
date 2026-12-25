// Shared by every shader. Must match FrameUbo in renderer.cpp.
layout(set = 0, binding = 0, std140) uniform Frame {
    mat4 viewProj;
    mat4 lightView;  // for shadowPlace(), like the next one
    vec4 lightFit;   // xy = scale, zw = offset
    vec4 lightTexel; // xy = size of a texel of the shadow map in the middle, z = depth per meter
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
// Where a point is in the shadow map: x and y from -1 to 1, z = depth. The map has room for everything,
// however far away it is. It's evenly sharp in the middle and gets coarser farther out. texel: size of one there
vec3 shadowPlace(vec3 p, out vec2 texel) {
    vec3 s = (f.lightView * vec4(p, 1.0)).xyz;
    vec2 a = max(abs(s.xy), 1.0), root = sqrt(a);
    texel = f.lightTexel.xy * a * root;
    return vec3(s.xy / a * (3.0 - 2.0 / root) * f.lightFit.xy + f.lightFit.zw, s.z);
}
vec3 shadowPlace(vec3 p) { vec2 texel; return shadowPlace(p, texel); }
const vec3 kSky = vec3(0.11, 0.13, 0.16);
