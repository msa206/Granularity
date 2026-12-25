// Smooth random patterns, from 0 to 1
float hash(ivec3 p) {
    uvec3 q = uvec3(p) * uvec3(1597334673u, 3812015801u, 2798796415u);
    uint h = q.x ^ q.y ^ q.z;
    h = (h ^ h >> 15) * 2246822519u;
    return float((h ^ h >> 13) >> 8) * (1.0 / 16777216.0);
}
float noise(vec3 p) {
    vec3 c = floor(p), t = p - c;
    ivec3 i = ivec3(c);
    t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    vec4 a = vec4(hash(i), hash(i + ivec3(0, 1, 0)), hash(i + ivec3(0, 0, 1)), hash(i + ivec3(0, 1, 1)));
    vec4 b = vec4(hash(i + ivec3(1, 0, 0)), hash(i + ivec3(1, 1, 0)), hash(i + ivec3(1, 0, 1)), hash(i + ivec3(1, 1, 1)));
    vec4 m = mix(a, b, t.x);
    vec2 y = mix(m.xz, m.yw, t.y);
    return mix(y.x, y.y, t.z);
}
// Turned from one size to the next, which hides the grid it's made from
float clouds(vec3 p) {
    const mat3 turn = mat3(0.0, 0.8, 0.6, -0.8, 0.36, -0.48, -0.6, -0.48, 0.64);
    p = turn * p;
    float sum = 0.5 * noise(p);
    p = turn * p * 2.03;
    sum += 0.3 * noise(p);
    p = turn * p * 2.01;
    return sum + 0.2 * noise(p);
}
// How much of a pattern can be seen: none once a pixel is as wide as one of its waves
float visible(vec3 p) {
    vec3 w = fwidth(p);
    return 1.0 - smoothstep(0.35, 1.0, max(w.x, max(w.y, w.z)));
}
// The normal of a surface with this height on top of it, in meters
vec3 bumped(vec3 p, vec3 n, float height) {
    vec3 x = dFdx(p), y = dFdy(p), a = cross(y, n), b = cross(n, x);
    float area = dot(x, a);
    return normalize(abs(area) * n - sign(area) * (dFdx(height) * a + dFdy(height) * b));
}
