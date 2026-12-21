struct Grain { vec3 p; uint color; };      // color: rgb8, then radius as a fraction of the largest
layout(set = 0, binding = 1, std430) readonly buffer Grains { Grain grains[]; };
// One triangle around the unit circle: half the vertices of a square
const vec2 kCorner[3] = vec2[](vec2(0, 2), vec2(-1.7320508, -1), vec2(1.7320508, -1));
