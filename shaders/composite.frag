#version 460
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(set = 0, binding = 3) uniform sampler2D colorTex;
layout(set = 0, binding = 6) uniform sampler2D aoTex;
layout(push_constant) uniform Push { vec2 from, size; } pc;   // the part of the window it goes to
layout(location = 0) out vec4 outColor;

vec3 toneMap(vec3 c) {                     // ACES fit by Krzysztof Narkowicz
    return clamp(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
}
void main() {
    vec2 uv = (gl_FragCoord.xy - pc.from) / pc.size;
    float ao = 0.0;                        // 4x4 average hides the sampling noise
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) ao += texture(aoTex, uv + (vec2(x, y) * 2.0 - 1.0) * f.viewSize.zw).r;
    vec3 c = toneMap(texture(colorTex, uv).rgb * ao * 0.25 * 0.8);
    outColor = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
}
