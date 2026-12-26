in vec2 vUV;
out vec4 oColor;
uniform sampler2D uScene, uClouds, uCloudDist, uHudTex;
uniform float uExposure;
uniform int uShowHud, uTemporal;
uniform vec2 uFullSize;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec4 scene = texelFetch(uScene, px, 0);

    vec2 stepUV = (uTemporal == 1) ? (0.25 / uFullSize) : (0.5 / vec2(textureSize(uClouds, 0)));
    vec4 cloud = vec4(0.0);
    float wSum = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 uv = clamp(vUV + stepUV * (vec2(i & 1, i >> 1) * 2.0 - 1.0), vec2(0.001), vec2(0.999));
        if (scene.a < 70.0 && texture(uCloudDist, uv).r > 1.15 * scene.a + 0.35) continue;
        cloud += texture(uClouds, uv);
        wSum += 1.0;
    }
    cloud /= max(wSum, 1.0);

    vec3 c = (scene.rgb * (1.0 - cloud.a) + cloud.rgb) * uExposure;
    c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
    c = pow(c, vec3(1.0 / 2.2));
    float dit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    c += (dit - 0.5) / 255.0;

    if (uShowHud == 1) {
        vec2 org = vec2(uFullSize.x - float(HUD_W) - 14.0, 14.0);
        vec2 rel = (gl_FragCoord.xy - org) / vec2(float(HUD_W), float(HUD_H));
        if (all(greaterThanEqual(rel, vec2(0.0))) && all(lessThanEqual(rel, vec2(1.0)))) {
            vec4 hud = texture(uHudTex, rel);
            c = mix(c, hud.rgb, hud.a);
        }
    }
    oColor = vec4(c, 1.0);
}
