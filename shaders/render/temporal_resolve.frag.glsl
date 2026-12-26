in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(location = 1) out float oDist;

uniform sampler2D uQuarterCol, uQuarterDist, uHistCol, uHistDist;
uniform mat4 uPrevViewProj;
uniform ivec2 uBayerOff;
uniform vec2 uFullSize;
uniform int uHistValid;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 qSize = textureSize(uQuarterCol, 0);
    ivec2 qCoord = clamp(px >> 1, ivec2(0), qSize - 1);

    vec4 freshCol = texelFetch(uQuarterCol, qCoord, 0);
    float freshDist = texelFetch(uQuarterDist, qCoord, 0).r;

    vec4 cMin = freshCol, cMax = freshCol;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            vec4 nb = texelFetch(uQuarterCol, clamp(qCoord + ivec2(dx, dy), ivec2(0), qSize - 1), 0);
            cMin = min(cMin, nb); cMax = max(cMax, nb);
        }

    bool isUpdated = ((px.x & 1) == uBayerOff.x) && ((px.y & 1) == uBayerOff.y);
    if (uHistValid == 0) {
        oColor = texture(uQuarterCol, vUV); oDist = texture(uQuarterDist, vUV).r; return;
    }

    vec3 rd = rayFromUV((vec2(px) + 0.5) / uFullSize);
    float dM = (freshDist > 0.05) ? (freshDist * 1000.0) : 14000.0;
    vec4 prevClip = uPrevViewProj * vec4(uCamPos + rd * dM, 1.0);
    vec2 prevUV = (prevClip.xy / max(prevClip.w, 1e-4)) * 0.5 + 0.5;
    bool inBounds = (prevClip.w > 0.0) && all(greaterThanEqual(prevUV, vec2(0.002))) && all(lessThanEqual(prevUV, vec2(0.998)));
    if (!inBounds) {
        oColor = isUpdated ? freshCol : texture(uQuarterCol, vUV);
        oDist = isUpdated ? freshDist : texture(uQuarterDist, vUV).r;
        return;
    }

    float hDist = texture(uHistDist, prevUV).r;
    bool depthOk = (freshDist < 0.05 && hDist < 0.05) || (abs(hDist - freshDist) < 0.18 * max(freshDist, 1.0) + 0.6);
    if (!depthOk) {
        oColor = isUpdated ? freshCol : texture(uQuarterCol, vUV);
        oDist = isUpdated ? freshDist : texture(uQuarterDist, vUV).r;
        return;
    }

    vec4 hCol = clamp(texture(uHistCol, prevUV), cMin, cMax);
    // Fase 7.5: Peso de mezcla adaptativo al desplazamiento en pantalla para reducir estelas/ghosting al mover cámara
    float motion = clamp(length(prevUV - vUV) * 18.0, 0.0, 1.0);
    float alphaDelta = clamp(abs(hCol.a - freshCol.a) * 2.5, 0.0, 1.0);
    float wFresh = mix(0.80, 0.94, max(motion, alphaDelta));
    float wReproj = mix(0.16, 0.65, max(motion, alphaDelta));
    if (isUpdated) {
        oColor = mix(hCol, freshCol, wFresh); oDist = mix(hDist, freshDist, wFresh);
    } else {
        oColor = mix(hCol, texture(uQuarterCol, vUV), wReproj); oDist = mix(hDist, texture(uQuarterDist, vUV).r, wReproj);
    }
}
