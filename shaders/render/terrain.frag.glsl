in vec3 vWorldPos;
in vec2 vTerrUV;
layout(location = 0) out vec4 oColor;
uniform sampler2D uTerrain, uBiomes;
uniform vec3 uGroundLight;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.53);
    return fract(p.x * p.y);
}
void main() {
    vec3 p = vWorldPos;
    vec3 rel = p - uCamPos;
    float t = length(rel);
    vec3 rd = rel / max(t, 1e-4);

    vec4 td = textureLod(uTerrain, vTerrUV, 0.0);
    vec4 bm = textureLod(uBiomes, vTerrUV, 0.0);
    float urban = td.g, river = clamp(td.b * 2.8, 0.0, 1.0);
    float forest = bm.r, paramo = bm.g, crop = bm.b, realAlb = bm.a;

    float eUV = max(1.0 / 512.0, (0.0025 * t) / TERRAIN_SPAN);
    float eM = eUV * TERRAIN_SPAN;
    float hL = textureLod(uTerrain, vTerrUV - vec2(eUV, 0.0), 0.0).r;
    float hR = textureLod(uTerrain, vTerrUV + vec2(eUV, 0.0), 0.0).r;
    float hD = textureLod(uTerrain, vTerrUV - vec2(0.0, eUV), 0.0).r;
    float hU = textureLod(uTerrain, vTerrUV + vec2(0.0, eUV), 0.0).r;
    vec3 N = normalize(vec3(hL - hR, 2.0 * eM, hD - hU));
    float slope = 1.0 - N.y;

    vec2 tex = textureLod(uNoise, vec3(p.xz / 1800.0, 0.37), 0.0).gb;
    float plots = textureLod(uNoise, vec3(p.xz / 520.0, 0.71), 0.0).g;

    vec3 albedo = mix(vec3(0.075, 0.115, 0.040), vec3(0.028, 0.068, 0.026), clamp(forest, 0.0, 1.0));
    albedo = mix(albedo, vec3(0.132, 0.122, 0.058), clamp(crop * 0.85, 0.0, 1.0));
    albedo = mix(albedo, vec3(0.118, 0.102, 0.052), clamp(paramo, 0.0, 1.0));
    albedo = mix(albedo, vec3(0.092, 0.086, 0.080), smoothstep(0.22, 0.48, slope));
    albedo *= (0.72 + 0.56 * tex.x) * (0.82 + 0.36 * plots) * clamp(realAlb / 0.17, 0.72, 1.32);

    vec2 pCity = p.xz;
    if (urban > 0.01) {
        float zone = smoothstep(0.35, 0.65, tex.x);
        vec2 warpU = (tex - 0.5) * 95.0;
        vec2 p1 = mat2(0.92, -0.39, 0.39, 0.92) * (p.xz + warpU);
        vec2 p2 = mat2(0.64,  0.77, -0.77, 0.64) * (p.xz - warpU * 0.7);
        pCity = mix(p1, p2, zone);

        vec2 blkUV = pCity / vec2(96.0, 74.0) + vec2(plots - 0.5, tex.y - 0.5) * 0.35;
        vec2 blkId = floor(blkUV);
        float hBlk = hash21(blkId);
        float hRoof = hash21(blkId + vec2(19.3, 47.1));
        float stX = smoothstep(0.045, 0.13, abs(fract(blkUV.x) - 0.5));
        float stZ = smoothstep(0.045, 0.13, abs(fract(blkUV.y) - 0.5));
        float aveX = smoothstep(0.035, 0.085, abs(fract(pCity.x / 420.0) - 0.5));
        float aveY = smoothstep(0.035, 0.085, abs(fract(pCity.y / 360.0) - 0.5));
        float isBlock = stX * stZ * aveX * aveY;

        vec3 streetCol = vec3(0.072, 0.074, 0.078) * (0.88 + 0.24 * plots);
        vec3 roofCol = mix(vec3(0.145, 0.135, 0.125), vec3(0.225, 0.118, 0.075), smoothstep(0.25, 0.80, hRoof));
        roofCol *= (0.84 + 0.32 * tex.y);
        vec3 parkCol = vec3(0.048, 0.088, 0.036) * (0.85 + 0.30 * plots);
        float isPark = smoothstep(0.84, 0.94, hBlk) * smoothstep(0.35, 0.70, plots);
        vec3 nearCity = mix(streetCol, mix(roofCol, parkCol, isPark), isBlock);

        vec3 farCity = mix(vec3(0.125, 0.102, 0.086), vec3(0.155, 0.122, 0.098), tex.y) * (0.86 + 0.28 * plots);
        vec3 cityAlb = mix(nearCity, farCity, smoothstep(1400.0, 6500.0, t));
        albedo = mix(albedo, cityAlb, clamp(urban * 1.15, 0.0, 0.94));
    }
    if (river > 0.01) albedo = mix(albedo, vec3(0.018, 0.044, 0.064), river);

    float od = 0.0;
    if (uLightDir.y > 0.02) {
        float invS = 1.0 / max(uLightDir.y, 0.18), slab = uDomain.y / 10.0;
        for (int i = 0; i < 10; ++i) {
            float yS = (float(i) + 0.5) * slab;
            if (yS > p.y) {
                vec2 sg = cloudSigmas(p + uLightDir * ((yS - p.y) * invS), false);
                od += (sg.x + sg.y) * slab;
            }
        }
        od *= min(invS, 4.0);
    }
    float shadow = 0.14 + 0.86 * exp(-0.55 * od);
    vec3 direct = uGroundLight * max(dot(N, uLightDir), 0.0) * shadow / PI;
    vec3 col = albedo * (direct + skyRadiance(vec3(0.0, 1.0, 0.0)) * (0.75 + 0.55 * N.y));

    if (river > 0.02) {
        vec3 refl = reflect(rd, normalize(mix(N, vec3(0.0, 1.0, 0.0), 0.72)));
        col += skyRadiance(refl) * river * (0.20 + 0.55 * pow(1.0 - max(dot(-rd, N), 0.0), 4.0));
        col += uGroundLight * pow(max(dot(N, normalize(uLightDir - rd)), 0.0), 96.0) * shadow * river * 0.35;
    }

    // Alumbrado urbano orgánico: se enciende recién en el crepúsculo civil, sin cuadrícula rígida
    float duskL = 1.0 - smoothstep(-0.075, 0.015, uSunDir.y);
    if (duskL > 0.005 && urban > 0.02) {

        float blkMask = smoothstep(0.25, 0.75, hash21(floor(pCity / 420.0)));
        float aveX = 1.0 - smoothstep(0.0, 0.055, abs(fract(pCity.x / 420.0) - 0.5));
        float aveY = 1.0 - smoothstep(0.0, 0.055, abs(fract(pCity.y / 360.0) - 0.5));
        float aves = max(aveX, aveY) * blkMask;

        vec2 gId = floor(pCity / 48.0);
        float rnd = hash21(gId);
        vec2 jitter = (vec2(hash21(gId + 13.7), hash21(gId + 41.3)) - 0.5) * 0.55;
        float dLamp = length(fract(pCity / 48.0) - 0.5 - jitter);
        float dotL = step(0.48, rnd) * (1.0 - smoothstep(0.06, 0.28, dLamp)) * (0.45 + 0.55 * hash21(gId + 7.1));

        float nearD = 1.0 - smoothstep(3200.0, 12500.0, t);
        float glowFar = 0.22 + 0.26 * tex.y + 0.14 * plots;
        float lum = mix(glowFar, 0.10 + 0.24 * aves + 0.78 * dotL, nearD);
        vec3 lCol = mix(vec3(1.00, 0.52, 0.16), vec3(1.00, 0.86, 0.66), step(0.72, rnd) * nearD);
        col += lCol * (0.046 * lum * pow(urban, 1.2) * duskL);
    }

    vec3 haze = skyRadiance(normalize(vec3(rd.x, max(rd.y, 0.025), rd.z)));
    float edgeFade = smoothstep(0.44 * TERRAIN_SPAN, 0.498 * TERRAIN_SPAN, max(abs(p.x), abs(p.z)));
    float fog = max(1.0 - exp(-t / 52000.0), edgeFade);
    oColor = vec4(mix(col, haze, clamp(fog, 0.0, 1.0)), t / 1000.0);
}
