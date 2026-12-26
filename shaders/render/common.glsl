#define PI 3.14159265359
uniform vec3 uDomain, uCamPos, uSunDir, uLightDir, uDrift, uNightSky;
uniform mat3 uCamRot;
uniform vec2 uTan;
uniform float uBlend;
uniform int uDetail, uRenderMode;
uniform sampler2D uLutR, uLutM;
uniform sampler3D uCloudPrev, uCloudCurr, uNoise;

float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
vec3 rayFromUV(vec2 uv) { return normalize(uCamRot * vec3((uv * 2.0 - 1.0) * uTan, -1.0)); }
float hgPhase(float mu, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}
vec3 skyRadiance(vec3 d) {
    float el = asin(clamp(d.y, -1.0, 1.0));
    float c = dot(d.xz, uSunDir.xz) / max(length(d.xz) * length(uSunDir.xz), 1e-5);
    vec2 uv = vec2(acos(clamp(c, -1.0, 1.0)) / PI, 0.5 + 0.5 * sign(el) * sqrt(abs(el) / (0.5 * PI)));
    float mu = dot(d, uSunDir), g = 0.76;
    float ray = (3.0 / (16.0 * PI)) * (1.0 + mu * mu);
    float mie = (3.0 / (8.0 * PI)) * (1.0 - g*g) * (1.0 + mu*mu) / ((2.0 + g*g) * pow(max(1.0 + g*g - 2.0*g*mu, 1e-4), 1.5));
    return textureLod(uLutR, uv, 0.0).rgb * ray + textureLod(uLutM, uv, 0.0).rgb * mie
         + uNightSky * (1.65 - clamp(d.y, 0.0, 1.0));
}
// Fase 7.1: Fuera del dominio fluido de 24 km x 24 km las nubes se desvanecen suavemente a 0
// en el margen exterior (sin reflexión especular/espejo).
vec3 sampleHyd(vec3 p) {
    if (p.y <= 0.0 || p.y >= uDomain.y) return vec3(0.0);
    vec2 rXZ = p.xz / uDomain.xz + 0.5;
    float edgeDist = max(abs(rXZ.x - 0.5), abs(rXZ.y - 0.5));
    if (edgeDist >= 0.5) return vec3(0.0);
    float latFade = 1.0 - smoothstep(0.45, 0.50, edgeDist);
    vec2 pad = 0.5 / vec2(float(NX), float(NZ));
    vec2 uvXZ = clamp(rXZ, pad, 1.0 - pad);
    vec3 uvw = vec3(uvXZ.x, p.y / uDomain.y, uvXZ.y);
    vec3 hyd = mix(textureLod(uCloudPrev, uvw, 0.0).rgb, textureLod(uCloudCurr, uvw, 0.0).rgb, uBlend);
    float topFade = 1.0 - smoothstep(uDomain.y - 450.0, uDomain.y - 30.0, p.y);
    return hyd * topFade * latFade;
}
// Fase 7.2: Separación explícita entre modo físico (uRenderMode == 1, extinción Mie pura sin
// esculpido ni piso 0.34 g/kg) y modo estético (uRenderMode == 0, factor 0.27 + Perlin-Worley).
vec2 cloudSigmas(vec3 p, bool fine) {
    vec3 hyd = sampleHyd(p);
    float ql = hyd.x, qi = hyd.y;
    if (ql + qi < 0.004) return vec2(0.0);
    if (uRenderMode == 1) {
        return vec2(ql * EXT_LIQ_PHYS, qi * EXT_ICE_PHYS);
    }
    if (fine && uDetail == 1) {
        vec3 pW = (p - uDrift) / NOISE_TILE;
        vec4 n = textureLod(uNoise, pW, 0.0);
        vec3 warp = (n.gbr - 0.5) * 0.16;
        vec4 n2 = textureLod(uNoise, pW * 2.65 + warp, 0.0);
        if (ql > 0.004) {
            float baseN = mix(n.r, n2.r, 0.36);
            float erodeN = mix(n.g, n2.a, 0.52);
            float s = clamp(ql / SCULPT_QL_FLOOR_GKG, 0.0, 1.0);
            float er = clamp(0.76 * (1.0 - baseN) + 0.40 * (1.0 - erodeN) - 0.16, 0.0, 0.90);
            float shaped = clamp((s - er) / max(1.0 - er, 0.07), 0.0, 1.0);
            ql = shaped * max(ql, SCULPT_QL_FLOOR_GKG) * (0.48 + 1.06 * baseN);
            float edge = 1.0 - smoothstep(0.14, 0.85, shaped);
            ql *= mix(1.0, 0.52 + 0.78 * n2.a, edge);
        }
        if (qi > 0.004) {
            float sI = clamp(qi / SCULPT_QI_FLOOR_GKG, 0.0, 1.0);
            float erI = clamp(0.58 * (1.0 - mix(n.b, n2.b, 0.35)), 0.0, 0.72);
            qi = clamp((sI - erI) / max(1.0 - erI, 0.12), 0.0, 1.0) * max(qi, SCULPT_QI_FLOOR_GKG);
        }
    }
    return vec2(ql * EXT_LIQ, qi * EXT_ICE);
}
