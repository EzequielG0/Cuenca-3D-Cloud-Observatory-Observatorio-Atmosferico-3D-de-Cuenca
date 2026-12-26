uniform sampler2D uEnvTex, uTerrainTex, uPatternTex, uGoesTex;
uniform vec4 uLowLayer, uMidLayer;
uniform float uCapeNorm;
uniform int uForcingEnable, uNudgeEnable, uUseGoes;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(rgba32f, binding = 1) writeonly uniform image3D uThermoOut;
layout(r32f,    binding = 2) writeonly uniform image3D uPrecipOut;
layout(r32f,    binding = 3) writeonly uniform image3D uPresOut;

void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(gid, GRID))) return;
    vec4 env0 = texelFetch(uEnvTex, ivec2(gid.y, 0), 0);
    vec4 env1 = texelFetch(uEnvTex, ivec2(gid.y, 1), 0);
    vec4 env2 = texelFetch(uEnvTex, ivec2(gid.y, 2), 0);
    float exner = env0.y, th0 = env0.z, qvs0 = env0.w;
    float U = env1.x, W = env1.y, rh = env1.z;
    float qv0_base = env2.y;
    bool fluid = isFluidCell(gid, GRID, CELL, uTerrainTex);
    // Fase 5.1 + 5.4: sin nudging (modo libre o pruebas idealizadas), el perfil inicial
    // conserva su humedad real sin recortes y las capas saturadas (rh >= 1.0) forman nube por sí mismas.
    if (uForcingEnable == 0 || uNudgeEnable == 0) {
        float qtFree = max(rh * qvs0, 0.0);
        float qvFree = min(qtFree, qvs0);
        float qCondFree = fluid ? max(qtFree - qvs0, 0.0) : 0.0;
        float iceFree = sstep(-4.0, -24.0, th0 * exner - 273.15);
        imageStore(uVelOut, gid, fluid ? vec4(U, 0.0, W, 0.0) : vec4(0.0));
        imageStore(uThermoOut, gid, vec4(0.0, qvFree, qCondFree * (1.0 - iceFree), qCondFree * iceFree));
        imageStore(uPrecipOut, gid, vec4(0.0));
        imageStore(uPresOut, gid, vec4(0.0));
        return;
    }
    vec2 uv = (vec2(gid.xz) + 0.5) / vec2(GRID.xz);
    vec4 pat = textureLod(uPatternTex, uv, 0.0);
    vec4 goes = textureLod(uGoesTex, cellToGISUV(gid.xz, GRID.xz), 0.0);
    float yc = (float(gid.y) + 0.5) * CELL.y;

    // Fase 5.2: máscara satelital GOES-19 (solo en modo asimilación con uUseGoes==1)
    if (uUseGoes == 1 && goes.r < 0.25) {
        rh = min(rh, 0.80);
    } else if (uUseGoes == 1 && goes.g > 0.35 && goes.b > 450.0) {
        float base = clamp(min(uLowLayer.x, goes.b - 550.0), 550.0, 2200.0);
        float top = clamp(goes.b + 160.0 * pat.r, base + 380.0, DOMAIN.y - 350.0);
        float win = sstep(base - 180.0, base + 120.0, yc) * (1.0 - sstep(top - 160.0, top + 200.0, yc));
        rh = mix(rh, max(rh, 1.0 + NUDGE_AMP * (0.45 + 0.75 * goes.a + 0.35 * pat.r)), win);
    } else {
        float satB = (uUseGoes == 1) ? (0.25 * goes.a) : 0.0;
        if (uLowLayer.z > 0.02) {
            float exc = (pat.r + satB) - uLowLayer.w;
            float top = uLowLayer.x + uLowLayer.y * (0.55 + 0.85 * clamp(exc / 1.4, 0.0, 1.0));
            float win = sstep(uLowLayer.x - 160.0, uLowLayer.x + 120.0, yc) * (1.0 - sstep(top - 140.0, top + 200.0, yc));
            rh = mix(rh, max(rh, 1.0 + NUDGE_AMP * clamp(exc, -0.7, 1.6)), win);
        }
        if (uMidLayer.z > 0.02) {
            float exc = (pat.b + satB) - uMidLayer.w;
            float top = uMidLayer.x + uMidLayer.y * (0.55 + 0.85 * clamp(exc / 1.4, 0.0, 1.0));
            float win = sstep(uMidLayer.x - 200.0, uMidLayer.x + 120.0, yc) * (1.0 - sstep(top - 160.0, top + 220.0, yc));
            rh = mix(rh, max(rh, 1.0 + 0.85 * NUDGE_AMP * clamp(exc, -0.7, 1.6)), win);
        }
    }

    float baseJitter = clamp((0.7 * pat.r + 0.3 * pat.g) * 0.75, -1.0, 1.0) * 130.0;
    float subLo = max(uLowLayer.x - 260.0 + baseJitter, 420.0);
    float subHi = max(uLowLayer.x - 40.0 + baseJitter, subLo + 220.0);
    float subCloud = 1.0 - sstep(subLo, subHi, yc);
    rh = mix(rh, min(rh, 0.82), subCloud);

    float qt = max(rh * qvs0, 0.0);
    float qv = min(qt, qvs0);
    float qCond = fluid ? max(qt - qvs0, 0.0) : 0.0;
    float iceF = sstep(-4.0, -24.0, th0 * exner - 273.15);
    float th_p = fluid ? (0.10 + 0.14 * uCapeNorm) * pat.g * exp(-yc / 1600.0) : 0.0;

    imageStore(uVelOut, gid, fluid ? vec4(U, 0.0, W, 0.0) : vec4(0.0));
    imageStore(uThermoOut, gid, vec4(th_p, qv, qCond * (1.0 - iceF), qCond * iceF));
    imageStore(uPrecipOut, gid, vec4(0.0));
    imageStore(uPresOut, gid, vec4(0.0));
}
