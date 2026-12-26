uniform sampler2D uEnvTex, uTerrainTex, uPatternTex, uGoesTex;
uniform vec4 uLowLayer, uMidLayer;
uniform float uCapeNorm, uPrecipBoost;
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

    // Balance físico de humedad en asimilación:
    //  - Cielo despejado conserva rh_env (sin humedecer capas secas 2-6 km).
    //  - Condensado objetivo acotado por qCap (< Q_AUTO en régimen sin lluvia / traza).
    //  - Máscara GOES-19 ancla el techo de nube con espesor físico acotado, sin saturar
    //    toda la columna entre base baja y techo medio.
    float qCap = mix(0.36e-3, 0.92e-3, clamp(uPrecipBoost, 0.0, 1.0));
    float cloudW = 0.0;
    float qCondTgt = 0.0;

    if (uLowLayer.z > 0.02) {
        float gL = pat.r;
        float satL = 0.0;
        bool goesLow = (uUseGoes == 1 && goes.g > 0.35 && goes.b > 450.0 && goes.b < 3000.0);
        if (uUseGoes == 1) {
            if (goes.r < 0.25) satL = -0.65;
            else if (goesLow)  satL = 0.35 * goes.a;
        }
        float excL = (gL + satL) - uLowLayer.w;
        if (excL > 0.0) {
            float baseL = clamp(uLowLayer.x, 550.0, 2300.0);
            float topL = min(max(baseL + uLowLayer.y * (0.70 + 0.65 * clamp(excL / 1.2, 0.0, 1.0)), baseL + 1.8 * CELL.y), 2920.0);
            if (goesLow) {
                topL = clamp(goes.b + 100.0 * gL, baseL + max(280.0, 1.6 * CELL.y), 2920.0);
            }
            float rL = 0.35 * CELL.y;
            float winL = sstep(baseL - rL, baseL + rL, yc) * (1.0 - sstep(topL - rL, topL + rL, yc));
            float mL = sstep(0.0, 0.22, excL) * winL;
            cloudW = max(cloudW, mL);
            qCondTgt = max(qCondTgt, mL * qCap * (0.45 + 0.55 * clamp(excL / 1.2, 0.0, 1.0)));
        }
    }

    if (uMidLayer.z > 0.02) {
        float gM = pat.b;
        float satM = 0.0;
        bool goesMid = (uUseGoes == 1 && goes.g > 0.35 && goes.b >= 3000.0);
        if (uUseGoes == 1) {
            if (goes.r < 0.25) satM = -0.75;
            else if (goesMid)  satM = 0.35 * goes.a;
            else               satM = -0.35;
        }
        float excM = (gM + satM) - uMidLayer.w;
        if (excM > 0.0) {
            float baseM, topM;
            if (goesMid) {
                topM = clamp(goes.b + 120.0 * gM, 3350.0, DOMAIN.y - 350.0);
                float thickM = clamp(450.0 + 550.0 * goes.a + 850.0 * clamp(uPrecipBoost - 0.25, 0.0, 1.0), 420.0, 1600.0);
                baseM = max(topM - thickM, (uPrecipBoost > 0.45) ? uLowLayer.x : 3040.0);
            } else {
                baseM = max(uMidLayer.x, 3040.0);
                topM = min(max(baseM + uMidLayer.y * (0.70 + 0.65 * clamp(excM / 1.2, 0.0, 1.0)), baseM + 1.8 * CELL.y), DOMAIN.y - 350.0);
            }
            float rM = 0.35 * CELL.y;
            float winM = sstep(baseM - rM, baseM + rM, yc) * (1.0 - sstep(topM - rM, topM + rM, yc));
            float mM = sstep(0.0, 0.22, excM) * winM;
            cloudW = max(cloudW, mM);
            qCondTgt = max(qCondTgt, mM * 0.90 * qCap * (0.45 + 0.55 * clamp(excM / 1.2, 0.0, 1.0)));
        }
    }

    float baseJitter = clamp((0.7 * pat.r + 0.3 * pat.g) * 0.75, -1.0, 1.0) * 130.0;
    float subLo = max(uLowLayer.x - 260.0 + baseJitter, 420.0);
    float subHi = max(uLowLayer.x - 40.0 + baseJitter, subLo + 220.0);
    float subCloud = 1.0 - sstep(subLo, subHi, yc);
    cloudW *= (1.0 - subCloud);
    qCondTgt *= (1.0 - subCloud);

    float qvEnv = min(rh, 0.995) * qvs0;
    float satW = sstep(0.0, 0.25, cloudW);
    float qt = max(mix(qvEnv, qvs0, satW) + qCondTgt, 0.0);
    float qv = min(qt, qvs0);
    float qCond = fluid ? max(qt - qvs0, 0.0) : 0.0;
    float iceF = sstep(-4.0, -24.0, th0 * exner - 273.15);
    float th_p = fluid ? (0.10 + 0.14 * uCapeNorm) * pat.g * exp(-yc / 1600.0) : 0.0;

    imageStore(uVelOut, gid, fluid ? vec4(U, 0.0, W, 0.0) : vec4(0.0));
    imageStore(uThermoOut, gid, vec4(th_p, qv, qCond * (1.0 - iceF), qCond * iceF));
    imageStore(uPrecipOut, gid, vec4(0.0));
    imageStore(uPresOut, gid, vec4(0.0));
}
