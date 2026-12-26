uniform sampler3D uVelIn, uThermoIn, uPrecipIn;
uniform sampler2D uEnvTex, uTerrainTex, uPatternTex, uGoesTex;
uniform vec4 uLowLayer, uMidLayer;
uniform vec2 uShiftLow, uShiftMid, uBias;
uniform float uPhase, uSunUp, uPrecipBoost, uLift;
uniform float uThetaRelaxRate, uWDampRate, uNuVel, uKappaTh, uDt;
uniform int uUseGoes, uForcingEnable, uNudgeEnable, uSpongeEnable, uMicroEnable, uOroBlendEnable;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(rgba32f, binding = 1) writeonly uniform image3D uThermoOut;
layout(r32f,    binding = 2) writeonly uniform image3D uPrecipOut;

vec3 velNb(ivec3 nb, vec3 vc) {
    if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z || nb.y >= GRID.y) return vc;
    if (nb.y < 0 || !isFluidCell(nb, GRID, CELL, uTerrainTex)) return vec3(0.0);
    return texelFetch(uVelIn, nb, 0).xyz;
}
vec3 lapVelMetric(ivec3 g, vec3 vc) {
    // Fase 4.5: laplaciano físico [m^-2] con métricas dx^-2, dy^-2, dz^-2
    float invDx2 = 1.0 / (CELL.x * CELL.x);
    float invDy2 = 1.0 / (CELL.y * CELL.y);
    float invDz2 = 1.0 / (CELL.z * CELL.z);
    vec3 lx = (velNb(g+ivec3(1,0,0), vc) - 2.0 * vc + velNb(g-ivec3(1,0,0), vc)) * invDx2;
    vec3 ly = (velNb(g+ivec3(0,1,0), vc) - 2.0 * vc + velNb(g-ivec3(0,1,0), vc)) * invDy2;
    vec3 lz = (velNb(g+ivec3(0,0,1), vc) - 2.0 * vc + velNb(g-ivec3(0,0,1), vc)) * invDz2;
    return lx + ly + lz;
}
vec4 thNb(ivec3 nb, vec4 tc) {
    return isFluidCell(nb, GRID, CELL, uTerrainTex) ? texelFetch(uThermoIn, nb, 0) : tc;
}
vec4 lapThMetric(ivec3 g, vec4 tc) {
    // Fase 3.5 + 4.5: laplaciano físico [m^-2] con Neumann homogénea en celdas sólidas y bordes
    float invDx2 = 1.0 / (CELL.x * CELL.x);
    float invDy2 = 1.0 / (CELL.y * CELL.y);
    float invDz2 = 1.0 / (CELL.z * CELL.z);
    vec4 lx = (thNb(g+ivec3(1,0,0), tc) - 2.0 * tc + thNb(g-ivec3(1,0,0), tc)) * invDx2;
    vec4 ly = (thNb(g+ivec3(0,1,0), tc) - 2.0 * tc + thNb(g-ivec3(0,1,0), tc)) * invDy2;
    vec4 lz = (thNb(g+ivec3(0,0,1), tc) - 2.0 * tc + thNb(g-ivec3(0,0,1), tc)) * invDz2;
    return lx + ly + lz;
}

void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(gid, GRID))) return;
    vec4 env0 = texelFetch(uEnvTex, ivec2(gid.y, 0), 0);
    vec4 env1 = texelFetch(uEnvTex, ivec2(gid.y, 1), 0);
    vec4 env2 = texelFetch(uEnvTex, ivec2(gid.y, 2), 0);
    float pHpa = env0.x, exner = env0.y, th0 = env0.z, qvs0 = env0.w;
    float U_tgt = env1.x, W_tgt = env1.y, rh_env = env1.z, windW = env1.w;
    float dth0_dz = env2.x, qv0_base = env2.y;

    vec4 th = texelFetch(uThermoIn, gid, 0);
    vec3 vel = texelFetch(uVelIn, gid, 0).xyz;
    float qr = max(texelFetch(uPrecipIn, gid, 0).r, 0.0);
    if (!isFluidCell(gid, GRID, CELL, uTerrainTex)) {
        imageStore(uVelOut, gid, vec4(0.0));
        imageStore(uThermoOut, gid, vec4(0.0, th.y, 0.0, 0.0));
        imageStore(uPrecipOut, gid, vec4(0.0));
        return;
    }

    float invH2Sum = 2.0 / (CELL.x * CELL.x) + 2.0 / (CELL.y * CELL.y) + 2.0 / (CELL.z * CELL.z);
    float maxNuStable = 0.45 / max(uDt * invH2Sum, 1e-12);
    if (uNuVel > 0.0)   vel += min(uNuVel, maxNuStable) * uDt * lapVelMetric(gid, vel);
    if (uKappaTh > 0.0) th  += min(uKappaTh, maxNuStable) * uDt * lapThMetric(gid, th);

    float th_p = th.x, qv = max(th.y, 0.0), qc = max(th.z, 0.0), qi = max(th.w, 0.0);
    float yc = (float(gid.y) + 0.5) * CELL.y;

    // Fase 2.2: advección vertical de la estratificación base D(theta')/Dt = -w * d(theta0)/dz + ...
    th_p -= vel.y * dth0_dz * uDt;

    if (uMicroEnable == 1) {
        microCondensation(th_p, qv, qc, th0, exner, pHpa);
        microFreezing(th_p, qc, qi, th0, exner, uDt);
        microDeposition(th_p, qv, qi, th0, exner, pHpa, uDt);
        microMelting(th_p, qc, qi, qr, th0, exner, uDt);
        microAutoconversion(qc, qi, qr, uPrecipBoost, uDt);
        microAccretion(qc, qi, qr, uDt);
        microRainEvaporation(th_p, qv, qr, th0, exner, pHpa, uDt);
    }

    float edgeD = float(min(min(gid.x, GRID.x - 1 - gid.x), min(gid.z, GRID.z - 1 - gid.z)));
    float latSp = (uSpongeEnable == 1) ? (1.0 - sstep(0.0, 4.5, edgeD)) : 0.0;
    float topSp = (uSpongeEnable == 1) ? (0.24 * sstep(DOMAIN.y - 950.0, DOMAIN.y, yc)) : 0.0;

    bool nearG = !isFluidCell(gid - ivec3(0, 1, 0), GRID, CELL, uTerrainTex);
    vec2 uv = (vec2(gid.xz) + 0.5) / vec2(GRID.xz);
    vec2 gisUV = cellToGISUV(gid.xz, GRID.xz);

    // Fase 5.1: calentamiento superficial solar activo en modo libre, asimilación y artístico
    // (desactivable mediante uForcingEnable == 0 para pruebas idealizadas)
    if (uForcingEnable == 1 && nearG) {
        float heatW = textureLod(uTerrainTex, gisUV, 0.0).a;
        float hp = (uNudgeEnable == 1)
            ? (0.75 + 0.50 * clamp(textureLod(uPatternTex, uv * 2.0, 0.0).g, -1.0, 1.0))
            : 1.0;
        float solarTerm = max(uSunUp, 0.0) * heatW - 0.03 * (1.0 - clamp(uSunUp * 4.0, 0.0, 1.0));
        th_p += uDt * SURF_HEAT * (solarTerm + max(heatW - 1.0, 0.0) * 0.08) * hp;
    }

    // Bloque de asimilación/forzamiento (desactivado en modo LIBRE):
    //   - Preserva rh_env en cielo despejado (no humedece capas secas 2-6 km).
    //   - Separa capas bajas (< 3 km) y medias (>= 3 km) con espesor físico acotado en GOES-19.
    //   - Acota el condensado objetivo (qCap < Q_AUTO sin precipitación significativa).
    //   - Secado simétrico cuando qt > qt_tgt (elimina condensado sobrante sin trinquete).
    if (uForcingEnable == 1 && uNudgeEnable == 1) {
        float c = cos(uPhase), s = sin(uPhase);
        vec4 goes = textureLod(uGoesTex, gisUV, 0.0);
        float qCap = mix(0.36e-3, 0.92e-3, clamp(uPrecipBoost, 0.0, 1.0));
        float cloudW = 0.0;
        float qCondTgt = 0.0;

        if (uLowLayer.z > 0.02) {
            vec2 pL = textureLod(uPatternTex, fract(uv - uShiftLow), 0.0).rg;
            float gL = c * pL.x + s * pL.y;
            float satL = 0.0;
            bool goesLow = (uUseGoes == 1 && goes.g > 0.35 && goes.b > 450.0 && goes.b < 3000.0);
            if (uUseGoes == 1) {
                if (goes.r < 0.25) satL = -0.65;
                else if (goesLow)  satL = 0.35 * goes.a;
            }
            float excL = (gL + satL) - uLowLayer.w + uBias.x;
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
            vec2 pM = textureLod(uPatternTex, fract(uv - uShiftMid), 0.0).ba;
            float gM = c * pM.x + s * pM.y;
            float satM = 0.0;
            bool goesMid = (uUseGoes == 1 && goes.g > 0.35 && goes.b >= 3000.0);
            if (uUseGoes == 1) {
                if (goes.r < 0.25) satM = -0.75;
                else if (goesMid)  satM = 0.35 * goes.a;
                else               satM = -0.35;
            }
            float excM = (gM + satM) - uMidLayer.w + uBias.y;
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

        vec2 pSub = textureLod(uPatternTex, fract(uv - uShiftLow), 0.0).rg;
        float baseJitter = clamp((c * pSub.x + s * pSub.y) * 0.75, -1.0, 1.0) * 130.0;
        float subLo = max(uLowLayer.x - 260.0 + baseJitter, 420.0);
        float subHi = max(uLowLayer.x - 40.0 + baseJitter, subLo + 220.0);
        float subCloud = 1.0 - sstep(subLo, subHi, yc);
        cloudW *= (1.0 - subCloud);
        qCondTgt *= (1.0 - subCloud);

        float qswLoc = qsatWater(clamp((th0 + th_p) * exner, 190.0, 330.0), pHpa);
        float qvEnv = min(rh_env, 0.995) * qswLoc;
        float satW = sstep(0.0, 0.25, cloudW);
        float qt_tgt = mix(qvEnv, qswLoc, satW) + qCondTgt;
        float tauQEff = mix(TAU_Q, 65.0, satW);
        float qRate = mix(clamp(uDt / tauQEff, 0.0, 0.45), 0.38, latSp);
        float dQt = (qt_tgt - (qv + qc + qi)) * qRate;
        if (dQt >= 0.0) {
            qv += dQt;
        } else {
            float dry = -dQt;
            float qCond = qc + qi;
            float excessCond = max(qCond - qCondTgt, 0.0);
            if (excessCond > 1e-6) {
                float cut = min(excessCond, dry);
                float fC = qc / max(qCond, 1e-7);
                qc = max(qc - cut * fC, 0.0);
                qi = max(qi - cut * (1.0 - fC), 0.0);
                dry -= cut;
            }
            qv = max(qv - dry, 0.0);
        }

        float wRel = mix(windW * (uDt / TAU_WIND), 0.45, latSp);
        vel.x += (U_tgt - vel.x) * wRel;
        vel.z += (W_tgt - vel.z) * wRel;
    } else if (uForcingEnable == 1 && latSp > 0.0) {
        // En modo LIBRE, solo la esponja lateral (borde externo) relaja el viento de entrada
        vel.x += (U_tgt - vel.x) * (0.35 * latSp);
        vel.z += (W_tgt - vel.z) * (0.35 * latSp);
    }

    // Fase 2.4: relajación térmica interior separada de la capa esponja
    float thRelax = max(1.0 - uDt * uThetaRelaxRate, 0.0);
    th_p = clamp(th_p * thRelax * (1.0 - topSp) * (1.0 - 0.35 * latSp), -THETA_P_CLAMP, THETA_P_CLAMP);

    // Fase 2.3: flotabilidad respecto al estado base explícito (theta0, qv0_base)
    float buoy = G_ACCEL * (th_p / max(th0, 200.0) + 0.608 * (qv - qv0_base) - qc - qi - qr);
    float wDamp = 1.0 + uDt * uWDampRate;
    vel.y = (vel.y + clamp(buoy, -BUOY_CLAMP, BUOY_CLAMP) * uDt) * (1.0 - topSp) * (1.0 - 0.45 * latSp) / wDamp;

    if (uForcingEnable == 1 && uOroBlendEnable == 1 && nearG) {
        ivec2 xl = ivec2(max(gid.x - 1, 0), gid.z), xr = ivec2(min(gid.x + 1, GRID.x - 1), gid.z);
        ivec2 zd = ivec2(gid.x, max(gid.z - 1, 0)), zu = ivec2(gid.x, min(gid.z + 1, GRID.z - 1));
        float dhdx = (terrainAtCell(xr, GRID.xz, uTerrainTex) - terrainAtCell(xl, GRID.xz, uTerrainTex)) / (float(xr.x - xl.x) * CELL.x);
        float dhdz = (terrainAtCell(zu, GRID.xz, uTerrainTex) - terrainAtCell(zd, GRID.xz, uTerrainTex)) / (float(zu.y - zd.y) * CELL.z);
        vel.y = mix(vel.y, uLift * clamp(vel.x * dhdx + vel.z * dhdz, -4.5, 4.5), 0.50);
    }
    if (gid.y == GRID.y - 1) vel.y = 0.0;

    imageStore(uVelOut, gid, vec4(clamp(vel.x, -UV_CLAMP, UV_CLAMP), clamp(vel.y, -W_CLAMP, W_CLAMP), clamp(vel.z, -UV_CLAMP, UV_CLAMP), 0.0));
    imageStore(uThermoOut, gid, vec4(th_p, max(qv, 0.0), max(qc, 0.0), max(qi, 0.0)));
    imageStore(uPrecipOut, gid, vec4(max(qr, 0.0), 0.0, 0.0, 0.0));
}
