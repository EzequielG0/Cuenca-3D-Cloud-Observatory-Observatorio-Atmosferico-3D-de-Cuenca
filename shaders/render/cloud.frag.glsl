in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(location = 1) out float oDist;

uniform sampler2D uScene;
uniform vec3 uSunLow, uSunHigh;
uniform float uTime, uNight;
uniform int uTemporal;
uniform ivec2 uBayerOff;
uniform vec2 uFullSize;

float stepSize(float t) {
    float nearBase = mix(26.0, STEP_M, smoothstep(600.0, 2600.0, t));
    return nearBase * (1.0 + t / 5200.0);
}
float rainSigma(vec3 p, float ds) {
    float qr = sampleHyd(p).z;
    if (qr < 0.008) return 0.0;
    float s1 = textureLod(uNoise, vec3(p.x / 520.0, (p.y + 460.0 * uTime) / 4800.0, p.z / 520.0), 0.0).a;
    float hiW = 0.45 * (1.0 - smoothstep(45.0, 140.0, ds));
    float streak = s1;
    if (hiW > 0.01) {
        float s2 = textureLod(uNoise, vec3(p.x / 210.0, (p.y + 620.0 * uTime) / 2600.0, p.z / 210.0), 0.0).g;
        streak = mix(s1, s2, hiW);
    }
    float onset = smoothstep(0.008, 0.065, qr);
    return qr * EXT_RAIN * onset * smoothstep(0.20, 0.80, streak);
}
float lightOD(vec3 p) {
    float od = 0.0, ds = 58.0;
    for (int i = 0; i < LIGHT_STEPS; ++i) {
        vec2 sg = cloudSigmas(p + uLightDir * (0.5 * ds), i < 3);
        od += (sg.x + sg.y) * ds;
        p += uLightDir * ds;
        ds *= 1.65;
    }
    return od;
}
vec3 evalGodRays(vec3 ro, vec3 rd, float maxT, float jitter, float mu) {
    if (uSunDir.y < -0.02 || maxT < 250.0) return vec3(0.0);
    float lim = min(maxT, 16000.0), ds = lim / 10.0, t = jitter * ds;
    float phaseMie = hgPhase(mu, 0.72) * 0.45 + 0.04;
    vec3 shafts = vec3(0.0);
    for (int i = 0; i < 10; ++i) {
        vec3 p = ro + rd * t;
        if (p.y > 0.0 && p.y < uDomain.y * 0.65) {
            float shOD = 0.0;
            for (int k = 1; k <= 3; ++k) {
                vec2 sg = cloudSigmas(p + uLightDir * (float(k) * 520.0), false);
                shOD += (sg.x + sg.y) * 520.0;
            }
            shafts += exp(-shOD * 1.15) * exp(-p.y / 2200.0) * ds;
        }
        t += ds;
    }
    float sunF = smoothstep(-0.02, 0.16, uSunDir.y) * (1.0 - 0.55 * smoothstep(0.35, 0.75, uSunDir.y));
    return uSunLow * shafts * (phaseMie * 1.35e-5 * sunF);
}

void main() {
    oColor = vec4(0.0);
    oDist = 0.0;

    ivec2 fullPx = (uTemporal == 1) ? (ivec2(gl_FragCoord.xy) * 2 + uBayerOff) : ivec2(vUV * uFullSize);
    vec2 rayUV = (uTemporal == 1) ? ((vec2(fullPx) + 0.5) / uFullSize) : vUV;

    vec3 ro = uCamPos, rd = rayFromUV(rayUV);
    float dy = abs(rd.y) < 1e-4 ? 1e-4 : rd.y;
    float ta = -ro.y / dy, tb = (uDomain.y - ro.y) / dy;
    float tMin = max(min(ta, tb), 0.0), tMax = min(max(ta, tb), FAR_M);

    ivec2 sceneCoord = clamp(fullPx, ivec2(0), textureSize(uScene, 0) - 1);
    float terrDistM = 1000.0 * texelFetch(uScene, sceneCoord, 0).a;
    tMax = min(tMax, terrDistM);
    if (tMax <= tMin) return;

    float mu = dot(rd, uLightDir);
    vec3 zen = skyRadiance(vec3(0.0, 1.0, 0.0));
    vec3 hor = skyRadiance(normalize(vec3(rd.x, 0.055, rd.z)));
    vec3 ambTop = 1.32 * zen + 0.45 * hor;
    vec3 ambBot = 0.28 * zen + 0.18 * hor;
    vec3 phase = vec3(
        mix(hgPhase(mu, -0.15), hgPhase(mu, 0.80), 0.54),
        mix(hgPhase(mu, -0.08), hgPhase(mu, 0.48), 0.52),
        mix(hgPhase(mu,  0.00), hgPhase(mu, 0.28), 0.50)
    );

    float jit = ign(vec2(fullPx) + fract(uTime * 13.7) * 17.0);
    float tStart = tMin + jit * min(stepSize(tMin), max(tMax - tMin, 1.0));
    float t = tStart, T = 1.0, od = 0.0, wsum = 0.0, dsum = 0.0;
    vec3 L = vec3(0.0);
    bool fine = false;
    int empty = 0;

    for (int i = 0; i < MAX_STEPS; ++i) {
        if (t >= tMax || T < 0.01) break;
        float ds = stepSize(t);
        vec3 p = ro + rd * t;
        if (!fine) {
            vec2 sg0 = cloudSigmas(p, false);
            if (t + ds * COARSE >= tMax || sg0.x + sg0.y > 0.0 || rainSigma(p, ds * COARSE) > 0.0) {
                fine = true; empty = 0; t = max(t - ds * (COARSE - 1.0), tStart);
            } else {
                t += ds * COARSE;
            }
            continue;
        }
        float fade = 1.0 - smoothstep(0.65 * FAR_M, FAR_M, t);
        vec2 sg = cloudSigmas(p, true) * fade;
        float cSig = sg.x + sg.y;
        float rSig = rainSigma(p, ds) * fade * exp(-cSig * 220.0);
        float sigma = cSig + rSig;
        if (sigma > 1e-6) {
            empty = 0;
            float hNorm = clamp(p.y / uDomain.y, 0.0, 1.0);
            vec3 sunCol = mix(uSunLow, uSunHigh, smoothstep(0.12, 0.78, hNorm));
            float cityFactor = uNight * exp(-dot(p.xz, p.xz) / 2.2e7) * (1.0 - smoothstep(0.05, 0.42, hNorm));

            // Lluvia translúcida fría con rebote urbano nocturno y dispersión ambiental
            vec3 rainCol = vec3(0.0);
            if (rSig > 1e-6) {
                float rOD = (T > 0.05) ? lightOD(p) : od;
                float rainShade = 0.24 + 0.76 * exp(-rOD * 0.85);
                float backlit = hgPhase(mu, 0.68) * 0.24;
                vec3 skyAmb = 0.45 * zen + 0.35 * hor;
                float skyLum = dot(skyAmb, vec3(0.299, 0.587, 0.114));
                vec3 coolBase = vec3(0.22, 0.34, 0.50) * mix(vec3(max(skyLum, 0.005)), skyAmb, 0.20);
                float sunLum = dot(sunCol, vec3(0.299, 0.587, 0.114));
                vec3 silverRim = vec3(0.42, 0.56, 0.72) * sunLum * backlit * exp(-rOD * 1.0);
                vec3 rainCityBounce = vec3(0.0055, 0.0046, 0.0042) * cityFactor;
                vec3 nightAmb = uNightSky * vec3(0.42, 0.52, 0.72) * uNight;
                rainCol = coolBase * rainShade + silverRim + rainCityBounce + nightAmb;
            }

            vec3 src = rainCol;
            if (cSig > 1e-6) {
                if (T > 0.05) od = lightOD(p);
                float iceFrac = sg.y / cSig;
                float ms = phase.x * exp(-od) + 0.50 * phase.y * exp(-0.40 * od) + 0.25 * phase.z * exp(-0.14 * od);
                float powder = 1.0 - exp(-cSig * 240.0);
                ms *= mix(1.0, powder, (1.0 - 0.55 * iceFrac) * 0.68 * (1.0 - smoothstep(-0.2, 0.72, mu)));
                vec3 iceTint = mix(vec3(1.0), vec3(0.95, 0.98, 1.05), iceFrac);
                vec3 cityBounce = vec3(0.012, 0.0068, 0.0030) * cityFactor;
                float coreDense = 1.0 - exp(-cSig * 165.0);
                float ambOcc = mix(1.0, (0.36 + 0.64 * exp(-od * 0.30)) * (1.0 - 0.34 * coreDense), uNight);
                vec3 nAmbBot = ambBot * mix(1.0, 0.58, uNight);
                vec3 nAmbTop = ambTop * mix(1.0, 1.15, uNight);
                float vGrad = smoothstep(0.08, mix(0.48, 0.82, uNight), hNorm);
                vec3 amb = mix(nAmbBot, nAmbTop, vGrad) * ambOcc + cityBounce * (0.65 + 0.35 * (1.0 - coreDense));
                vec3 lit = (sunCol * ms + amb) * iceTint;
                src = mix(rainCol, lit, cSig / sigma);
            }
            float tr = exp(-min(sigma * ds, 1.6));
            float w = T * (1.0 - tr);
            L += w * src; dsum += w * t; wsum += w; T *= tr;
        } else if (++empty > 5) {
            fine = false;
        }
        t += ds;
    }

    float firstDist = (wsum > 0.0) ? (dsum / wsum) : tMax;
    if (wsum > 0.0) {
        L = mix(L, hor * (1.0 - T), 1.0 - exp(-max(firstDist - 3500.0, 0.0) / 34000.0));
        oDist = firstDist / 1000.0;
    }
    L += evalGodRays(ro, rd, min(firstDist, terrDistM), jit, mu);
    oColor = vec4(L, clamp((1.0 - T) / 0.99, 0.0, 1.0));
}
