in vec2 vUV;
layout(location = 0) out vec4 oColor;
uniform sampler2D uGoesReg;
uniform vec3 uMoonDir, uSunDisk, uCirrusLight;
uniform vec2 uCirrusDrift, uUpperWindDir;
uniform float uCirrusCover, uCirrusThr, uCirrusAlt, uNight;
uniform int uUseGoes;

void main() {
    vec3 ro = uCamPos, rd = rayFromUV(vUV);
    vec3 col = skyRadiance(rd.y < 0.004 ? normalize(vec3(rd.x, 0.004, rd.z)) : rd);

    if (uNight > 0.02 && rd.y > 0.0) {
        vec3 g = rd * 260.0;
        float r = fract(sin(dot(floor(g), vec3(12.9898, 78.233, 37.719))) * 43758.5453);
        if (r > 0.9955)
            col += vec3(0.055, 0.062, 0.080) * uNight * (1.0 - smoothstep(0.04, 0.34, length(fract(g) - 0.5))) * smoothstep(0.0, 0.18, rd.y);
    }
    col += uSunDisk * smoothstep(0.999976, 0.999988, dot(rd, uSunDir));
    float mm = dot(rd, uMoonDir);
    if (mm > 0.999968) {
        vec3 off = (rd - uMoonDir * mm) / 0.0075;
        float r2 = dot(off, off);
        if (r2 < 1.0) {
            vec3 nM = off - uMoonDir * sqrt(1.0 - r2);
            col += vec3(0.55, 0.54, 0.50) * (0.015 + max(dot(nM, uSunDir), 0.0)) * (1.0 - smoothstep(0.84, 1.0, sqrt(r2)));
        }
    }

    // Manto alto de cirros/cirrostratos estirado por el viento real en 200-300 hPa
    if (rd.y > 0.012 && ro.y < uCirrusAlt) {
        float t = (uCirrusAlt - ro.y) / rd.y;
        vec2 xzRaw = ro.xz + rd.xz * t;
        vec2 xz = xzRaw - uCirrusDrift;
        vec2 wDir = uUpperWindDir;
        vec2 wPerp = vec2(-wDir.y, wDir.x);
        vec2 xzRot = vec2(dot(xz, wDir), dot(xz, wPerp));
        xzRot += 320.0 * (textureLod(uNoise, vec3(xzRot / 42000.0, 0.31), 0.0).bg - 0.5);

        float a = textureLod(uNoise, vec3(xzRot.x / 54000.0, xzRot.y / 22000.0, 0.21), 0.0).b;
        float b = textureLod(uNoise, vec3(xzRot.x / 19000.0, xzRot.y / 7200.0, 0.67), 0.0).b;
        float streak = textureLod(uNoise, vec3(xzRot.x / 26000.0, xzRot.y / 4200.0, 0.43), 0.0).b;

        float dens = 0.0, thick = 0.0;
        if (uUseGoes == 1) {
            vec2 regUV = clamp((xzRaw - uCirrusDrift * 0.20) / REG_SPAN + 0.5, vec2(0.002), vec2(0.998));
            vec2 gr = textureLod(uGoesReg, regUV, 0.0).rg;
            thick = gr.g;
            dens = clamp(gr.r * (0.74 + 0.30 * mix(a, streak, 0.45)), 0.0, 0.88);
        } else if (uCirrusCover > 0.01) {
            dens = smoothstep(uCirrusThr - 0.08, uCirrusThr + 0.32, mix(a, b, 0.38)) * (0.52 + 0.36 * streak);
        }

        dens *= smoothstep(0.015, 0.14, rd.y) * exp(-t / 115000.0);
        if (dens > 0.002) {
            float selfShade = 1.0 - 0.38 * thick;
            vec3 lit = uCirrusLight * selfShade * (0.28 * hgPhase(dot(rd, uLightDir), 0.62) + 0.032)
                     + skyRadiance(vec3(0.0, 1.0, 0.0)) * (0.50 - 0.14 * thick);
            col = mix(col, lit, dens);
        }
    }
    oColor = vec4(col, 85.0);
}
