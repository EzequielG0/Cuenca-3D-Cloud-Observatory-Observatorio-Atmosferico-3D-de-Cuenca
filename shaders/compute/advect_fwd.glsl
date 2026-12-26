uniform sampler3D uVelIn, uThermoIn, uPrecipIn;
uniform sampler2D uTerrainTex, uEnvTex;
uniform float uDt;
uniform int uSedimentEnable;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelStar;
layout(rgba32f, binding = 1) writeonly uniform image3D uThermoStar;
layout(r32f,    binding = 2) writeonly uniform image3D uPrecipOut;
layout(r32f,    binding = 3) uniform image2D uSurfPrecipIO;

void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(gid, GRID))) return;
    if (!isFluidCell(gid, GRID, CELL, uTerrainTex)) {
        vec4 th = texelFetch(uThermoIn, gid, 0);
        imageStore(uVelStar, gid, vec4(0.0));
        imageStore(uThermoStar, gid, vec4(th.x, th.y, 0.0, 0.0));
        imageStore(uPrecipOut, gid, vec4(0.0));
        return;
    }
    vec3 pos = (vec3(gid) + 0.5) * CELL;
    vec3 v0 = texelFetch(uVelIn, gid, 0).xyz;
    vec3 midPos = clampToFluidPos(pos - 0.5 * uDt * v0, uTerrainTex);
    vec3 vMid = textureLod(uVelIn, worldPosToUVW(midPos), 0.0).xyz;
    vec3 prevPos = clampToFluidPos(pos - uDt * vMid, uTerrainTex);
    vec3 uvwPrev = worldPosToUVW(prevPos);
    vec3 velS = textureLod(uVelIn, uvwPrev, 0.0).xyz;
    vec4 thS = textureLod(uThermoIn, uvwPrev, 0.0);

    float iceFall = (uSedimentEnable == 1) ? ICE_FALL : 0.0;
    float rainFall = (uSedimentEnable == 1) ? RAIN_FALL : 0.0;

    // Fase 3.4: acumular lluvia que sale por la primera celda fluida sobre el suelo en campo 2D [mm == kg/m^2]
    bool nearG = !isFluidCell(gid - ivec3(0, 1, 0), GRID, CELL, uTerrainTex);
    if (nearG && rainFall > 0.0) {
        float qrHere = max(texelFetch(uPrecipIn, gid, 0).r, 0.0);
        float vDown = max(rainFall - v0.y, 0.0);
        if (qrHere > 0.0 && vDown > 0.0) {
            float rho0 = texelFetch(uEnvTex, ivec2(gid.y, 2), 0).z;
            float dMm = rho0 * qrHere * min(vDown * uDt, CELL.y);
            float prevMm = imageLoad(uSurfPrecipIO, ivec2(gid.x, gid.z)).r;
            imageStore(uSurfPrecipIO, ivec2(gid.x, gid.z), vec4(prevMm + dMm, 0.0, 0.0, 0.0));
        }
    }

    vec3 icePrev = pos - uDt * (vMid - vec3(0.0, iceFall, 0.0));
    float qiS = (icePrev.y >= DOMAIN.y) ? 0.0 : textureLod(uThermoIn, worldPosToUVW(clampToFluidPos(icePrev, uTerrainTex)), 0.0).w;
    vec3 rainPrev = pos - uDt * (vMid - vec3(0.0, rainFall, 0.0));
    float qrOut = (rainPrev.y >= DOMAIN.y) ? 0.0 : textureLod(uPrecipIn, worldPosToUVW(clampToFluidPos(rainPrev, uTerrainTex)), 0.0).r;

    imageStore(uVelStar, gid, vec4(velS, 0.0));
    imageStore(uThermoStar, gid, vec4(thS.x, max(thS.y, 0.0), max(thS.z, 0.0), max(qiS, 0.0)));
    imageStore(uPrecipOut, gid, vec4(max(qrOut, 0.0), 0.0, 0.0, 0.0));
}
