uniform sampler3D uVelOrig, uVelStar, uThermoOrig, uThermoStar;
uniform sampler2D uTerrainTex;
uniform float uDt;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(rgba32f, binding = 1) writeonly uniform image3D uThermoOut;

void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(gid, GRID))) return;
    if (!isFluidCell(gid, GRID, CELL, uTerrainTex)) {
        vec4 th = texelFetch(uThermoStar, gid, 0);
        imageStore(uVelOut, gid, vec4(0.0));
        imageStore(uThermoOut, gid, vec4(th.x, th.y, 0.0, 0.0));
        return;
    }
    vec3 pos = (vec3(gid) + 0.5) * CELL;
    vec3 v0 = texelFetch(uVelOrig, gid, 0).xyz;
    vec3 midPos = clampToFluidPos(pos - 0.5 * uDt * v0, uTerrainTex);
    vec3 vMid = textureLod(uVelOrig, worldPosToUVW(midPos), 0.0).xyz;
    vec3 prevPos = clampToFluidPos(pos - uDt * vMid, uTerrainTex);
    vec3 uvwFwd = worldPosToUVW(clampToFluidPos(pos + uDt * v0, uTerrainTex));

    vec3 velStar = texelFetch(uVelStar, gid, 0).xyz;
    vec3 velMC = velStar + 0.5 * (v0 - textureLod(uVelStar, uvwFwd, 0.0).xyz);
    vec4 thOrig = texelFetch(uThermoOrig, gid, 0);
    vec4 thStar = texelFetch(uThermoStar, gid, 0);
    vec3 thMC = thStar.xyz + 0.5 * (thOrig.xyz - textureLod(uThermoStar, uvwFwd, 0.0).xyz);

    ivec3 c0 = ivec3(floor(clamp(prevPos / CELL - 0.5, vec3(0.0), vec3(GRID - 2))));
    vec3 vMin = vec3(1e9), vMax = vec3(-1e9), tMin = vec3(1e9), tMax = vec3(-1e9);
    int flCnt = 0;
    for (int dz = 0; dz <= 1; ++dz)
        for (int dy = 0; dy <= 1; ++dy)
            for (int dx = 0; dx <= 1; ++dx) {
                ivec3 nb = c0 + ivec3(dx, dy, dz);
                if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) continue;
                vec3 vn = texelFetch(uVelOrig, nb, 0).xyz;
                vec3 tn = texelFetch(uThermoOrig, nb, 0).xyz;
                vMin = min(vMin, vn); vMax = max(vMax, vn);
                tMin = min(tMin, tn); tMax = max(tMax, tn);
                flCnt++;
            }

    vec3 velF = (flCnt > 0) ? clamp(velMC, vMin, vMax) : velStar;
    vec3 th3F = (flCnt > 0) ? clamp(thMC, tMin, tMax) : thStar.xyz;
    vec4 thF = vec4(th3F.x, max(th3F.y, 0.0), max(th3F.z, 0.0), max(thStar.w, 0.0));
    if (gid.x <= 1 || gid.x >= GRID.x - 2 || gid.z <= 1 || gid.z >= GRID.z - 2) {
        velF = velStar; thF = thStar;
    }
    imageStore(uVelOut, gid, vec4(velF, 0.0));
    imageStore(uThermoOut, gid, thF);
}
