uniform sampler3D uPresFine, uRhsFine;
uniform sampler2D uTerrainTex;
layout(r32f, binding = 0) writeonly uniform image3D uCoarseRhs;
layout(r32f, binding = 1) writeonly uniform image3D uCoarseErr;

float fineRes(ivec3 c) {
    if (!isFluidCell(c, GRID, CELL, uTerrainTex)) return 0.0;
    float wx = 1.0/(CELL.x*CELL.x), wy = 1.0/(CELL.y*CELL.y), wz = 1.0/(CELL.z*CELL.z);
    ivec3 offs[6] = ivec3[6](ivec3(1,0,0),ivec3(-1,0,0),ivec3(0,1,0),ivec3(0,-1,0),ivec3(0,0,1),ivec3(0,0,-1));
    float ws[6] = float[6](wx, wx, wy, wy, wz, wz);
    float diag = 0.0, sumN = 0.0;
    for (int i = 0; i < 6; ++i) {
        ivec3 nb = c + offs[i];
        if (nb.y < 0 || nb.y >= GRID.y) continue;
        if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z) { diag += ws[i]; continue; }
        if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) continue;
        diag += ws[i]; sumN += ws[i] * texelFetch(uPresFine, nb, 0).r;
    }
    return texelFetch(uRhsFine, c, 0).r - (diag * texelFetch(uPresFine, c, 0).r - sumN);
}
void main() {
    ivec3 cid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(cid, ivec3(CNX, CNY, CNZ)))) return;
    float sumR = 0.0; int cnt = 0;
    for (int dz = 0; dz < 2; ++dz)
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                ivec3 f = cid * 2 + ivec3(dx, dy, dz);
                if (isFluidCell(f, GRID, CELL, uTerrainTex)) { sumR += fineRes(f); cnt++; }
            }
    imageStore(uCoarseRhs, cid, vec4(cnt > 0 ? sumR / float(cnt) : 0.0, 0.0, 0.0, 0.0));
    imageStore(uCoarseErr, cid, vec4(0.0));
}
