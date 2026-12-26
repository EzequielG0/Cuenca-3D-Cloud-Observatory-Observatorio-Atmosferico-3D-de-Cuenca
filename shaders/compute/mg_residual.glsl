layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
const ivec3 GRID = ivec3(NX, NY, NZ);
const vec3 DOMAIN = vec3(LX, LY, LZ);
const vec3 CELL = vec3(DX, DY, DZ);
uniform sampler3D uPresFine, uRhsFine;
uniform sampler2D uTerrainTex;
layout(rgba32f, binding = 0) writeonly uniform image2D uResOut;

vec2 cellToGISUV(ivec2 xz, ivec2 gridXZ) {
    vec2 wXZ = ((vec2(xz) + 0.5) / vec2(gridXZ) - 0.5) * DOMAIN.xz;
    return clamp(wXZ / TERRAIN_SPAN + 0.5, vec2(0.001), vec2(0.999));
}
bool isFluidCell(ivec3 c, ivec3 gDim, vec3 cDim, sampler2D terrainTex) {
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, gDim))) return false;
    return ((float(c.y) + 0.5) * cDim.y) >= textureLod(terrainTex, cellToGISUV(c.xz, gDim.xz), 0.0).r;
}
void main() {
    ivec2 tid = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(tid, ivec2(16)))) return;
    float wx = 1.0 / (CELL.x * CELL.x);
    float wy = 1.0 / (CELL.y * CELL.y);
    float wz = 1.0 / (CELL.z * CELL.z);
    ivec3 offs[6] = ivec3[6](ivec3(1,0,0), ivec3(-1,0,0), ivec3(0,1,0), ivec3(0,-1,0), ivec3(0,0,1), ivec3(0,0,-1));
    float ws[6] = float[6](wx, wx, wy, wy, wz, wz);

    float sumR2 = 0.0, sumB2 = 0.0, maxR = 0.0;
    int cnt = 0;
    for (int z = tid.y; z < GRID.z; z += 16) {
        for (int x = tid.x; x < GRID.x; x += 16) {
            for (int y = 0; y < GRID.y; ++y) {
                ivec3 c = ivec3(x, y, z);
                if (!isFluidCell(c, GRID, CELL, uTerrainTex)) continue;
                float diag = 0.0, sumN = 0.0;
                for (int i = 0; i < 6; ++i) {
                    ivec3 nb = c + offs[i];
                    if (nb.y < 0 || nb.y >= GRID.y) continue;
                    if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z) { diag += ws[i]; continue; }
                    if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) continue;
                    diag += ws[i];
                    sumN += ws[i] * texelFetch(uPresFine, nb, 0).r;
                }
                float b = texelFetch(uRhsFine, c, 0).r;
                float r = b - (diag * texelFetch(uPresFine, c, 0).r - sumN);
                sumR2 += r * r;
                sumB2 += b * b;
                maxR = max(maxR, abs(r));
                cnt++;
            }
        }
    }
    imageStore(uResOut, tid, vec4(sumR2, sumB2, maxR, float(cnt)));
}
