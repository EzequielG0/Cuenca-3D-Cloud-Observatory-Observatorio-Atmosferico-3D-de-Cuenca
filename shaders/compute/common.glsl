layout(local_size_x = WG_X, local_size_y = WG_Y, local_size_z = WG_Z) in;
const ivec3 GRID = ivec3(NX, NY, NZ);
const vec3 DOMAIN = vec3(LX, LY, LZ);
const vec3 CELL = vec3(DX, DY, DZ);

float sstep(float a, float b, float x) {
    float d = b - a;
    if (abs(d) < 1e-6) return (x >= a) ? 1.0 : 0.0;
    float t = clamp((x - a) / d, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
float qsatWater(float tempK, float pHpa) {
    float tc = clamp(tempK - 273.15, -75.0, 55.0);
    float es = ES_A_HPA * exp((ES_B_WATER * tc) / (tc + ES_C_WATER));
    return (EPS_GAS * es) / max(pHpa - es, 1.5);
}
float qsatIce(float tempK, float pHpa) {
    float tc = clamp(tempK - 273.15, -80.0, 0.0);
    float es = ES_A_HPA * exp((ES_B_ICE * tc) / (tc + ES_C_ICE));
    return (EPS_GAS * es) / max(pHpa - es, 1.5);
}
vec2 cellToGISUV(ivec2 xz, ivec2 gridXZ) {
    vec2 wXZ = ((vec2(xz) + 0.5) / vec2(gridXZ) - 0.5) * DOMAIN.xz;
    return clamp(wXZ / TERRAIN_SPAN + 0.5, vec2(0.001), vec2(0.999));
}
float terrainAtCell(ivec2 xz, ivec2 gridXZ, sampler2D terrainTex) {
    return textureLod(terrainTex, cellToGISUV(xz, gridXZ), 0.0).r;
}
bool isFluidCell(ivec3 c, ivec3 gDim, vec3 cDim, sampler2D terrainTex) {
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, gDim))) return false;
    return ((float(c.y) + 0.5) * cDim.y) >= terrainAtCell(c.xz, gDim.xz, terrainTex);
}
vec3 worldPosToUVW(vec3 posM) {
    vec3 hc = 0.5 / vec3(GRID);
    return clamp(posM / DOMAIN, hc, 1.0 - hc);
}
float terrainAtWorldXZ(vec2 posXZ, sampler2D terrainTex) {
    vec2 wXZ = posXZ - 0.5 * DOMAIN.xz;
    vec2 uv = clamp(wXZ / TERRAIN_SPAN + 0.5, vec2(0.001), vec2(0.999));
    return textureLod(terrainTex, uv, 0.0).r;
}
vec3 clampToFluidPos(vec3 posM, sampler2D terrainTex) {
    vec3 p = clamp(posM, 0.5 * CELL, DOMAIN - 0.5 * CELL);
    float hMin = terrainAtWorldXZ(p.xz, terrainTex) + 0.5 * CELL.y;
    p.y = max(p.y, min(hMin, DOMAIN.y - 0.5 * CELL.y));
    return p;
}
