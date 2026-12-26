uniform sampler3D uVelIn, uPresIn, uThermoIn, uPrecipIn;
uniform sampler2D uTerrainTex, uEnvTex;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(rgba16f, binding = 1) writeonly uniform image3D uCloudSnapOut;

// Gradiente de presión en cara consistente con Neumann en sólido/techo/suelo y Dirichlet p=0 en laterales
float faceGradP(ivec3 nb, float pC, float dx, float signDir) {
    if (nb.y < 0 || nb.y >= GRID.y) return 0.0;
    if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z) return signDir * (0.0 - pC) / dx;
    if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) return 0.0;
    return signDir * (texelFetch(uPresIn, nb, 0).r - pC) / dx;
}
void main() {
    ivec3 g = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(g, GRID))) return;
    bool fl = isFluidCell(g, GRID, CELL, uTerrainTex);
    vec4 th = texelFetch(uThermoIn, g, 0);
    float qr = texelFetch(uPrecipIn, g, 0).r;
    float qc_g = fl ? clamp(th.z * 1000.0, 0.0, 6.0) : 0.0;
    float qi_g = fl ? clamp(th.w * 1000.0, 0.0, 6.0) : 0.0;
    float qr_g = fl ? clamp(qr * 1000.0, 0.0, 6.0) : 0.0;
    if (g.y == 0 || g.y == GRID.y - 1) { qc_g = 0.0; qi_g = 0.0; }
    imageStore(uCloudSnapOut, g, vec4(qc_g, qi_g, qr_g, 0.0));
    if (!fl) { imageStore(uVelOut, g, vec4(0.0)); return; }

    float pC = texelFetch(uPresIn, g, 0).r;
    float invRho = 1.0 / max(texelFetch(uEnvTex, ivec2(g.y, 2), 0).z, 0.1);
    vec3 vel = texelFetch(uVelIn, g, 0).xyz;
    float gx = 0.5 * (faceGradP(g+ivec3(1,0,0), pC, CELL.x, 1.0) + faceGradP(g-ivec3(1,0,0), pC, CELL.x, -1.0));
    float gy = 0.5 * (faceGradP(g+ivec3(0,1,0), pC, CELL.y, 1.0) + faceGradP(g-ivec3(0,1,0), pC, CELL.y, -1.0));
    float gz = 0.5 * (faceGradP(g+ivec3(0,0,1), pC, CELL.z, 1.0) + faceGradP(g-ivec3(0,0,1), pC, CELL.z, -1.0));
    vel -= invRho * vec3(gx, gy, gz);
    if (g.y == GRID.y - 1) vel.y = 0.0;
    imageStore(uVelOut, g, vec4(vel, 0.0));
}
