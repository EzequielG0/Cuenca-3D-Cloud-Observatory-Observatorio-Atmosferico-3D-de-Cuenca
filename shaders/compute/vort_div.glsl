uniform sampler3D uVelIn, uVortIn;
uniform sampler2D uTerrainTex, uEnvTex;
uniform float uVortEps, uDt;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(r32f,    binding = 1) writeonly uniform image3D uRhsOut;
float fwm(ivec3 c) { return texelFetch(uVortIn, clamp(c, ivec3(0), GRID - 1), 0).w; }
float rhoAtY(int j) {
    return texelFetch(uEnvTex, ivec2(clamp(j, 0, GRID.y - 1), 2), 0).z;
}
// Flujo másico conservativo en la cara entre g y nb (Fase 4.1 + 4.2 + 4.4):
// - Caras sólido-fluido y techo/suelo: flujo normal = 0 (consistente con Neumann en Poisson)
// - Caras laterales abiertas: flujo = rho0 * u_c (consistente con Dirichlet p' = 0)
float faceMassFlux(ivec3 g, ivec3 nb, int axis, vec3 velG, float rhoG) {
    if (nb.y < 0 || nb.y >= GRID.y) return 0.0;
    if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z) {
        return rhoG * velG[axis];
    }
    if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) return 0.0;
    vec3 velNb = texelFetch(uVelIn, nb, 0).xyz;
    float rhoNb = rhoAtY(nb.y);
    return 0.5 * (rhoG * velG[axis] + rhoNb * velNb[axis]);
}
void main() {
    ivec3 g = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(g, GRID))) return;
    if (!isFluidCell(g, GRID, CELL, uTerrainTex)) {
        imageStore(uVelOut, g, vec4(0.0)); imageStore(uRhsOut, g, vec4(0.0)); return;
    }
    vec3 vel = texelFetch(uVelIn, g, 0).xyz, w = texelFetch(uVortIn, g, 0).xyz;
    vec3 gr = vec3((fwm(g+ivec3(1,0,0))-fwm(g-ivec3(1,0,0)))/(2.0*CELL.x),
                   (fwm(g+ivec3(0,1,0))-fwm(g-ivec3(0,1,0)))/(2.0*CELL.y),
                   (fwm(g+ivec3(0,0,1))-fwm(g-ivec3(0,0,1)))/(2.0*CELL.z));
    if (uVortEps > 0.0) vel += (uDt * uVortEps * pow(CELL.x * CELL.y * CELL.z, 1.0 / 3.0)) * cross(gr / (length(gr) + 1e-10), w);
    if (g.y == GRID.y - 1) vel.y = 0.0;

    float rhoG = rhoAtY(g.y);
    float fxP = faceMassFlux(g, g + ivec3(1,0,0), 0, vel, rhoG);
    float fxM = faceMassFlux(g, g - ivec3(1,0,0), 0, vel, rhoG);
    float fyP = faceMassFlux(g, g + ivec3(0,1,0), 1, vel, rhoG);
    float fyM = faceMassFlux(g, g - ivec3(0,1,0), 1, vel, rhoG);
    float fzP = faceMassFlux(g, g + ivec3(0,0,1), 2, vel, rhoG);
    float fzM = faceMassFlux(g, g - ivec3(0,0,1), 2, vel, rhoG);

    float massDiv = (fxP - fxM) / CELL.x + (fyP - fyM) / CELL.y + (fzP - fzM) / CELL.z;
    imageStore(uVelOut, g, vec4(vel, 0.0));
    imageStore(uRhsOut, g, vec4(-massDiv, 0.0, 0.0, 0.0));
}
