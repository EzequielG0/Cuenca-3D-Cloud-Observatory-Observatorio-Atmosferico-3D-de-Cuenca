uniform sampler3D uCoarseErr;
uniform sampler2D uTerrainTex;
layout(r32f, binding = 0) uniform image3D uPresFine;
void main() {
    ivec3 g = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(g, GRID)) || !isFluidCell(g, GRID, CELL, uTerrainTex)) return;
    float corr = textureLod(uCoarseErr, (vec3(g) + 0.5) / vec3(GRID), 0.0).r;
    imageStore(uPresFine, g, vec4(imageLoad(uPresFine, g).r + corr, 0.0, 0.0, 0.0));
}
