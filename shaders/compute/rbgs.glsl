uniform sampler3D uRhsIn;
uniform sampler2D uTerrainTex;
uniform ivec3 uGridDim;
uniform vec3 uCellDim;
uniform int uParity;
layout(r32f, binding = 0) uniform image3D uPresIO;

void accNb(ivec3 nb, float w, inout float diag, inout float sumN) {
    if (nb.y < 0 || nb.y >= uGridDim.y) return;
    if (nb.x < 0 || nb.x >= uGridDim.x || nb.z < 0 || nb.z >= uGridDim.z) { diag += w; return; }
    if (!isFluidCell(nb, uGridDim, uCellDim, uTerrainTex)) return;
    diag += w; sumN += w * imageLoad(uPresIO, nb).r;
}
void main() {
    ivec3 g = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(g, uGridDim)) || (((g.x + g.y + g.z) & 1) != uParity)) return;
    if (!isFluidCell(g, uGridDim, uCellDim, uTerrainTex)) { imageStore(uPresIO, g, vec4(0.0)); return; }
    float wx = 1.0/(uCellDim.x*uCellDim.x), wy = 1.0/(uCellDim.y*uCellDim.y), wz = 1.0/(uCellDim.z*uCellDim.z);
    float diag = 0.0, sumN = 0.0;
    accNb(g+ivec3(1,0,0), wx, diag, sumN); accNb(g-ivec3(1,0,0), wx, diag, sumN);
    accNb(g+ivec3(0,1,0), wy, diag, sumN); accNb(g-ivec3(0,1,0), wy, diag, sumN);
    accNb(g+ivec3(0,0,1), wz, diag, sumN); accNb(g-ivec3(0,0,1), wz, diag, sumN);
    float rhs = texelFetch(uRhsIn, g, 0).r;
    imageStore(uPresIO, g, vec4(diag > 1e-12 ? (rhs + sumN) / diag : 0.0, 0.0, 0.0, 0.0));
}
