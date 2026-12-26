layout(local_size_x = NY, local_size_y = 1, local_size_z = 1) in;
uniform sampler3D uVelIn, uThermoIn, uPrecipIn;
uniform sampler2D uEnvTex;
uniform ivec2 uProbeXZ;
layout(rgba32f, binding = 0) writeonly uniform image2D uProbeOut;

float qsatW(float tempK, float pHpa) {
    float tc = clamp(tempK - 273.15, -75.0, 55.0);
    float es = ES_A_HPA * exp((ES_B_WATER * tc) / (tc + ES_C_WATER));
    return (EPS_GAS * es) / max(pHpa - es, 1.5);
}
void main() {
    int j = int(gl_GlobalInvocationID.x);
    if (j >= NY) return;
    int cx = clamp(uProbeXZ.x, 1, NX - 2);
    int cz = clamp(uProbeXZ.y, 1, NZ - 2);
    vec4 thS = vec4(0.0); float wS = 0.0, qrS = 0.0;
    for (int dz = -1; dz <= 1; ++dz)
        for (int dx = -1; dx <= 1; ++dx) {
            ivec3 c = ivec3(cx + dx, j, cz + dz);
            thS += texelFetch(uThermoIn, c, 0);
            wS += texelFetch(uVelIn, c, 0).y;
            qrS += texelFetch(uPrecipIn, c, 0).r;
        }
    vec4 th = thS / 9.0;
    vec4 env0 = texelFetch(uEnvTex, ivec2(j, 0), 0);
    float tempK = clamp((env0.z + th.x) * env0.y, 190.0, 330.0);
    float tc = tempK - 273.15;
    float rh = clamp(th.y / max(qsatW(tempK, env0.x), 1e-6), 0.01, 1.0);
    float gam = log(rh) + (ES_B_WATER * tc) / max(ES_C_WATER + tc, 15.0);
    float td = (ES_C_WATER * gam) / max(ES_B_WATER - gam, 0.5);
    imageStore(uProbeOut, ivec2(j, 0), vec4(tc, td, wS / 9.0, th.z * 1000.0));
    imageStore(uProbeOut, ivec2(j, 1), vec4(th.w * 1000.0, (qrS / 9.0) * 1000.0, rh * 100.0, env0.x));
}
