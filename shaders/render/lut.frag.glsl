in vec2 vUV;
layout(location = 0) out vec4 oRayleigh;
layout(location = 1) out vec4 oMie;
uniform float uSunY, uAltitude;
const float PI = 3.14159265359, RE = 6360e3, RT = 6460e3;
const vec3 BR = vec3(5.802e-6, 13.558e-6, 33.1e-6), BO = vec3(0.650e-6, 1.881e-6, 0.085e-6);
const float BMS = 3.996e-6, BME = 4.44e-6;

vec3 atmDens(vec3 p) {
    float h = max(length(p) - RE, 0.0);
    return vec3(exp(-h / 8000.0), exp(-h / 1200.0), max(0.0, 1.0 - abs(h - 25000.0) / 15000.0));
}
float toTop(vec3 p, vec3 d) { float b = dot(p, d); return -b + sqrt(max(b*b - dot(p, p) + RT*RT, 0.0)); }
void main() {
    float s = vUV.y * 2.0 - 1.0, el = sign(s) * s * s * 0.5 * PI, az = vUV.x * PI;
    vec3 sun = vec3(sqrt(max(1.0 - uSunY*uSunY, 0.0)), uSunY, 0.0);
    vec3 rd = vec3(cos(el) * cos(az), sin(el), cos(el) * sin(az));
    vec3 ro = vec3(0.0, RE + uAltitude, 0.0);
    float tMax = toTop(ro, rd), b = dot(ro, rd), disc = b*b - dot(ro, ro) + RE*RE;
    if (b < 0.0 && disc > 0.0) tMax = -b - sqrt(disc);
    vec3 vOD = vec3(0.0), R = vec3(0.0), M = vec3(0.0);
    for (int i = 0; i < 24; ++i) {
        float a = float(i) / 24.0, c = float(i + 1) / 24.0, ds = tMax * (c*c - a*a);
        vec3 p = ro + rd * (tMax * 0.5 * (a*a + c*c)), d = atmDens(p) * ds;
        vOD += d;
        float bs = dot(p, sun);
        float lit = bs < 0.0 ? smoothstep(RE - 3000.0, RE + 3000.0, sqrt(max(dot(p, p) - bs*bs, 0.0))) : 1.0;
        if (lit <= 0.0) continue;
        vec3 sOD = vec3(0.0); float len = toTop(p, sun);
        for (int j = 0; j < 8; ++j) {
            float u = float(j) / 8.0, v = float(j + 1) / 8.0;
            sOD += atmDens(p + sun * (len * 0.5 * (u*u + v*v))) * (len * (v*v - u*u));
        }
        vec3 od = vOD - 0.5 * d + sOD;
        vec3 T = exp(-(BR * od.x + BME * od.y + BO * od.z)) * lit;
        R += T * d.x; M += T * d.y;
    }
    oRayleigh = vec4(R * BR * SUN_I, 1.0);
    oMie = vec4(M * BMS * SUN_I, 1.0);
}
