uniform sampler3D uVelIn;
layout(rgba32f, binding = 0) writeonly uniform image3D uVortOut;
vec3 fv(ivec3 c) { return texelFetch(uVelIn, clamp(c, ivec3(0), GRID - 1), 0).xyz; }
void main() {
    ivec3 g = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(g, GRID))) return;
    vec3 xp = fv(g+ivec3(1,0,0)), xm = fv(g-ivec3(1,0,0));
    vec3 yp = fv(g+ivec3(0,1,0)), ym = fv(g-ivec3(0,1,0));
    vec3 zp = fv(g+ivec3(0,0,1)), zm = fv(g-ivec3(0,0,1));
    vec3 w = vec3((yp.z-ym.z)/(2.0*CELL.y) - (zp.y-zm.y)/(2.0*CELL.z),
                  (zp.x-zm.x)/(2.0*CELL.z) - (xp.z-xm.z)/(2.0*CELL.x),
                  (xp.y-xm.y)/(2.0*CELL.x) - (yp.x-ym.x)/(2.0*CELL.y));
    imageStore(uVortOut, g, vec4(w, length(w)));
}
