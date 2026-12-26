layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
uniform sampler3D uThermoIn;
layout(rgba32f, binding = 0) writeonly uniform image2D uCoverOut;
void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(id, ivec2(16)))) return;
    int cx = 6 + (id.x * (NX - 12)) / 16;
    int cz = 6 + (id.y * (NZ - 12)) / 16;
    int splitY = int(3000.0 / DY);
    float lowMax = 0.0, midMax = 0.0;
    for (int j = 1; j < NY - 1; ++j) {
        vec4 th = texelFetch(uThermoIn, ivec3(cx, j, cz), 0);
        float q = th.z + th.w;
        if (j < splitY) lowMax = max(lowMax, q);
        else midMax = max(midMax, q);
    }
    imageStore(uCoverOut, id, vec4(lowMax > CLOUD_VIS ? 1.0 : 0.0, midMax > CLOUD_VIS ? 1.0 : 0.0, 0.0, 0.0));
}
