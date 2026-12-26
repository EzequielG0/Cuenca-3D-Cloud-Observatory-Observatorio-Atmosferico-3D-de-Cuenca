in vec2 in_xz;
uniform sampler2D uTerrain;
uniform mat4 uViewProj;
out vec3 vWorldPos;
out vec2 vTerrUV;

void main() {
    vec2 uv = clamp(in_xz / TERRAIN_SPAN + 0.5, vec2(0.0005), vec2(0.9995));
    float h = textureLod(uTerrain, uv, 0.0).r;
    vWorldPos = vec3(in_xz.x, h, in_xz.y);
    vTerrUV = uv;
    gl_Position = uViewProj * vec4(vWorldPos, 1.0);
}
