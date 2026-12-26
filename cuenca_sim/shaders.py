"""Carga de shaders GLSL 430 desde archivos `.glsl` e inyección de constantes compartidas."""
from __future__ import annotations

import os
from functools import lru_cache

from .config import SHADERS_DIR
from .constants import build_glsl_defines


@lru_cache(maxsize=64)
def load_shader(rel_path: str) -> str:
    """Carga un archivo `.glsl` relativo al directorio `shaders/`."""
    full_path = os.path.join(SHADERS_DIR, rel_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"Archivo de shader GLSL no encontrado: {full_path}")
    with open(full_path, "r", encoding="utf-8") as fh:
        return fh.read()


def prep_glsl(src: str, overrides: dict | None = None) -> str:
    """Antepone `#version 430 core` y las macros `#define` desde `cuenca_sim.constants`."""
    defs = build_glsl_defines(overrides)
    return "#version 430 core\n" + "".join(f"#define {k} {v}\n" for k, v in defs.items()) + src


# Compute shaders (GLSL 430)
CS_COMMON = load_shader("compute/common.glsl")
CS_MICROPHYSICS = load_shader("compute/microphysics.glsl")
CS_INIT = CS_COMMON + load_shader("compute/init.glsl")
CS_ADVECT_FWD = CS_COMMON + load_shader("compute/advect_fwd.glsl")
CS_ADVECT_MACCORMACK = CS_COMMON + load_shader("compute/advect_maccormack.glsl")
CS_THERMO_FORCES = CS_COMMON + CS_MICROPHYSICS + load_shader("compute/thermo_forces.glsl")
CS_VORTICITY = CS_COMMON + load_shader("compute/vorticity.glsl")
CS_VORT_DIV = CS_COMMON + load_shader("compute/vort_div.glsl")
CS_RBGS = CS_COMMON + load_shader("compute/rbgs.glsl")
CS_MG_RESTRICT = CS_COMMON + load_shader("compute/mg_restrict.glsl")
CS_MG_PROLONG = CS_COMMON + load_shader("compute/mg_prolong.glsl")
CS_MG_RESIDUAL = load_shader("compute/mg_residual.glsl")
CS_PROJECT_PACK = CS_COMMON + load_shader("compute/project_pack.glsl")
CS_COLUMN_PROBE = load_shader("compute/column_probe.glsl")
CS_COVER = load_shader("compute/cover.glsl")

# Render shaders (GLSL 430)
FULLSCREEN_VERT = load_shader("render/fullscreen.vert.glsl")
RENDER_COMMON = load_shader("render/common.glsl")
LUT_FRAG = load_shader("render/lut.frag.glsl")
SKY_BG_FRAG = RENDER_COMMON + load_shader("render/sky_bg.frag.glsl")
TERRAIN_VERT = load_shader("render/terrain.vert.glsl")
TERRAIN_FRAG = RENDER_COMMON + load_shader("render/terrain.frag.glsl")
CLOUD_FRAG = RENDER_COMMON + load_shader("render/cloud.frag.glsl")
TEMPORAL_RESOLVE_FRAG = RENDER_COMMON + load_shader("render/temporal_resolve.frag.glsl")
COMPOSITE_FRAG = load_shader("render/composite.frag.glsl")
