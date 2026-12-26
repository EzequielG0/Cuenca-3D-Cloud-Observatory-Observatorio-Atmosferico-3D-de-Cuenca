#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sim_Nubes.py — Observatorio Atmosférico 3D GPU conectado a datos reales de Cuenca, Ecuador.

Fachada retrocompatible sobre el paquete modular `cuenca_sim/` (Fase 8.1):
- `cuenca_sim.constants`: fuente única de constantes físicas, ópticas y GLSL
- `cuenca_sim.config`: rutas, modos y `SimConfig`
- `cuenca_sim.shaders`: carga de archivos `shaders/**/*.glsl`
- `cuenca_sim.data`: carga `.npz`, interpolación, astronomía y geometría/ruido
- `cuenca_sim.solver`: solver 3D GPU (`GPUCloudObservatory`)
- `cuenca_sim.render`: pipeline de renderizado y `Camera`
- `cuenca_sim.hud`: panel diagnóstico (`ObservatoryHUD`)
- `cuenca_sim.app`: punto de entrada CLI (`run_headless`, `main`)

Uso:
    python Sim_Nubes.py                  hora real, datos actuales
    python Sim_Nubes.py --hora 17.3      atardecer desde el Mirador de Turi
    python Sim_Nubes.py --refresh        actualiza GOES-19 + Open-Meteo antes de abrir
    python Sim_Nubes.py --headless       ejecución reproducible sin ventana
"""
from __future__ import annotations

from cuenca_sim import *  # noqa: F401, F403
from cuenca_sim.app import main, run_headless  # noqa: F401
from cuenca_sim.config import (  # noqa: F401
    BASE_DIR,
    CARDINALS,
    LIVE_NPZ,
    PIPELINE_SCRIPT,
    RENDER_MODES,
    SHADERS_DIR,
    SIM_MODE_LABELS,
    SIM_MODES,
    STATIC_NPZ,
    WIN_SIZE,
    SimConfig,
)
from cuenca_sim.constants import (  # noqa: F401
    BUOY_CLAMP,
    CLOUD_VISIBLE,
    CNX,
    CNY,
    CNZ,
    COARSE_MULT,
    CP,
    DEFAULT_TIME_SCALE,
    DT_SIM,
    DX,
    DY,
    DZ,
    EPS_GAS,
    ES_A_HPA,
    ES_B_ICE,
    ES_B_WATER,
    ES_C_ICE,
    ES_C_WATER,
    EXT_ICE,
    EXT_ICE_PHYS,
    EXT_LIQ,
    EXT_LIQ_AESTHETIC_SCALE,
    EXT_LIQ_PHYS,
    EXT_RAIN,
    FAR_M,
    FOV_Y,
    G_ACCEL,
    GLSL_DEFINES,
    HUD_H,
    HUD_W,
    ICE_FALL_MS,
    K_ACC_C,
    K_ACC_I,
    K_AUTO,
    K_DEP,
    K_EVAP_R,
    K_FREEZE,
    K_MELT,
    KAPPA_TH_M2S,
    LAT,
    LF,
    LIGHT_STEPS,
    LON,
    LS,
    LV,
    LX,
    LY,
    LZ,
    MAX_STEPS,
    MG_COARSE_SMOOTH,
    MG_MAX_CYCLES,
    MG_POST_SMOOTH,
    MG_PRE_SMOOTH,
    MG_TOL_ABS,
    MG_TOL_REL,
    MOON_INTENSITY,
    NOISE_N,
    NOISE_TILE_M,
    NU_VEL_M2S,
    NUDGE_AMP,
    NX,
    NY,
    NZ,
    PATTERN_N,
    PHYS_HZ,
    Q_AUTO,
    R_EFF_LIQ,
    RAIN_FALL_MS,
    RD,
    REG_SPAN,
    RV,
    SCHEMA_VER,
    SCULPT_QI_FLOOR_GKG,
    SCULPT_QL_FLOOR_GKG,
    STEP_M,
    SUN_INTENSITY,
    SURF_HEAT,
    TAU_Q,
    TAU_THETA_RELAX,
    TAU_W_DAMP,
    TAU_WIND,
    TERRAIN_MESH_N,
    TERRAIN_N,
    TERRAIN_SPAN,
    THETA_P_CLAMP,
    TZ_EC,
    UV_CLAMP,
    VORT_EPS,
    W_CLAMP,
    WARMUP_STEPS,
    WG_X,
    WG_Y,
    WG_Z,
    Z_FAR,
    Z_NEAR,
    build_glsl_defines,
)
from cuenca_sim.data import (  # noqa: F401
    AtmosDataset,
    AtmosTimeSeries,
    bake_noise_3d,
    build_cloud_patterns_rgba,
    build_terrain_mesh,
    compute_environment,
    describe_atmos,
    describe_npz_age,
    dewpoint_c_np,
    ensure_npz_exist,
    es_water_hpa_np,
    interpolate_atmos,
    inv_normal_cdf,
    load_live_atmos,
    load_static_gis,
    moon_direction,
    parse_fixed_datetime,
    qsat_water_np,
    smoothstep_np,
    sun_direction,
    sun_transmittance,
)
from cuenca_sim.errors import (  # noqa: F401
    CuencaSimError,
    InvalidDatasetError,
    NetworkDataError,
    OpenGLRequirementError,
)
from cuenca_sim.hud import ObservatoryHUD  # noqa: F401
from cuenca_sim.render import (  # noqa: F401
    Camera,
    ObservatoryRenderMixin,
    reset_uniform_warning_cache,
    set_uniforms,
)
from cuenca_sim.shaders import (  # noqa: F401
    CLOUD_FRAG,
    COMPOSITE_FRAG,
    CS_ADVECT_FWD,
    CS_ADVECT_MACCORMACK,
    CS_COLUMN_PROBE,
    CS_COMMON,
    CS_COVER,
    CS_INIT,
    CS_MG_PROLONG,
    CS_MG_RESIDUAL,
    CS_MG_RESTRICT,
    CS_MICROPHYSICS,
    CS_PROJECT_PACK,
    CS_RBGS,
    CS_THERMO_FORCES,
    CS_VORT_DIV,
    CS_VORTICITY,
    FULLSCREEN_VERT,
    LUT_FRAG,
    RENDER_COMMON,
    SKY_BG_FRAG,
    TEMPORAL_RESOLVE_FRAG,
    TERRAIN_FRAG,
    TERRAIN_VERT,
    load_shader,
    prep_glsl,
)
from cuenca_sim.solver import (  # noqa: F401
    GPUCloudObservatory,
    create_headless_context,
    validate_opengl_context,
)

if __name__ == "__main__":
    main()