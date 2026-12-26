"""Configuración de rutas, modos de ejecución y parámetros de aplicación."""
from __future__ import annotations

import os
from dataclasses import dataclass

from .constants import DEFAULT_TIME_SCALE, NX, NY, NZ, WARMUP_STEPS

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_NPZ = os.path.join(BASE_DIR, "cuenca_static_gis.npz")
LIVE_NPZ = os.path.join(BASE_DIR, "cuenca_live_atmos.npz")
PIPELINE_SCRIPT = os.path.join(BASE_DIR, "cuenca_data_pipeline.py")
SHADERS_DIR = os.path.join(BASE_DIR, "shaders")

# Fase 5.1: modos explícitos de simulación y sus etiquetas de procedencia
SIM_MODES = ("free", "assimilation", "artistic")
SIM_MODE_LABELS = {
    "free": "LIBRE (Modelado)",
    "assimilation": "ASIMILACIÓN (Obs+GOES)",
    "artistic": "ARTÍSTICO (Manual)",
}

RENDER_MODES = ("aesthetic", "physical")
WIN_SIZE = (1280, 720)
CARDINALS = "N NNE NE ENE E ESE SE SSE S SSO SO OSO O ONO NO NNO".split()


@dataclass(frozen=True)
class SimConfig:
    """Configuración inmutable para una ejecución del simulador."""

    static_path: str = STATIC_NPZ
    live_path: str = LIVE_NPZ
    grid_dim: tuple[int, int, int] = (NX, NY, NZ)
    sim_mode: str = "assimilation"
    render_mode: str = "aesthetic"
    time_scale: float = DEFAULT_TIME_SCALE
    warmup_steps: int = WARMUP_STEPS
    win_size: tuple[int, int] = WIN_SIZE
