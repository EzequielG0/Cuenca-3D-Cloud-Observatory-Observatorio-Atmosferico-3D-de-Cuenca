#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sim_Nubes.py — Observatorio Atmosférico 3D GPU conectado a datos reales de Cuenca, Ecuador.
Lee cuenca_static_gis.npz (Copernicus 30 m + ESA WorldCover 10 m) y cuenca_live_atmos.npz
(Open-Meteo multinivel + GOES-19 NetCDF4) generados por cuenca_data_pipeline.py.

Uso:
    python Sim_Nubes.py                  hora real, datos actuales
    python Sim_Nubes.py --hora 17.3      atardecer desde el Mirador de Turi
    python Sim_Nubes.py --refresh        actualiza GOES-19 + Open-Meteo antes de abrir

Controles:
    Clic izq. (arrastrar) / C : Girar cámara / capturar ratón
    W A S D + R / F           : Volar horizontal / subir-bajar (Shift = x4)
    Q / E / T                 : Hora solar atrás / adelante / hora real
    1 / 2 / 3 / 4             : Render 0.5x / 0.75x / 1.0x / Temporal Bayer 2x2 (Nativo)
    I / L / M / Espacio       : HUD / Sonda (Centro vs Cámara) / Microdetalle / Pausar física
    U                         : Actualizar GOES-19 + Open-Meteo en segundo plano
    G / H / V / B             : Menos nubes / Más nubes / Lluvia / Restaurar observación
    O / P / ESC               : Mirador de Turi / Captura PNG / Soltar ratón o salir
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import moderngl
import numpy as np
import pygame


# =============================================================================
# 1. CONSTANTES FÍSICAS, GEOGRÁFICAS Y DE RENDIMIENTO (GTX 1050 Ti)
# =============================================================================

LAT, LON = -2.9001, -79.0059
TZ_EC = timezone(timedelta(hours=-5))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_NPZ = os.path.join(BASE_DIR, "cuenca_static_gis.npz")
LIVE_NPZ = os.path.join(BASE_DIR, "cuenca_live_atmos.npz")
PIPELINE_SCRIPT = os.path.join(BASE_DIR, "cuenca_data_pipeline.py")

# Dominio físico 3D centrado en Cuenca (x=Este, y=Arriba AGL, z=Sur)
NX, NY, NZ = 96, 40, 96
CNX, CNY, CNZ = NX // 2, NY // 2, NZ // 2
WG_X, WG_Y, WG_Z = 8, 4, 8
LX, LY, LZ = 24_000.0, 6_400.0, 24_000.0
DX, DY, DZ = LX / NX, LY / NY, LZ / NZ

TERRAIN_N = 512
TERRAIN_MESH_N = 256
TERRAIN_SPAN = 40_000.0
REG_SPAN = 240_000.0

PHYS_HZ = 14.0
DT_SIM = 6.5
# Fase 5.5: aceleración temporal por defecto (14 pasos/s * 6.5 s = 91x tiempo real), configurable en [1, 240]
DEFAULT_TIME_SCALE = PHYS_HZ * DT_SIM
WARMUP_STEPS = 22
MG_PRE_SMOOTH, MG_COARSE_SMOOTH, MG_POST_SMOOTH = 4, 12, 4
# Fase 4.3: parada adaptativa del solver multigrid de Poisson por tolerancia de residuo
# MG_MAX_CYCLES: tope de ciclos V por paso (rango [1, 8]; 2-3 ciclos mantienen presupuesto <1.5 ms en GTX 1050 Ti)
# MG_TOL_REL: tolerancia relativa ||r||_2 / ||b||_2 (adimensional; rango [1e-4, 0.2])
# MG_TOL_ABS: tolerancia absoluta ||r||_2 [kg/(m^3*s)] para estados casi en reposo
MG_MAX_CYCLES = 3
MG_TOL_REL = 0.05
MG_TOL_ABS = 1e-6

G_ACCEL, CP, RD, RV = 9.80665, 1004.0, 287.05, 461.50
LV, LF = 2.501e6, 3.337e5
LS = LV + LF
EPS_GAS = RD / RV

VORT_EPS = 0.008
# Fase 5.1: modos explícitos de simulación y sus etiquetas de procedencia
SIM_MODES = ("free", "assimilation", "artistic")
SIM_MODE_LABELS = {
    "free": "LIBRE (Modelado)",
    "assimilation": "ASIMILACIÓN (Obs+GOES)",
    "artistic": "ARTÍSTICO (Manual)",
}
# Fase 5.2 + 5.6: tiempos de relajación de asimilación (TAU_THETA y TAU_W eliminados por no tener uso)
# TAU_WIND [s]: nudging horizontal hacia perfil Open-Meteo (solo en modos asimilación/artístico)
# TAU_Q [s]: nudging de humedad total hacia objetivo GOES/patrón (solo en modos asimilación/artístico)
TAU_WIND, TAU_Q = 260.0, 300.0
# Fase 2: relajación térmica interior separada de la esponja (s; >3x periodo BV típico ~550 s; rango [600, inf])
TAU_THETA_RELAX = 1800.0
# Amortiguamiento vertical y viscosidad/difusividad física de subescala (Fase 4.5)
# NU_VEL_M2S [m^2/s]: viscosidad turbulenta LES/mesoescala para dx~250m (rango [50, 300] m^2/s)
# KAPPA_TH_M2S [m^2/s]: difusividad escalar (Pr_t = 1.25 -> 120 m^2/s; estabilidad explícita r ~ 0.14 << 1)
TAU_W_DAMP = 95.0
NU_VEL_M2S, KAPPA_TH_M2S = 150.0, 120.0
# Límites de seguridad física (Fase 2.5):
# - THETA_P_CLAMP [K]: excursión adiabática seca máxima en 6.4 km (~3.5 K/km * 6.4 km = 22.4 K -> 25 K)
# - BUOY_CLAMP [m/s^2]: g * (15 K / 300 K) ~ 0.49 m/s^2 -> 0.50 m/s^2
# - UV_CLAMP, W_CLAMP [m/s]: cotas de seguridad para viento horizontal y vertical
THETA_P_CLAMP, BUOY_CLAMP = 25.0, 0.50
UV_CLAMP, W_CLAMP = 40.0, 15.0
NUDGE_AMP = 0.14
Q_AUTO, K_AUTO = 0.48e-3, 1.3e-3  # [kg/kg], [s^-1] umbral y tasa de autoconversión tipo Kessler
K_FREEZE = 0.004                  # [s^-1] tasa de congelación heterogénea (-4 a -34 °C)
K_DEP = 0.092                     # [s^-1] tasa de deposición/sublimación de hielo (-ln(1-0.45)/6.5 s -> invariante en dt)
K_MELT = 0.025                    # [K^-1 s^-1] tasa de fusión de hielo sobre 0.5 °C
K_ACC_C, K_ACC_I = 1.8, 1.4       # [(kg/kg)^-1 s^-1] tasas de acreción líquido y hielo por lluvia
K_EVAP_R = 0.00058                # [(kg/kg)^0.5 s^-1] coeficiente de evaporación de lluvia tipo Kessler
RAIN_FALL_MS, ICE_FALL_MS = 5.0, 0.55
SURF_HEAT = 1.05e-3
CLOUD_VISIBLE = 0.08e-3

WIN_SIZE = (1280, 720)
MAX_STEPS, LIGHT_STEPS = 128, 6
STEP_M, COARSE_MULT, FAR_M = 80.0, 3.0, 44_000.0
FOV_Y = 66.0
Z_NEAR, Z_FAR = 12.0, 95_000.0

# Fase 7.2: Constantes ópticas documentadas (unidades: m^-1 por g/kg de condensado)
# Límite de óptica geométrica de Mie: sigma_ext = (3 * rho_air * q) / (2 * rho_w * r_eff)
# con rho_air ~ 0.9 kg/m^3 (cota ~3.5 km ASL en Cuenca), rho_w = 1000 kg/m^3, r_eff = 8.5 um (rango 6-14 um).
R_EFF_LIQ = 8.5e-6                                                      # [m] radio efectivo gotas nube
EXT_LIQ_PHYS = (3.0 * 0.9 * 1e-3) / (2.0 * 1000.0 * R_EFF_LIQ)          # [m^-1/(g/kg)] ~0.1588 extinción física Mie
EXT_ICE_PHYS = EXT_LIQ_PHYS * 0.46                                       # [m^-1/(g/kg)] ~0.0731 hielo (r_eff mayor ~18-25 um)
# Factor estético 0.27: compensa la dispersión múltiple simplificada (dual-lobe) y celdas gruesas de 250 m
# en modo estético para evitar bloques ópticamente opacos (rango empírico 0.20-0.40).
EXT_LIQ_AESTHETIC_SCALE = 0.27
EXT_LIQ = EXT_LIQ_AESTHETIC_SCALE * EXT_LIQ_PHYS                        # [m^-1/(g/kg)] ~0.0429 modo estético
EXT_ICE = EXT_LIQ * 0.46                                                # [m^-1/(g/kg)] ~0.0197 modo estético
EXT_RAIN = 0.0028                                                       # [m^-1/(g/kg)] lluvia (gotas ~0.5-1 mm)
# Piso mínimo estético del esculpido Perlin-Worley (0.34 g/kg líquido, 0.24 g/kg hielo):
# usado SOLO en modo estético (uRenderMode == 0); desactivado en modo físico (uRenderMode == 1).
SCULPT_QL_FLOOR_GKG = 0.34
SCULPT_QI_FLOOR_GKG = 0.24
RENDER_MODES = ("aesthetic", "physical")
SUN_INTENSITY, MOON_INTENSITY = 21.5, 0.36
NOISE_N, NOISE_TILE_M, PATTERN_N = 64, 1350.0, 128
HUD_W, HUD_H = 486, 276

CARDINALS = "N NNE NE ENE E ESE SE SSE S SSO SO OSO O ONO NO NNO".split()


# =============================================================================
# 2. CARGA DE DATOS REALES (.NPZ), ASTRONOMÍA Y UTILIDADES
# =============================================================================

@dataclass
class AtmosDataset:
    stamp: str
    source: str
    goes_file: str
    z_agl: np.ndarray
    p_hpa: np.ndarray
    t_c: np.ndarray
    td_c: np.ndarray
    rh_pct: np.ndarray
    u_east: np.ndarray
    w_south: np.ndarray
    precip_mm: float
    low: float
    mid: float
    high: float
    lcl_m: float
    freeze_m: float
    cape: float
    cin: float
    cirrus_alt_m: float
    goes_local_rgba: np.ndarray
    goes_reg_rg: np.ndarray


def interpolate_atmos(a0: AtmosDataset, a1: AtmosDataset, alpha: float) -> AtmosDataset:
    """Interpola linealmente (y log-linealmente en presión) entre dos estados AtmosDataset (Fase 5.5)."""
    w = float(np.clip(alpha, 0.0, 1.0))
    if w <= 0.0:
        return a0
    if w >= 1.0:
        return a1
    z = a0.z_agl.astype(np.float64)
    same_z = (a0.z_agl.shape == a1.z_agl.shape) and np.allclose(a0.z_agl, a1.z_agl)
    p1 = a1.p_hpa if same_z else np.exp(np.interp(z, a1.z_agl, np.log(np.maximum(a1.p_hpa, 1.0))))
    t1 = a1.t_c if same_z else np.interp(z, a1.z_agl, a1.t_c)
    td1 = a1.td_c if same_z else np.interp(z, a1.z_agl, a1.td_c)
    rh1 = a1.rh_pct if same_z else np.interp(z, a1.z_agl, a1.rh_pct)
    u1 = a1.u_east if same_z else np.interp(z, a1.z_agl, a1.u_east)
    w1 = a1.w_south if same_z else np.interp(z, a1.z_agl, a1.w_south)

    p_hpa = np.exp((1.0 - w) * np.log(np.maximum(a0.p_hpa, 1.0)) + w * np.log(np.maximum(p1, 1.0)))
    gl = ((1.0 - w) * a0.goes_local_rgba.astype(np.float32) + w * a1.goes_local_rgba.astype(np.float32)).astype(np.float16)
    gr = ((1.0 - w) * a0.goes_reg_rg.astype(np.float32) + w * a1.goes_reg_rg.astype(np.float32)).astype(np.float16)
    return AtmosDataset(
        stamp=f"{a0.stamp}->{a1.stamp}({w:.2f})",
        source=a0.source if a0.source == a1.source else f"{a0.source}/{a1.source}",
        goes_file=a0.goes_file if w < 0.5 else a1.goes_file,
        z_agl=z.copy(),
        p_hpa=p_hpa,
        t_c=(1.0 - w) * a0.t_c + w * t1,
        td_c=(1.0 - w) * a0.td_c + w * td1,
        rh_pct=(1.0 - w) * a0.rh_pct + w * rh1,
        u_east=(1.0 - w) * a0.u_east + w * u1,
        w_south=(1.0 - w) * a0.w_south + w * w1,
        precip_mm=float((1.0 - w) * a0.precip_mm + w * a1.precip_mm),
        low=float((1.0 - w) * a0.low + w * a1.low),
        mid=float((1.0 - w) * a0.mid + w * a1.mid),
        high=float((1.0 - w) * a0.high + w * a1.high),
        lcl_m=float((1.0 - w) * a0.lcl_m + w * a1.lcl_m),
        freeze_m=float((1.0 - w) * a0.freeze_m + w * a1.freeze_m),
        cape=float((1.0 - w) * a0.cape + w * a1.cape),
        cin=float((1.0 - w) * a0.cin + w * a1.cin),
        cirrus_alt_m=float((1.0 - w) * a0.cirrus_alt_m + w * a1.cirrus_alt_m),
        goes_local_rgba=gl,
        goes_reg_rg=gr,
    )


class AtmosTimeSeries:
    """Serie temporal de snapshots AtmosDataset interpolados al reloj simulado (Fase 5.5)."""
    def __init__(self, samples: list[tuple[float, AtmosDataset]]):
        if not samples:
            raise ValueError("AtmosTimeSeries requiere al menos un snapshot.")
        self.samples = sorted(samples, key=lambda x: x[0])

    def at(self, sim_time_s: float) -> AtmosDataset:
        if len(self.samples) == 1 or sim_time_s <= self.samples[0][0]:
            return self.samples[0][1]
        if sim_time_s >= self.samples[-1][0]:
            return self.samples[-1][1]
        for i in range(len(self.samples) - 1):
            t0, a0 = self.samples[i]
            t1, a1 = self.samples[i + 1]
            if t0 <= sim_time_s <= t1:
                alpha = (sim_time_s - t0) / max(t1 - t0, 1e-9)
                return interpolate_atmos(a0, a1, alpha)
        return self.samples[-1][1]


def smoothstep_np(a: float, b: float, x):
    d = b - a
    if abs(d) < 1e-12:
        res = np.where(np.asarray(x) >= a, 1.0, 0.0)
        return float(res) if np.ndim(x) == 0 else res
    t = np.clip((x - a) / d, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def inv_normal_cdf(p: float) -> float:
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    a = (-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.3577518672690, -30.66479806614716, 2.506628277459239)
    b = (-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572)
    c = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416)
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= 0.97575:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


# Constantes unificadas de presión de saturación (Alduchov & Eskridge 1996, J. Appl. Meteor. 35, 601-609)
ES_A_HPA = 6.1094
ES_B_WATER = 17.625
ES_C_WATER = 243.04


def es_water_hpa_np(temp_c: np.ndarray) -> np.ndarray:
    tc = np.clip(np.asarray(temp_c, dtype=np.float64), -75.0, 55.0)
    return ES_A_HPA * np.exp((ES_B_WATER * tc) / (tc + ES_C_WATER))


def qsat_water_np(temp_k: np.ndarray, p_hpa: np.ndarray) -> np.ndarray:
    es = es_water_hpa_np(np.asarray(temp_k, dtype=np.float64) - 273.15)
    return (EPS_GAS * es) / np.maximum(np.asarray(p_hpa, dtype=np.float64) - es, 1.5)


def dewpoint_c_np(temp_c: np.ndarray, rh_frac: np.ndarray) -> np.ndarray:
    """Punto de rocío [°C] como inversa exacta de es_water_hpa_np (Alduchov-Eskridge 1996)."""
    tc = np.clip(np.asarray(temp_c, dtype=np.float64), -75.0, 55.0)
    rh = np.clip(np.asarray(rh_frac, dtype=np.float64), 0.01, 1.0)
    gam = np.log(rh) + (ES_B_WATER * tc) / (ES_C_WATER + tc)
    return (ES_C_WATER * gam) / np.maximum(ES_B_WATER - gam, 0.5)


def parse_fixed_datetime(dt_str: str) -> datetime:
    """Parsea una fecha/hora ISO-8601 y la normaliza a TZ_EC (UTC-5)."""
    dt = datetime.fromisoformat(dt_str)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=TZ_EC)
    return dt.astimezone(TZ_EC)


def ensure_npz_exist(
    refresh: bool = False,
    static_path: str = STATIC_NPZ,
    live_path: str = LIVE_NPZ,
) -> None:
    if refresh or not (os.path.exists(static_path) and os.path.exists(live_path)):
        if static_path != STATIC_NPZ or live_path != LIVE_NPZ:
            missing = [p for p in (static_path, live_path) if not os.path.exists(p)]
            raise FileNotFoundError(f"No se encontraron los archivos .npz especificados: {missing}")
        if not os.path.exists(PIPELINE_SCRIPT):
            raise FileNotFoundError(
                f"Faltan los .npz y no se encontró {PIPELINE_SCRIPT}. "
                "Coloca cuenca_data_pipeline.py en la misma carpeta y ejecútalo."
            )
        print("[Datos] Ejecutando cuenca_data_pipeline.py...")
        subprocess.run([sys.executable, PIPELINE_SCRIPT], check=True)


def describe_npz_age(path: str, d=None, now_utc: datetime | None = None) -> tuple[float | None, str]:
    """Fase 6.5: Calcula la antigüedad [min] de un .npz usando generated_utc / goes_c13_time_utc / mtime."""
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    ts_utc = None
    source_lbl = "mtime"
    if d is not None:
        for key in ("goes_c13_time_utc", "generated_utc"):
            if key in d:
                raw = str(d[key].item() if hasattr(d[key], "item") else d[key]).strip()
                if raw:
                    try:
                        s = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
                        dt = datetime.fromisoformat(s)
                        ts_utc = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
                        source_lbl = key
                        break
                    except ValueError:
                        pass
    if ts_utc is None and os.path.exists(path):
        ts_utc = datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc)
    if ts_utc is None:
        return None, "desconocida"
    age_min = (now_utc - ts_utc).total_seconds() / 60.0
    if abs(age_min) < 120.0:
        return age_min, f"{age_min:.0f} min ({source_lbl})"
    return age_min, f"{age_min / 60.0:.1f} h ({source_lbl})"


def load_static_gis(path: str = STATIC_NPZ) -> tuple[np.ndarray, np.ndarray, float, float]:
    d = np.load(path)
    h_agl = d["elevation_agl"].astype(np.float32)
    urban = d["urban_mask"].astype(np.float32)
    water = d["water_mask"].astype(np.float32)
    heat_w = d["heat_weight"].astype(np.float32)
    forest = d["forest_mask"].astype(np.float32)
    paramo = d["paramo_mask"].astype(np.float32)
    crop = (d["crop_mask"] + d["shrub_mask"]).astype(np.float32) if "crop_mask" in d else np.zeros_like(h_agl)
    albedo = d["albedo"].astype(np.float32)

    terrain_rgba = np.stack((h_agl, urban, water, heat_w), axis=-1).astype(np.float32)
    biomes_rgba = np.stack((forest, paramo, np.clip(crop, 0.0, 1.0), albedo), axis=-1).astype(np.float16)
    z_ref_asl = float(d["z_ref_asl"]) if "z_ref_asl" in d else float(d["valley_asl"])
    return terrain_rgba, biomes_rgba, z_ref_asl, float(h_agl.max())


def load_live_atmos(valley_asl: float, path: str = LIVE_NPZ) -> AtmosDataset:
    d = np.load(path, allow_pickle=False)
    stamp = str(d["stamp"].item())[-5:]
    goes_file = str(d["goes_c13_file"].item())

    cm = d["goes_cloud_mask"].astype(np.float32)
    lm = d["goes_low_mid_mask"].astype(np.float32) if "goes_low_mid_mask" in d else cm
    cth_agl = np.clip(np.nan_to_num(d["goes_cth_agl_m"], nan=0.0), 0.0, 12_000.0).astype(np.float32)
    tau_n = np.clip(d["goes_tau_opt"] / 35.0, 0.0, 1.0).astype(np.float32)
    goes_local = np.stack((cm, lm, cth_agl, tau_n), axis=-1).astype(np.float16)

    tb_reg = d["goes_tb_reg_k"].astype(np.float32)
    ht_reg_agl = d["goes_ht_reg_asl_m"].astype(np.float32) - valley_asl
    bcm_reg = np.nan_to_num(d["goes_bcm_reg"].astype(np.float32), nan=0.0)
    cold = np.clip((260.0 - np.nan_to_num(tb_reg, nan=280.0)) / 48.0, 0.0, 1.0)
    is_high = np.where(np.isfinite(ht_reg_agl), smoothstep_np(5600.0, 6800.0, ht_reg_agl), smoothstep_np(258.0, 242.0, tb_reg))
    high_op = np.clip(is_high * np.maximum(bcm_reg, smoothstep_np(266.0, 248.0, tb_reg)) * (0.45 + 0.55 * cold), 0.0, 1.0)
    goes_reg = np.stack((high_op, cold), axis=-1).astype(np.float16)

    hm = d["goes_high_mask"] > 0.5 if "goes_high_mask" in d else (cth_agl > 6200.0)
    valid_hi = hm & (cth_agl > 6200.0)
    cirrus_alt = float(np.clip(np.nanmedian(cth_agl[valid_hi]), 7200.0, 10_500.0)) if valid_hi.any() else 8600.0

    is_synth = "SYNTHETIC" in goes_file.upper()
    age_min, age_desc = describe_npz_age(path, d)
    schema_v = int(d["schema_ver"]) if "schema_ver" in d else 2
    tag_src = "Sintético" if is_synth else "Live"
    print(f"[Datos][{tag_src}] {os.path.basename(path)} (v{schema_v}) | Antigüedad: {age_desc}")
    if (not is_synth) and (age_min is not None) and (age_min > 60.0):
        print(f"[Datos][Aviso] {os.path.basename(path)} tiene {age_min:.0f} min (>60 min); considera ejecutar --refresh.")

    return AtmosDataset(
        stamp=stamp, source="GOES19+OM(NWP)", goes_file=goes_file,
        z_agl=d["z_agl_m"].astype(np.float64), p_hpa=d["p_hpa"].astype(np.float64),
        t_c=d["t_c"].astype(np.float64), td_c=d["td_c"].astype(np.float64),
        rh_pct=d["rh_pct"].astype(np.float64),
        u_east=d["u_ms"].astype(np.float64), w_south=-d["v_ms"].astype(np.float64),
        precip_mm=float(d["precip_mm"]),
        low=float(d["cloud_low"]), mid=float(d["cloud_mid"]), high=float(d["cloud_high"]),
        lcl_m=float(d["lcl_agl_m"]), freeze_m=float(d["freeze_agl_m"]),
        cape=float(d["cape_jkg"]), cin=float(d["cin_jkg"]),
        cirrus_alt_m=cirrus_alt, goes_local_rgba=goes_local, goes_reg_rg=goes_reg,
    )


def describe_atmos(a: AtmosDataset) -> str:
    spd = math.hypot(float(a.u_east[0]), float(a.w_south[0]))
    deg = (math.degrees(math.atan2(-a.u_east[0], a.w_south[0])) + 360.0) % 360.0
    card = CARDINALS[int((deg + 11.25) // 22.5) % 16]
    return (
        f"{a.t_c[0]:.1f}°C HR {a.rh_pct[0]:.0f}% | B/M/A "
        f"{100*a.low:.0f}/{100*a.mid:.0f}/{100*a.high:.0f}% | "
        f"{card} {3.6*spd:.0f} km/h | {a.precip_mm:.2f} mm"
    )


J2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
RE, RTOP = 6360e3, 6460e3
BETA_R = np.array((5.802e-6, 13.558e-6, 33.1e-6))
BETA_ME = 4.44e-6
BETA_O = np.array((0.650e-6, 1.881e-6, 0.085e-6))


def _ecliptic_to_world(lon: float, lat: float, days: float) -> np.ndarray:
    eps = math.radians(23.439 - 4e-7 * days)
    x = math.cos(lat) * math.cos(lon)
    y = math.cos(eps) * math.cos(lat) * math.sin(lon) - math.sin(eps) * math.sin(lat)
    z = math.sin(eps) * math.cos(lat) * math.sin(lon) + math.cos(eps) * math.sin(lat)
    ra, dec = math.atan2(y, x), math.asin(max(-1.0, min(1.0, z)))
    hour = math.radians((280.46061837 + 360.98564736629 * days + LON) % 360.0) - ra
    phi = math.radians(LAT)
    east = -math.cos(dec) * math.sin(hour)
    north = math.cos(phi) * math.sin(dec) - math.sin(phi) * math.cos(dec) * math.cos(hour)
    up = math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(hour)
    v = np.array((east, up, -north), dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def sun_direction(when: datetime) -> np.ndarray:
    d = (when - J2000).total_seconds() / 86400.0
    g = math.radians(357.528 + 0.9856003 * d)
    lon = 280.460 + 0.9856474 * d + 1.915 * math.sin(g) + 0.020 * math.sin(2.0 * g)
    return _ecliptic_to_world(math.radians(lon % 360.0), 0.0, d)


def moon_direction(when: datetime) -> np.ndarray:
    d = (when - J2000).total_seconds() / 86400.0
    T = d / 36525.0
    s = lambda a, b: math.sin(math.radians(a + b * T))
    lon = (
        218.32 + 481267.881*T + 6.29*s(134.9, 477198.85) - 1.27*s(259.2, -413335.38)
        + 0.66*s(235.7, 890534.23) + 0.21*s(269.9, 954397.70)
        - 0.19*s(357.5, 35999.05) - 0.11*s(186.6, 966404.05)
    )
    lat = (
        5.13*s(93.3, 483202.03) + 0.28*s(228.2, 960400.87)
        - 0.28*s(318.3, 6003.18) - 0.17*s(217.6, -407332.20)
    )
    return _ecliptic_to_world(math.radians(lon % 360.0), math.radians(lat), d)


def sun_transmittance(sin_el: float, alt_asl: float) -> np.ndarray:
    r0 = RE + alt_asl
    closest = r0 * math.sqrt(max(1.0 - sin_el * sin_el, 0.0)) if sin_el < 0.0 else r0
    vis = float(smoothstep_np(RE - 600.0, RE + 2600.0, closest))
    if vis <= 0.0:
        return np.zeros(3)
    length = -r0 * sin_el + math.sqrt(max((r0 * sin_el)**2 + RTOP*RTOP - r0*r0, 0.0))
    s = length * np.linspace(0.0, 1.0, 97) ** 2
    mid, ds = 0.5 * (s[1:] + s[:-1]), np.diff(s)
    h = np.maximum(np.sqrt(r0*r0 + mid*mid + 2.0*r0*mid*sin_el) - RE, 0.0)
    tau = (
        BETA_R * np.sum(np.exp(-h / 8000.0) * ds)
        + BETA_ME * np.sum(np.exp(-h / 1200.0) * ds)
        + BETA_O * np.sum(np.maximum(0.0, 1.0 - np.abs(h - 25e3) / 15e3) * ds)
    )
    return np.exp(-tau) * vis


def compute_environment(when: datetime, valley_asl: float, cirrus_alt_m: float) -> dict:
    sun, moon = sun_direction(when), moon_direction(when)
    el_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(sun[1])))))
    moon_illum = 0.5 * (1.0 - float(np.dot(sun, moon)))
    lights = [SUN_INTENSITY * sun_transmittance(float(sun[1]), valley_asl + h) for h in (200, 1100, 5000, cirrus_alt_m)]
    moon_vis = float(smoothstep_np(-0.04, 0.16, float(moon[1])))
    moonlight = MOON_INTENSITY * (0.25 + 0.75 * moon_illum) * moon_vis * np.array((0.56, 0.70, 1.0))

    light_dir, sun_disk = sun, 1.6 * lights[0]
    if lights[2].sum() < moonlight.sum():
        light_dir, lights = moon, [moonlight] * 4

    night = float(smoothstep_np(1.5, -7.5, el_deg))
    night_sky = np.array((0.0018, 0.0026, 0.0052)) * night * (1.0 + 1.8 * moon_illum * max(float(moon[1]), 0.0))
    exposure = float(np.interp(el_deg, (-14, -6, -2, 3, 14, 90), (6.4, 4.1, 2.3, 1.35, 1.0, 0.82)))
    return {
        "sun_y": float(sun[1]),
        "uniforms": {
            "uSunDir": sun, "uMoonDir": moon, "uLightDir": light_dir,
            "uGroundLight": lights[0], "uSunLow": lights[1], "uSunHigh": lights[2],
            "uCirrusLight": lights[3], "uSunDisk": sun_disk,
            "uNight": night, "uNightSky": night_sky, "uExposure": exposure,
        },
    }


# =============================================================================
# 3. MALLA DE TERRENO, PATRONES DE TURBULENCIA Y RUIDO 3D PERLIN-WORLEY
# =============================================================================

def build_terrain_mesh(grid_n: int = TERRAIN_MESH_N) -> tuple[np.ndarray, np.ndarray]:
    lin = np.linspace(-0.5 * TERRAIN_SPAN, 0.5 * TERRAIN_SPAN, grid_n, dtype=np.float32)
    gx, gz = np.meshgrid(lin, lin)
    verts = np.stack((gx, gz), axis=-1).reshape(-1, 2).astype(np.float32)
    r, c = np.arange(grid_n - 1, dtype=np.uint32)[:, None], np.arange(grid_n - 1, dtype=np.uint32)[None, :]
    v00 = r * grid_n + c
    tris = np.stack((v00, v00 + grid_n, v00 + 1, v00 + 1, v00 + grid_n, v00 + grid_n + 1), axis=-1).reshape(-1)
    return verts, tris.astype(np.uint32)


def _periodic_fbm_2d(n: int, k_min: int, k_max: int, slope: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = np.hypot(np.fft.fftfreq(n)[None, :] * n, np.fft.fftfreq(n)[:, None] * n)
    spec = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    filt = np.where((k >= k_min) & (k <= k_max), np.power(np.maximum(k, 1.0), -slope), 0.0)
    f = np.fft.ifft2(spec * filt).real
    return ((f - f.mean()) / (f.std() + 1e-8)).astype(np.float32)


def build_cloud_patterns_rgba(n: int = PATTERN_N) -> np.ndarray:
    return np.stack((
        _periodic_fbm_2d(n, 2, 11, 1.35, 101), _periodic_fbm_2d(n, 2, 11, 1.35, 202),
        _periodic_fbm_2d(n, 2, 9, 1.45, 303), _periodic_fbm_2d(n, 2, 9, 1.45, 404),
    ), axis=-1).astype(np.float32)


def _norm_pct(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, (1.0, 99.0))
    return np.clip((a - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)


def _lattice3(n: int, freq: int):
    c = (np.arange(n, dtype=np.float32) + 0.5) * freq / n
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    ci = [a.astype(np.int32) for a in (x, y, z)]
    return ci, [a - i for a, i in zip((x, y, z), ci)]


def _perlin3(n: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    grad = rng.standard_normal((freq, freq, freq, 3)).astype(np.float32)
    grad /= np.linalg.norm(grad, axis=-1, keepdims=True) + 1e-8
    (xi, yi, zi), (xf, yf, zf) = _lattice3(n, freq)
    u, v, w = (t * t * t * (t * (t * 6.0 - 15.0) + 10.0) for t in (xf, yf, zf))
    out = np.zeros_like(xf)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                g = grad[(zi + dz) % freq, (yi + dy) % freq, (xi + dx) % freq]
                dot = g[..., 0]*(xf - dx) + g[..., 1]*(yf - dy) + g[..., 2]*(zf - dz)
                out += dot * (u if dx else 1.0 - u) * (v if dy else 1.0 - v) * (w if dz else 1.0 - w)
    return out


def _worley3(n: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    pts = rng.random((freq, freq, freq, 3), dtype=np.float32)
    (xi, yi, zi), (xf, yf, zf) = _lattice3(n, freq)
    best = np.full(xf.shape, 9.0, dtype=np.float32)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                p = pts[(zi + dz) % freq, (yi + dy) % freq, (xi + dx) % freq]
                np.minimum(best, (p[..., 0]+dx-xf)**2 + (p[..., 1]+dy-yf)**2 + (p[..., 2]+dz-zf)**2, out=best)
    return 1.0 - np.clip(np.sqrt(best), 0.0, 1.0)


def bake_noise_3d(n: int = NOISE_N, seed: int = 7) -> np.ndarray:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    perlin = _norm_pct(_perlin3(n, 4, rng) + 0.5 * _perlin3(n, 8, rng) + 0.25 * _perlin3(n, 16, rng))
    w4, w8, w16 = _worley3(n, 4, rng), _worley3(n, 8, rng), _worley3(n, 16, rng)
    billow = _norm_pct(0.625 * w4 + 0.25 * w8 + 0.125 * w16)
    pw = _norm_pct(billow + perlin * (1.0 - billow))
    erode = _norm_pct(0.65 * w8 + 0.35 * w16)
    print(f"[GPU] Ruido 3D Perlin-Worley {n}³ horneado en {(time.perf_counter()-t0)*1000:.0f} ms")
    return (np.stack((pw, erode, perlin, w16), axis=-1) * 255.0 + 0.5).astype(np.uint8)


# =============================================================================
# 4. COMPUTE SHADERS GLSL 430 (MACCORMACK + MULTIGRID + HIELO + GOES-19)
# =============================================================================

GLSL_DEFINES = {
    "NX": NX, "NY": NY, "NZ": NZ, "CNX": CNX, "CNY": CNY, "CNZ": CNZ,
    "WG_X": WG_X, "WG_Y": WG_Y, "WG_Z": WG_Z,
    "LX": f"{LX:.1f}", "LY": f"{LY:.1f}", "LZ": f"{LZ:.1f}",
    "DX": f"{DX:.4f}", "DY": f"{DY:.4f}", "DZ": f"{DZ:.4f}",
    "TERRAIN_SPAN": f"{TERRAIN_SPAN:.1f}", "REG_SPAN": f"{REG_SPAN:.1f}", "DT_SIM": f"{DT_SIM:.4f}",
    "G_ACCEL": f"{G_ACCEL:.5f}", "CP": f"{CP:.2f}", "RD": f"{RD:.3f}", "RV": f"{RV:.3f}",
    "LV": f"{LV:.1f}", "LF": f"{LF:.1f}", "LS": f"{LS:.1f}", "EPS_GAS": f"{EPS_GAS:.6f}",
    "VORT_EPS": f"{VORT_EPS:.5f}", "TAU_WIND": f"{TAU_WIND:.2f}", "TAU_Q": f"{TAU_Q:.2f}",
    "THETA_P_CLAMP": f"{THETA_P_CLAMP:.2f}", "BUOY_CLAMP": f"{BUOY_CLAMP:.3f}",
    "UV_CLAMP": f"{UV_CLAMP:.2f}", "W_CLAMP": f"{W_CLAMP:.2f}",
    "NUDGE_AMP": f"{NUDGE_AMP:.4f}",
    "Q_AUTO": f"{Q_AUTO:.7f}", "K_AUTO": f"{K_AUTO:.6f}",
    "K_FREEZE": f"{K_FREEZE:.6f}", "K_DEP": f"{K_DEP:.6f}", "K_MELT": f"{K_MELT:.6f}",
    "K_ACC_C": f"{K_ACC_C:.4f}", "K_ACC_I": f"{K_ACC_I:.4f}", "K_EVAP_R": f"{K_EVAP_R:.7f}",
    "RAIN_FALL": f"{RAIN_FALL_MS:.3f}", "ICE_FALL": f"{ICE_FALL_MS:.3f}", "SURF_HEAT": f"{SURF_HEAT:.6f}",
    "CLOUD_VIS": f"{CLOUD_VISIBLE:.7f}",
    "EXT_LIQ": f"{EXT_LIQ:.6f}", "EXT_ICE": f"{EXT_ICE:.6f}", "EXT_RAIN": f"{EXT_RAIN:.6f}",
        "EXT_LIQ_PHYS": f"{EXT_LIQ_PHYS:.6f}", "EXT_ICE_PHYS": f"{EXT_ICE_PHYS:.6f}",
    "SUN_I": f"{SUN_INTENSITY:.2f}", "NOISE_TILE": f"{NOISE_TILE_M:.1f}",
    "STEP_M": f"{STEP_M:.2f}", "COARSE": f"{COARSE_MULT:.2f}", "FAR_M": f"{FAR_M:.1f}",
    "MAX_STEPS": MAX_STEPS, "LIGHT_STEPS": LIGHT_STEPS, "HUD_W": HUD_W, "HUD_H": HUD_H,
}


def prep_glsl(src: str, overrides: dict | None = None) -> str:
    defs = dict(GLSL_DEFINES)
    if overrides:
        defs.update(overrides)
    return "#version 430 core\n" + "".join(f"#define {k} {v}\n" for k, v in defs.items()) + src


CS_COMMON = """
layout(local_size_x = WG_X, local_size_y = WG_Y, local_size_z = WG_Z) in;
const ivec3 GRID = ivec3(NX, NY, NZ);
const vec3 DOMAIN = vec3(LX, LY, LZ);
const vec3 CELL = vec3(DX, DY, DZ);

float sstep(float a, float b, float x) {
    float d = b - a;
    if (abs(d) < 1e-6) return (x >= a) ? 1.0 : 0.0;
    float t = clamp((x - a) / d, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
float qsatWater(float tempK, float pHpa) {
    float tc = clamp(tempK - 273.15, -75.0, 55.0);
    float es = 6.1094 * exp((17.625 * tc) / (tc + 243.04));
    return (EPS_GAS * es) / max(pHpa - es, 1.5);
}
float qsatIce(float tempK, float pHpa) {
    float tc = clamp(tempK - 273.15, -80.0, 0.0);
    float es = 6.1094 * exp((21.875 * tc) / (tc + 265.5));
    return (EPS_GAS * es) / max(pHpa - es, 1.5);
}
vec2 cellToGISUV(ivec2 xz, ivec2 gridXZ) {
    vec2 wXZ = ((vec2(xz) + 0.5) / vec2(gridXZ) - 0.5) * DOMAIN.xz;
    return clamp(wXZ / TERRAIN_SPAN + 0.5, vec2(0.001), vec2(0.999));
}
float terrainAtCell(ivec2 xz, ivec2 gridXZ, sampler2D terrainTex) {
    return textureLod(terrainTex, cellToGISUV(xz, gridXZ), 0.0).r;
}
bool isFluidCell(ivec3 c, ivec3 gDim, vec3 cDim, sampler2D terrainTex) {
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, gDim))) return false;
    return ((float(c.y) + 0.5) * cDim.y) >= terrainAtCell(c.xz, gDim.xz, terrainTex);
}
vec3 worldPosToUVW(vec3 posM) {
    vec3 hc = 0.5 / vec3(GRID);
    return clamp(posM / DOMAIN, hc, 1.0 - hc);
}
float terrainAtWorldXZ(vec2 posXZ, sampler2D terrainTex) {
    vec2 wXZ = posXZ - 0.5 * DOMAIN.xz;
    vec2 uv = clamp(wXZ / TERRAIN_SPAN + 0.5, vec2(0.001), vec2(0.999));
    return textureLod(terrainTex, uv, 0.0).r;
}
vec3 clampToFluidPos(vec3 posM, sampler2D terrainTex) {
    vec3 p = clamp(posM, 0.5 * CELL, DOMAIN - 0.5 * CELL);
    float hMin = terrainAtWorldXZ(p.xz, terrainTex) + 0.5 * CELL.y;
    p.y = max(p.y, min(hMin, DOMAIN.y - 0.5 * CELL.y));
    return p;
}
"""

CS_INIT = CS_COMMON + """
uniform sampler2D uEnvTex, uTerrainTex, uPatternTex, uGoesTex;
uniform vec4 uLowLayer, uMidLayer;
uniform float uCapeNorm;
uniform int uForcingEnable, uNudgeEnable, uUseGoes;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(rgba32f, binding = 1) writeonly uniform image3D uThermoOut;
layout(r32f,    binding = 2) writeonly uniform image3D uPrecipOut;
layout(r32f,    binding = 3) writeonly uniform image3D uPresOut;

void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(gid, GRID))) return;
    vec4 env0 = texelFetch(uEnvTex, ivec2(gid.y, 0), 0);
    vec4 env1 = texelFetch(uEnvTex, ivec2(gid.y, 1), 0);
    vec4 env2 = texelFetch(uEnvTex, ivec2(gid.y, 2), 0);
    float exner = env0.y, th0 = env0.z, qvs0 = env0.w;
    float U = env1.x, W = env1.y, rh = env1.z;
    float qv0_base = env2.y;
    bool fluid = isFluidCell(gid, GRID, CELL, uTerrainTex);
    // Fase 5.1 + 5.4: sin nudging (modo libre o pruebas idealizadas), el perfil inicial
    // conserva su humedad real sin recortes y las capas saturadas (rh >= 1.0) forman nube por sí mismas.
    if (uForcingEnable == 0 || uNudgeEnable == 0) {
        float qtFree = max(rh * qvs0, 0.0);
        float qvFree = min(qtFree, qvs0);
        float qCondFree = fluid ? max(qtFree - qvs0, 0.0) : 0.0;
        float iceFree = sstep(-4.0, -24.0, th0 * exner - 273.15);
        imageStore(uVelOut, gid, fluid ? vec4(U, 0.0, W, 0.0) : vec4(0.0));
        imageStore(uThermoOut, gid, vec4(0.0, qvFree, qCondFree * (1.0 - iceFree), qCondFree * iceFree));
        imageStore(uPrecipOut, gid, vec4(0.0));
        imageStore(uPresOut, gid, vec4(0.0));
        return;
    }
    vec2 uv = (vec2(gid.xz) + 0.5) / vec2(GRID.xz);
    vec4 pat = textureLod(uPatternTex, uv, 0.0);
    vec4 goes = textureLod(uGoesTex, cellToGISUV(gid.xz, GRID.xz), 0.0);
    float yc = (float(gid.y) + 0.5) * CELL.y;

    // Fase 5.2: máscara satelital GOES-19 (solo en modo asimilación con uUseGoes==1)
    if (uUseGoes == 1 && goes.r < 0.25) {
        rh = min(rh, 0.80);
    } else if (uUseGoes == 1 && goes.g > 0.35 && goes.b > 450.0) {
        float base = clamp(min(uLowLayer.x, goes.b - 550.0), 550.0, 2200.0);
        float top = clamp(goes.b + 160.0 * pat.r, base + 380.0, DOMAIN.y - 350.0);
        float win = sstep(base - 180.0, base + 120.0, yc) * (1.0 - sstep(top - 160.0, top + 200.0, yc));
        rh = mix(rh, max(rh, 1.0 + NUDGE_AMP * (0.45 + 0.75 * goes.a + 0.35 * pat.r)), win);
    } else {
        float satB = (uUseGoes == 1) ? (0.25 * goes.a) : 0.0;
        if (uLowLayer.z > 0.02) {
            float exc = (pat.r + satB) - uLowLayer.w;
            float top = uLowLayer.x + uLowLayer.y * (0.55 + 0.85 * clamp(exc / 1.4, 0.0, 1.0));
            float win = sstep(uLowLayer.x - 160.0, uLowLayer.x + 120.0, yc) * (1.0 - sstep(top - 140.0, top + 200.0, yc));
            rh = mix(rh, max(rh, 1.0 + NUDGE_AMP * clamp(exc, -0.7, 1.6)), win);
        }
        if (uMidLayer.z > 0.02) {
            float exc = (pat.b + satB) - uMidLayer.w;
            float top = uMidLayer.x + uMidLayer.y * (0.55 + 0.85 * clamp(exc / 1.4, 0.0, 1.0));
            float win = sstep(uMidLayer.x - 200.0, uMidLayer.x + 120.0, yc) * (1.0 - sstep(top - 160.0, top + 220.0, yc));
            rh = mix(rh, max(rh, 1.0 + 0.85 * NUDGE_AMP * clamp(exc, -0.7, 1.6)), win);
        }
    }

    float baseJitter = clamp((0.7 * pat.r + 0.3 * pat.g) * 0.75, -1.0, 1.0) * 130.0;
    float subLo = max(uLowLayer.x - 260.0 + baseJitter, 420.0);
    float subHi = max(uLowLayer.x - 40.0 + baseJitter, subLo + 220.0);
    float subCloud = 1.0 - sstep(subLo, subHi, yc);
    rh = mix(rh, min(rh, 0.82), subCloud);

    float qt = max(rh * qvs0, 0.0);
    float qv = min(qt, qvs0);
    float qCond = fluid ? max(qt - qvs0, 0.0) : 0.0;
    float iceF = sstep(-4.0, -24.0, th0 * exner - 273.15);
    float th_p = fluid ? (0.10 + 0.14 * uCapeNorm) * pat.g * exp(-yc / 1600.0) : 0.0;

    imageStore(uVelOut, gid, fluid ? vec4(U, 0.0, W, 0.0) : vec4(0.0));
    imageStore(uThermoOut, gid, vec4(th_p, qv, qCond * (1.0 - iceF), qCond * iceF));
    imageStore(uPrecipOut, gid, vec4(0.0));
    imageStore(uPresOut, gid, vec4(0.0));
}
"""

CS_ADVECT_FWD = CS_COMMON + """
uniform sampler3D uVelIn, uThermoIn, uPrecipIn;
uniform sampler2D uTerrainTex, uEnvTex;
uniform float uDt;
uniform int uSedimentEnable;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelStar;
layout(rgba32f, binding = 1) writeonly uniform image3D uThermoStar;
layout(r32f,    binding = 2) writeonly uniform image3D uPrecipOut;
layout(r32f,    binding = 3) uniform image2D uSurfPrecipIO;

void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(gid, GRID))) return;
    if (!isFluidCell(gid, GRID, CELL, uTerrainTex)) {
        vec4 th = texelFetch(uThermoIn, gid, 0);
        imageStore(uVelStar, gid, vec4(0.0));
        imageStore(uThermoStar, gid, vec4(th.x, th.y, 0.0, 0.0));
        imageStore(uPrecipOut, gid, vec4(0.0));
        return;
    }
    vec3 pos = (vec3(gid) + 0.5) * CELL;
    vec3 v0 = texelFetch(uVelIn, gid, 0).xyz;
    vec3 midPos = clampToFluidPos(pos - 0.5 * uDt * v0, uTerrainTex);
    vec3 vMid = textureLod(uVelIn, worldPosToUVW(midPos), 0.0).xyz;
    vec3 prevPos = clampToFluidPos(pos - uDt * vMid, uTerrainTex);
    vec3 uvwPrev = worldPosToUVW(prevPos);
    vec3 velS = textureLod(uVelIn, uvwPrev, 0.0).xyz;
    vec4 thS = textureLod(uThermoIn, uvwPrev, 0.0);

    float iceFall = (uSedimentEnable == 1) ? ICE_FALL : 0.0;
    float rainFall = (uSedimentEnable == 1) ? RAIN_FALL : 0.0;

    // Fase 3.4: acumular lluvia que sale por la primera celda fluida sobre el suelo en campo 2D [mm == kg/m^2]
    bool nearG = !isFluidCell(gid - ivec3(0, 1, 0), GRID, CELL, uTerrainTex);
    if (nearG && rainFall > 0.0) {
        float qrHere = max(texelFetch(uPrecipIn, gid, 0).r, 0.0);
        float vDown = max(rainFall - v0.y, 0.0);
        if (qrHere > 0.0 && vDown > 0.0) {
            float rho0 = texelFetch(uEnvTex, ivec2(gid.y, 2), 0).z;
            float dMm = rho0 * qrHere * min(vDown * uDt, CELL.y);
            float prevMm = imageLoad(uSurfPrecipIO, ivec2(gid.x, gid.z)).r;
            imageStore(uSurfPrecipIO, ivec2(gid.x, gid.z), vec4(prevMm + dMm, 0.0, 0.0, 0.0));
        }
    }

    vec3 icePrev = pos - uDt * (vMid - vec3(0.0, iceFall, 0.0));
    float qiS = (icePrev.y >= DOMAIN.y) ? 0.0 : textureLod(uThermoIn, worldPosToUVW(clampToFluidPos(icePrev, uTerrainTex)), 0.0).w;
    vec3 rainPrev = pos - uDt * (vMid - vec3(0.0, rainFall, 0.0));
    float qrOut = (rainPrev.y >= DOMAIN.y) ? 0.0 : textureLod(uPrecipIn, worldPosToUVW(clampToFluidPos(rainPrev, uTerrainTex)), 0.0).r;

    imageStore(uVelStar, gid, vec4(velS, 0.0));
    imageStore(uThermoStar, gid, vec4(thS.x, max(thS.y, 0.0), max(thS.z, 0.0), max(qiS, 0.0)));
    imageStore(uPrecipOut, gid, vec4(max(qrOut, 0.0), 0.0, 0.0, 0.0));
}
"""

CS_ADVECT_MACCORMACK = CS_COMMON + """
uniform sampler3D uVelOrig, uVelStar, uThermoOrig, uThermoStar;
uniform sampler2D uTerrainTex;
uniform float uDt;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(rgba32f, binding = 1) writeonly uniform image3D uThermoOut;

void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(gid, GRID))) return;
    if (!isFluidCell(gid, GRID, CELL, uTerrainTex)) {
        vec4 th = texelFetch(uThermoStar, gid, 0);
        imageStore(uVelOut, gid, vec4(0.0));
        imageStore(uThermoOut, gid, vec4(th.x, th.y, 0.0, 0.0));
        return;
    }
    vec3 pos = (vec3(gid) + 0.5) * CELL;
    vec3 v0 = texelFetch(uVelOrig, gid, 0).xyz;
    vec3 midPos = clampToFluidPos(pos - 0.5 * uDt * v0, uTerrainTex);
    vec3 vMid = textureLod(uVelOrig, worldPosToUVW(midPos), 0.0).xyz;
    vec3 prevPos = clampToFluidPos(pos - uDt * vMid, uTerrainTex);
    vec3 uvwFwd = worldPosToUVW(clampToFluidPos(pos + uDt * v0, uTerrainTex));

    vec3 velStar = texelFetch(uVelStar, gid, 0).xyz;
    vec3 velMC = velStar + 0.5 * (v0 - textureLod(uVelStar, uvwFwd, 0.0).xyz);
    vec4 thOrig = texelFetch(uThermoOrig, gid, 0);
    vec4 thStar = texelFetch(uThermoStar, gid, 0);
    vec3 thMC = thStar.xyz + 0.5 * (thOrig.xyz - textureLod(uThermoStar, uvwFwd, 0.0).xyz);

    ivec3 c0 = ivec3(floor(clamp(prevPos / CELL - 0.5, vec3(0.0), vec3(GRID - 2))));
    vec3 vMin = vec3(1e9), vMax = vec3(-1e9), tMin = vec3(1e9), tMax = vec3(-1e9);
    int flCnt = 0;
    for (int dz = 0; dz <= 1; ++dz)
        for (int dy = 0; dy <= 1; ++dy)
            for (int dx = 0; dx <= 1; ++dx) {
                ivec3 nb = c0 + ivec3(dx, dy, dz);
                if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) continue;
                vec3 vn = texelFetch(uVelOrig, nb, 0).xyz;
                vec3 tn = texelFetch(uThermoOrig, nb, 0).xyz;
                vMin = min(vMin, vn); vMax = max(vMax, vn);
                tMin = min(tMin, tn); tMax = max(tMax, tn);
                flCnt++;
            }

    vec3 velF = (flCnt > 0) ? clamp(velMC, vMin, vMax) : velStar;
    vec3 th3F = (flCnt > 0) ? clamp(thMC, tMin, tMax) : thStar.xyz;
    vec4 thF = vec4(th3F.x, max(th3F.y, 0.0), max(th3F.z, 0.0), max(thStar.w, 0.0));
    if (gid.x <= 1 || gid.x >= GRID.x - 2 || gid.z <= 1 || gid.z >= GRID.z - 2) {
        velF = velStar; thF = thStar;
    }
    imageStore(uVelOut, gid, vec4(velF, 0.0));
    imageStore(uThermoOut, gid, thF);
}
"""

CS_MICROPHYSICS = """
// =============================================================================
// Microfísica bulk documentada (Fase 3.1): todas las razones de mezcla en [kg/kg],
// temperatura potencial th_p, th0 en [K], presión pHpa en [hPa], paso dt en [s].
// =============================================================================

// 1. Condensación / evaporación de agua nubosa por ajuste de saturación (Clausius-Clapeyron).
//    Conserva qv + qc y la entalpía húmeda cp * Exner * th_p + LV * qv.
void microCondensation(inout float th_p, inout float qv, inout float qc,
                       float th0, float exner, float pHpa) {
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float qsw = qsatWater(tempK, pHpa);
    float denom = 1.0 + (LV * LV * qsw) / (CP * RV * tempK * tempK);
    float dqw = clamp((qv - qsw) / denom, -qc, qv);
    qv = max(qv - dqw, 0.0);
    qc = max(qc + dqw, 0.0);
    th_p += (LV / (CP * exner)) * dqw;
}

// 2. Congelación homogénea (T < -38 °C) y heterogénea (-38 <= T < -2 °C).
//    Tasa heterogénea: d(qc)/dt = -K_FREEZE * sstep(-4, -34, Tc) * qc [kg/kg/s].
//    Conserva qc + qi y cp * Exner * th_p - LF * qi.
void microFreezing(inout float th_p, inout float qc, inout float qi,
                   float th0, float exner, float dt) {
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float tc = tempK - 273.15;
    if (tc < -38.0 && qc > 0.0) {
        float dF = qc;
        qc = 0.0;
        qi += dF;
        th_p += (LF / (CP * exner)) * dF;
    } else if (tc < -2.0 && qc > 1e-6) {
        float rate = K_FREEZE * sstep(-4.0, -34.0, tc);
        float dF = qc * (1.0 - exp(-rate * dt));
        qc = max(qc - dF, 0.0);
        qi += dF;
        th_p += (LF / (CP * exner)) * dF;
    }
}

// 3. Deposición / sublimación de vapor sobre hielo (Bergeron-Findeisen, T < -2 °C).
//    Integración exponencial en dt con tasa K_DEP [s^-1] modulada por activación térmica.
//    Conserva qv + qi y cp * Exner * th_p + LV * qv - LF * qi.
void microDeposition(inout float th_p, inout float qv, inout float qi,
                     float th0, float exner, float pHpa, float dt) {
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float tc = tempK - 273.15;
    if (tc >= -2.0) return;
    float qsi = qsatIce(tempK, pHpa);
    if (qi > 1e-6 || qv > qsi * 1.04) {
        float act = clamp(0.18 + 0.82 * sstep(-6.0, -25.0, tc), 0.0, 1.0);
        float depFrac = 1.0 - exp(-K_DEP * act * dt);
        float denom = 1.0 + (LS * LS * qsi) / (CP * RV * tempK * tempK);
        float dqi = clamp(((qv - qsi) / denom) * depFrac, -qi, qv);
        qv = max(qv - dqi, 0.0);
        qi = max(qi + dqi, 0.0);
        th_p += (LS / (CP * exner)) * dqi;
    }
}

// 4. Fusión de hielo nuboso por encima de 0.5 °C (65% a qc, 35% a qr).
//    Tasa: d(qi)/dt = -K_MELT * (Tc - 0.5) * qi [kg/kg/s].
//    Conserva qc + qi + qr y cp * Exner * th_p - LF * qi.
void microMelting(inout float th_p, inout float qc, inout float qi, inout float qr,
                  float th0, float exner, float dt) {
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float tc = tempK - 273.15;
    if (tc > 0.5 && qi > 0.0) {
        float melt = qi * (1.0 - exp(-K_MELT * (tc - 0.5) * dt));
        qi = max(qi - melt, 0.0);
        qc += 0.65 * melt;
        qr += 0.35 * melt;
        th_p -= (LF / (CP * exner)) * melt;
    }
}

// 5. Autoconversión tipo Kessler (condensado qc + 0.75*qi sobre umbral Q_AUTO -> qr).
//    Conserva masa total qc + qi + qr.
void microAutoconversion(inout float qc, inout float qi, inout float qr,
                         float precipBoost, float dt) {
    float qAutoEff = Q_AUTO * mix(1.0, 0.52, clamp(precipBoost, 0.0, 1.0));
    float qTot = qc + 0.75 * qi;
    float autoC = max(qTot - qAutoEff, 0.0) * (1.0 - exp(-K_AUTO * (1.0 + 1.9 * precipBoost) * dt));
    float fLiq = (qTot > 1e-7) ? (qc / qTot) : 1.0;
    float dAC = min(qc, autoC * fLiq);
    float dAI = min(qi, autoC * (1.0 - fLiq));
    qc = max(qc - dAC, 0.0);
    qi = max(qi - dAI, 0.0);
    qr += dAC + dAI;
}

// 6. Acreción de agua nubosa y hielo por precipitación descendente (integración exponencial en dt).
//    Conserva masa total qc + qi + qr.
void microAccretion(inout float qc, inout float qi, inout float qr, float dt) {
    if (qr <= 0.0) return;
    float accC = qc * (1.0 - exp(-K_ACC_C * qr * dt));
    float accI = qi * (1.0 - exp(-K_ACC_I * qr * dt));
    qc = max(qc - accC, 0.0);
    qi = max(qi - accI, 0.0);
    qr += accC + accI;
}

// 7. Evaporación de lluvia en aire subsaturado (tasa Kessler limitada por saturación de bulbo húmedo).
//    Conserva qv + qr y cp * Exner * th_p + LV * qv.
void microRainEvaporation(inout float th_p, inout float qv, inout float qr,
                          float th0, float exner, float pHpa, float dt) {
    if (qr <= 1e-6) return;
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float qsw = qsatWater(tempK, pHpa);
    if (qv < qsw) {
        float denom = 1.0 + (LV * LV * qsw) / (CP * RV * tempK * tempK);
        float maxEvap = (qsw - qv) / denom;
        float rateEvap = K_EVAP_R * sqrt(qr) * (1.0 - qv / max(qsw, 1e-6)) * dt;
        float evap = min(qr, min(maxEvap, max(rateEvap, 0.0)));
        qr = max(qr - evap, 0.0);
        qv += evap;
        th_p -= (LV / (CP * exner)) * evap;
    }
}
"""

CS_THERMO_FORCES = CS_COMMON + CS_MICROPHYSICS + """
uniform sampler3D uVelIn, uThermoIn, uPrecipIn;
uniform sampler2D uEnvTex, uTerrainTex, uPatternTex, uGoesTex;
uniform vec4 uLowLayer, uMidLayer;
uniform vec2 uShiftLow, uShiftMid, uBias;
uniform float uPhase, uSunUp, uPrecipBoost, uLift;
uniform float uThetaRelaxRate, uWDampRate, uNuVel, uKappaTh, uDt;
uniform int uUseGoes, uForcingEnable, uNudgeEnable, uSpongeEnable, uMicroEnable, uOroBlendEnable;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(rgba32f, binding = 1) writeonly uniform image3D uThermoOut;
layout(r32f,    binding = 2) writeonly uniform image3D uPrecipOut;

vec3 velNb(ivec3 nb, vec3 vc) {
    if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z || nb.y >= GRID.y) return vc;
    if (nb.y < 0 || !isFluidCell(nb, GRID, CELL, uTerrainTex)) return vec3(0.0);
    return texelFetch(uVelIn, nb, 0).xyz;
}
vec3 lapVelMetric(ivec3 g, vec3 vc) {
    // Fase 4.5: laplaciano físico [m^-2] con métricas dx^-2, dy^-2, dz^-2
    float invDx2 = 1.0 / (CELL.x * CELL.x);
    float invDy2 = 1.0 / (CELL.y * CELL.y);
    float invDz2 = 1.0 / (CELL.z * CELL.z);
    vec3 lx = (velNb(g+ivec3(1,0,0), vc) - 2.0 * vc + velNb(g-ivec3(1,0,0), vc)) * invDx2;
    vec3 ly = (velNb(g+ivec3(0,1,0), vc) - 2.0 * vc + velNb(g-ivec3(0,1,0), vc)) * invDy2;
    vec3 lz = (velNb(g+ivec3(0,0,1), vc) - 2.0 * vc + velNb(g-ivec3(0,0,1), vc)) * invDz2;
    return lx + ly + lz;
}
vec4 thNb(ivec3 nb, vec4 tc) {
    return isFluidCell(nb, GRID, CELL, uTerrainTex) ? texelFetch(uThermoIn, nb, 0) : tc;
}
vec4 lapThMetric(ivec3 g, vec4 tc) {
    // Fase 3.5 + 4.5: laplaciano físico [m^-2] con Neumann homogénea en celdas sólidas y bordes
    float invDx2 = 1.0 / (CELL.x * CELL.x);
    float invDy2 = 1.0 / (CELL.y * CELL.y);
    float invDz2 = 1.0 / (CELL.z * CELL.z);
    vec4 lx = (thNb(g+ivec3(1,0,0), tc) - 2.0 * tc + thNb(g-ivec3(1,0,0), tc)) * invDx2;
    vec4 ly = (thNb(g+ivec3(0,1,0), tc) - 2.0 * tc + thNb(g-ivec3(0,1,0), tc)) * invDy2;
    vec4 lz = (thNb(g+ivec3(0,0,1), tc) - 2.0 * tc + thNb(g-ivec3(0,0,1), tc)) * invDz2;
    return lx + ly + lz;
}

void main() {
    ivec3 gid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(gid, GRID))) return;
    vec4 env0 = texelFetch(uEnvTex, ivec2(gid.y, 0), 0);
    vec4 env1 = texelFetch(uEnvTex, ivec2(gid.y, 1), 0);
    vec4 env2 = texelFetch(uEnvTex, ivec2(gid.y, 2), 0);
    float pHpa = env0.x, exner = env0.y, th0 = env0.z, qvs0 = env0.w;
    float U_tgt = env1.x, W_tgt = env1.y, rh_env = env1.z, windW = env1.w;
    float dth0_dz = env2.x, qv0_base = env2.y;

    vec4 th = texelFetch(uThermoIn, gid, 0);
    vec3 vel = texelFetch(uVelIn, gid, 0).xyz;
    float qr = max(texelFetch(uPrecipIn, gid, 0).r, 0.0);
    if (!isFluidCell(gid, GRID, CELL, uTerrainTex)) {
        imageStore(uVelOut, gid, vec4(0.0));
        imageStore(uThermoOut, gid, vec4(0.0, th.y, 0.0, 0.0));
        imageStore(uPrecipOut, gid, vec4(0.0));
        return;
    }

    float invH2Sum = 2.0 / (CELL.x * CELL.x) + 2.0 / (CELL.y * CELL.y) + 2.0 / (CELL.z * CELL.z);
    float maxNuStable = 0.45 / max(uDt * invH2Sum, 1e-12);
    if (uNuVel > 0.0)   vel += min(uNuVel, maxNuStable) * uDt * lapVelMetric(gid, vel);
    if (uKappaTh > 0.0) th  += min(uKappaTh, maxNuStable) * uDt * lapThMetric(gid, th);

    float th_p = th.x, qv = max(th.y, 0.0), qc = max(th.z, 0.0), qi = max(th.w, 0.0);
    float yc = (float(gid.y) + 0.5) * CELL.y;

    // Fase 2.2: advección vertical de la estratificación base D(theta')/Dt = -w * d(theta0)/dz + ...
    th_p -= vel.y * dth0_dz * uDt;

    if (uMicroEnable == 1) {
        microCondensation(th_p, qv, qc, th0, exner, pHpa);
        microFreezing(th_p, qc, qi, th0, exner, uDt);
        microDeposition(th_p, qv, qi, th0, exner, pHpa, uDt);
        microMelting(th_p, qc, qi, qr, th0, exner, uDt);
        microAutoconversion(qc, qi, qr, uPrecipBoost, uDt);
        microAccretion(qc, qi, qr, uDt);
        microRainEvaporation(th_p, qv, qr, th0, exner, pHpa, uDt);
    }

    float edgeD = float(min(min(gid.x, GRID.x - 1 - gid.x), min(gid.z, GRID.z - 1 - gid.z)));
    float latSp = (uSpongeEnable == 1) ? (1.0 - sstep(0.0, 4.5, edgeD)) : 0.0;
    float topSp = (uSpongeEnable == 1) ? (0.24 * sstep(DOMAIN.y - 950.0, DOMAIN.y, yc)) : 0.0;

    bool nearG = !isFluidCell(gid - ivec3(0, 1, 0), GRID, CELL, uTerrainTex);
    vec2 uv = (vec2(gid.xz) + 0.5) / vec2(GRID.xz);
    vec2 gisUV = cellToGISUV(gid.xz, GRID.xz);

    // Fase 5.1: calentamiento superficial solar activo en modo libre, asimilación y artístico
    // (desactivable mediante uForcingEnable == 0 para pruebas idealizadas)
    if (uForcingEnable == 1 && nearG) {
        float heatW = textureLod(uTerrainTex, gisUV, 0.0).a;
        float hp = (uNudgeEnable == 1)
            ? (0.75 + 0.50 * clamp(textureLod(uPatternTex, uv * 2.0, 0.0).g, -1.0, 1.0))
            : 1.0;
        float solarTerm = max(uSunUp, 0.0) * heatW - 0.03 * (1.0 - clamp(uSunUp * 4.0, 0.0, 1.0));
        th_p += uDt * SURF_HEAT * (solarTerm + max(heatW - 1.0, 0.0) * 0.08) * hp;
    }

    // Fase 5.1 + 5.2: bloque de asimilación/forzamiento (desactivado en modo LIBRE):
    //   (1) Máscara GOES-19 (uGoesTex), (2) Patrones procedurales 2D (uPatternTex),
    //   (3) Controlador integral de cobertura (uBias de CS_COVER),
    //   (4) Nudging de humedad total (TAU_Q) y viento horizontal interior (TAU_WIND).
    if (uForcingEnable == 1 && uNudgeEnable == 1) {
        float c = cos(uPhase), s = sin(uPhase), rh_tgt = rh_env;
        vec4 goes = textureLod(uGoesTex, gisUV, 0.0);
        if (uUseGoes == 1 && goes.r < 0.25) {
            rh_tgt = min(rh_tgt, 0.78);
        } else if (uUseGoes == 1 && goes.g > 0.35 && goes.b > 450.0) {
            vec2 pL = textureLod(uPatternTex, fract(uv - uShiftLow), 0.0).rg;
            float gPat = c * pL.x + s * pL.y;
            float base = clamp(min(uLowLayer.x, goes.b - 550.0), 550.0, 2200.0);
            float top = clamp(goes.b + 160.0 * gPat, base + 380.0, DOMAIN.y - 350.0);
            float win = sstep(base - 180.0, base + 140.0, yc) * (1.0 - sstep(top - 160.0, top + 200.0, yc));
            rh_tgt = mix(rh_tgt, max(rh_tgt, 1.0 + NUDGE_AMP * (0.40 + 0.80 * goes.a + 0.35 * gPat) + uBias.x), win);
        } else {
            float satB = (uUseGoes == 1) ? (0.25 * goes.a) : 0.0;
            if (uLowLayer.z > 0.02) {
                vec2 pL = textureLod(uPatternTex, fract(uv - uShiftLow), 0.0).rg;
                float exc = (c * pL.x + s * pL.y + satB) - uLowLayer.w;
                float top = uLowLayer.x + uLowLayer.y * (0.55 + 0.85 * clamp(exc / 1.4, 0.0, 1.0));
                float win = sstep(uLowLayer.x - 160.0, uLowLayer.x + 120.0, yc) * (1.0 - sstep(top - 140.0, top + 200.0, yc));
                rh_tgt = mix(rh_tgt, max(rh_tgt, 1.0 + NUDGE_AMP * clamp(exc, -0.75, 1.65) + uBias.x), win);
            }
            if (uMidLayer.z > 0.02) {
                vec2 pM = textureLod(uPatternTex, fract(uv - uShiftMid), 0.0).ba;
                float exc = (c * pM.x + s * pM.y + satB) - uMidLayer.w;
                float top = uMidLayer.x + uMidLayer.y * (0.55 + 0.85 * clamp(exc / 1.4, 0.0, 1.0));
                float win = sstep(uMidLayer.x - 200.0, uMidLayer.x + 120.0, yc) * (1.0 - sstep(top - 160.0, top + 220.0, yc));
                rh_tgt = mix(rh_tgt, max(rh_tgt, 1.0 + 0.85 * NUDGE_AMP * clamp(exc, -0.75, 1.65) + uBias.y), win);
            }
        }

        vec2 pSub = textureLod(uPatternTex, fract(uv - uShiftLow), 0.0).rg;
        float baseJitter = clamp((c * pSub.x + s * pSub.y) * 0.75, -1.0, 1.0) * 130.0;
        float subLo = max(uLowLayer.x - 260.0 + baseJitter, 420.0);
        float subHi = max(uLowLayer.x - 40.0 + baseJitter, subLo + 220.0);
        float subCloud = 1.0 - sstep(subLo, subHi, yc);
        rh_tgt = mix(rh_tgt, min(rh_tgt, 0.82), subCloud);

        float qswLoc = qsatWater(clamp((th0 + th_p) * exner, 190.0, 330.0), pHpa);
        float qt_tgt = min(rh_tgt, 1.0) * qswLoc + max(rh_tgt - 1.0, 0.0) * qvs0;
        float qRate = mix(uDt / TAU_Q, 0.38, latSp);
        float dQt = (qt_tgt - (qv + qc + qi)) * qRate;
        if (dQt >= 0.0) {
            qv += dQt;
        } else {
            float dry = -dQt;
            float qCond = qc + qi;
            if (rh_tgt < 0.93 && qCond > 1e-6) {
                float cut = min(qCond, dry * 0.42);
                float fC = qc / qCond;
                qc = max(qc - cut * fC, 0.0);
                qi = max(qi - cut * (1.0 - fC), 0.0);
                dry -= cut;
            }
            qv = max(qv - dry, 0.0);
        }

        float wRel = mix(windW * (uDt / TAU_WIND), 0.45, latSp);
        vel.x += (U_tgt - vel.x) * wRel;
        vel.z += (W_tgt - vel.z) * wRel;
    } else if (uForcingEnable == 1 && latSp > 0.0) {
        // En modo LIBRE, solo la esponja lateral (borde externo) relaja el viento de entrada
        vel.x += (U_tgt - vel.x) * (0.35 * latSp);
        vel.z += (W_tgt - vel.z) * (0.35 * latSp);
    }

    // Fase 2.4: relajación térmica interior separada de la capa esponja
    float thRelax = max(1.0 - uDt * uThetaRelaxRate, 0.0);
    th_p = clamp(th_p * thRelax * (1.0 - topSp) * (1.0 - 0.35 * latSp), -THETA_P_CLAMP, THETA_P_CLAMP);

    // Fase 2.3: flotabilidad respecto al estado base explícito (theta0, qv0_base)
    float buoy = G_ACCEL * (th_p / max(th0, 200.0) + 0.608 * (qv - qv0_base) - qc - qi - qr);
    float wDamp = 1.0 + uDt * uWDampRate;
    vel.y = (vel.y + clamp(buoy, -BUOY_CLAMP, BUOY_CLAMP) * uDt) * (1.0 - topSp) * (1.0 - 0.45 * latSp) / wDamp;

    if (uForcingEnable == 1 && uOroBlendEnable == 1 && nearG) {
        ivec2 xl = ivec2(max(gid.x - 1, 0), gid.z), xr = ivec2(min(gid.x + 1, GRID.x - 1), gid.z);
        ivec2 zd = ivec2(gid.x, max(gid.z - 1, 0)), zu = ivec2(gid.x, min(gid.z + 1, GRID.z - 1));
        float dhdx = (terrainAtCell(xr, GRID.xz, uTerrainTex) - terrainAtCell(xl, GRID.xz, uTerrainTex)) / (float(xr.x - xl.x) * CELL.x);
        float dhdz = (terrainAtCell(zu, GRID.xz, uTerrainTex) - terrainAtCell(zd, GRID.xz, uTerrainTex)) / (float(zu.y - zd.y) * CELL.z);
        vel.y = mix(vel.y, uLift * clamp(vel.x * dhdx + vel.z * dhdz, -4.5, 4.5), 0.50);
    }
    if (gid.y == GRID.y - 1) vel.y = 0.0;

    imageStore(uVelOut, gid, vec4(clamp(vel.x, -UV_CLAMP, UV_CLAMP), clamp(vel.y, -W_CLAMP, W_CLAMP), clamp(vel.z, -UV_CLAMP, UV_CLAMP), 0.0));
    imageStore(uThermoOut, gid, vec4(th_p, max(qv, 0.0), max(qc, 0.0), max(qi, 0.0)));
    imageStore(uPrecipOut, gid, vec4(max(qr, 0.0), 0.0, 0.0, 0.0));
}
"""

CS_VORTICITY = CS_COMMON + """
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
"""

CS_VORT_DIV = CS_COMMON + """
uniform sampler3D uVelIn, uVortIn;
uniform sampler2D uTerrainTex, uEnvTex;
uniform float uVortEps, uDt;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(r32f,    binding = 1) writeonly uniform image3D uRhsOut;
float fwm(ivec3 c) { return texelFetch(uVortIn, clamp(c, ivec3(0), GRID - 1), 0).w; }
float rhoAtY(int j) {
    return texelFetch(uEnvTex, ivec2(clamp(j, 0, GRID.y - 1), 2), 0).z;
}
// Flujo másico conservativo en la cara entre g y nb (Fase 4.1 + 4.2 + 4.4):
// - Caras sólido-fluido y techo/suelo: flujo normal = 0 (consistente con Neumann en Poisson)
// - Caras laterales abiertas: flujo = rho0 * u_c (consistente con Dirichlet p' = 0)
float faceMassFlux(ivec3 g, ivec3 nb, int axis, vec3 velG, float rhoG) {
    if (nb.y < 0 || nb.y >= GRID.y) return 0.0;
    if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z) {
        return rhoG * velG[axis];
    }
    if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) return 0.0;
    vec3 velNb = texelFetch(uVelIn, nb, 0).xyz;
    float rhoNb = rhoAtY(nb.y);
    return 0.5 * (rhoG * velG[axis] + rhoNb * velNb[axis]);
}
void main() {
    ivec3 g = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(g, GRID))) return;
    if (!isFluidCell(g, GRID, CELL, uTerrainTex)) {
        imageStore(uVelOut, g, vec4(0.0)); imageStore(uRhsOut, g, vec4(0.0)); return;
    }
    vec3 vel = texelFetch(uVelIn, g, 0).xyz, w = texelFetch(uVortIn, g, 0).xyz;
    vec3 gr = vec3((fwm(g+ivec3(1,0,0))-fwm(g-ivec3(1,0,0)))/(2.0*CELL.x),
                   (fwm(g+ivec3(0,1,0))-fwm(g-ivec3(0,1,0)))/(2.0*CELL.y),
                   (fwm(g+ivec3(0,0,1))-fwm(g-ivec3(0,0,1)))/(2.0*CELL.z));
    if (uVortEps > 0.0) vel += (uDt * uVortEps * pow(CELL.x * CELL.y * CELL.z, 1.0 / 3.0)) * cross(gr / (length(gr) + 1e-10), w);
    if (g.y == GRID.y - 1) vel.y = 0.0;

    float rhoG = rhoAtY(g.y);
    float fxP = faceMassFlux(g, g + ivec3(1,0,0), 0, vel, rhoG);
    float fxM = faceMassFlux(g, g - ivec3(1,0,0), 0, vel, rhoG);
    float fyP = faceMassFlux(g, g + ivec3(0,1,0), 1, vel, rhoG);
    float fyM = faceMassFlux(g, g - ivec3(0,1,0), 1, vel, rhoG);
    float fzP = faceMassFlux(g, g + ivec3(0,0,1), 2, vel, rhoG);
    float fzM = faceMassFlux(g, g - ivec3(0,0,1), 2, vel, rhoG);

    float massDiv = (fxP - fxM) / CELL.x + (fyP - fyM) / CELL.y + (fzP - fzM) / CELL.z;
    imageStore(uVelOut, g, vec4(vel, 0.0));
    imageStore(uRhsOut, g, vec4(-massDiv, 0.0, 0.0, 0.0));
}
"""

CS_RBGS = CS_COMMON + """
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
"""

CS_MG_RESTRICT = CS_COMMON + """
uniform sampler3D uPresFine, uRhsFine;
uniform sampler2D uTerrainTex;
layout(r32f, binding = 0) writeonly uniform image3D uCoarseRhs;
layout(r32f, binding = 1) writeonly uniform image3D uCoarseErr;

float fineRes(ivec3 c) {
    if (!isFluidCell(c, GRID, CELL, uTerrainTex)) return 0.0;
    float wx = 1.0/(CELL.x*CELL.x), wy = 1.0/(CELL.y*CELL.y), wz = 1.0/(CELL.z*CELL.z);
    ivec3 offs[6] = ivec3[6](ivec3(1,0,0),ivec3(-1,0,0),ivec3(0,1,0),ivec3(0,-1,0),ivec3(0,0,1),ivec3(0,0,-1));
    float ws[6] = float[6](wx, wx, wy, wy, wz, wz);
    float diag = 0.0, sumN = 0.0;
    for (int i = 0; i < 6; ++i) {
        ivec3 nb = c + offs[i];
        if (nb.y < 0 || nb.y >= GRID.y) continue;
        if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z) { diag += ws[i]; continue; }
        if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) continue;
        diag += ws[i]; sumN += ws[i] * texelFetch(uPresFine, nb, 0).r;
    }
    return texelFetch(uRhsFine, c, 0).r - (diag * texelFetch(uPresFine, c, 0).r - sumN);
}
void main() {
    ivec3 cid = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(cid, ivec3(CNX, CNY, CNZ)))) return;
    float sumR = 0.0; int cnt = 0;
    for (int dz = 0; dz < 2; ++dz)
        for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
                ivec3 f = cid * 2 + ivec3(dx, dy, dz);
                if (isFluidCell(f, GRID, CELL, uTerrainTex)) { sumR += fineRes(f); cnt++; }
            }
    imageStore(uCoarseRhs, cid, vec4(cnt > 0 ? sumR / float(cnt) : 0.0, 0.0, 0.0, 0.0));
    imageStore(uCoarseErr, cid, vec4(0.0));
}
"""

CS_MG_PROLONG = CS_COMMON + """
uniform sampler3D uCoarseErr;
uniform sampler2D uTerrainTex;
layout(r32f, binding = 0) uniform image3D uPresFine;
void main() {
    ivec3 g = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(g, GRID)) || !isFluidCell(g, GRID, CELL, uTerrainTex)) return;
    float corr = textureLod(uCoarseErr, (vec3(g) + 0.5) / vec3(GRID), 0.0).r;
    imageStore(uPresFine, g, vec4(imageLoad(uPresFine, g).r + corr, 0.0, 0.0, 0.0));
}
"""

CS_MG_RESIDUAL = """
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
const ivec3 GRID = ivec3(NX, NY, NZ);
const vec3 DOMAIN = vec3(LX, LY, LZ);
const vec3 CELL = vec3(DX, DY, DZ);
uniform sampler3D uPresFine, uRhsFine;
uniform sampler2D uTerrainTex;
layout(rgba32f, binding = 0) writeonly uniform image2D uResOut;

vec2 cellToGISUV(ivec2 xz, ivec2 gridXZ) {
    vec2 wXZ = ((vec2(xz) + 0.5) / vec2(gridXZ) - 0.5) * DOMAIN.xz;
    return clamp(wXZ / TERRAIN_SPAN + 0.5, vec2(0.001), vec2(0.999));
}
bool isFluidCell(ivec3 c, ivec3 gDim, vec3 cDim, sampler2D terrainTex) {
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, gDim))) return false;
    return ((float(c.y) + 0.5) * cDim.y) >= textureLod(terrainTex, cellToGISUV(c.xz, gDim.xz), 0.0).r;
}
void main() {
    ivec2 tid = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(tid, ivec2(16)))) return;
    float wx = 1.0 / (CELL.x * CELL.x);
    float wy = 1.0 / (CELL.y * CELL.y);
    float wz = 1.0 / (CELL.z * CELL.z);
    ivec3 offs[6] = ivec3[6](ivec3(1,0,0), ivec3(-1,0,0), ivec3(0,1,0), ivec3(0,-1,0), ivec3(0,0,1), ivec3(0,0,-1));
    float ws[6] = float[6](wx, wx, wy, wy, wz, wz);

    float sumR2 = 0.0, sumB2 = 0.0, maxR = 0.0;
    int cnt = 0;
    for (int z = tid.y; z < GRID.z; z += 16) {
        for (int x = tid.x; x < GRID.x; x += 16) {
            for (int y = 0; y < GRID.y; ++y) {
                ivec3 c = ivec3(x, y, z);
                if (!isFluidCell(c, GRID, CELL, uTerrainTex)) continue;
                float diag = 0.0, sumN = 0.0;
                for (int i = 0; i < 6; ++i) {
                    ivec3 nb = c + offs[i];
                    if (nb.y < 0 || nb.y >= GRID.y) continue;
                    if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z) { diag += ws[i]; continue; }
                    if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) continue;
                    diag += ws[i];
                    sumN += ws[i] * texelFetch(uPresFine, nb, 0).r;
                }
                float b = texelFetch(uRhsFine, c, 0).r;
                float r = b - (diag * texelFetch(uPresFine, c, 0).r - sumN);
                sumR2 += r * r;
                sumB2 += b * b;
                maxR = max(maxR, abs(r));
                cnt++;
            }
        }
    }
    imageStore(uResOut, tid, vec4(sumR2, sumB2, maxR, float(cnt)));
}
"""

CS_PROJECT_PACK = CS_COMMON + """
uniform sampler3D uVelIn, uPresIn, uThermoIn, uPrecipIn;
uniform sampler2D uTerrainTex, uEnvTex;
layout(rgba32f, binding = 0) writeonly uniform image3D uVelOut;
layout(rgba16f, binding = 1) writeonly uniform image3D uCloudSnapOut;

// Gradiente de presión en cara consistente con Neumann en sólido/techo/suelo y Dirichlet p=0 en laterales
float faceGradP(ivec3 nb, float pC, float dx, float signDir) {
    if (nb.y < 0 || nb.y >= GRID.y) return 0.0;
    if (nb.x < 0 || nb.x >= GRID.x || nb.z < 0 || nb.z >= GRID.z) return signDir * (0.0 - pC) / dx;
    if (!isFluidCell(nb, GRID, CELL, uTerrainTex)) return 0.0;
    return signDir * (texelFetch(uPresIn, nb, 0).r - pC) / dx;
}
void main() {
    ivec3 g = ivec3(gl_GlobalInvocationID);
    if (any(greaterThanEqual(g, GRID))) return;
    bool fl = isFluidCell(g, GRID, CELL, uTerrainTex);
    vec4 th = texelFetch(uThermoIn, g, 0);
    float qr = texelFetch(uPrecipIn, g, 0).r;
    float qc_g = fl ? clamp(th.z * 1000.0, 0.0, 6.0) : 0.0;
    float qi_g = fl ? clamp(th.w * 1000.0, 0.0, 6.0) : 0.0;
    float qr_g = fl ? clamp(qr * 1000.0, 0.0, 6.0) : 0.0;
    if (g.y == 0 || g.y == GRID.y - 1) { qc_g = 0.0; qi_g = 0.0; }
    imageStore(uCloudSnapOut, g, vec4(qc_g, qi_g, qr_g, 0.0));
    if (!fl) { imageStore(uVelOut, g, vec4(0.0)); return; }

    float pC = texelFetch(uPresIn, g, 0).r;
    float invRho = 1.0 / max(texelFetch(uEnvTex, ivec2(g.y, 2), 0).z, 0.1);
    vec3 vel = texelFetch(uVelIn, g, 0).xyz;
    float gx = 0.5 * (faceGradP(g+ivec3(1,0,0), pC, CELL.x, 1.0) + faceGradP(g-ivec3(1,0,0), pC, CELL.x, -1.0));
    float gy = 0.5 * (faceGradP(g+ivec3(0,1,0), pC, CELL.y, 1.0) + faceGradP(g-ivec3(0,1,0), pC, CELL.y, -1.0));
    float gz = 0.5 * (faceGradP(g+ivec3(0,0,1), pC, CELL.z, 1.0) + faceGradP(g-ivec3(0,0,1), pC, CELL.z, -1.0));
    vel -= invRho * vec3(gx, gy, gz);
    if (g.y == GRID.y - 1) vel.y = 0.0;
    imageStore(uVelOut, g, vec4(vel, 0.0));
}
"""

CS_COLUMN_PROBE = """
layout(local_size_x = NY, local_size_y = 1, local_size_z = 1) in;
uniform sampler3D uVelIn, uThermoIn, uPrecipIn;
uniform sampler2D uEnvTex;
uniform ivec2 uProbeXZ;
layout(rgba32f, binding = 0) writeonly uniform image2D uProbeOut;

float qsatW(float tempK, float pHpa) {
    float tc = clamp(tempK - 273.15, -75.0, 55.0);
    float es = 6.1094 * exp((17.625 * tc) / (tc + 243.04));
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
    float gam = log(rh) + (17.625 * tc) / max(243.04 + tc, 15.0);
    float td = (243.04 * gam) / max(17.625 - gam, 0.5);
    imageStore(uProbeOut, ivec2(j, 0), vec4(tc, td, wS / 9.0, th.z * 1000.0));
    imageStore(uProbeOut, ivec2(j, 1), vec4(th.w * 1000.0, (qrS / 9.0) * 1000.0, rh * 100.0, env0.x));
}
"""

CS_COVER = """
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
"""


# =============================================================================
# 5. SHADERS DE RENDERIZADO (NUBES ESCULPIDAS + CIRROS + CIUDAD + LLUVIA FRÍA)
# =============================================================================

FULLSCREEN_VERT = """
out vec2 vUV;
void main() {
    vUV = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(vUV * 2.0 - 1.0, 0.0, 1.0);
}
"""

RENDER_COMMON = """
#define PI 3.14159265359
uniform vec3 uDomain, uCamPos, uSunDir, uLightDir, uDrift, uNightSky;
uniform mat3 uCamRot;
uniform vec2 uTan;
uniform float uBlend;
uniform int uDetail, uRenderMode;
uniform sampler2D uLutR, uLutM;
uniform sampler3D uCloudPrev, uCloudCurr, uNoise;

float ign(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
vec3 rayFromUV(vec2 uv) { return normalize(uCamRot * vec3((uv * 2.0 - 1.0) * uTan, -1.0)); }
float hgPhase(float mu, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * mu, 1e-4), 1.5));
}
vec3 skyRadiance(vec3 d) {
    float el = asin(clamp(d.y, -1.0, 1.0));
    float c = dot(d.xz, uSunDir.xz) / max(length(d.xz) * length(uSunDir.xz), 1e-5);
    vec2 uv = vec2(acos(clamp(c, -1.0, 1.0)) / PI, 0.5 + 0.5 * sign(el) * sqrt(abs(el) / (0.5 * PI)));
    float mu = dot(d, uSunDir), g = 0.76;
    float ray = (3.0 / (16.0 * PI)) * (1.0 + mu * mu);
    float mie = (3.0 / (8.0 * PI)) * (1.0 - g*g) * (1.0 + mu*mu) / ((2.0 + g*g) * pow(max(1.0 + g*g - 2.0*g*mu, 1e-4), 1.5));
    return textureLod(uLutR, uv, 0.0).rgb * ray + textureLod(uLutM, uv, 0.0).rgb * mie
         + uNightSky * (1.65 - clamp(d.y, 0.0, 1.0));
}
// Fase 7.1: Fuera del dominio fluido de 24 km x 24 km las nubes se desvanecen suavemente a 0
// en el margen exterior (sin reflexión especular/espejo).
vec3 sampleHyd(vec3 p) {
    if (p.y <= 0.0 || p.y >= uDomain.y) return vec3(0.0);
    vec2 rXZ = p.xz / uDomain.xz + 0.5;
    float edgeDist = max(abs(rXZ.x - 0.5), abs(rXZ.y - 0.5));
    if (edgeDist >= 0.5) return vec3(0.0);
    float latFade = 1.0 - smoothstep(0.45, 0.50, edgeDist);
    vec2 pad = 0.5 / vec2(float(NX), float(NZ));
    vec2 uvXZ = clamp(rXZ, pad, 1.0 - pad);
    vec3 uvw = vec3(uvXZ.x, p.y / uDomain.y, uvXZ.y);
    vec3 hyd = mix(textureLod(uCloudPrev, uvw, 0.0).rgb, textureLod(uCloudCurr, uvw, 0.0).rgb, uBlend);
    float topFade = 1.0 - smoothstep(uDomain.y - 450.0, uDomain.y - 30.0, p.y);
    return hyd * topFade * latFade;
}
// Fase 7.2: Separación explícita entre modo físico (uRenderMode == 1, extinción Mie pura sin
// esculpido ni piso 0.34 g/kg) y modo estético (uRenderMode == 0, factor 0.27 + Perlin-Worley).
vec2 cloudSigmas(vec3 p, bool fine) {
    vec3 hyd = sampleHyd(p);
    float ql = hyd.x, qi = hyd.y;
    if (ql + qi < 0.004) return vec2(0.0);
    if (uRenderMode == 1) {
        return vec2(ql * EXT_LIQ_PHYS, qi * EXT_ICE_PHYS);
    }
    if (fine && uDetail == 1) {
        vec3 pW = (p - uDrift) / NOISE_TILE;
        vec4 n = textureLod(uNoise, pW, 0.0);
        vec3 warp = (n.gbr - 0.5) * 0.16;
        vec4 n2 = textureLod(uNoise, pW * 2.65 + warp, 0.0);
        if (ql > 0.004) {
            float baseN = mix(n.r, n2.r, 0.36);
            float erodeN = mix(n.g, n2.a, 0.52);
            float s = clamp(ql / 0.34, 0.0, 1.0);
            float er = clamp(0.76 * (1.0 - baseN) + 0.40 * (1.0 - erodeN) - 0.16, 0.0, 0.90);
            float shaped = clamp((s - er) / max(1.0 - er, 0.07), 0.0, 1.0);
            ql = shaped * max(ql, 0.34) * (0.48 + 1.06 * baseN);
            float edge = 1.0 - smoothstep(0.14, 0.85, shaped);
            ql *= mix(1.0, 0.52 + 0.78 * n2.a, edge);
        }
        if (qi > 0.004) {
            float sI = clamp(qi / 0.24, 0.0, 1.0);
            float erI = clamp(0.58 * (1.0 - mix(n.b, n2.b, 0.35)), 0.0, 0.72);
            qi = clamp((sI - erI) / max(1.0 - erI, 0.12), 0.0, 1.0) * max(qi, 0.24);
        }
    }
    return vec2(ql * EXT_LIQ, qi * EXT_ICE);
}
"""

LUT_FRAG = """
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
"""

SKY_BG_FRAG = RENDER_COMMON + """
in vec2 vUV;
layout(location = 0) out vec4 oColor;
uniform sampler2D uGoesReg;
uniform vec3 uMoonDir, uSunDisk, uCirrusLight;
uniform vec2 uCirrusDrift, uUpperWindDir;
uniform float uCirrusCover, uCirrusThr, uCirrusAlt, uNight;
uniform int uUseGoes;

void main() {
    vec3 ro = uCamPos, rd = rayFromUV(vUV);
    vec3 col = skyRadiance(rd.y < 0.004 ? normalize(vec3(rd.x, 0.004, rd.z)) : rd);

    if (uNight > 0.02 && rd.y > 0.0) {
        vec3 g = rd * 260.0;
        float r = fract(sin(dot(floor(g), vec3(12.9898, 78.233, 37.719))) * 43758.5453);
        if (r > 0.9955)
            col += vec3(0.055, 0.062, 0.080) * uNight * (1.0 - smoothstep(0.04, 0.34, length(fract(g) - 0.5))) * smoothstep(0.0, 0.18, rd.y);
    }
    col += uSunDisk * smoothstep(0.999976, 0.999988, dot(rd, uSunDir));
    float mm = dot(rd, uMoonDir);
    if (mm > 0.999968) {
        vec3 off = (rd - uMoonDir * mm) / 0.0075;
        float r2 = dot(off, off);
        if (r2 < 1.0) {
            vec3 nM = off - uMoonDir * sqrt(1.0 - r2);
            col += vec3(0.55, 0.54, 0.50) * (0.015 + max(dot(nM, uSunDir), 0.0)) * (1.0 - smoothstep(0.84, 1.0, sqrt(r2)));
        }
    }

    // Manto alto de cirros/cirrostratos estirado por el viento real en 200-300 hPa
    if (rd.y > 0.012 && ro.y < uCirrusAlt) {
        float t = (uCirrusAlt - ro.y) / rd.y;
        vec2 xzRaw = ro.xz + rd.xz * t;
        vec2 xz = xzRaw - uCirrusDrift;
        vec2 wDir = uUpperWindDir;
        vec2 wPerp = vec2(-wDir.y, wDir.x);
        vec2 xzRot = vec2(dot(xz, wDir), dot(xz, wPerp));
        xzRot += 320.0 * (textureLod(uNoise, vec3(xzRot / 42000.0, 0.31), 0.0).bg - 0.5);

        float a = textureLod(uNoise, vec3(xzRot.x / 54000.0, xzRot.y / 22000.0, 0.21), 0.0).b;
        float b = textureLod(uNoise, vec3(xzRot.x / 19000.0, xzRot.y / 7200.0, 0.67), 0.0).b;
        float streak = textureLod(uNoise, vec3(xzRot.x / 26000.0, xzRot.y / 4200.0, 0.43), 0.0).b;

        float dens = 0.0, thick = 0.0;
        if (uUseGoes == 1) {
            vec2 regUV = clamp((xzRaw - uCirrusDrift * 0.20) / REG_SPAN + 0.5, vec2(0.002), vec2(0.998));
            vec2 gr = textureLod(uGoesReg, regUV, 0.0).rg;
            thick = gr.g;
            dens = clamp(gr.r * (0.74 + 0.30 * mix(a, streak, 0.45)), 0.0, 0.88);
        } else if (uCirrusCover > 0.01) {
            dens = smoothstep(uCirrusThr - 0.08, uCirrusThr + 0.32, mix(a, b, 0.38)) * (0.52 + 0.36 * streak);
        }

        dens *= smoothstep(0.015, 0.14, rd.y) * exp(-t / 115000.0);
        if (dens > 0.002) {
            float selfShade = 1.0 - 0.38 * thick;
            vec3 lit = uCirrusLight * selfShade * (0.28 * hgPhase(dot(rd, uLightDir), 0.62) + 0.032)
                     + skyRadiance(vec3(0.0, 1.0, 0.0)) * (0.50 - 0.14 * thick);
            col = mix(col, lit, dens);
        }
    }
    oColor = vec4(col, 85.0);
}
"""

TERRAIN_VERT = """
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
"""

TERRAIN_FRAG = RENDER_COMMON + """
in vec3 vWorldPos;
in vec2 vTerrUV;
layout(location = 0) out vec4 oColor;
uniform sampler2D uTerrain, uBiomes;
uniform vec3 uGroundLight;

float hash21(vec2 p) {
    p = fract(p * vec2(127.1, 311.7));
    p += dot(p, p + 34.53);
    return fract(p.x * p.y);
}
void main() {
    vec3 p = vWorldPos;
    vec3 rel = p - uCamPos;
    float t = length(rel);
    vec3 rd = rel / max(t, 1e-4);

    vec4 td = textureLod(uTerrain, vTerrUV, 0.0);
    vec4 bm = textureLod(uBiomes, vTerrUV, 0.0);
    float urban = td.g, river = clamp(td.b * 2.8, 0.0, 1.0);
    float forest = bm.r, paramo = bm.g, crop = bm.b, realAlb = bm.a;

    float eUV = max(1.0 / 512.0, (0.0025 * t) / TERRAIN_SPAN);
    float eM = eUV * TERRAIN_SPAN;
    float hL = textureLod(uTerrain, vTerrUV - vec2(eUV, 0.0), 0.0).r;
    float hR = textureLod(uTerrain, vTerrUV + vec2(eUV, 0.0), 0.0).r;
    float hD = textureLod(uTerrain, vTerrUV - vec2(0.0, eUV), 0.0).r;
    float hU = textureLod(uTerrain, vTerrUV + vec2(0.0, eUV), 0.0).r;
    vec3 N = normalize(vec3(hL - hR, 2.0 * eM, hD - hU));
    float slope = 1.0 - N.y;

    vec2 tex = textureLod(uNoise, vec3(p.xz / 1800.0, 0.37), 0.0).gb;
    float plots = textureLod(uNoise, vec3(p.xz / 520.0, 0.71), 0.0).g;

    vec3 albedo = mix(vec3(0.075, 0.115, 0.040), vec3(0.028, 0.068, 0.026), clamp(forest, 0.0, 1.0));
    albedo = mix(albedo, vec3(0.132, 0.122, 0.058), clamp(crop * 0.85, 0.0, 1.0));
    albedo = mix(albedo, vec3(0.118, 0.102, 0.052), clamp(paramo, 0.0, 1.0));
    albedo = mix(albedo, vec3(0.092, 0.086, 0.080), smoothstep(0.22, 0.48, slope));
    albedo *= (0.72 + 0.56 * tex.x) * (0.82 + 0.36 * plots) * clamp(realAlb / 0.17, 0.72, 1.32);

    vec2 pCity = p.xz;
    if (urban > 0.01) {
        float zone = smoothstep(0.35, 0.65, tex.x);
        vec2 warpU = (tex - 0.5) * 95.0;
        vec2 p1 = mat2(0.92, -0.39, 0.39, 0.92) * (p.xz + warpU);
        vec2 p2 = mat2(0.64,  0.77, -0.77, 0.64) * (p.xz - warpU * 0.7);
        pCity = mix(p1, p2, zone);

        vec2 blkUV = pCity / vec2(96.0, 74.0) + vec2(plots - 0.5, tex.y - 0.5) * 0.35;
        vec2 blkId = floor(blkUV);
        float hBlk = hash21(blkId);
        float hRoof = hash21(blkId + vec2(19.3, 47.1));
        float stX = smoothstep(0.045, 0.13, abs(fract(blkUV.x) - 0.5));
        float stZ = smoothstep(0.045, 0.13, abs(fract(blkUV.y) - 0.5));
        float aveX = smoothstep(0.035, 0.085, abs(fract(pCity.x / 420.0) - 0.5));
        float aveY = smoothstep(0.035, 0.085, abs(fract(pCity.y / 360.0) - 0.5));
        float isBlock = stX * stZ * aveX * aveY;

        vec3 streetCol = vec3(0.072, 0.074, 0.078) * (0.88 + 0.24 * plots);
        vec3 roofCol = mix(vec3(0.145, 0.135, 0.125), vec3(0.225, 0.118, 0.075), smoothstep(0.25, 0.80, hRoof));
        roofCol *= (0.84 + 0.32 * tex.y);
        vec3 parkCol = vec3(0.048, 0.088, 0.036) * (0.85 + 0.30 * plots);
        float isPark = smoothstep(0.84, 0.94, hBlk) * smoothstep(0.35, 0.70, plots);
        vec3 nearCity = mix(streetCol, mix(roofCol, parkCol, isPark), isBlock);

        vec3 farCity = mix(vec3(0.125, 0.102, 0.086), vec3(0.155, 0.122, 0.098), tex.y) * (0.86 + 0.28 * plots);
        vec3 cityAlb = mix(nearCity, farCity, smoothstep(1400.0, 6500.0, t));
        albedo = mix(albedo, cityAlb, clamp(urban * 1.15, 0.0, 0.94));
    }
    if (river > 0.01) albedo = mix(albedo, vec3(0.018, 0.044, 0.064), river);

    float od = 0.0;
    if (uLightDir.y > 0.02) {
        float invS = 1.0 / max(uLightDir.y, 0.18), slab = uDomain.y / 10.0;
        for (int i = 0; i < 10; ++i) {
            float yS = (float(i) + 0.5) * slab;
            if (yS > p.y) {
                vec2 sg = cloudSigmas(p + uLightDir * ((yS - p.y) * invS), false);
                od += (sg.x + sg.y) * slab;
            }
        }
        od *= min(invS, 4.0);
    }
    float shadow = 0.14 + 0.86 * exp(-0.55 * od);
    vec3 direct = uGroundLight * max(dot(N, uLightDir), 0.0) * shadow / PI;
    vec3 col = albedo * (direct + skyRadiance(vec3(0.0, 1.0, 0.0)) * (0.75 + 0.55 * N.y));

    if (river > 0.02) {
        vec3 refl = reflect(rd, normalize(mix(N, vec3(0.0, 1.0, 0.0), 0.72)));
        col += skyRadiance(refl) * river * (0.20 + 0.55 * pow(1.0 - max(dot(-rd, N), 0.0), 4.0));
        col += uGroundLight * pow(max(dot(N, normalize(uLightDir - rd)), 0.0), 96.0) * shadow * river * 0.35;
    }

    // Alumbrado urbano orgánico: se enciende recién en el crepúsculo civil, sin cuadrícula rígida
    float duskL = 1.0 - smoothstep(-0.075, 0.015, uSunDir.y);
    if (duskL > 0.005 && urban > 0.02) {

        float blkMask = smoothstep(0.25, 0.75, hash21(floor(pCity / 420.0)));
        float aveX = 1.0 - smoothstep(0.0, 0.055, abs(fract(pCity.x / 420.0) - 0.5));
        float aveY = 1.0 - smoothstep(0.0, 0.055, abs(fract(pCity.y / 360.0) - 0.5));
        float aves = max(aveX, aveY) * blkMask;

        vec2 gId = floor(pCity / 48.0);
        float rnd = hash21(gId);
        vec2 jitter = (vec2(hash21(gId + 13.7), hash21(gId + 41.3)) - 0.5) * 0.55;
        float dLamp = length(fract(pCity / 48.0) - 0.5 - jitter);
        float dotL = step(0.48, rnd) * (1.0 - smoothstep(0.06, 0.28, dLamp)) * (0.45 + 0.55 * hash21(gId + 7.1));

        float nearD = 1.0 - smoothstep(3200.0, 12500.0, t);
        float glowFar = 0.22 + 0.26 * tex.y + 0.14 * plots;
        float lum = mix(glowFar, 0.10 + 0.24 * aves + 0.78 * dotL, nearD);
        vec3 lCol = mix(vec3(1.00, 0.52, 0.16), vec3(1.00, 0.86, 0.66), step(0.72, rnd) * nearD);
        col += lCol * (0.046 * lum * pow(urban, 1.2) * duskL);
    }

    vec3 haze = skyRadiance(normalize(vec3(rd.x, max(rd.y, 0.025), rd.z)));
    float edgeFade = smoothstep(0.44 * TERRAIN_SPAN, 0.498 * TERRAIN_SPAN, max(abs(p.x), abs(p.z)));
    float fog = max(1.0 - exp(-t / 52000.0), edgeFade);
    oColor = vec4(mix(col, haze, clamp(fog, 0.0, 1.0)), t / 1000.0);
}
"""

CLOUD_FRAG = RENDER_COMMON + """
in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(location = 1) out float oDist;

uniform sampler2D uScene;
uniform vec3 uSunLow, uSunHigh;
uniform float uTime, uNight;
uniform int uTemporal;
uniform ivec2 uBayerOff;
uniform vec2 uFullSize;

float stepSize(float t) {
    float nearBase = mix(26.0, STEP_M, smoothstep(600.0, 2600.0, t));
    return nearBase * (1.0 + t / 5200.0);
}
float rainSigma(vec3 p, float ds) {
    float qr = sampleHyd(p).z;
    if (qr < 0.008) return 0.0;
    float s1 = textureLod(uNoise, vec3(p.x / 520.0, (p.y + 460.0 * uTime) / 4800.0, p.z / 520.0), 0.0).a;
    float hiW = 0.45 * (1.0 - smoothstep(45.0, 140.0, ds));
    float streak = s1;
    if (hiW > 0.01) {
        float s2 = textureLod(uNoise, vec3(p.x / 210.0, (p.y + 620.0 * uTime) / 2600.0, p.z / 210.0), 0.0).g;
        streak = mix(s1, s2, hiW);
    }
    float onset = smoothstep(0.008, 0.065, qr);
    return qr * EXT_RAIN * onset * smoothstep(0.20, 0.80, streak);
}
float lightOD(vec3 p) {
    float od = 0.0, ds = 58.0;
    for (int i = 0; i < LIGHT_STEPS; ++i) {
        vec2 sg = cloudSigmas(p + uLightDir * (0.5 * ds), i < 3);
        od += (sg.x + sg.y) * ds;
        p += uLightDir * ds;
        ds *= 1.65;
    }
    return od;
}
vec3 evalGodRays(vec3 ro, vec3 rd, float maxT, float jitter, float mu) {
    if (uSunDir.y < -0.02 || maxT < 250.0) return vec3(0.0);
    float lim = min(maxT, 16000.0), ds = lim / 10.0, t = jitter * ds;
    float phaseMie = hgPhase(mu, 0.72) * 0.45 + 0.04;
    vec3 shafts = vec3(0.0);
    for (int i = 0; i < 10; ++i) {
        vec3 p = ro + rd * t;
        if (p.y > 0.0 && p.y < uDomain.y * 0.65) {
            float shOD = 0.0;
            for (int k = 1; k <= 3; ++k) {
                vec2 sg = cloudSigmas(p + uLightDir * (float(k) * 520.0), false);
                shOD += (sg.x + sg.y) * 520.0;
            }
            shafts += exp(-shOD * 1.15) * exp(-p.y / 2200.0) * ds;
        }
        t += ds;
    }
    float sunF = smoothstep(-0.02, 0.16, uSunDir.y) * (1.0 - 0.55 * smoothstep(0.35, 0.75, uSunDir.y));
    return uSunLow * shafts * (phaseMie * 1.35e-5 * sunF);
}

void main() {
    oColor = vec4(0.0);
    oDist = 0.0;

    ivec2 fullPx = (uTemporal == 1) ? (ivec2(gl_FragCoord.xy) * 2 + uBayerOff) : ivec2(vUV * uFullSize);
    vec2 rayUV = (uTemporal == 1) ? ((vec2(fullPx) + 0.5) / uFullSize) : vUV;

    vec3 ro = uCamPos, rd = rayFromUV(rayUV);
    float dy = abs(rd.y) < 1e-4 ? 1e-4 : rd.y;
    float ta = -ro.y / dy, tb = (uDomain.y - ro.y) / dy;
    float tMin = max(min(ta, tb), 0.0), tMax = min(max(ta, tb), FAR_M);

    ivec2 sceneCoord = clamp(fullPx, ivec2(0), textureSize(uScene, 0) - 1);
    float terrDistM = 1000.0 * texelFetch(uScene, sceneCoord, 0).a;
    tMax = min(tMax, terrDistM);
    if (tMax <= tMin) return;

    float mu = dot(rd, uLightDir);
    vec3 zen = skyRadiance(vec3(0.0, 1.0, 0.0));
    vec3 hor = skyRadiance(normalize(vec3(rd.x, 0.055, rd.z)));
    vec3 ambTop = 1.32 * zen + 0.45 * hor;
    vec3 ambBot = 0.28 * zen + 0.18 * hor;
    vec3 phase = vec3(
        mix(hgPhase(mu, -0.15), hgPhase(mu, 0.80), 0.54),
        mix(hgPhase(mu, -0.08), hgPhase(mu, 0.48), 0.52),
        mix(hgPhase(mu,  0.00), hgPhase(mu, 0.28), 0.50)
    );

    float jit = ign(vec2(fullPx) + fract(uTime * 13.7) * 17.0);
    float tStart = tMin + jit * min(stepSize(tMin), max(tMax - tMin, 1.0));
    float t = tStart, T = 1.0, od = 0.0, wsum = 0.0, dsum = 0.0;
    vec3 L = vec3(0.0);
    bool fine = false;
    int empty = 0;

    for (int i = 0; i < MAX_STEPS; ++i) {
        if (t >= tMax || T < 0.01) break;
        float ds = stepSize(t);
        vec3 p = ro + rd * t;
        if (!fine) {
            vec2 sg0 = cloudSigmas(p, false);
            if (t + ds * COARSE >= tMax || sg0.x + sg0.y > 0.0 || rainSigma(p, ds * COARSE) > 0.0) {
                fine = true; empty = 0; t = max(t - ds * (COARSE - 1.0), tStart);
            } else {
                t += ds * COARSE;
            }
            continue;
        }
        float fade = 1.0 - smoothstep(0.65 * FAR_M, FAR_M, t);
        vec2 sg = cloudSigmas(p, true) * fade;
        float cSig = sg.x + sg.y;
        float rSig = rainSigma(p, ds) * fade * exp(-cSig * 220.0);
        float sigma = cSig + rSig;
        if (sigma > 1e-6) {
            empty = 0;
            float hNorm = clamp(p.y / uDomain.y, 0.0, 1.0);
            vec3 sunCol = mix(uSunLow, uSunHigh, smoothstep(0.12, 0.78, hNorm));
            float cityFactor = uNight * exp(-dot(p.xz, p.xz) / 2.2e7) * (1.0 - smoothstep(0.05, 0.42, hNorm));

            // Lluvia translúcida fría con rebote urbano nocturno y dispersión ambiental
            vec3 rainCol = vec3(0.0);
            if (rSig > 1e-6) {
                float rOD = (T > 0.05) ? lightOD(p) : od;
                float rainShade = 0.24 + 0.76 * exp(-rOD * 0.85);
                float backlit = hgPhase(mu, 0.68) * 0.24;
                vec3 skyAmb = 0.45 * zen + 0.35 * hor;
                float skyLum = dot(skyAmb, vec3(0.299, 0.587, 0.114));
                vec3 coolBase = vec3(0.22, 0.34, 0.50) * mix(vec3(max(skyLum, 0.005)), skyAmb, 0.20);
                float sunLum = dot(sunCol, vec3(0.299, 0.587, 0.114));
                vec3 silverRim = vec3(0.42, 0.56, 0.72) * sunLum * backlit * exp(-rOD * 1.0);
                vec3 rainCityBounce = vec3(0.0055, 0.0046, 0.0042) * cityFactor;
                vec3 nightAmb = uNightSky * vec3(0.42, 0.52, 0.72) * uNight;
                rainCol = coolBase * rainShade + silverRim + rainCityBounce + nightAmb;
            }

            vec3 src = rainCol;
            if (cSig > 1e-6) {
                if (T > 0.05) od = lightOD(p);
                float iceFrac = sg.y / cSig;
                float ms = phase.x * exp(-od) + 0.50 * phase.y * exp(-0.40 * od) + 0.25 * phase.z * exp(-0.14 * od);
                float powder = 1.0 - exp(-cSig * 240.0);
                ms *= mix(1.0, powder, (1.0 - 0.55 * iceFrac) * 0.68 * (1.0 - smoothstep(-0.2, 0.72, mu)));
                vec3 iceTint = mix(vec3(1.0), vec3(0.95, 0.98, 1.05), iceFrac);
                vec3 cityBounce = vec3(0.012, 0.0068, 0.0030) * cityFactor;
                float coreDense = 1.0 - exp(-cSig * 165.0);
                float ambOcc = mix(1.0, (0.36 + 0.64 * exp(-od * 0.30)) * (1.0 - 0.34 * coreDense), uNight);
                vec3 nAmbBot = ambBot * mix(1.0, 0.58, uNight);
                vec3 nAmbTop = ambTop * mix(1.0, 1.15, uNight);
                float vGrad = smoothstep(0.08, mix(0.48, 0.82, uNight), hNorm);
                vec3 amb = mix(nAmbBot, nAmbTop, vGrad) * ambOcc + cityBounce * (0.65 + 0.35 * (1.0 - coreDense));
                vec3 lit = (sunCol * ms + amb) * iceTint;
                src = mix(rainCol, lit, cSig / sigma);
            }
            float tr = exp(-min(sigma * ds, 1.6));
            float w = T * (1.0 - tr);
            L += w * src; dsum += w * t; wsum += w; T *= tr;
        } else if (++empty > 5) {
            fine = false;
        }
        t += ds;
    }

    float firstDist = (wsum > 0.0) ? (dsum / wsum) : tMax;
    if (wsum > 0.0) {
        L = mix(L, hor * (1.0 - T), 1.0 - exp(-max(firstDist - 3500.0, 0.0) / 34000.0));
        oDist = firstDist / 1000.0;
    }
    L += evalGodRays(ro, rd, min(firstDist, terrDistM), jit, mu);
    oColor = vec4(L, clamp((1.0 - T) / 0.99, 0.0, 1.0));
}
"""

TEMPORAL_RESOLVE_FRAG = RENDER_COMMON + """
in vec2 vUV;
layout(location = 0) out vec4 oColor;
layout(location = 1) out float oDist;

uniform sampler2D uQuarterCol, uQuarterDist, uHistCol, uHistDist;
uniform mat4 uPrevViewProj;
uniform ivec2 uBayerOff;
uniform vec2 uFullSize;
uniform int uHistValid;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 qSize = textureSize(uQuarterCol, 0);
    ivec2 qCoord = clamp(px >> 1, ivec2(0), qSize - 1);

    vec4 freshCol = texelFetch(uQuarterCol, qCoord, 0);
    float freshDist = texelFetch(uQuarterDist, qCoord, 0).r;

    vec4 cMin = freshCol, cMax = freshCol;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            vec4 nb = texelFetch(uQuarterCol, clamp(qCoord + ivec2(dx, dy), ivec2(0), qSize - 1), 0);
            cMin = min(cMin, nb); cMax = max(cMax, nb);
        }

    bool isUpdated = ((px.x & 1) == uBayerOff.x) && ((px.y & 1) == uBayerOff.y);
    if (uHistValid == 0) {
        oColor = texture(uQuarterCol, vUV); oDist = texture(uQuarterDist, vUV).r; return;
    }

    vec3 rd = rayFromUV((vec2(px) + 0.5) / uFullSize);
    float dM = (freshDist > 0.05) ? (freshDist * 1000.0) : 14000.0;
    vec4 prevClip = uPrevViewProj * vec4(uCamPos + rd * dM, 1.0);
    vec2 prevUV = (prevClip.xy / max(prevClip.w, 1e-4)) * 0.5 + 0.5;
    bool inBounds = (prevClip.w > 0.0) && all(greaterThanEqual(prevUV, vec2(0.002))) && all(lessThanEqual(prevUV, vec2(0.998)));
    if (!inBounds) {
        oColor = isUpdated ? freshCol : texture(uQuarterCol, vUV);
        oDist = isUpdated ? freshDist : texture(uQuarterDist, vUV).r;
        return;
    }

    float hDist = texture(uHistDist, prevUV).r;
    bool depthOk = (freshDist < 0.05 && hDist < 0.05) || (abs(hDist - freshDist) < 0.18 * max(freshDist, 1.0) + 0.6);
    if (!depthOk) {
        oColor = isUpdated ? freshCol : texture(uQuarterCol, vUV);
        oDist = isUpdated ? freshDist : texture(uQuarterDist, vUV).r;
        return;
    }

    vec4 hCol = clamp(texture(uHistCol, prevUV), cMin, cMax);
    // Fase 7.5: Peso de mezcla adaptativo al desplazamiento en pantalla para reducir estelas/ghosting al mover cámara
    float motion = clamp(length(prevUV - vUV) * 18.0, 0.0, 1.0);
    float alphaDelta = clamp(abs(hCol.a - freshCol.a) * 2.5, 0.0, 1.0);
    float wFresh = mix(0.80, 0.94, max(motion, alphaDelta));
    float wReproj = mix(0.16, 0.65, max(motion, alphaDelta));
    if (isUpdated) {
        oColor = mix(hCol, freshCol, wFresh); oDist = mix(hDist, freshDist, wFresh);
    } else {
        oColor = mix(hCol, texture(uQuarterCol, vUV), wReproj); oDist = mix(hDist, texture(uQuarterDist, vUV).r, wReproj);
    }
}
"""

COMPOSITE_FRAG = """
in vec2 vUV;
out vec4 oColor;
uniform sampler2D uScene, uClouds, uCloudDist, uHudTex;
uniform float uExposure;
uniform int uShowHud, uTemporal;
uniform vec2 uFullSize;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec4 scene = texelFetch(uScene, px, 0);

    vec2 stepUV = (uTemporal == 1) ? (0.25 / uFullSize) : (0.5 / vec2(textureSize(uClouds, 0)));
    vec4 cloud = vec4(0.0);
    float wSum = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec2 uv = clamp(vUV + stepUV * (vec2(i & 1, i >> 1) * 2.0 - 1.0), vec2(0.001), vec2(0.999));
        if (scene.a < 70.0 && texture(uCloudDist, uv).r > 1.15 * scene.a + 0.35) continue;
        cloud += texture(uClouds, uv);
        wSum += 1.0;
    }
    cloud /= max(wSum, 1.0);

    vec3 c = (scene.rgb * (1.0 - cloud.a) + cloud.rgb) * uExposure;
    c = clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
    c = pow(c, vec3(1.0 / 2.2));
    float dit = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    c += (dit - 0.5) / 255.0;

    if (uShowHud == 1) {
        vec2 org = vec2(uFullSize.x - float(HUD_W) - 14.0, 14.0);
        vec2 rel = (gl_FragCoord.xy - org) / vec2(float(HUD_W), float(HUD_H));
        if (all(greaterThanEqual(rel, vec2(0.0))) && all(lessThanEqual(rel, vec2(1.0)))) {
            vec4 hud = texture(uHudTex, rel);
            c = mix(c, hud.rgb, hud.a);
        }
    }
    oColor = vec4(c, 1.0);
}
"""


# =============================================================================
# 6. PANEL DIAGNÓSTICO (CIELÓMETRO SINTÉTICO + PERFIL NWP OPEN-METEO VS GPU)
# =============================================================================

class ObservatoryHUD:
    def __init__(self, ctx: moderngl.Context):
        self.surf = pygame.Surface((HUD_W, HUD_H), pygame.SRCALPHA)
        self.font_s = pygame.font.SysFont("consolas,dejavusansmono,monospace", 11)
        self.font_b = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12, bold=True)
        self.history: deque[np.ndarray] = deque(maxlen=108)
        self.tex = ctx.texture((HUD_W, HUD_H), 4)
        self.tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.cbh_m: float | None = None

    # Fase 7.3: Ecuación lidar elástica de retrodispersión atenuada (Platt 1973; O'Connor et al. 2004):
    #   beta_att(z) = beta(z) * exp(-2 * eta * integral_0^z sigma(z') dz')   [m^-1 sr^-1]
    # con razones lidar S_k = sigma_k / beta_k [sr]:
    #   S_c = 18.8 sr (nubes líquidas, rango 18-20 sr a 905-1064 nm),
    #   S_i = 25.0 sr (cristales de hielo, rango 20-35 sr),
    #   S_r = 12.0 sr (lluvia), eta = 0.70 (factor de dispersión múltiple en FOV de cielómetro).
    LIDAR_S_LIQ_SR = 18.8
    LIDAR_S_ICE_SR = 25.0
    LIDAR_S_RAIN_SR = 12.0
    LIDAR_ETA_MS = 0.70
    LIDAR_LOG10_MIN = -6.0   # log10(m^-1 sr^-1) piso de detección
    LIDAR_LOG10_MAX = -2.5   # log10(m^-1 sr^-1) techo de saturación

    def _attenuated_backscatter_phys(self, qc: np.ndarray, qi: np.ndarray, qr: np.ndarray,
                                     dy_m: float = DY) -> np.ndarray:
        """Calcula beta_att(z) [m^-1 sr^-1] mediante la ecuación lidar elástica documentada."""
        qc_p = np.maximum(np.asarray(qc, dtype=np.float64), 0.0)
        qi_p = np.maximum(np.asarray(qi, dtype=np.float64), 0.0)
        qr_p = np.maximum(np.asarray(qr, dtype=np.float64), 0.0)
        sig_c = qc_p * EXT_LIQ_PHYS
        sig_i = qi_p * EXT_ICE_PHYS
        sig_r = qr_p * EXT_RAIN
        sigma = sig_c + sig_i + sig_r
        beta = (sig_c / self.LIDAR_S_LIQ_SR) + (sig_i / self.LIDAR_S_ICE_SR) + (sig_r / self.LIDAR_S_RAIN_SR)
        tau_cum = np.cumsum(sigma * float(dy_m))
        return (beta * np.exp(-2.0 * self.LIDAR_ETA_MS * np.minimum(tau_cum, 12.0))).astype(np.float64)

    def _attenuated_backscatter(self, qc: np.ndarray, qi: np.ndarray, qr: np.ndarray,
                                dy_m: float = DY) -> np.ndarray:
        """Mapea log10(beta_att) en [-6.0, -2.5] m^-1 sr^-1 al rango normalizado [0, 1] del panel."""
        att = self._attenuated_backscatter_phys(qc, qi, qr, dy_m=dy_m)
        with np.errstate(divide="ignore"):
            log_att = np.where(att > 10.0 ** self.LIDAR_LOG10_MIN, np.log10(np.maximum(att, 1e-12)), self.LIDAR_LOG10_MIN)
        norm = (log_att - self.LIDAR_LOG10_MIN) / (self.LIDAR_LOG10_MAX - self.LIDAR_LOG10_MIN)
        return np.clip(norm, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _cmap_lidar(v: float) -> tuple[int, int, int]:
        if v < 0.04:
            return (12, 18, 30)
        if v < 0.35:
            t = (v - 0.04) / 0.31
            return (int(12 + 25 * t), int(35 + 145 * t), int(75 + 145 * t))
        if v < 0.72:
            t = (v - 0.35) / 0.37
            return (int(37 + 210 * t), int(180 + 60 * t), int(220 - 150 * t))
        t = (v - 0.72) / 0.28
        return (255, int(240 + 15 * t), int(70 + 185 * t))

    def update(self, probe_2xny: np.ndarray, atmos: AtmosDataset, sim_cov: tuple[float, float],
               probe_label: str = "CENTRO", refreshing: bool = False,
               sim_mode: str = "assimilation", sim_time_s: float = 0.0,
               time_scale: float = DEFAULT_TIME_SCALE) -> None:
        tc, td, w_ms, qc = probe_2xny[0, :, 0], probe_2xny[0, :, 1], probe_2xny[0, :, 2], probe_2xny[0, :, 3]
        qi, qr = probe_2xny[1, :, 0], probe_2xny[1, :, 1]
        n_y = len(tc)
        dy_local = LY / float(n_y)

        self.history.append(self._attenuated_backscatter(qc, qi, qr, dy_m=dy_local))
        cloudy = np.where((qc + qi) > 0.06)[0]
        self.cbh_m = float((cloudy[0] + 0.5) * dy_local) if len(cloudy) > 0 else None

        s = self.surf
        s.fill((10, 15, 24, 214))
        pygame.draw.rect(s, (75, 110, 150, 230), (0, 0, HUD_W, HUD_H), 1)

        mode_lbl = SIM_MODE_LABELS.get(sim_mode, sim_mode.upper())
        tag = "ACTUALIZANDO..." if refreshing else f"{mode_lbl} | {time_scale:.0f}x (+{sim_time_s/60.0:.1f}m)"
        hdr = f"CUENCA 3D [{probe_label}] | {tag}"
        self.last_header = hdr
        s.blit(self.font_b.render(hdr[:68], True, (215, 235, 255)), (8, 5))
        cbh_txt = f"{self.cbh_m:.0f}m" if self.cbh_m is not None else "Desp."
        goes_txt = f"SAT:{atmos.cirrus_alt_m/1000:.1f}km" if sim_mode == "assimilation" else "SAT:OFF"
        man_txt = " [MANUAL]" if sim_mode == "artistic" else ""
        sub = (f"MOD CBH:{cbh_txt} | OM LCL:{atmos.lcl_m:.0f}m 0°C:{atmos.freeze_m:.0f}m | "
               f"{goes_txt}{man_txt}")
        self.last_subheader = sub
        s.blit(self.font_s.render(sub[:70], True, (150, 210, 230)), (8, 22))

        lx, ly, lw, lh = 34, 43, 216, 204
        pygame.draw.rect(s, (12, 18, 30, 255), (lx, ly, lw, lh))
        col_w, row_h = max(1, lw // 108), lh / float(n_y)
        for idx, col_arr in enumerate(self.history):
            x0 = lx + idx * col_w
            for j in range(min(n_y, len(col_arr))):
                v = float(col_arr[j])
                if v > 0.04:
                    y0 = int(ly + lh - (j + 1) * row_h)
                    pygame.draw.rect(s, self._cmap_lidar(v), (x0, y0, col_w, max(1, int(row_h) + 1)))

        y_frz = int(ly + lh - (atmos.freeze_m / LY) * lh)
        if ly <= y_frz <= ly + lh:
            for xx in range(lx, lx + lw, 8):
                pygame.draw.line(s, (100, 215, 255), (xx, y_frz), (min(xx + 4, lx + lw), y_frz), 1)
        pygame.draw.rect(s, (90, 125, 160), (lx, ly, lw, lh), 1)
        prov_short = "Asim" if sim_mode == "assimilation" else ("Man" if sim_mode == "artistic" else "Libre")
        ceil_cap = f"Cielóm. sintético (lidar) | t_sim +{sim_time_s/60.0:.1f}m ({prov_short})"
        self.last_ceilometer_caption = ceil_cap
        s.blit(self.font_s.render(ceil_cap[:39], True, (185, 205, 225)), (lx, ly + lh + 5))
        s.blit(self.font_s.render("z(km)", True, (140, 165, 190)), (2, ly - 1))
        for km in (0, 2, 4, 6):
            yy = int(ly + lh - (km * 1000.0 / LY) * lh)
            s.blit(self.font_s.render(f"{km}k", True, (140, 165, 190)), (8, yy - 6))
        s.blit(self.font_s.render(f"B/M:{100*sim_cov[0]:.0f}/{100*sim_cov[1]:.0f}%", True, (150, 185, 210)), (lx + 4, ly + 3))

        rx, ry, rw, rh_px = 266, 43, 208, 204
        pygame.draw.rect(s, (14, 20, 32, 255), (rx, ry, rw, rh_px))
        t_min, t_max = -32.0, 24.0
        tx_fn = lambda tv: int(rx + np.clip((tv - t_min) / (t_max - t_min), 0.0, 1.0) * rw)
        ty_z = lambda zm: int(ry + rh_px - np.clip(zm / LY, 0.0, 1.0) * rh_px)
        ty_j = lambda j: int(ry + rh_px - ((j + 0.5) / n_y) * rh_px)

        for t_ref, col_g in ((-20, (42, 56, 76)), (0, (70, 145, 195)), (15, (42, 56, 76))):
            pygame.draw.line(s, col_g, (tx_fn(t_ref), ry), (tx_fn(t_ref), ry + rh_px), 1)

        obs_m = atmos.z_agl <= LY * 1.05
        if obs_m.sum() >= 2:
            pygame.draw.lines(s, (120, 55, 55), False, [(tx_fn(float(t)), ty_z(float(z))) for z, t in zip(atmos.z_agl[obs_m], atmos.t_c[obs_m])], 1)
            pygame.draw.lines(s, (45, 110, 70), False, [(tx_fn(float(t)), ty_z(float(z))) for z, t in zip(atmos.z_agl[obs_m], atmos.td_c[obs_m])], 1)

        for j in range(n_y):
            yy = ty_j(j)
            ql_px = int(min(qc[j] * 48.0, 48.0))
            qi_px = int(min(qi[j] * 48.0, 48.0))
            qr_px = int(min(qr[j] * 55.0, 44.0))
            if ql_px > 0:
                pygame.draw.line(s, (70, 150, 245), (rx + 1, yy), (rx + 1 + ql_px, yy), 2)
            if qi_px > 0:
                pygame.draw.line(s, (185, 235, 255), (rx + 1 + ql_px, yy), (rx + 1 + ql_px + qi_px, yy), 2)
            if qr_px > 0:
                pygame.draw.line(s, (55, 215, 210), (rx + 1, yy + 1), (rx + 1 + qr_px, yy + 1), 1)
            if abs(w_ms[j]) > 0.12:
                w_px = int(np.clip(w_ms[j] * 14.0, -24.0, 24.0))
                w_col = (245, 185, 70) if w_px > 0 else (175, 110, 235)
                pygame.draw.line(s, w_col, (rx + rw - 26, yy), (rx + rw - 26 + w_px, yy), 2)

        pygame.draw.lines(s, (245, 95, 85), False, [(tx_fn(float(tc[j])), ty_j(j)) for j in range(n_y)], 2)
        pygame.draw.lines(s, (85, 225, 130), False, [(tx_fn(float(td[j])), ty_j(j)) for j in range(n_y)], 2)
        pygame.draw.rect(s, (90, 125, 160), (rx, ry, rw, rh_px), 1)
        for t_lbl in (-20, 0, 15):
            s.blit(self.font_s.render(f"{t_lbl}°", True, (135, 165, 190)), (tx_fn(t_lbl) - 8, ry + rh_px - 13))
        prof_cap = "GPU vs Entrada NWP (no valid.) T/Td°C"
        self.last_profile_caption = prof_cap
        s.blit(self.font_s.render(prof_cap[:38], True, (185, 205, 225)), (rx, ry + rh_px + 5))

        self.tex.write(pygame.image.tobytes(s, "RGBA", True))


# =============================================================================
# 7. MOTOR GPU (COMPUTE + MULTIGRID + MALLA DEM + ASIMILACIÓN GOES-19)
# =============================================================================

def set_uniforms(prog, values: dict) -> None:
    for name, val in values.items():
        u = prog.get(name, None)
        if u is None:
            continue
        if isinstance(val, np.ndarray):
            if val.size in (9, 16):
                u.write(np.ascontiguousarray(val, dtype="f4").tobytes())
                continue
            val = tuple(float(v) for v in val)
        u.value = val


def create_headless_context() -> moderngl.Context:
    """Crea un contexto OpenGL 4.3+ standalone sin ventana (EGL preferido en Linux)."""
    errors: list[str] = []
    for kwargs in ({"require": 430, "backend": "egl"}, {"require": 430}):
        try:
            return moderngl.create_standalone_context(**kwargs)
        except Exception as exc:
            errors.append(f"{kwargs}: {exc}")
    raise RuntimeError("No se pudo crear un contexto OpenGL 4.3 headless: " + " | ".join(errors))


class GPUCloudObservatory:
    def __init__(self, ctx: moderngl.Context, terrain_rgba: np.ndarray, biomes_rgba: np.ndarray,
                 valley_asl: float, max_h: float, atmos: AtmosDataset,
                 grid_dim: tuple[int, int, int] = (NX, NY, NZ)):
        self.ctx = ctx
        self.nx, self.ny, self.nz = int(grid_dim[0]), int(grid_dim[1]), int(grid_dim[2])
        self.cnx, self.cny, self.cnz = self.nx // 2, self.ny // 2, self.nz // 2
        self.dx, self.dy, self.dz = LX / self.nx, LY / self.ny, LZ / self.nz
        self.glsl_overrides = {
            "NX": self.nx, "NY": self.ny, "NZ": self.nz,
            "CNX": self.cnx, "CNY": self.cny, "CNZ": self.cnz,
            "DX": f"{self.dx:.4f}", "DY": f"{self.dy:.4f}", "DZ": f"{self.dz:.4f}",
        }
        self.valley_asl = valley_asl
        self.terrain_h = terrain_rgba[..., 0].copy()
        self.max_terrain_h = max_h

        terr_h, terr_w = terrain_rgba.shape[:2]
        goes_h, goes_w = atmos.goes_local_rgba.shape[:2]
        self.t_terrain = ctx.texture((terr_w, terr_h), 4, terrain_rgba.tobytes(), dtype="f4")
        self.t_biomes = ctx.texture((terr_w, terr_h), 4, biomes_rgba.tobytes(), dtype="f2")
        self.t_goes = ctx.texture((goes_w, goes_h), 4, dtype="f2")
        reg_n = atmos.goes_reg_rg.shape[0]
        self.t_goes_reg = ctx.texture((reg_n, reg_n), 2, dtype="f2")
        for t in (self.t_terrain, self.t_biomes, self.t_goes, self.t_goes_reg):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False

        self.t_pattern = ctx.texture((PATTERN_N, PATTERN_N), 4, build_cloud_patterns_rgba().tobytes(), dtype="f4")
        self.t_pattern.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.t_pattern.repeat_x = self.t_pattern.repeat_y = True

        noise_rgba = bake_noise_3d(NOISE_N)
        self.cirrus_samples = noise_rgba[..., 2].ravel() / 255.0
        self.t_noise = ctx.texture3d((NOISE_N, NOISE_N, NOISE_N), 4, noise_rgba.tobytes())
        self.t_noise.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.t_noise.repeat_x = self.t_noise.repeat_y = self.t_noise.repeat_z = True

        self.t_env = ctx.texture((self.ny, 3), 4, dtype="f4")
        self.t_probe = ctx.texture((self.ny, 2), 4, dtype="f4")
        self.t_cover = ctx.texture((16, 16), 4, dtype="f4")
        self.t_mg_res = ctx.texture((16, 16), 4, dtype="f4")
        self.t_surf_precip = ctx.texture((self.nx, self.nz), 1, dtype="f4")
        self.t_surf_precip.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.t_dummy_hud = ctx.texture((1, 1), 4, bytes(4))
        for t in (self.t_env, self.t_probe, self.t_cover, self.t_mg_res):
            t.filter = (moderngl.NEAREST, moderngl.NEAREST)

        def vol3d(dim, comp: int, dtype: str = "f4"):
            t = ctx.texture3d(dim, comp, dtype=dtype)
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = t.repeat_z = False
            return t

        fine, coarse = (self.nx, self.ny, self.nz), (self.cnx, self.cny, self.cnz)
        self.vel = [vol3d(fine, 4), vol3d(fine, 4)]
        self.vel_star = vol3d(fine, 4)
        self.thermo = [vol3d(fine, 4), vol3d(fine, 4)]
        self.thermo_star = vol3d(fine, 4)
        self.precip = [vol3d(fine, 1), vol3d(fine, 1)]
        self.vort = vol3d(fine, 4)
        self.rhs = vol3d(fine, 1)
        self.pres = vol3d(fine, 1)
        self.c_rhs = vol3d(coarse, 1)
        self.c_err = vol3d(coarse, 1)
        self.cloud_snap = [vol3d(fine, 4, "f2"), vol3d(fine, 4, "f2")]
        self.vi = self.ti = self.ri = self.ci = 0

        self.cs_init = ctx.compute_shader(prep_glsl(CS_INIT, self.glsl_overrides))
        self.cs_adv_fwd = ctx.compute_shader(prep_glsl(CS_ADVECT_FWD, self.glsl_overrides))
        self.cs_adv_mc = ctx.compute_shader(prep_glsl(CS_ADVECT_MACCORMACK, self.glsl_overrides))
        self.cs_forces = ctx.compute_shader(prep_glsl(CS_THERMO_FORCES, self.glsl_overrides))
        self.cs_vort = ctx.compute_shader(prep_glsl(CS_VORTICITY, self.glsl_overrides))
        self.cs_vort_div = ctx.compute_shader(prep_glsl(CS_VORT_DIV, self.glsl_overrides))
        self.cs_rbgs = ctx.compute_shader(prep_glsl(CS_RBGS, self.glsl_overrides))
        self.cs_mg_res = ctx.compute_shader(prep_glsl(CS_MG_RESTRICT, self.glsl_overrides))
        self.cs_mg_pro = ctx.compute_shader(prep_glsl(CS_MG_PROLONG, self.glsl_overrides))
        self.cs_mg_resid = ctx.compute_shader(prep_glsl(CS_MG_RESIDUAL, self.glsl_overrides))
        self.cs_proj = ctx.compute_shader(prep_glsl(CS_PROJECT_PACK, self.glsl_overrides))
        self.cs_probe = ctx.compute_shader(prep_glsl(CS_COLUMN_PROBE, self.glsl_overrides))
        self.cs_cover = ctx.compute_shader(prep_glsl(CS_COVER, self.glsl_overrides))

        self.p_lut, self.v_lut = self._fs_prog(LUT_FRAG)
        self.p_sky, self.v_sky = self._fs_prog(SKY_BG_FRAG)
        self.p_cloud, self.v_cloud = self._fs_prog(CLOUD_FRAG)
        self.p_res, self.v_res = self._fs_prog(TEMPORAL_RESOLVE_FRAG)
        self.p_comp, self.v_comp = self._fs_prog(COMPOSITE_FRAG)

        verts, tris = build_terrain_mesh(TERRAIN_MESH_N)
        self.p_terr = ctx.program(vertex_shader=prep_glsl(TERRAIN_VERT), fragment_shader=prep_glsl(TERRAIN_FRAG))
        self.vbo_terr = ctx.buffer(verts.tobytes())
        self.ibo_terr = ctx.buffer(tris.tobytes())
        self.vao_terr = ctx.vertex_array(self.p_terr, [(self.vbo_terr, "2f", "in_xz")], self.ibo_terr)

        self.t_lut = [ctx.texture((192, 108), 4, dtype="f2") for _ in range(2)]
        for t in self.t_lut:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
        self.f_lut = ctx.framebuffer(color_attachments=self.t_lut)
        self.lut_key = None

        self.fb_key = None
        self.fb_objs: list = []
        self.hi = 0
        self.hist_valid = False
        self.frame_idx = 0

        self.shift_low = np.zeros(2, dtype=np.float64)
        self.shift_mid = np.zeros(2, dtype=np.float64)
        self.phase = 0.0
        self.step_count = 0
        self.sim_time_s = 0.0
        self.sim_time_scale = DEFAULT_TIME_SCALE
        self.atmos_series: AtmosTimeSeries | None = None
        self.bias = [0.0, 0.0]
        self.sim_cover = (atmos.low, atmos.mid)
        self.upper_wind_dir = (1.0, 0.0)
        self.sim_mode = "assimilation"
        self.use_goes = True
        self.nudge_enabled = True
        self.cover_feedback_enabled = True
        self.forcing_enabled = True
        self.layer_derivation: dict[str, str] = {}
        self.damping_enabled = True
        self.sponge_enabled = True
        self.microphysics_enabled = True
        self.sedimentation_enabled = True
        self.tau_theta_relax: float | None = TAU_THETA_RELAX
        self.tau_w_damp: float | None = TAU_W_DAMP
        self.nu_vel_m2s = NU_VEL_M2S
        self.kappa_th_m2s = KAPPA_TH_M2S
        self.orographic_blend_enabled = False
        self.vort_eps = VORT_EPS
        self.dt_sim = DT_SIM
        self.mg_max_cycles = MG_MAX_CYCLES
        self.mg_tol_rel = MG_TOL_REL
        self.mg_tol_abs = MG_TOL_ABS
        self.mg_adaptive = True
        # Fase 7.6: cadencia de verificación MG (1=cada paso en tests; >1 reduce lecturas síncronas en tiempo real)
        self.mg_check_every = 1
        self.mg_cached_cycles = 1
        self.async_readback = False
        self.sync_readback_count = 0
        self.async_pbo_cover = [ctx.buffer(reserve=16 * 16 * 4 * 4) for _ in range(2)]
        self.async_pbo_cover_idx = 0
        self.async_pbo_cover_primed = False
        self.async_pbo_probe = [ctx.buffer(reserve=2 * self.ny * 4 * 4) for _ in range(2)]
        self.async_pbo_probe_idx = 0
        self.async_pbo_probe_primed = False
        self.last_render_profile: dict[str, float] = {}
        self.last_mg_residuals: list[dict[str, float]] = []
        self.atmos = atmos
        self.set_atmos(atmos, reinit=True)

    def _fs_prog(self, frag: str):
        prog = self.ctx.program(vertex_shader=prep_glsl(FULLSCREEN_VERT), fragment_shader=prep_glsl(frag))
        return prog, self.ctx.vertex_array(prog, [])

    def terrain_height_at(self, x_m: float, z_m: float) -> float:
        th_h, th_w = self.terrain_h.shape
        u = np.clip(x_m / TERRAIN_SPAN + 0.5, 0.0, 0.999) * (th_w - 1)
        v = np.clip(z_m / TERRAIN_SPAN + 0.5, 0.0, 0.999) * (th_h - 1)
        return float(self.terrain_h[int(v), int(u)])

    def set_mode(self, mode: str, reinit: bool = False) -> None:
        """Cambia explícitamente el modo físico: 'free' (libre), 'assimilation' o 'artistic'."""
        if mode not in SIM_MODES:
            raise ValueError(f"Modo inválido '{mode}'. Válidos: {SIM_MODES}")
        self.sim_mode = mode
        if mode == "free":
            self.forcing_enabled = True
            self.nudge_enabled = False
            self.use_goes = False
            self.cover_feedback_enabled = False
            self.bias = [0.0, 0.0]
        elif mode == "assimilation":
            self.forcing_enabled = True
            self.nudge_enabled = True
            self.use_goes = True
            self.cover_feedback_enabled = True
        elif mode == "artistic":
            self.forcing_enabled = True
            self.nudge_enabled = True
            self.use_goes = False
            self.cover_feedback_enabled = True
        if reinit:
            self._init_fields_gpu()

    def set_atmos_series(self, series: AtmosTimeSeries | None) -> None:
        """Conecta una serie temporal de perfiles para interpolar el forzamiento con sim_time_s."""
        self.atmos_series = series
        if series is not None:
            self.set_atmos(series.at(self.sim_time_s), reinit=False)

    def set_atmos(self, a: AtmosDataset, reinit: bool = False) -> None:
        self.atmos = a
        y = (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy

        T0 = np.interp(y, a.z_agl, a.t_c + 273.15)
        p0 = np.exp(np.interp(y, a.z_agl, np.log(a.p_hpa)))
        exner = np.power(p0 / 1000.0, RD / CP)
        th0 = T0 / exner
        qvs0 = qsat_water_np(T0, p0)
        # Fase 5.3 + 5.4: eliminar recortes artificiales de HR (0.93 y 0.81) para permitir
        # que capas saturadas (RH >= 100%) del perfil formen nubes por sí mismas.
        rh_profile = np.clip(np.interp(y, a.z_agl, a.rh_pct) / 100.0, 0.0, 1.05)

        self.U_prof = np.interp(y, a.z_agl, a.u_east)
        self.W_prof = np.interp(y, a.z_agl, a.w_south)
        u_hi, w_hi = float(a.u_east[-1]), float(a.w_south[-1])
        spd_hi = math.hypot(u_hi, w_hi)
        self.upper_wind_dir = (u_hi / spd_hi, w_hi / spd_hi) if spd_hi > 0.1 else (1.0, 0.0)

        k_top = min(8, self.ny - 1)
        dth_dz = max(float(th0[k_top] - th0[0]) / (k_top * self.dy), 1e-4)
        n_bv = math.sqrt(G_ACCEL * dth_dz / float(th0[min(4, self.ny - 1)]))
        spd_1km = math.hypot(float(np.interp(1000.0, y, self.U_prof)), float(np.interp(1000.0, y, self.W_prof)))
        h_ref = max(self.max_terrain_h, 500.0)
        self.lift = float(np.clip(spd_1km / max(n_bv * h_ref, 1e-3), 0.22, 1.0))
        wind_weight = 0.15 + 0.85 * smoothstep_np(0.0, h_ref + 300.0, y)
        self.cape_norm = float(np.clip(a.cape / 1500.0, 0.0, 1.2))

        # Fase 5.3: bases y espesores derivados físicamente del perfil (LCL y bandas húmedas),
        # con respaldo empírico documentado solo cuando el perfil es subsaturado.
        base_low = float(np.clip(a.lcl_m, 1.5 * self.dy, LY - 1200.0))
        low_band = (y >= max(base_low - 300.0, self.dy)) & (y <= min(base_low + 2200.0, 3200.0)) & (rh_profile >= 0.80)
        if np.any(low_band):
            z_lo = y[low_band]
            thick_low = float(max(z_lo[-1] - z_lo[0] + self.dy, 2.0 * self.dy))
            low_src = "perfil_rh>=80%"
        else:
            thick_low = 450.0 + 550.0 * a.low
            low_src = "respaldo_empírico"

        mid_mask = (y >= max(base_low + 600.0, 2200.0)) & (y <= min(5200.0, LY - 600.0))
        if np.any(mid_mask) and float(rh_profile[mid_mask].max()) >= 0.55:
            rh_mid_max = float(rh_profile[mid_mask].max())
            moist_mid = mid_mask & (rh_profile >= min(0.80, 0.85 * rh_mid_max))
            z_mi = y[moist_mid]
            base_mid = float(z_mi[0])
            thick_mid = float(max(z_mi[-1] - z_mi[0] + self.dy, 2.0 * self.dy))
            mid_src = "perfil_banda_húmeda"
        else:
            base_mid = float(np.clip(a.freeze_m, 2400.0, 4800.0)) if a.freeze_m > 500.0 else 3350.0
            thick_mid = 500.0 + 350.0 * a.mid
            mid_src = "respaldo_isoterma_0C"

        self.layer_derivation = {
            "base_low_m": base_low,
            "thick_low_m": thick_low,
            "low_source": low_src,
            "base_mid_m": base_mid,
            "thick_mid_m": thick_mid,
            "mid_source": mid_src,
        }
        self.low_layer = (base_low, thick_low, a.low, inv_normal_cdf(1.0 - a.low) if a.low > 0.01 else 4.0)
        self.mid_layer = (base_mid, thick_mid, a.mid, inv_normal_cdf(1.0 - a.mid) if a.mid > 0.01 else 4.0)
        self.cirrus_thr = float(np.quantile(self.cirrus_samples, 1.0 - min(max(a.high, 0.0), 1.0)))
        self.bias = [0.0, 0.0]

        # Fase 2.2: d(theta0)/dz con diferencias centradas en el interior y unilaterales en extremos
        dth0_dz = np.empty_like(th0)
        dth0_dz[1:-1] = (th0[2:] - th0[:-2]) / (2.0 * self.dy)
        dth0_dz[0] = (th0[1] - th0[0]) / self.dy
        dth0_dz[-1] = (th0[-1] - th0[-2]) / self.dy
        # Fase 2.3 + 5.3: estado base explícito de vapor qv0_base sin recorte artificial
        rh0_base = np.clip(rh_profile, 0.0, 1.0)
        qv0_base = rh0_base * qvs0
        rho0 = (p0 * 100.0) / (RD * T0 * (1.0 + 0.608 * qv0_base))
        self.th0_prof = th0.copy()
        self.dth0_dz_prof = dth0_dz.copy()
        self.qv0_base_prof = qv0_base.copy()
        self.rho0_prof = rho0.copy()
        self.rh_profile = rh_profile.copy()

        env = np.zeros((3, self.ny, 4), dtype=np.float32)
        env[0, :, 0], env[0, :, 1], env[0, :, 2], env[0, :, 3] = p0, exner, th0, qvs0
        env[1, :, 0], env[1, :, 1], env[1, :, 2], env[1, :, 3] = self.U_prof, self.W_prof, rh_profile, wind_weight
        env[2, :, 0], env[2, :, 1], env[2, :, 2], env[2, :, 3] = dth0_dz, qv0_base, rho0, 0.0
        self.t_env.write(env.tobytes())
        self.t_goes.write(a.goes_local_rgba.tobytes())
        self.t_goes_reg.write(a.goes_reg_rg.tobytes())

        if reinit:
            self._init_fields_gpu()

    def _run_fine(self, cs) -> None:
        cs.run((self.nx + WG_X - 1) // WG_X, (self.ny + WG_Y - 1) // WG_Y, (self.nz + WG_Z - 1) // WG_Z)
        self.ctx.memory_barrier()

    def _run_coarse(self, cs) -> None:
        cs.run((self.cnx + WG_X - 1) // WG_X, (self.cny + WG_Y - 1) // WG_Y, (self.cnz + WG_Z - 1) // WG_Z)
        self.ctx.memory_barrier()

    def _init_fields_gpu(self) -> None:
        self.t_env.use(0); self.t_terrain.use(1); self.t_pattern.use(2); self.t_goes.use(3)
        set_uniforms(self.cs_init, {
            "uEnvTex": 0, "uTerrainTex": 1, "uPatternTex": 2, "uGoesTex": 3,
            "uLowLayer": self.low_layer, "uMidLayer": self.mid_layer, "uCapeNorm": self.cape_norm,
            "uForcingEnable": 1 if self.forcing_enabled else 0,
            "uNudgeEnable": 1 if (self.forcing_enabled and self.nudge_enabled) else 0,
            "uUseGoes": 1 if (self.forcing_enabled and self.nudge_enabled and self.use_goes) else 0,
        })
        self.vel[self.vi].bind_to_image(0, read=False, write=True)
        self.thermo[self.ti].bind_to_image(1, read=False, write=True)
        self.precip[self.ri].bind_to_image(2, read=False, write=True)
        self.pres.bind_to_image(3, read=False, write=True)
        self._run_fine(self.cs_init)
        self.sim_time_s = 0.0
        self.reset_surface_precip()
        for _ in range(2):
            self._project_and_pack()

    def reset_surface_precip(self) -> None:
        """Reinicia el campo 2D de precipitación acumulada en superficie [mm] a cero."""
        self.t_surf_precip.write(np.zeros((self.nz, self.nx), dtype=np.float32).tobytes())

    def _rbgs_pass(self, pres_tex, rhs_tex, grid_dim, cell_dim, iters: int, coarse: bool) -> None:
        rhs_tex.use(0); self.t_terrain.use(1)
        pres_tex.bind_to_image(0, read=True, write=True)
        set_uniforms(self.cs_rbgs, {"uRhsIn": 0, "uTerrainTex": 1, "uGridDim": grid_dim, "uCellDim": cell_dim})
        runner = self._run_coarse if coarse else self._run_fine
        for _ in range(iters):
            set_uniforms(self.cs_rbgs, {"uParity": 0}); runner(self.cs_rbgs)
            set_uniforms(self.cs_rbgs, {"uParity": 1}); runner(self.cs_rbgs)

    def measure_mg_residual(self) -> dict[str, float]:
        """Mide el residuo fino de Poisson r = b - A*p en GPU mediante reducción 16x16."""
        self.pres.use(0); self.rhs.use(1); self.t_terrain.use(2)
        set_uniforms(self.cs_mg_resid, {"uPresFine": 0, "uRhsFine": 1, "uTerrainTex": 2})
        self.t_mg_res.bind_to_image(0, read=False, write=True)
        self.cs_mg_resid.run(1, 1, 1)
        self.ctx.memory_barrier()
        self.sync_readback_count += 1
        arr = np.frombuffer(self.t_mg_res.read(), dtype=np.float32).reshape(16, 16, 4).astype(np.float64)
        l2_res = float(math.sqrt(max(float(arr[..., 0].sum()), 0.0)))
        l2_rhs = float(math.sqrt(max(float(arr[..., 1].sum()), 0.0)))
        max_abs = float(arr[..., 2].max())
        rel_res = l2_res / l2_rhs if l2_rhs > 1e-12 else 0.0
        return {"l2": l2_res, "rhs_l2": l2_rhs, "rel": rel_res, "max_abs": max_abs}

    def _run_mg_vcycle(self, fine_d, fine_c, coarse_d, coarse_c) -> None:
        self._rbgs_pass(self.pres, self.rhs, fine_d, fine_c, MG_PRE_SMOOTH, coarse=False)

        self.pres.use(0); self.rhs.use(1); self.t_terrain.use(2)
        set_uniforms(self.cs_mg_res, {"uPresFine": 0, "uRhsFine": 1, "uTerrainTex": 2})
        self.c_rhs.bind_to_image(0, read=False, write=True)
        self.c_err.bind_to_image(1, read=False, write=True)
        self._run_coarse(self.cs_mg_res)

        self._rbgs_pass(self.c_err, self.c_rhs, coarse_d, coarse_c, MG_COARSE_SMOOTH, coarse=True)

        self.c_err.use(0); self.t_terrain.use(1)
        set_uniforms(self.cs_mg_pro, {"uCoarseErr": 0, "uTerrainTex": 1})
        self.pres.bind_to_image(0, read=True, write=True)
        self._run_fine(self.cs_mg_pro)

        self._rbgs_pass(self.pres, self.rhs, fine_d, fine_c, MG_POST_SMOOTH, coarse=False)

    def _project_and_pack(self) -> None:
        vn, cn = 1 - self.vi, 1 - self.ci
        self.vel[self.vi].use(0); self.pres.use(1); self.thermo[self.ti].use(2)
        self.precip[self.ri].use(3); self.t_terrain.use(4); self.t_env.use(5)
        set_uniforms(self.cs_proj, {"uVelIn": 0, "uPresIn": 1, "uThermoIn": 2, "uPrecipIn": 3, "uTerrainTex": 4, "uEnvTex": 5})
        self.vel[vn].bind_to_image(0, read=False, write=True)
        self.cloud_snap[cn].bind_to_image(1, read=False, write=True)
        self._run_fine(self.cs_proj)
        self.vi, self.ci = vn, cn

    def update_cover_feedback(self) -> None:
        self.thermo[self.ti].use(0)
        set_uniforms(self.cs_cover, {"uThermoIn": 0})
        self.t_cover.bind_to_image(0, read=False, write=True)
        self.cs_cover.run(1, 1, 1)
        self.ctx.memory_barrier()
        if self.async_readback:
            # Fase 7.6: doble búfer PBO (copia asíncrona en idx actual, lectura del ciclo previo)
            cur = self.async_pbo_cover_idx
            prev = 1 - cur
            self.t_cover.read_into(self.async_pbo_cover[cur])
            self.async_pbo_cover_idx = prev
            if not self.async_pbo_cover_primed:
                self.async_pbo_cover_primed = True
                return
            arr = np.frombuffer(self.async_pbo_cover[prev].read(), dtype=np.float32).reshape(16, 16, 4)
        else:
            self.sync_readback_count += 1
            arr = np.frombuffer(self.t_cover.read(), dtype=np.float32).reshape(16, 16, 4)
        low_now, mid_now = float(arr[..., 0].mean()), float(arr[..., 1].mean())
        self.sim_cover = (low_now, mid_now)
        if self.cover_feedback_enabled and self.nudge_enabled and self.forcing_enabled:
            self.bias[0] = float(np.clip(self.bias[0] + 0.028 * (self.atmos.low - low_now), -0.08, 0.24))
            self.bias[1] = float(np.clip(self.bias[1] + 0.028 * (self.atmos.mid - mid_now), -0.08, 0.24))
        else:
            self.bias = [0.0, 0.0]

    def step_physics(self, sun_up: float, dt: float | None = None) -> float:
        t0 = time.perf_counter()
        dt_step = float(self.dt_sim if dt is None else dt)

        rn = 1 - self.ri
        self.vel[self.vi].use(0); self.thermo[self.ti].use(1); self.precip[self.ri].use(2)
        self.t_terrain.use(3); self.t_env.use(4)
        set_uniforms(self.cs_adv_fwd, {
            "uVelIn": 0, "uThermoIn": 1, "uPrecipIn": 2, "uTerrainTex": 3, "uEnvTex": 4,
            "uDt": dt_step, "uSedimentEnable": 1 if self.sedimentation_enabled else 0,
        })
        self.vel_star.bind_to_image(0, read=False, write=True)
        self.thermo_star.bind_to_image(1, read=False, write=True)
        self.precip[rn].bind_to_image(2, read=False, write=True)
        self.t_surf_precip.bind_to_image(3, read=True, write=True)
        self._run_fine(self.cs_adv_fwd)
        self.ri = rn

        vn, tn = 1 - self.vi, 1 - self.ti
        self.vel[self.vi].use(0); self.vel_star.use(1); self.thermo[self.ti].use(2)
        self.thermo_star.use(3); self.t_terrain.use(4)
        set_uniforms(self.cs_adv_mc, {
            "uVelOrig": 0, "uVelStar": 1, "uThermoOrig": 2, "uThermoStar": 3, "uTerrainTex": 4, "uDt": dt_step,
        })
        self.vel[vn].bind_to_image(0, read=False, write=True)
        self.thermo[tn].bind_to_image(1, read=False, write=True)
        self._run_fine(self.cs_adv_mc)
        self.vi, self.ti = vn, tn

        vn, tn, rn = 1 - self.vi, 1 - self.ti, 1 - self.ri
        self.vel[self.vi].use(0); self.thermo[self.ti].use(1); self.precip[self.ri].use(2)
        self.t_env.use(3); self.t_terrain.use(4); self.t_pattern.use(5); self.t_goes.use(6)
        p_boost = min(self.atmos.precip_mm * 1.4, 1.0) if self.atmos.precip_mm > 0.02 else 0.0
        set_uniforms(self.cs_forces, {
            "uVelIn": 0, "uThermoIn": 1, "uPrecipIn": 2, "uEnvTex": 3, "uTerrainTex": 4,
            "uPatternTex": 5, "uGoesTex": 6,
            "uLowLayer": self.low_layer, "uMidLayer": self.mid_layer,
            "uShiftLow": tuple(self.shift_low), "uShiftMid": tuple(self.shift_mid),
            "uBias": (self.bias[0], self.bias[1]), "uPhase": self.phase,
            "uSunUp": float(sun_up), "uPrecipBoost": float(p_boost),
            "uLift": float(self.lift),
            "uUseGoes": 1 if (self.use_goes and self.forcing_enabled and self.nudge_enabled) else 0,
            "uForcingEnable": 1 if self.forcing_enabled else 0,
            "uNudgeEnable": 1 if (self.forcing_enabled and self.nudge_enabled) else 0,
            "uSpongeEnable": 1 if self.sponge_enabled else 0,
            "uMicroEnable": 1 if self.microphysics_enabled else 0,
            "uThetaRelaxRate": float(1.0 / self.tau_theta_relax) if (self.damping_enabled and self.tau_theta_relax and self.tau_theta_relax > 0.0) else 0.0,
            "uWDampRate": float(1.0 / self.tau_w_damp) if (self.damping_enabled and self.tau_w_damp and self.tau_w_damp > 0.0) else 0.0,
            "uNuVel": float(self.nu_vel_m2s) if self.damping_enabled else 0.0,
            "uKappaTh": float(self.kappa_th_m2s) if self.damping_enabled else 0.0,
            "uOroBlendEnable": 1 if self.orographic_blend_enabled else 0,
            "uDt": dt_step,
        })
        self.vel[vn].bind_to_image(0, read=False, write=True)
        self.thermo[tn].bind_to_image(1, read=False, write=True)
        self.precip[rn].bind_to_image(2, read=False, write=True)
        self._run_fine(self.cs_forces)
        self.vi, self.ti, self.ri = vn, tn, rn

        self.vel[self.vi].use(0)
        set_uniforms(self.cs_vort, {"uVelIn": 0})
        self.vort.bind_to_image(0, read=False, write=True)
        self._run_fine(self.cs_vort)

        vn = 1 - self.vi
        self.vel[self.vi].use(0); self.vort.use(1); self.t_terrain.use(2); self.t_env.use(3)
        set_uniforms(self.cs_vort_div, {
            "uVelIn": 0, "uVortIn": 1, "uTerrainTex": 2, "uEnvTex": 3,
            "uVortEps": float(self.vort_eps) if self.damping_enabled else 0.0,
            "uDt": dt_step,
        })
        self.vel[vn].bind_to_image(0, read=False, write=True)
        self.rhs.bind_to_image(1, read=False, write=True)
        self._run_fine(self.cs_vort_div)
        self.vi = vn

        fine_d, fine_c = (self.nx, self.ny, self.nz), (self.dx, self.dy, self.dz)
        coarse_d, coarse_c = (self.cnx, self.cny, self.cnz), (self.dx * 2.0, self.dy * 2.0, self.dz * 2.0)
        max_cycles = max(int(self.mg_max_cycles), 1)
        mg_hist: list[dict[str, float]] = []
        check_every = max(int(self.mg_check_every), 1)
        do_mg_check = self.mg_adaptive and (self.step_count % check_every == 0)
        if do_mg_check:
            r0 = self.measure_mg_residual()
            r0["cycle"] = 0
            mg_hist.append(r0)
            cycles_done = 0
            if r0["l2"] > self.mg_tol_abs and r0["rel"] > self.mg_tol_rel:
                for cyc in range(1, max_cycles + 1):
                    self._run_mg_vcycle(fine_d, fine_c, coarse_d, coarse_c)
                    cycles_done = cyc
                    rc = self.measure_mg_residual()
                    rc["cycle"] = cyc
                    mg_hist.append(rc)
                    if rc["l2"] <= self.mg_tol_abs or rc["rel"] <= self.mg_tol_rel:
                        break
            self.mg_cached_cycles = max(cycles_done, 1)
        else:
            n_cyc = self.mg_cached_cycles if self.mg_adaptive else max_cycles
            for _ in range(n_cyc):
                self._run_mg_vcycle(fine_d, fine_c, coarse_d, coarse_c)
        self.last_mg_residuals = mg_hist
        self._project_and_pack()

        jl = min(int((self.low_layer[0] + 0.5 * self.low_layer[1]) / self.dy), self.ny - 1)
        jm = min(int((self.mid_layer[0] + 0.5 * self.mid_layer[1]) / self.dy), self.ny - 1)
        self.shift_low = (self.shift_low + np.array((self.U_prof[jl] / LX, self.W_prof[jl] / LZ)) * dt_step) % 1.0
        self.shift_mid = (self.shift_mid + np.array((self.U_prof[jm] / LX, self.W_prof[jm] / LZ)) * dt_step) % 1.0
        self.phase = (self.phase + dt_step / 2200.0) % (2.0 * math.pi)
        self.step_count += 1
        self.sim_time_s += dt_step
        if self.atmos_series is not None:
            saved_bias = list(self.bias)
            self.set_atmos(self.atmos_series.at(self.sim_time_s), reinit=False)
            self.bias = saved_bias
        if self.forcing_enabled and self.cover_feedback_enabled and self.step_count % 6 == 0:
            self.update_cover_feedback()
        return (time.perf_counter() - t0) * 1000.0

    def read_column_probe(self, world_xz: tuple[float, float] | None = None) -> np.ndarray:
        if world_xz is None:
            cx, cz = self.nx // 2, self.nz // 2
        else:
            cx = int(np.clip((world_xz[0] / LX + 0.5) * self.nx, 1, self.nx - 2))
            cz = int(np.clip((world_xz[1] / LZ + 0.5) * self.nz, 1, self.nz - 2))
        self.vel[self.vi].use(0); self.thermo[self.ti].use(1); self.precip[self.ri].use(2); self.t_env.use(3)
        set_uniforms(self.cs_probe, {
            "uVelIn": 0, "uThermoIn": 1, "uPrecipIn": 2, "uEnvTex": 3, "uProbeXZ": (cx, cz),
        })
        self.t_probe.bind_to_image(0, read=False, write=True)
        self.cs_probe.run(1, 1, 1)
        self.ctx.memory_barrier()
        if self.async_readback:
            cur = self.async_pbo_probe_idx
            prev = 1 - cur
            self.t_probe.read_into(self.async_pbo_probe[cur])
            self.async_pbo_probe_idx = prev
            if self.async_pbo_probe_primed:
                return np.frombuffer(self.async_pbo_probe[prev].read(), dtype=np.float32).reshape(2, self.ny, 4)
            self.async_pbo_probe_primed = True
            return np.frombuffer(self.async_pbo_probe[cur].read(), dtype=np.float32).reshape(2, self.ny, 4)
        self.sync_readback_count += 1
        return np.frombuffer(self.t_probe.read(), dtype=np.float32).reshape(2, self.ny, 4)

    def _terrain_at_grid_xz(self) -> np.ndarray:
        """Muestrea self.terrain_h en los centros (z, x) de la malla 3D igual que GLSL terrainAtCell."""
        th_h, th_w = self.terrain_h.shape
        gx = np.arange(self.nx, dtype=np.float64)
        gz = np.arange(self.nz, dtype=np.float64)
        wx = ((gx + 0.5) / self.nx - 0.5) * LX
        wz = ((gz + 0.5) / self.nz - 0.5) * LZ
        u = np.clip(wx / TERRAIN_SPAN + 0.5, 0.001, 0.999)
        v = np.clip(wz / TERRAIN_SPAN + 0.5, 0.001, 0.999)

        # Bilineal equivalente a OpenGL GL_LINEAR (centros de texel en i + 0.5)
        fx = np.clip(u * th_w - 0.5, 0.0, th_w - 1.0)
        fz = np.clip(v * th_h - 0.5, 0.0, th_h - 1.0)
        x0 = np.floor(fx).astype(np.int64)
        z0 = np.floor(fz).astype(np.int64)
        x1 = np.minimum(x0 + 1, th_w - 1)
        z1 = np.minimum(z0 + 1, th_h - 1)
        ax = (fx - x0)[None, :]
        az = (fz - z0)[:, None]

        h00 = self.terrain_h[np.ix_(z0, x0)]
        h10 = self.terrain_h[np.ix_(z0, x1)]
        h01 = self.terrain_h[np.ix_(z1, x0)]
        h11 = self.terrain_h[np.ix_(z1, x1)]
        return ((1.0 - az) * ((1.0 - ax) * h00 + ax * h10) + az * ((1.0 - ax) * h01 + ax * h11)).astype(np.float64)

    def read_fields_3d(self) -> dict[str, np.ndarray]:
        """Lee los campos 3D actuales de la GPU en orden (NZ, NY, NX[, C])."""
        self.ctx.finish()
        vel = np.frombuffer(self.vel[self.vi].read(), dtype=np.float32).reshape(self.nz, self.ny, self.nx, 4)
        thermo = np.frombuffer(self.thermo[self.ti].read(), dtype=np.float32).reshape(self.nz, self.ny, self.nx, 4)
        precip = np.frombuffer(self.precip[self.ri].read(), dtype=np.float32).reshape(self.nz, self.ny, self.nx)
        env = np.frombuffer(self.t_env.read(), dtype=np.float32).reshape(3, self.ny, 4)
        surf_precip_mm = np.frombuffer(self.t_surf_precip.read(), dtype=np.float32).reshape(self.nz, self.nx)
        return {"vel": vel, "thermo": thermo, "precip": precip, "env": env, "surf_precip_mm": surf_precip_mm}

    def compute_diagnostics(self) -> dict:
        """Calcula métricas físicas de línea base sin alterar el estado del solver."""
        fields = self.read_fields_3d()
        vel = fields["vel"].astype(np.float64)       # (NZ, NY, NX, 4): u, w, v_south, _
        thermo = fields["thermo"].astype(np.float64) # (NZ, NY, NX, 4): theta', qv, qc, qi
        qr = fields["precip"].astype(np.float64)     # (NZ, NY, NX)
        env = fields["env"].astype(np.float64)       # (2, NY, 4)

        p0_hpa = env[0, :, 0]
        exner = env[0, :, 1]
        th0 = env[0, :, 2]
        t0_k = th0 * exner
        rho0 = (p0_hpa * 100.0) / (RD * t0_k)  # kg/m^3

        y_centers = (np.arange(self.ny, dtype=np.float64) + 0.5) * self.dy
        h_terr = self._terrain_at_grid_xz()  # (NZ, NX)
        fluid = y_centers[None, :, None] >= h_terr[:, None, :]  # (NZ, NY, NX)
        n_fluid = int(fluid.sum())

        u = np.where(fluid, vel[..., 0], 0.0)
        w = np.where(fluid, vel[..., 1], 0.0)
        v = np.where(fluid, vel[..., 2], 0.0)

        # Divergencia geométrica centrada (para comparación directa con Fase 0)
        u_xp = np.concatenate([u[:, :, 1:], u[:, :, -1:]], axis=2)
        u_xm = np.concatenate([u[:, :, :1], u[:, :, :-1]], axis=2)
        w_yp = np.concatenate([w[:, 1:, :], np.zeros((self.nz, 1, self.nx), dtype=np.float64)], axis=1)
        w_ym = np.concatenate([np.zeros((self.nz, 1, self.nx), dtype=np.float64), w[:, :-1, :]], axis=1)
        v_zp = np.concatenate([v[1:, :, :], v[-1:, :, :]], axis=0)
        v_zm = np.concatenate([v[:1, :, :], v[:-1, :, :]], axis=0)
        div = (u_xp - u_xm) / (2.0 * self.dx) + (w_yp - w_ym) / (2.0 * self.dy) + (v_zp - v_zm) / (2.0 * self.dz)
        div_f = div[fluid]

        # Fase 4.1 + 4.2: divergencia másica conservativa en caras div(rho0 * u) [kg/(m^3*s)]
        rho_env = env[2, :, 2][None, :, None]
        ru, rw, rv = rho_env * u, rho_env * w, rho_env * v
        fl_xp = np.concatenate([fluid[:, :, 1:], np.ones((self.nz, self.ny, 1), dtype=bool)], axis=2)
        fl_xm = np.concatenate([np.ones((self.nz, self.ny, 1), dtype=bool), fluid[:, :, :-1]], axis=2)
        fl_yp = np.concatenate([fluid[:, 1:, :], np.zeros((self.nz, 1, self.nx), dtype=bool)], axis=1)
        fl_ym = np.concatenate([np.zeros((self.nz, 1, self.nx), dtype=bool), fluid[:, :-1, :]], axis=1)
        fl_zp = np.concatenate([fluid[1:, :, :], np.ones((1, self.ny, self.nx), dtype=bool)], axis=0)
        fl_zm = np.concatenate([np.ones((1, self.ny, self.nx), dtype=bool), fluid[:-1, :, :]], axis=0)

        ru_xp = np.concatenate([ru[:, :, 1:], ru[:, :, -1:]], axis=2)
        ru_xm = np.concatenate([ru[:, :, :1], ru[:, :, :-1]], axis=2)
        rw_yp = np.concatenate([rw[:, 1:, :], np.zeros((self.nz, 1, self.nx), dtype=np.float64)], axis=1)
        rw_ym = np.concatenate([np.zeros((self.nz, 1, self.nx), dtype=np.float64), rw[:, :-1, :]], axis=1)
        rv_zp = np.concatenate([rv[1:, :, :], rv[-1:, :, :]], axis=0)
        rv_zm = np.concatenate([rv[:1, :, :], rv[:-1, :, :]], axis=0)

        fx_p = np.where(fl_xp, 0.5 * (ru + ru_xp), 0.0)
        fx_m = np.where(fl_xm, 0.5 * (ru + ru_xm), 0.0)
        fy_p = np.where(fl_yp, 0.5 * (rw + rw_yp), 0.0)
        fy_m = np.where(fl_ym, 0.5 * (rw + rw_ym), 0.0)
        fz_p = np.where(fl_zp, 0.5 * (rv + rv_zp), 0.0)
        fz_m = np.where(fl_zm, 0.5 * (rv + rv_zm), 0.0)
        mass_div = (fx_p - fx_m) / self.dx + (fy_p - fy_m) / self.dy + (fz_p - fz_m) / self.dz
        mass_div_f = mass_div[fluid]

        # Fase 4.2: divergencia másica con interpolación de caras Rhie-Chow (acopla grad_1h(p) compacto con Poisson)
        pres = np.frombuffer(self.pres.read(), dtype=np.float32).reshape(self.nz, self.ny, self.nx).astype(np.float64)
        p_xp = np.concatenate([pres[:, :, 1:], np.zeros((self.nz, self.ny, 1), dtype=np.float64)], axis=2)
        p_xm = np.concatenate([np.zeros((self.nz, self.ny, 1), dtype=np.float64), pres[:, :, :-1]], axis=2)
        p_yp = np.concatenate([pres[:, 1:, :], np.zeros((self.nz, 1, self.nx), dtype=np.float64)], axis=1)
        p_ym = np.concatenate([np.zeros((self.nz, 1, self.nx), dtype=np.float64), pres[:, :-1, :]], axis=1)
        p_zp = np.concatenate([pres[1:, :, :], np.zeros((1, self.ny, self.nx), dtype=np.float64)], axis=0)
        p_zm = np.concatenate([np.zeros((1, self.ny, self.nx), dtype=np.float64), pres[:-1, :, :]], axis=0)

        gxp = np.where(fl_xp, (p_xp - pres) / self.dx, 0.0)
        gxm = np.where(fl_xm, (pres - p_xm) / self.dx, 0.0)
        gyp = np.where(fl_yp, (p_yp - pres) / self.dy, 0.0)
        gym = np.where(fl_ym, (pres - p_ym) / self.dy, 0.0)
        gzp = np.where(fl_zp, (p_zp - pres) / self.dz, 0.0)
        gzm = np.where(fl_zm, (pres - p_zm) / self.dz, 0.0)
        gx, gy, gz = 0.5 * (gxp + gxm), 0.5 * (gyp + gym), 0.5 * (gzp + gzm)

        gx_xp = np.concatenate([gx[:, :, 1:], gx[:, :, -1:]], axis=2)
        gx_xm = np.concatenate([gx[:, :, :1], gx[:, :, :-1]], axis=2)
        gy_yp = np.concatenate([gy[:, 1:, :], np.zeros((self.nz, 1, self.nx), dtype=np.float64)], axis=1)
        gy_ym = np.concatenate([np.zeros((self.nz, 1, self.nx), dtype=np.float64), gy[:, :-1, :]], axis=1)
        gz_zp = np.concatenate([gz[1:, :, :], gz[-1:, :, :]], axis=0)
        gz_zm = np.concatenate([gz[:1, :, :], gz[:-1, :, :]], axis=0)

        rc_fx_p = np.where(fl_xp, fx_p - (gxp - 0.5 * (gx + gx_xp)), 0.0)
        rc_fx_m = np.where(fl_xm, fx_m - (gxm - 0.5 * (gx + gx_xm)), 0.0)
        rc_fy_p = np.where(fl_yp, fy_p - (gyp - 0.5 * (gy + gy_yp)), 0.0)
        rc_fy_m = np.where(fl_ym, fy_m - (gym - 0.5 * (gy + gy_ym)), 0.0)
        rc_fz_p = np.where(fl_zp, fz_p - (gzp - 0.5 * (gz + gz_zp)), 0.0)
        rc_fz_m = np.where(fl_zm, fz_m - (gzm - 0.5 * (gz + gz_zm)), 0.0)
        rc_mass_div = (rc_fx_p - rc_fx_m) / self.dx + (rc_fy_p - rc_fy_m) / self.dy + (rc_fz_p - rc_fz_m) / self.dz
        rc_mass_div_f = rc_mass_div[fluid]

        cfl_3d = self.dt_sim * (np.abs(u) / self.dx + np.abs(w) / self.dy + np.abs(v) / self.dz)
        cfl_max = float(np.max(cfl_3d[fluid])) if n_fluid else 0.0

        th_p = thermo[..., 0]
        qv = thermo[..., 1]
        qc = thermo[..., 2]
        qi = thermo[..., 3]
        q_tot = qv + qc + qi + qr

        dv = self.dx * self.dy * self.dz
        rho_3d = rho0[None, :, None]

        def _water_stats(arr: np.ndarray) -> dict[str, float]:
            af = arr[fluid]
            mass_kg = float(np.sum((arr * rho_3d)[fluid]) * dv)
            return {
                "mean_kgkg": float(af.mean()) if n_fluid else 0.0,
                "mean_gkg": float(af.mean() * 1000.0) if n_fluid else 0.0,
                "max_gkg": float(af.max() * 1000.0) if n_fluid else 0.0,
                "min_kgkg": float(af.min()) if n_fluid else 0.0,
                "volume_integral_m3_kgkg": float(af.sum() * dv),
                "approx_mass_kg": mass_kg,
            }

        # Perfiles verticales medios sobre celdas fluidas
        temp_k = np.clip((th0[None, :, None] + th_p) * exner[None, :, None], 190.0, 330.0)
        qsw = qsat_water_np(temp_k, p0_hpa[None, :, None])
        rh_pct = 100.0 * qv / np.maximum(qsw, 1e-8)

        profiles = {
            "z_agl_m": [],
            "n_fluid": [],
            "theta_p_mean_k": [],
            "qv_mean_gkg": [],
            "rh_mean_pct": [],
            "qc_mean_gkg": [],
            "qi_mean_gkg": [],
            "qr_mean_gkg": [],
        }
        for j in range(self.ny):
            m = fluid[:, j, :]
            cnt = int(m.sum())
            profiles["z_agl_m"].append(float(y_centers[j]))
            profiles["n_fluid"].append(cnt)
            if cnt > 0:
                profiles["theta_p_mean_k"].append(float(th_p[:, j, :][m].mean()))
                profiles["qv_mean_gkg"].append(float(qv[:, j, :][m].mean() * 1000.0))
                profiles["rh_mean_pct"].append(float(rh_pct[:, j, :][m].mean()))
                profiles["qc_mean_gkg"].append(float(qc[:, j, :][m].mean() * 1000.0))
                profiles["qi_mean_gkg"].append(float(qi[:, j, :][m].mean() * 1000.0))
                profiles["qr_mean_gkg"].append(float(qr[:, j, :][m].mean() * 1000.0))
            else:
                for k in ("theta_p_mean_k", "qv_mean_gkg", "rh_mean_pct", "qc_mean_gkg", "qi_mean_gkg", "qr_mean_gkg"):
                    profiles[k].append(0.0)

        # Cobertura (tanto CS_COVER como dominio completo)
        self.update_cover_feedback()
        split_y = max(2, min(int(3000.0 / self.dy), self.ny - 2))
        q_cond = np.where(fluid, qc + qi, 0.0)
        low_col = np.max(q_cond[:, 1:split_y, :], axis=1) > CLOUD_VISIBLE
        mid_col = np.max(q_cond[:, split_y:self.ny - 1, :], axis=1) > CLOUD_VISIBLE
        tot_col = low_col | mid_col

        # Fase 2.5: conteo de celdas fluidas que alcanzan los recortes activos y los antiguos (±10 K, ±0.25 m/s^2)
        qv0_3d = env[2, :, 1][None, :, None]
        buoy_3d = G_ACCEL * (
            th_p / np.maximum(th0[None, :, None], 200.0) + 0.608 * (qv - qv0_3d) - qc - qi - qr
        )
        eps_c = 1e-4
        clamps = {
            "limits": {
                "theta_p_k": float(THETA_P_CLAMP),
                "buoyancy_ms2": float(BUOY_CLAMP),
                "uv_ms": float(UV_CLAMP),
                "w_ms": float(W_CLAMP),
            },
            "theta_p_hits": int(np.sum(np.abs(th_p[fluid]) >= THETA_P_CLAMP - eps_c)),
            "theta_p_ge_10k": int(np.sum(np.abs(th_p[fluid]) >= 10.0 - eps_c)),
            "buoyancy_hits": int(np.sum(np.abs(buoy_3d[fluid]) >= BUOY_CLAMP - eps_c)),
            "buoyancy_ge_025": int(np.sum(np.abs(buoy_3d[fluid]) >= 0.25 - eps_c)),
            "uv_hits": int(np.sum((np.abs(u[fluid]) >= UV_CLAMP - eps_c) | (np.abs(v[fluid]) >= UV_CLAMP - eps_c))),
            "w_hits": int(np.sum(np.abs(w[fluid]) >= W_CLAMP - eps_c)),
            "max_abs_theta_p_k": float(np.max(np.abs(th_p[fluid]))) if n_fluid else 0.0,
            "max_abs_buoyancy_ms2": float(np.max(np.abs(buoy_3d[fluid]))) if n_fluid else 0.0,
        }

        has_nan = bool(
            np.isnan(vel).any() or np.isnan(thermo).any() or np.isnan(qr).any()
        )

        mg_hist = self.last_mg_residuals
        if mg_hist:
            mg_info = {
                "cycles_run": int(mg_hist[-1]["cycle"]),
                "max_cycles": int(self.mg_max_cycles),
                "tol_rel": float(self.mg_tol_rel),
                "tol_abs": float(self.mg_tol_abs),
                "rhs_l2": float(mg_hist[0]["rhs_l2"]),
                "initial_l2": float(mg_hist[0]["l2"]),
                "initial_rel": float(mg_hist[0]["rel"]),
                "final_l2": float(mg_hist[-1]["l2"]),
                "final_rel": float(mg_hist[-1]["rel"]),
                "final_max_abs": float(mg_hist[-1]["max_abs"]),
                "history": mg_hist,
            }
        else:
            mg_info = {
                "cycles_run": int(self.mg_max_cycles) if not self.mg_adaptive else 0,
                "max_cycles": int(self.mg_max_cycles),
                "tol_rel": float(self.mg_tol_rel),
                "tol_abs": float(self.mg_tol_abs),
                "rhs_l2": 0.0,
                "initial_l2": 0.0,
                "initial_rel": 0.0,
                "final_l2": 0.0,
                "final_rel": 0.0,
                "final_max_abs": 0.0,
                "history": [],
            }

        forcing_info = {
            "mode": self.sim_mode,
            "mode_label": SIM_MODE_LABELS.get(self.sim_mode, self.sim_mode),
            "sim_time_s": float(self.sim_time_s),
            "sim_time_scale": float(self.sim_time_scale),
            "forcing_enabled": bool(self.forcing_enabled),
            "nudge_enabled": bool(self.forcing_enabled and self.nudge_enabled),
            "use_goes": bool(self.forcing_enabled and self.nudge_enabled and self.use_goes),
            "cover_feedback_enabled": bool(self.forcing_enabled and self.cover_feedback_enabled),
            "bias": [float(self.bias[0]), float(self.bias[1])],
            "layers": dict(self.layer_derivation),
        }

        return {
            "clamps": clamps,
            "forcing": forcing_info,
            "multigrid": mg_info,
            "grid": {"nx": self.nx, "ny": self.ny, "nz": self.nz, "dx_m": self.dx, "dy_m": self.dy, "dz_m": self.dz, "n_fluid": n_fluid},
            "step_count": int(self.step_count),
            "has_nan": has_nan,
            "max_abs_w_ms": float(np.max(np.abs(w[fluid]))) if n_fluid else 0.0,
            "max_speed_ms": float(np.max(np.sqrt(u[fluid]**2 + w[fluid]**2 + v[fluid]**2))) if n_fluid else 0.0,
            "cfl_max": cfl_max,
            "divergence": {
                "l2_s_inv": float(np.linalg.norm(div_f)) if n_fluid else 0.0,
                "rms_s_inv": float(np.sqrt(np.mean(div_f ** 2))) if n_fluid else 0.0,
                "max_abs_s_inv": float(np.max(np.abs(div_f))) if n_fluid else 0.0,
                "mass_l2_kg_m3_s": float(np.linalg.norm(mass_div_f)) if n_fluid else 0.0,
                "mass_rms_kg_m3_s": float(np.sqrt(np.mean(mass_div_f ** 2))) if n_fluid else 0.0,
                "mass_max_abs_kg_m3_s": float(np.max(np.abs(mass_div_f))) if n_fluid else 0.0,
                "rhie_chow_mass_l2_kg_m3_s": float(np.linalg.norm(rc_mass_div_f)) if n_fluid else 0.0,
                "rhie_chow_mass_rms_kg_m3_s": float(np.sqrt(np.mean(rc_mass_div_f ** 2))) if n_fluid else 0.0,
                "rhie_chow_mass_max_abs_kg_m3_s": float(np.max(np.abs(rc_mass_div_f))) if n_fluid else 0.0,
            },
            "water": {
                "qv": _water_stats(qv),
                "qc": _water_stats(qc),
                "qi": _water_stats(qi),
                "qr": _water_stats(qr),
                "total": _water_stats(q_tot),
                "surface_precip": {
                    "mean_mm": float(fields["surf_precip_mm"].mean()),
                    "max_mm": float(fields["surf_precip_mm"].max()),
                    "min_mm": float(fields["surf_precip_mm"].min()),
                    "total_mass_kg": float(np.sum(fields["surf_precip_mm"].astype(np.float64)) * self.dx * self.dz),
                },
            },
            "coverage": {
                "sim_cover_low": float(self.sim_cover[0]),
                "sim_cover_mid": float(self.sim_cover[1]),
                "domain_cover_low": float(low_col.mean()),
                "domain_cover_mid": float(mid_col.mean()),
                "domain_cover_total": float(tot_col.mean()),
            },
            "profiles": profiles,
        }

    def ensure_fbos(self, size: tuple[int, int], scale: float, temporal: bool) -> None:
        key = (size, round(scale, 2), temporal)
        if key == self.fb_key:
            return
        for obj in self.fb_objs:
            obj.release()
        self.fb_key = key
        w, h = max(size[0], 16), max(size[1], 16)
        cw = (w + 1) // 2 if temporal else max(int(w * scale), 16)
        ch = (h + 1) // 2 if temporal else max(int(h * scale), 16)

        self.t_scene = self.ctx.texture((w, h), 4, dtype="f2")
        self.r_depth = self.ctx.depth_renderbuffer((w, h))
        self.f_scene = self.ctx.framebuffer(color_attachments=[self.t_scene], depth_attachment=self.r_depth)

        self.t_cloud_raw = self.ctx.texture((cw, ch), 4, dtype="f2")
        self.t_dist_raw = self.ctx.texture((cw, ch), 1, dtype="f2")
        self.f_cloud = self.ctx.framebuffer(color_attachments=[self.t_cloud_raw, self.t_dist_raw])

        self.t_hist_col = [self.ctx.texture((w, h), 4, dtype="f2"), self.ctx.texture((w, h), 4, dtype="f2")]
        self.t_hist_dist = [self.ctx.texture((w, h), 1, dtype="f2"), self.ctx.texture((w, h), 1, dtype="f2")]
        self.f_hist = [
            self.ctx.framebuffer(color_attachments=[self.t_hist_col[0], self.t_hist_dist[0]]),
            self.ctx.framebuffer(color_attachments=[self.t_hist_col[1], self.t_hist_dist[1]]),
        ]
        for t in (self.t_scene, self.t_cloud_raw, self.t_dist_raw, *self.t_hist_col, *self.t_hist_dist):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False

        self.fb_objs = [
            self.f_scene, self.f_cloud, *self.f_hist, self.r_depth,
            self.t_scene, self.t_cloud_raw, self.t_dist_raw, *self.t_hist_col, *self.t_hist_dist,
        ]
        self.hist_valid = False

    def render(self, size: tuple[int, int], scale: float, temporal: bool, uniforms: dict,
               view_proj: np.ndarray, prev_vp: np.ndarray, sun_y: float, alt_asl: float,
               hud_tex, show_hud: bool, target_fbo=None, profile_passes: bool = False) -> None:
        self.ensure_fbos(size, scale, temporal)
        prof: dict[str, float] = {}

        def _t_mark():
            if profile_passes:
                self.ctx.finish()
                return time.perf_counter()
            return 0.0

        t_tot0 = _t_mark()

        lkey = (round(sun_y, 3), round(alt_asl / 120.0))
        t0 = t_tot0
        if lkey != self.lut_key:
            self.lut_key = lkey
            self.f_lut.use()
            self.ctx.viewport = (0, 0, 192, 108)
            set_uniforms(self.p_lut, {"uSunY": float(sun_y), "uAltitude": float(alt_asl)})
            self.v_lut.render(vertices=3)
        t1 = _t_mark()
        if profile_passes:
            prof["lut_ms"] = (t1 - t0) * 1000.0

        self.cloud_snap[1 - self.ci].use(0)
        self.cloud_snap[self.ci].use(1)
        self.t_noise.use(2); self.t_lut[0].use(3); self.t_lut[1].use(4); self.t_terrain.use(5)
        common = {"uCloudPrev": 0, "uCloudCurr": 1, "uNoise": 2, "uLutR": 3, "uLutM": 4, "uTerrain": 5}

        self.f_scene.use()
        self.ctx.viewport = (0, 0, size[0], size[1])
        self.ctx.clear(depth=1.0)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.t_goes_reg.use(6)
        set_uniforms(self.p_sky, {
            **common, **uniforms, "uGoesReg": 6,
            "uCirrusAlt": float(self.atmos.cirrus_alt_m),
            "uUpperWindDir": self.upper_wind_dir,
            "uUseGoes": 1 if self.use_goes else 0,
        })
        self.v_sky.render(vertices=3)
        t2 = _t_mark()
        if profile_passes:
            prof["sky_ms"] = (t2 - t1) * 1000.0

        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_func = "<"
        self.t_biomes.use(6)
        set_uniforms(self.p_terr, {**common, **uniforms, "uBiomes": 6, "uViewProj": view_proj.T})
        self.vao_terr.render(moderngl.TRIANGLES)
        self.ctx.disable(moderngl.DEPTH_TEST)
        t3 = _t_mark()
        if profile_passes:
            prof["terrain_ms"] = (t3 - t2) * 1000.0

        bayer = ((0, 0), (1, 1), (1, 0), (0, 1))[self.frame_idx & 3]
        self.f_cloud.use()
        self.ctx.viewport = (0, 0, self.f_cloud.width, self.f_cloud.height)
        self.t_scene.use(6)
        set_uniforms(self.p_cloud, {
            **common, **uniforms, "uScene": 6,
            "uTemporal": 1 if temporal else 0, "uBayerOff": bayer,
            "uFullSize": (float(size[0]), float(size[1])),
        })
        self.v_cloud.render(vertices=3)
        t4 = _t_mark()
        if profile_passes:
            prof["clouds_ms"] = (t4 - t3) * 1000.0

        if temporal:
            hn = 1 - self.hi
            self.f_hist[hn].use()
            self.ctx.viewport = (0, 0, size[0], size[1])
            self.t_cloud_raw.use(6); self.t_dist_raw.use(7)
            self.t_hist_col[self.hi].use(8); self.t_hist_dist[self.hi].use(9)
            set_uniforms(self.p_res, {
                **common, **uniforms,
                "uQuarterCol": 6, "uQuarterDist": 7, "uHistCol": 8, "uHistDist": 9,
                "uPrevViewProj": prev_vp.T, "uBayerOff": bayer,
                "uFullSize": (float(size[0]), float(size[1])),
                "uHistValid": 1 if self.hist_valid else 0,
            })
            self.v_res.render(vertices=3)
            self.hi = hn
            self.hist_valid = True
            cloud_col_tex, cloud_dist_tex = self.t_hist_col[self.hi], self.t_hist_dist[self.hi]
        else:
            cloud_col_tex, cloud_dist_tex = self.t_cloud_raw, self.t_dist_raw
        t5 = _t_mark()
        if profile_passes:
            prof["temporal_ms"] = (t5 - t4) * 1000.0

        (target_fbo if target_fbo is not None else self.ctx.screen).use()
        self.ctx.viewport = (0, 0, size[0], size[1])
        self.t_scene.use(6); cloud_col_tex.use(7); cloud_dist_tex.use(8)
        (hud_tex if hud_tex is not None else self.t_dummy_hud).use(9)
        set_uniforms(self.p_comp, {
            "uScene": 6, "uClouds": 7, "uCloudDist": 8, "uHudTex": 9,
            "uExposure": uniforms["uExposure"], "uShowHud": 1 if show_hud else 0,
            "uTemporal": 1 if temporal else 0, "uFullSize": (float(size[0]), float(size[1])),
        })
        self.v_comp.render(vertices=3)
        t6 = _t_mark()
        if profile_passes:
            prof["composite_ms"] = (t6 - t5) * 1000.0
            prof["total_ms"] = (t6 - t_tot0) * 1000.0
            self.last_render_profile = prof
        self.frame_idx += 1


# =============================================================================
# 8. CÁMARA (MIRADOR DE TURI -> CUENCA + CAJAS) Y BUCLE PRINCIPAL
# =============================================================================

class Camera:
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.pos = np.array((400.0, 420.0, 3200.0), dtype=np.float64)
        self.yaw, self.pitch = 328.0, 7.5

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        fwd = np.array((math.sin(y) * math.cos(p), math.sin(p), -math.cos(y) * math.cos(p)))
        right = np.array((math.cos(y), 0.0, math.sin(y)))
        return right, np.cross(right, fwd), fwd

    def view_proj(self, aspect: float) -> np.ndarray:
        right, up, fwd = self.basis()
        V = np.eye(4, dtype=np.float64)
        V[0, :3], V[0, 3] = right, -np.dot(right, self.pos)
        V[1, :3], V[1, 3] = up, -np.dot(up, self.pos)
        V[2, :3], V[2, 3] = -fwd, np.dot(fwd, self.pos)

        f = 1.0 / math.tan(math.radians(FOV_Y) * 0.5)
        P = np.zeros((4, 4), dtype=np.float64)
        P[0, 0], P[1, 1] = f / max(aspect, 1e-4), f
        P[2, 2] = (Z_FAR + Z_NEAR) / (Z_NEAR - Z_FAR)
        P[2, 3] = (2.0 * Z_FAR * Z_NEAR) / (Z_NEAR - Z_FAR)
        P[3, 2] = -1.0
        return P @ V

    def look(self, dx: float, dy: float) -> None:
        self.yaw = (self.yaw + 0.16 * dx) % 360.0
        self.pitch = min(max(self.pitch - 0.16 * dy, -88.0), 88.0)

    def move(self, keys, dt: float, engine: GPUCloudObservatory) -> None:
        right, _, fwd = self.basis()
        fast = 4.0 if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) else 1.0
        step = (
            fwd * (keys[pygame.K_w] - keys[pygame.K_s])
            + right * (keys[pygame.K_d] - keys[pygame.K_a])
            + np.array((0.0, 1.0, 0.0)) * (keys[pygame.K_r] - keys[pygame.K_f])
        )
        self.pos += 650.0 * fast * dt * step
        lim = 0.47 * TERRAIN_SPAN
        self.pos[0] = min(max(self.pos[0], -lim), lim)
        self.pos[2] = min(max(self.pos[2], -lim), lim)
        floor_h = engine.terrain_height_at(self.pos[0], self.pos[2]) + 35.0
        self.pos[1] = min(max(self.pos[1], floor_h), 14_500.0)


def run_headless(
    static_path: str,
    live_path: str,
    when: datetime,
    steps: int = WARMUP_STEPS,
    render_frames: int = 4,
    size: tuple[int, int] = WIN_SIZE,
    scale: float = 0.75,
    temporal: bool = True,
    detail: bool = True,
    cam_pos: tuple[float, float, float] | None = None,
    cam_yaw: float | None = None,
    cam_pitch: float | None = None,
    mode: str = "assimilation",
    time_scale: float = DEFAULT_TIME_SCALE,
    render_mode: str = "aesthetic",
    metrics_out: str | None = None,
    capture_out: str | None = None,
) -> dict:
    """Ejecuta N pasos de física y render opcional sin ventana (modo headless determinista)."""
    terrain_rgba, biomes_rgba, valley_asl, max_h = load_static_gis(static_path)
    live_atmos = load_live_atmos(valley_asl, live_path)

    ctx = create_headless_context()
    try:
        gl_renderer = ctx.info.get("GL_RENDERER", "unknown")
        gl_version = ctx.info.get("GL_VERSION", "unknown")
        engine = GPUCloudObservatory(ctx, terrain_rgba, biomes_rgba, valley_asl, max_h, live_atmos)
        engine.sim_time_scale = float(np.clip(time_scale, 1.0, 240.0))
        if mode != "assimilation":
            engine.set_mode(mode, reinit=True)

        env = compute_environment(when, valley_asl, engine.atmos.cirrus_alt_m)
        sun_y = float(env["sun_y"])

        ctx.finish()
        step_times_ms: list[float] = []
        t_phys_start = time.perf_counter()
        for _ in range(steps):
            t_s0 = time.perf_counter()
            engine.step_physics(sun_y)
            ctx.finish()
            step_times_ms.append((time.perf_counter() - t_s0) * 1000.0)
        total_phys_ms = (time.perf_counter() - t_phys_start) * 1000.0

        diag = engine.compute_diagnostics()

        # Render offscreen determinista con cámara y fecha/hora fijas
        render_times_ms: list[float] = []
        pass_profiles: list[dict[str, float]] = []
        n_frames = max(int(render_frames), 1 if capture_out else 0)
        camera = Camera()
        if cam_pos is not None:
            camera.pos = np.array(cam_pos, dtype=np.float64)
        else:
            camera.pos[1] = max(camera.pos[1], engine.terrain_height_at(camera.pos[0], camera.pos[2]) + 140.0)
        if cam_yaw is not None:
            camera.yaw = float(cam_yaw)
        if cam_pitch is not None:
            camera.pitch = float(cam_pitch)

        if n_frames > 0:
            w, h = int(size[0]), int(size[1])
            color_out = ctx.texture((w, h), 4, dtype="f1")
            out_fbo = ctx.framebuffer(color_attachments=[color_out])
            try:
                aspect = w / float(h)
                vp = camera.view_proj(aspect)
                prev_vp = vp.copy()
                right, up, fwd = camera.basis()
                tan_y = math.tan(math.radians(FOV_Y) * 0.5)

                jl = min(int(engine.low_layer[0] / DY), NY - 1)
                sim_t = float(engine.step_count * DT_SIM)
                drift = (np.array((engine.U_prof[jl], 0.12, engine.W_prof[jl])) * sim_t) % NOISE_TILE_M
                cirrus_drift = (np.array((engine.U_prof[-1], engine.W_prof[-1])) * sim_t) % (240_000.0, 240_000.0)

                uniforms = dict(env["uniforms"])
                uniforms.update({
                    "uDomain": (LX, LY, LZ), "uCamPos": camera.pos,
                    "uCamRot": np.vstack((right, up, -fwd)), "uTan": (tan_y * aspect, tan_y),
                    "uBlend": 1.0, "uDetail": int(detail), "uRenderMode": 1 if render_mode == "physical" else 0,
                    "uDrift": drift, "uCirrusDrift": cirrus_drift,
                    "uCirrusCover": float(engine.atmos.high), "uCirrusThr": float(engine.cirrus_thr),
                    "uTime": float(sim_t % 1000.0),
                })

                ctx.finish()
                for _ in range(n_frames):
                    t_r0 = time.perf_counter()
                    engine.render(
                        (w, h), scale, temporal, uniforms, vp, prev_vp,
                        sun_y, valley_asl + camera.pos[1], None, False,
                        target_fbo=out_fbo, profile_passes=True,
                    )
                    ctx.finish()
                    render_times_ms.append((time.perf_counter() - t_r0) * 1000.0)
                    if engine.last_render_profile:
                        pass_profiles.append(dict(engine.last_render_profile))
                    prev_vp = vp

                if capture_out:
                    os.makedirs(os.path.dirname(os.path.abspath(capture_out)), exist_ok=True)
                    raw = out_fbo.read(components=3)
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3))[::-1, :, :]
                    try:
                        from PIL import Image
                        Image.fromarray(arr, mode="RGB").save(capture_out)
                    except ImportError:
                        img = pygame.image.frombuffer(arr.tobytes(), (w, h), "RGB")
                        pygame.image.save(img, capture_out)
            finally:
                out_fbo.release()
                color_out.release()

        st_arr = np.array(step_times_ms, dtype=np.float64) if step_times_ms else np.zeros(1)
        rt_arr = np.array(render_times_ms, dtype=np.float64) if render_times_ms else np.array([], dtype=np.float64)
        render_ms_mean = float(rt_arr.mean()) if rt_arr.size else None
        render_ms_p99 = float(np.percentile(rt_arr, 99)) if rt_arr.size else None
        render_fps = float(1000.0 / render_ms_mean) if (render_ms_mean and render_ms_mean > 0.0) else None
        render_fps_p1 = float(1000.0 / render_ms_p99) if (render_ms_p99 and render_ms_p99 > 0.0) else None
        render_passes_mean = {}
        if pass_profiles:
            for k_p in pass_profiles[0].keys():
                render_passes_mean[k_p] = float(np.mean([p[k_p] for p in pass_profiles]))

        result = {
            "meta": {
                "gl_renderer": gl_renderer,
                "gl_version": gl_version,
                "static_npz": os.path.abspath(static_path),
                "live_npz": os.path.abspath(live_path),
                "datetime_iso": when.isoformat(),
                "steps": int(steps),
                "dt_sim_s": float(DT_SIM),
                "sim_mode": engine.sim_mode,
                "sim_time_s": float(engine.sim_time_s),
                "sim_time_scale": float(engine.sim_time_scale),
                "camera": {
                    "pos_m": [float(v) for v in camera.pos],
                    "yaw_deg": float(camera.yaw),
                    "pitch_deg": float(camera.pitch),
                },
                "render_config": {
                    "width": int(size[0]),
                    "height": int(size[1]),
                    "scale": float(scale),
                    "temporal": bool(temporal),
                    "detail": bool(detail),
                    "frames": int(n_frames),
                },
            },
            "timing": {
                "step_ms_mean": float(st_arr.mean()) if step_times_ms else 0.0,
                "step_ms_median": float(np.median(st_arr)) if step_times_ms else 0.0,
                "step_ms_p95": float(np.percentile(st_arr, 95)) if step_times_ms else 0.0,
                "step_ms_min": float(st_arr.min()) if step_times_ms else 0.0,
                "step_ms_max": float(st_arr.max()) if step_times_ms else 0.0,
                "total_phys_ms": float(total_phys_ms),
                "render_ms_mean": render_ms_mean,
                "render_ms_p99": render_ms_p99,
                "render_fps": render_fps,
                "render_fps_p1": render_fps_p1,
                "render_passes_ms": render_passes_mean,
                "render_mode": render_mode,
            },
            "diagnostics": diag,
        }

        if metrics_out:
            os.makedirs(os.path.dirname(os.path.abspath(metrics_out)), exist_ok=True)
            with open(metrics_out, "w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=2)
        return result
    finally:
        ctx.release()


def main() -> None:
    ap = argparse.ArgumentParser(description="Observatorio Atmosférico 3D GPU conectado a datos reales de Cuenca")
    ap.add_argument("--refresh", action="store_true", help="Actualizar GOES-19 + Open-Meteo antes de abrir")
    ap.add_argument("--hora", type=float, help="Hora local inicial (0..24), ej. 17.3")
    ap.add_argument("--datetime", type=str, help="Fecha y hora fijas ISO-8601 (ej. 2026-03-20T15:00:00-05:00)")
    ap.add_argument("--static-npz", type=str, default=STATIC_NPZ, help="Ruta a cuenca_static_gis.npz")
    ap.add_argument("--live-npz", type=str, default=LIVE_NPZ, help="Ruta a cuenca_live_atmos.npz")
    ap.add_argument("--synthetic", action="store_true", help="Genera y usa datos sintéticos deterministas sin internet")
    ap.add_argument("--headless", action="store_true", help="Ejecuta sin ventana (contexto OpenGL standalone)")
    ap.add_argument("--steps", type=int, default=WARMUP_STEPS, help="Pasos de física en modo headless")
    ap.add_argument("--render-frames", type=int, default=4, help="Fotogramas a renderizar en modo headless")
    ap.add_argument("--width", type=int, default=WIN_SIZE[0], help="Ancho de render en modo headless")
    ap.add_argument("--height", type=int, default=WIN_SIZE[1], help="Alto de render en modo headless")
    ap.add_argument("--scale", type=float, default=0.75, help="Escala de nubes en modo headless (sin temporal)")
    ap.add_argument("--no-temporal", action="store_true", help="Desactiva reproyección temporal Bayer 2x2 en headless")
    ap.add_argument("--mode", type=str, choices=SIM_MODES, default="assimilation",
                    help="Modo de simulación: free (libre sin nudging), assimilation (Obs+GOES), artistic (manual)")
    ap.add_argument("--time-scale", type=float, default=DEFAULT_TIME_SCALE,
                    help="Aceleración del tiempo simulado respecto al tiempo real (defecto: 91x)")
    ap.add_argument("--render-mode", type=str, choices=RENDER_MODES, default="aesthetic",
                    help="Modo óptico de nubes: aesthetic (0.27+esculpido) o physical (Mie puro)")
    ap.add_argument("--metrics-out", type=str, help="Ruta JSON donde guardar métricas de diagnóstico headless")
    ap.add_argument("--capture-out", type=str, help="Ruta PNG donde guardar captura de referencia headless")
    args = ap.parse_args()

    static_path, live_path = args.static_npz, args.live_npz
    if args.synthetic:
        from synthetic_data import DEFAULT_DATETIME_ISO, generate_synthetic_dataset
        synth_dir = os.path.join(BASE_DIR, "synthetic_data")
        dt_iso = args.datetime or DEFAULT_DATETIME_ISO
        static_path, live_path = generate_synthetic_dataset(synth_dir, stamp_iso=dt_iso)
        if args.datetime is None and args.hora is None:
            args.datetime = DEFAULT_DATETIME_ISO

    ensure_npz_exist(refresh=args.refresh, static_path=static_path, live_path=live_path)
    terrain_rgba, biomes_rgba, valley_asl, max_h = load_static_gis(static_path)
    live_atmos = load_live_atmos(valley_asl, live_path)

    print(f"[GIS] {os.path.basename(static_path)} ({terrain_rgba.shape[1]}x{terrain_rgba.shape[0]}) | Valle: {valley_asl:.0f} m ASL | Cima máx: +{max_h:.0f} m")
    print(f"[Obs {live_atmos.stamp}] {describe_atmos(live_atmos)}")
    print(f"[GOES-19] {live_atmos.goes_file}")

    fixed_base_dt = parse_fixed_datetime(args.datetime) if args.datetime else None
    now = fixed_base_dt if fixed_base_dt is not None else datetime.now(TZ_EC)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    hour_offset = 0.0 if args.hora is None else (midnight + timedelta(hours=args.hora) - now).total_seconds() / 3600.0

    if args.headless:
        when_fixed = now + timedelta(hours=hour_offset)
        res = run_headless(
            static_path=static_path,
            live_path=live_path,
            when=when_fixed,
            steps=args.steps,
            render_frames=args.render_frames,
            size=(args.width, args.height),
            scale=args.scale,
            temporal=not args.no_temporal,
            mode=args.mode,
            time_scale=args.time_scale,
            render_mode=args.render_mode,
            metrics_out=args.metrics_out,
            capture_out=args.capture_out,
        )
        d = res["diagnostics"]
        t = res["timing"]
        print(f"[Headless] Renderer: {res['meta']['gl_renderer']} | {res['meta']['gl_version']}")
        print(
            f"[Headless] {args.steps} pasos: {t['step_ms_mean']:.2f} ms/paso "
            f"(med {t['step_ms_median']:.2f}, p95 {t['step_ms_p95']:.2f}) | "
            f"Render: {t['render_ms_mean']:.1f} ms ({t['render_fps']:.2f} FPS)"
            if t["render_ms_mean"] is not None else
            f"[Headless] {args.steps} pasos: {t['step_ms_mean']:.2f} ms/paso"
        )
        print(
            f"[Métricas] max|w|={d['max_abs_w_ms']:.4f} m/s | "
            f"div L2={d['divergence']['l2_s_inv']:.4e} s^-1, max={d['divergence']['max_abs_s_inv']:.4e} s^-1 | "
            f"q_tot={d['water']['total']['mean_gkg']:.4f} g/kg "
            f"(qv={d['water']['qv']['mean_gkg']:.4f}, qc={d['water']['qc']['mean_gkg']:.4f}, "
            f"qi={d['water']['qi']['mean_gkg']:.4f}, qr={d['water']['qr']['mean_gkg']:.4f}) | "
            f"Cob SimB/M={100*d['coverage']['sim_cover_low']:.1f}/{100*d['coverage']['sim_cover_mid']:.1f}%"
        )
        if args.metrics_out:
            print(f"[Headless] Métricas guardadas en {args.metrics_out}")
        if args.capture_out:
            print(f"[Headless] Captura guardada en {args.capture_out}")
        return

    pygame.init()
    for attr, val in (
        (pygame.GL_CONTEXT_MAJOR_VERSION, 4),
        (pygame.GL_CONTEXT_MINOR_VERSION, 3),
        (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE),
    ):
        pygame.display.gl_set_attribute(attr, val)
    pygame.display.set_mode(WIN_SIZE, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
    ctx = moderngl.create_context(require=430)
    print(f"[GPU] {ctx.info.get('GL_RENDERER', 'OpenGL')} | OpenGL {ctx.info.get('GL_VERSION', '')}")

    engine = GPUCloudObservatory(ctx, terrain_rgba, biomes_rgba, valley_asl, max_h, live_atmos)
    engine.async_readback = True
    engine.mg_check_every = 8
    engine.sim_time_scale = float(np.clip(args.time_scale, 1.0, 240.0))
    if args.mode != "assimilation":
        engine.set_mode(args.mode, reinit=True)
    hud = ObservatoryHUD(ctx)

    init_sun_y = float(sun_direction(now + timedelta(hours=hour_offset))[1])
    t0 = time.perf_counter()
    for _ in range(WARMUP_STEPS):
        engine.step_physics(init_sun_y)
    engine.update_cover_feedback()
    ctx.finish()
    print(f"[Física GPU] {WARMUP_STEPS} pasos ({NX}×{NY}×{NZ}, Fr={engine.lift:.2f}) en {(time.perf_counter()-t0)*1000:.0f} ms")
    hud.update(engine.read_column_probe(), engine.atmos, engine.sim_cover, "CENTRO", False, engine.sim_mode, engine.sim_time_s, engine.sim_time_scale)

    print(
        "\nControles:\n"
        "  W A S D + R/F     : Volar (Shift = x4, arrastrar clic izq. o C = mirar)\n"
        "  Q / E / T         : Hora solar atrás / adelante / hora real\n"
        "  1 / 2 / 3 / 4     : Render 0.5x / 0.75x / 1.0x / Temporal Bayer 2x2 (Nativo)\n"
        "  I / L / M / Esp   : HUD / Sonda (Centro vs Cámara) / Microdetalle / Pausar física\n"
        "  U                 : Actualizar GOES-19 + Open-Meteo en segundo plano\n"
        "  N / [ / ] / 0     : Modo (Libre/Asim/Artístico) / Velocidad tiempo x0.5, x2, 1x\n"
        "  G / H / V / B     : Menos nubes / Más nubes / Lluvia (Artístico) / Restaurar Asimilación\n"
        "  O / P / ESC       : Mirador de Turi / Captura PNG / Soltar ratón o salir\n"
    )

    camera = Camera()
    camera.pos[1] = max(camera.pos[1], engine.terrain_height_at(camera.pos[0], camera.pos[2]) + 140.0)
    prev_vp = camera.view_proj(WIN_SIZE[0] / WIN_SIZE[1])

    clock = pygame.time.Clock()
    temporal, scale, detail, show_hud = True, 0.75, True, True
    render_mode = args.render_mode
    probe_follow_cam = False
    paused = mouse_locked = dragging = False
    running, capture_path = True, None

    refresh_state = {"busy": False, "ready": None}

    def trigger_refresh():
        if refresh_state["busy"] or not os.path.exists(PIPELINE_SCRIPT):
            return
        refresh_state["busy"] = True
        def _worker():
            try:
                subprocess.run([sys.executable, PIPELINE_SCRIPT], check=True)
                refresh_state["ready"] = load_live_atmos(valley_asl)
                print("[Datos] GOES-19 + Open-Meteo actualizados en vivo.")
            except Exception as exc:
                print(f"[Datos] Error al actualizar ({exc}).")
            finally:
                refresh_state["busy"] = False
        threading.Thread(target=_worker, daemon=True).start()

    phys_interval = 1.0 / PHYS_HZ
    phys_accum, phys_ms_ema, hud_timer, title_timer = 0.0, 2.0, 0.0, 0.0
    drift, cirrus_drift = np.zeros(3), np.zeros(2)
    started = time.perf_counter()
    env_key = None
    env = compute_environment(now + timedelta(hours=hour_offset), valley_asl, engine.atmos.cirrus_alt_m)

    while running:
        dt = min(clock.tick(144) / 1000.0, 0.1)

        if refresh_state["ready"] is not None:
            live_atmos = refresh_state["ready"]
            refresh_state["ready"] = None
            engine.use_goes = True
            engine.set_atmos(live_atmos, reinit=False)

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                dragging = True; pygame.mouse.get_rel()
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
                dragging = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k == pygame.K_ESCAPE:
                    if mouse_locked:
                        mouse_locked = False; pygame.event.set_grab(False); pygame.mouse.set_visible(True)
                    else:
                        running = False
                elif k == pygame.K_c:
                    mouse_locked = not mouse_locked
                    pygame.event.set_grab(mouse_locked); pygame.mouse.set_visible(not mouse_locked); pygame.mouse.get_rel()
                elif k == pygame.K_SPACE:
                    paused = not paused
                elif k == pygame.K_i:
                    show_hud = not show_hud
                elif k == pygame.K_l:
                    probe_follow_cam = not probe_follow_cam
                    hud.history.clear()
                elif k == pygame.K_m:
                    detail = not detail
                elif k == pygame.K_u:
                    trigger_refresh()
                elif k == pygame.K_1:
                    temporal, scale = False, 0.50
                elif k == pygame.K_2:
                    temporal, scale = False, 0.75
                elif k == pygame.K_3:
                    temporal, scale = False, 1.00
                elif k == pygame.K_4:
                    temporal = True
                elif k == pygame.K_t:
                    hour_offset = 0.0
                elif k == pygame.K_o:
                    camera.reset()
                    camera.pos[1] = max(camera.pos[1], engine.terrain_height_at(camera.pos[0], camera.pos[2]) + 140.0)
                elif k == pygame.K_p:
                    capture_path = f"cuenca_obs_{datetime.now():%Y%m%d_%H%M%S}.png"
                elif k == pygame.K_k:
                    render_mode = "physical" if render_mode == "aesthetic" else "aesthetic"
                    engine.hist_valid = False
                    print(f"[Render] Modo óptico -> {render_mode.upper()}")
                elif k == pygame.K_n:
                    idx = (SIM_MODES.index(engine.sim_mode) + 1) % len(SIM_MODES)
                    engine.set_mode(SIM_MODES[idx], reinit=False)
                elif k == pygame.K_LEFTBRACKET:
                    engine.sim_time_scale = max(1.0, engine.sim_time_scale * 0.5)
                elif k == pygame.K_RIGHTBRACKET:
                    engine.sim_time_scale = min(240.0, engine.sim_time_scale * 2.0)
                elif k == pygame.K_0:
                    engine.sim_time_scale = 1.0
                elif k in (pygame.K_g, pygame.K_h):
                    d_cov = -0.15 if k == pygame.K_g else 0.15
                    a = engine.atmos
                    engine.set_mode("artistic", reinit=False)
                    engine.set_atmos(replace(
                        a, low=min(max(a.low + d_cov, 0.0), 0.96),
                        mid=min(max(a.mid + d_cov, 0.0), 0.96),
                        high=min(max(a.high + d_cov, 0.0), 0.98), source="Manual"
                    ), reinit=False)
                elif k == pygame.K_v:
                    a = engine.atmos
                    engine.set_mode("artistic", reinit=False)
                    engine.set_atmos(replace(a, precip_mm=0.0 if a.precip_mm > 0.5 else 2.2, source="Manual"), reinit=False)
                elif k == pygame.K_b:
                    engine.set_mode("assimilation", reinit=False)
                    engine.set_atmos(live_atmos, reinit=False)

        width, height = pygame.display.get_window_size()
        if width < 16 or height < 16:
            time.sleep(0.05)
            continue

        if mouse_locked or dragging:
            camera.look(*pygame.mouse.get_rel())
        else:
            pygame.mouse.get_rel()

        keys = pygame.key.get_pressed()
        fast = 4.0 if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) else 1.0
        hour_offset += (keys[pygame.K_e] - keys[pygame.K_q]) * 0.65 * fast * dt
        camera.move(keys, dt, engine)

        when = datetime.now(TZ_EC) + timedelta(hours=hour_offset)
        ek = int(when.timestamp() // 2)
        if ek != env_key:
            env_key = ek
            env = compute_environment(when, valley_asl, engine.atmos.cirrus_alt_m)

        phys_interval = DT_SIM / max(engine.sim_time_scale, 1.0)
        if not paused:
            phys_accum += dt
            if phys_accum >= phys_interval:
                phys_accum = min(phys_accum - phys_interval, phys_interval)
                ms = engine.step_physics(env["sun_y"])
                phys_ms_ema = 0.88 * phys_ms_ema + 0.12 * ms
            jl = min(int(engine.low_layer[0] / DY), NY - 1)
            sim_dt = engine.sim_time_scale * dt
            drift = (drift + np.array((engine.U_prof[jl], 0.12, engine.W_prof[jl])) * sim_dt) % NOISE_TILE_M
            cirrus_drift = (cirrus_drift + np.array((engine.U_prof[-1], engine.W_prof[-1])) * sim_dt) % (240_000.0, 240_000.0)

        hud_timer += dt
        if show_hud and hud_timer >= 0.18:
            hud_timer = 0.0
            if probe_follow_cam:
                probe_data = engine.read_column_probe((camera.pos[0], camera.pos[2]))
                p_lbl = f"CAM {camera.pos[0]/1000:+.1f},{camera.pos[2]/1000:+.1f}km"
            else:
                probe_data = engine.read_column_probe(None)
                p_lbl = "CENTRO"
            hud.update(probe_data, engine.atmos, engine.sim_cover, p_lbl, refresh_state["busy"], engine.sim_mode, engine.sim_time_s, engine.sim_time_scale)

        aspect = width / float(height)
        vp = camera.view_proj(aspect)
        right, up, fwd = camera.basis()
        tan_y = math.tan(math.radians(FOV_Y) * 0.5)

        uniforms = dict(env["uniforms"])
        uniforms.update({
            "uDomain": (LX, LY, LZ), "uCamPos": camera.pos,
            "uCamRot": np.vstack((right, up, -fwd)), "uTan": (tan_y * aspect, tan_y),
            "uBlend": float(min(max(phys_accum / phys_interval, 0.0), 1.0)),
            "uDetail": int(detail), "uRenderMode": 1 if render_mode == "physical" else 0, "uDrift": drift, "uCirrusDrift": cirrus_drift,
            "uCirrusCover": float(engine.atmos.high), "uCirrusThr": float(engine.cirrus_thr),
            "uTime": float((time.perf_counter() - started) % 1000.0),
        })

        engine.render(
            (width, height), scale, temporal, uniforms, vp, prev_vp,
            env["sun_y"], valley_asl + camera.pos[1], hud.tex, show_hud
        )
        prev_vp = vp

        if capture_path:
            px_bytes = ctx.screen.read(viewport=(0, 0, width, height), components=3)
            img = pygame.image.frombuffer(px_bytes, (width, height), "RGB")
            pygame.image.save(pygame.transform.flip(img, False, True), capture_path)
            print(f"[Captura] Guardada en {capture_path}")
            capture_path = None

        pygame.display.flip()

        title_timer += dt
        if title_timer >= 0.4:
            title_timer = 0.0
            mode_tag = "Bayer2x2" if temporal else f"{scale:.2f}x"
            st = "PAUSA" if paused else f"GPU {phys_ms_ema:.1f}ms"
            sc_l, sc_m = engine.sim_cover
            if abs(hour_offset) > 1e-3:
                time_tag = f"Sol {when:%H:%M} [{hour_offset:+.1f}h] (Obs {engine.atmos.stamp})"
            else:
                time_tag = f"Sol {when:%H:%M} (Obs {engine.atmos.stamp})"
            pygame.display.set_caption(
                f"Cuenca 3D [{SIM_MODE_LABELS.get(engine.sim_mode, engine.sim_mode)}] "
                f"{engine.sim_time_scale:.0f}x (+{engine.sim_time_s/60:.1f}m) | {time_tag} | "
                f"{clock.get_fps():.0f} FPS | {st} | {mode_tag} | "
                f"Mod B/M {100*sc_l:.0f}/{100*sc_m:.0f}% | {describe_atmos(engine.atmos)}"
            )

    pygame.quit()


if __name__ == "__main__":
    main()