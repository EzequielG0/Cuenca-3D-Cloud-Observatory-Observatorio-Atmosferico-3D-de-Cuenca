#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
synthetic_data.py — Generador determinista de archivos .npz sintéticos pequeños
para pruebas offline y línea base reproducible de Sim_Nubes.py (Fase 0.2).

No requiere acceso a internet ni dependencias externas más allá de NumPy.
Todas las fórmulas son analíticas y 100% deterministas (sin estado aleatorio global).
"""
from __future__ import annotations

import argparse
import os
import numpy as np

from cuenca_sim.constants import (
    EPS_GAS,
    ES_A_HPA,
    ES_B_WATER,
    ES_C_WATER,
    G_ACCEL,
    RD,
)

DEFAULT_DATETIME_ISO = "2026-03-20T15:00:00-05:00"
DEFAULT_VALLEY_ASL = 2550.0


def _es_water_hpa(t_c: np.ndarray) -> np.ndarray:
    tc = np.clip(t_c, -75.0, 55.0)
    return ES_A_HPA * np.exp((ES_B_WATER * tc) / (tc + ES_C_WATER))


def _dewpoint_from_t_rh(t_c: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    rh = np.clip(rh_pct / 100.0, 0.01, 1.0)
    gam = np.log(rh) + (ES_B_WATER * t_c) / (ES_C_WATER + t_c)
    return (ES_C_WATER * gam) / (ES_B_WATER - gam)


def generate_synthetic_static_gis(
    path: str,
    grid_n: int = 64,
    span_m: float = 40_000.0,
    valley_asl: float = DEFAULT_VALLEY_ASL,
) -> dict[str, np.ndarray]:
    """Genera un archivo cuenca_static_gis.npz sintético, pequeño y determinista."""
    coords = np.linspace(-0.5 * span_m, 0.5 * span_m, grid_n, dtype=np.float32)
    xx, zz = np.meshgrid(coords, coords)  # x=Este, z=Sur
    xn = xx / (0.5 * span_m)
    zn = zz / (0.5 * span_m)

    # Topografía analítica inspirada en el valle de Cuenca y el macizo del Cajas al oeste:
    # - Cordillera occidental (x < 0): hasta ~1350 m AGL
    # - Valle central alrededor de (0, 0): ~0-120 m AGL
    # - Estribaciones orientales (x > 0): hasta ~600 m AGL
    west_ridge = 1150.0 * np.exp(-((xn + 0.65) ** 2) / 0.22) * (
        0.78 + 0.22 * np.cos(2.0 * np.pi * zn)
    )
    east_hills = 520.0 * np.exp(-((xn - 0.72) ** 2) / 0.20) * (
        0.80 + 0.20 * np.sin(2.0 * np.pi * zn + 0.5)
    )
    turi_hill = 220.0 * np.exp(-((xn - 0.04) ** 2 + (zn - 0.16) ** 2) / 0.025)
    undulation = 85.0 * (
        0.5 + 0.5 * np.sin(3.0 * np.pi * xn + 0.4) * np.cos(2.0 * np.pi * zn - 0.3)
    )
    valley_floor = 1.0 - 0.85 * np.exp(-(xn ** 2 + zn ** 2) / 0.08)
    elevation_agl = np.maximum(
        (west_ridge + east_hills + turi_hill + undulation * valley_floor), 0.0
    ).astype(np.float32)
    elevation_asl = (elevation_agl + valley_asl).astype(np.float32)

    # Máscaras de cobertura deterministas
    r_center = np.hypot(xn, zn)
    urban_mask = np.clip(np.exp(-((r_center / 0.18) ** 2)), 0.0, 1.0).astype(np.float32)
    water_mask = np.clip(
        np.exp(-(((zn - 0.04 * np.sin(3.0 * xn)) / 0.025) ** 2)) * (elevation_agl < 220.0),
        0.0,
        1.0,
    ).astype(np.float32)
    paramo_mask = np.clip((elevation_agl - 900.0) / 350.0, 0.0, 1.0).astype(np.float32)
    forest_mask = np.clip(
        np.exp(-(((elevation_agl - 550.0) / 320.0) ** 2)) * (1.0 - urban_mask),
        0.0,
        1.0,
    ).astype(np.float32)
    crop_mask = np.clip(
        (1.0 - urban_mask - paramo_mask - forest_mask - water_mask) * 0.6,
        0.0,
        1.0,
    ).astype(np.float32)
    shrub_mask = np.clip(
        (1.0 - urban_mask - paramo_mask - forest_mask - water_mask - crop_mask) * 0.5,
        0.0,
        1.0,
    ).astype(np.float32)
    albedo = np.clip(
        0.18 - 0.05 * forest_mask + 0.04 * urban_mask - 0.08 * water_mask + 0.03 * paramo_mask,
        0.06,
        0.35,
    ).astype(np.float32)
    heat_weight = np.clip(
        0.85 + 0.45 * urban_mask - 0.35 * water_mask - 0.15 * forest_mask,
        0.30,
        1.40,
    ).astype(np.float32)

    static = {
        "schema_ver": np.int32(2),
        "elevation_asl": elevation_asl,
        "elevation_agl": elevation_agl,
        "valley_asl": np.float32(valley_asl),
        "domain_min_asl": np.float32(float(elevation_asl.min())),
        "z_ref_asl": np.float32(float(valley_asl)),
        "urban_mask": urban_mask,
        "water_mask": water_mask,
        "forest_mask": forest_mask,
        "shrub_mask": shrub_mask,
        "crop_mask": crop_mask,
        "paramo_mask": paramo_mask,
        "albedo": albedo,
        "heat_weight": heat_weight,
        "span_m": np.float32(span_m),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **static)
    return static


def generate_synthetic_live_atmos(
    path: str,
    grid_n: int = 64,
    reg_n: int = 32,
    valley_asl: float = DEFAULT_VALLEY_ASL,
    stamp_iso: str = DEFAULT_DATETIME_ISO,
) -> dict[str, np.ndarray]:
    """Genera un archivo cuenca_live_atmos.npz sintético, pequeño y determinista."""
    z_agl = np.linspace(0.0, 12_000.0, 25, dtype=np.float64)

    # Perfil térmico típico de Cuenca (gradiente ~6.5 K/km; 0°C ~ 2.5 km AGL; -24°C ~ 6.2 km AGL)
    t_c = 16.5 - 6.5 * (z_agl / 1000.0)
    t_k = t_c + 273.15

    # Presión hidrostática exacta a partir de p0 = 750 hPa (2550 m ASL)
    p_hpa = np.empty_like(z_agl)
    p_hpa[0] = 750.0
    for i in range(1, len(z_agl)):
        dz = z_agl[i] - z_agl[i - 1]
        t_mean = 0.5 * (t_k[i] + t_k[i - 1])
        p_hpa[i] = p_hpa[i - 1] * np.exp(-G_ACCEL * dz / (RD * t_mean))

    # Perfil de humedad relativa con capa baja húmeda y capa media húmeda
    rh_pct = (
        58.0
        + 26.0 * np.exp(-(((z_agl - 1600.0) / 900.0) ** 2))
        + 22.0 * np.exp(-(((z_agl - 4200.0) / 1100.0) ** 2))
        - 18.0 * np.clip((z_agl - 7500.0) / 4500.0, 0.0, 1.0)
    )
    rh_pct = np.clip(rh_pct, 20.0, 92.0)
    td_c = _dewpoint_from_t_rh(t_c, rh_pct)

    # Perfil de viento (alisios del este moderados con cizalladura suave)
    u_ms = -3.0 - 4.5 * np.tanh(z_agl / 3500.0)
    v_ms = -0.8 + 1.8 * np.sin(np.pi * z_agl / 12_000.0)

    # Nivel de congelación (0 °C) y LCL aproximado (Espy: 125 * (T - Td))
    freeze_agl_m = float(np.interp(0.0, t_c[::-1], z_agl[::-1]))
    lcl_agl_m = float(np.clip(125.0 * (t_c[0] - td_c[0]), 600.0, 2200.0))

    # Campos GOES-19 locales sintéticos deterministas (grid_n x grid_n)
    lin = np.linspace(-1.0, 1.0, grid_n, dtype=np.float32)
    xx, zz = np.meshgrid(lin, lin)
    cloud_field = (
        0.55 * np.exp(-((xx + 0.35) ** 2 + (zz + 0.15) ** 2) / 0.28)
        + 0.45 * np.exp(-((xx - 0.25) ** 2 + (zz - 0.20) ** 2) / 0.22)
        + 0.25 * (0.5 + 0.5 * np.sin(2.5 * np.pi * xx) * np.cos(2.0 * np.pi * zz))
    )
    goes_cloud_mask = np.clip((cloud_field - 0.32) / 0.45, 0.0, 1.0).astype(np.float32)
    goes_low_mid_mask = np.clip(goes_cloud_mask * 0.90, 0.0, 1.0).astype(np.float32)
    goes_cth_agl_m = np.where(
        goes_cloud_mask > 0.25,
        2200.0 + 2600.0 * goes_cloud_mask + 450.0 * np.sin(np.pi * xx),
        0.0,
    ).astype(np.float32)
    goes_tau_opt = (goes_cloud_mask * 22.0).astype(np.float32)
    goes_high_mask = (goes_cth_agl_m > 6200.0).astype(np.float32)

    # Campos GOES-19 regionales sintéticos deterministas (reg_n x reg_n)
    rlin = np.linspace(-1.0, 1.0, reg_n, dtype=np.float32)
    rx, rz = np.meshgrid(rlin, rlin)
    reg_blob = np.exp(-((rx + 0.2) ** 2 + (rz - 0.1) ** 2) / 0.45)
    goes_tb_reg_k = (278.0 - 34.0 * reg_blob).astype(np.float32)
    goes_ht_reg_asl_m = (valley_asl + 4500.0 + 3800.0 * reg_blob).astype(np.float32)
    goes_bcm_reg = np.clip(reg_blob, 0.0, 1.0).astype(np.float32)

    live = {
        "schema_ver": np.int32(2),
        "stamp": np.array(stamp_iso[:16]),
        "goes_c13_file": np.array("SYNTHETIC_GOES19_C13_DETERMINISTIC.nc"),
        "z_agl_m": z_agl.astype(np.float32),
        "p_hpa": p_hpa.astype(np.float32),
        "t_c": t_c.astype(np.float32),
        "td_c": td_c.astype(np.float32),
        "rh_pct": rh_pct.astype(np.float32),
        "u_ms": u_ms.astype(np.float32),
        "v_ms": v_ms.astype(np.float32),
        "precip_mm": np.float32(0.25),
        "cloud_low": np.float32(0.45),
        "cloud_mid": np.float32(0.35),
        "cloud_high": np.float32(0.25),
        "lcl_agl_m": np.float32(lcl_agl_m),
        "freeze_agl_m": np.float32(freeze_agl_m),
        "cape_jkg": np.float32(420.0),
        "cin_jkg": np.float32(-15.0),
        "goes_cloud_mask": goes_cloud_mask,
        "goes_low_mid_mask": goes_low_mid_mask,
        "goes_cth_agl_m": goes_cth_agl_m,
        "goes_tau_opt": goes_tau_opt,
        "goes_high_mask": goes_high_mask,
        "goes_tb_reg_k": goes_tb_reg_k,
        "goes_ht_reg_asl_m": goes_ht_reg_asl_m,
        "goes_bcm_reg": goes_bcm_reg,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **live)
    return live


def generate_synthetic_dataset(
    out_dir: str,
    grid_n: int = 64,
    reg_n: int = 32,
    stamp_iso: str = DEFAULT_DATETIME_ISO,
) -> tuple[str, str]:
    """Genera ambos archivos .npz sintéticos en out_dir y devuelve (static_path, live_path)."""
    os.makedirs(out_dir, exist_ok=True)
    static_path = os.path.join(out_dir, "synthetic_static_gis.npz")
    live_path = os.path.join(out_dir, "synthetic_live_atmos.npz")
    generate_synthetic_static_gis(static_path, grid_n=grid_n)
    generate_synthetic_live_atmos(live_path, grid_n=grid_n, reg_n=reg_n, stamp_iso=stamp_iso)
    return static_path, live_path




def generate_regime_dataset(
    out_dir: str,
    regime: str,
    grid_n: int = 64,
    reg_n: int = 32,
    valley_asl: float = DEFAULT_VALLEY_ASL,
):
    """Fase 9.3: Genera un dataset sintético determinista y su observación independiente
    (`EvaluationObs`) para 5 regímenes atmosféricos de Cuenca:
    - clear_morning, clear_night, stratiform_morning, convective_afternoon, stratiform_night.
    """
    from cuenca_sim.validation import EvaluationObs

    specs = {
        "clear_morning": {
            "local_iso": "2026-03-20T08:00:00-05:00",
            "utc_iso": "2026-03-20T13:00:00+00:00",
            "t_surf": 14.5, "lapse": 6.2e-3, "inv_k": 0.0,
            "rh_base": 36.0, "rh_amp": 0.0, "rh_z0": 2000.0, "rh_w": 700.0,
            "u0": -2.0, "v0": 0.8, "cape": 40.0, "cin": -60.0,
            "obs_cov": 0.05, "obs_cbh": None, "obs_prec": 0.0,
        },
        "clear_night": {
            "local_iso": "2026-03-20T22:30:00-05:00",
            "utc_iso": "2026-03-21T03:30:00+00:00",
            "t_surf": 10.5, "lapse": 6.0e-3, "inv_k": 1.8,
            "rh_base": 42.0, "rh_amp": 0.0, "rh_z0": 2000.0, "rh_w": 700.0,
            "u0": -1.5, "v0": 0.5, "cape": 10.0, "cin": -90.0,
            "obs_cov": 0.0, "obs_cbh": None, "obs_prec": 0.0,
        },
        "stratiform_morning": {
            "local_iso": "2026-03-21T07:30:00-05:00",
            "utc_iso": "2026-03-21T12:30:00+00:00",
            "t_surf": 13.0, "lapse": 5.6e-3, "inv_k": 0.0,
            "rh_base": 72.0, "rh_amp": 30.0, "rh_z0": 2000.0, "rh_w": 850.0,
            "u0": -3.2, "v0": 1.0, "cape": 180.0, "cin": -20.0,
            "obs_cov": 0.85, "obs_cbh": 1200.0, "obs_prec": 0.2,
        },
        "convective_afternoon": {
            "local_iso": "2026-03-21T15:00:00-05:00",
            "utc_iso": "2026-03-21T20:00:00+00:00",
            "t_surf": 22.0, "lapse": 7.6e-3, "inv_k": 0.0,
            "rh_base": 78.0, "rh_amp": 26.0, "rh_z0": 2800.0, "rh_w": 1650.0,
            "u0": -4.5, "v0": 1.8, "cape": 1250.0, "cin": -5.0,
            "obs_cov": 0.85, "obs_cbh": 1000.0, "obs_prec": 2.5,
        },
        "stratiform_night": {
            "local_iso": "2026-03-21T21:00:00-05:00",
            "utc_iso": "2026-03-22T02:00:00+00:00",
            "t_surf": 12.5, "lapse": 5.5e-3, "inv_k": 0.5,
            "rh_base": 70.0, "rh_amp": 31.5, "rh_z0": 2200.0, "rh_w": 850.0,
            "u0": -2.8, "v0": 0.9, "cape": 110.0, "cin": -35.0,
            "obs_cov": 0.80, "obs_cbh": 1400.0, "obs_prec": 0.1,
        },
    }
    if regime not in specs:
        raise ValueError(f"Régimen desconocido '{regime}'. Válidos: {tuple(specs)}")

    sp = specs[regime]
    os.makedirs(out_dir, exist_ok=True)
    static_path = os.path.join(out_dir, f"{regime}_static_gis.npz")
    live_path = os.path.join(out_dir, f"{regime}_live_atmos.npz")
    generate_synthetic_static_gis(static_path, grid_n=grid_n, valley_asl=valley_asl)

    z_agl = np.linspace(0.0, 9500.0, 32, dtype=np.float64)
    t_c = sp["t_surf"] - sp["lapse"] * z_agl
    if sp["inv_k"] > 0.0:
        t_c = t_c - sp["inv_k"] * np.exp(-z_agl / 250.0)
    t_k = t_c + 273.15

    p_hpa = np.empty_like(z_agl)
    p_hpa[0] = 755.0
    for i in range(1, len(z_agl)):
        dz = z_agl[i] - z_agl[i - 1]
        tm = 0.5 * (t_k[i] + t_k[i - 1])
        p_hpa[i] = p_hpa[i - 1] * np.exp(-G_ACCEL * dz / (RD * tm))

    rh_pct = np.clip(
        sp["rh_base"]
        + sp["rh_amp"] * np.exp(-0.5 * ((z_agl - sp["rh_z0"]) / sp["rh_w"]) ** 2)
        - 18.0 * np.clip((z_agl - 6200.0) / 3000.0, 0.0, 1.0),
        12.0,
        104.0,
    )
    td_c = _dewpoint_from_t_rh(t_c, np.minimum(rh_pct, 100.0))
    u_ms = sp["u0"] - 3.5 * np.tanh(z_agl / 4500.0)
    v_ms = sp["v0"] * np.cos(z_agl / 3200.0)

    lcl_agl_m = float(np.clip(125.0 * (t_c[0] - td_c[0]), 350.0, 3500.0))
    idx_f = np.where(t_c <= 0.0)[0]
    freeze_agl_m = float(z_agl[idx_f[0]]) if idx_f.size else 2500.0

    # GOES-19 en cero/neutro para garantizar que en modo 'free' no hay dependencia alguna de GOES
    zeros_loc = np.zeros((grid_n, grid_n), dtype=np.float32)
    zeros_reg = np.zeros((reg_n, reg_n), dtype=np.float32)

    live = {
        "schema_ver": np.int32(3),
        "stamp": np.array(sp["local_iso"][:16]),
        "generated_utc": np.array(sp["utc_iso"]),
        "goes_c13_file": np.array(f"SYNTHETIC_REGIME_{regime.upper()}.nc"),
        "z_agl_m": z_agl.astype(np.float32),
        "p_hpa": p_hpa.astype(np.float32),
        "t_c": t_c.astype(np.float32),
        "td_c": td_c.astype(np.float32),
        "rh_pct": rh_pct.astype(np.float32),
        "u_ms": u_ms.astype(np.float32),
        "v_ms": v_ms.astype(np.float32),
        "precip_mm": np.float32(sp["obs_prec"]),
        "cloud_low": np.float32(sp["obs_cov"]),
        "cloud_mid": np.float32(sp["obs_cov"] * 0.6),
        "cloud_high": np.float32(0.15 if sp["obs_cov"] > 0.5 else 0.0),
        "lcl_agl_m": np.float32(lcl_agl_m),
        "freeze_agl_m": np.float32(freeze_agl_m),
        "cape_jkg": np.float32(sp["cape"]),
        "cin_jkg": np.float32(sp["cin"]),
        "goes_cloud_mask": zeros_loc,
        "goes_low_mid_mask": zeros_loc,
        "goes_cth_agl_m": zeros_loc,
        "goes_tau_opt": zeros_loc,
        "goes_high_mask": zeros_loc,
        "goes_tb_reg_k": np.full((reg_n, reg_n), 285.0, dtype=np.float32),
        "goes_ht_reg_asl_m": np.full((reg_n, reg_n), valley_asl, dtype=np.float32),
        "goes_bcm_reg": zeros_reg,
    }
    np.savez_compressed(live_path, **live)

    obs = EvaluationObs(
        source_id=f"synthetic_independent_eval_{regime}",
        timestamp_utc=sp["utc_iso"],
        regime=regime,
        t_2m_c=float(t_c[0]),
        td_2m_c=float(td_c[0]),
        rh_2m_pct=float(rh_pct[0]),
        wind_speed_ms=float(np.hypot(u_ms[0], v_ms[0])),
        cloud_cover_frac=float(sp["obs_cov"]),
        cbh_agl_m=sp["obs_cbh"],
        precip_mm_hr=float(sp["obs_prec"]),
        metadata={"local_datetime_iso": sp["local_iso"]},
    )
    return static_path, live_path, obs


def main() -> None:
    ap = argparse.ArgumentParser(description="Genera datos sintéticos .npz deterministas para Sim_Nubes.py")
    ap.add_argument("--out-dir", default="synthetic_data", help="Directorio de salida para los .npz")
    ap.add_argument("--grid-n", type=int, default=64, help="Resolución de malla local (default: 64)")
    ap.add_argument("--reg-n", type=int, default=32, help="Resolución de malla regional (default: 32)")
    ap.add_argument("--datetime", default=DEFAULT_DATETIME_ISO, help="Marca temporal ISO-8601")
    args = ap.parse_args()

    s_path, l_path = generate_synthetic_dataset(args.out_dir, args.grid_n, args.reg_n, args.datetime)
    s_kb = os.path.getsize(s_path) / 1024.0
    l_kb = os.path.getsize(l_path) / 1024.0
    print(f"[Sintético] Static: {s_path} ({s_kb:.1f} KiB)")
    print(f"[Sintético] Live:   {l_path} ({l_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
