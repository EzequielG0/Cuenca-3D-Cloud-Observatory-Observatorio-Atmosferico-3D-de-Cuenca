#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pruebas físicas de aceptación de la Fase 2 (Termodinámica y estratificación).

Todas las pruebas dinámicas se ejecutan con forzamientos, amortiguamientos,
esponjas y microfísica desactivados y terreno plano (h = 0):
1. Atmósfera en reposo y horizontalmente homogénea: |w| ~ 0.
2. Parcela seca desplazada en perfil estable: oscila con periodo 2*pi/N (error < 10 %).
3. Parcela seca ascendente: se enfría a ~9.8 K/km (Gamma_d = g/cp = 9.767 K/km).
4. Burbuja térmica en atmósfera neutra: asciende de forma aproximadamente simétrica.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import Sim_Nubes as sim
from synthetic_data import generate_synthetic_dataset


def _make_ideal_engine(
    ctx,
    tmp_path: Path,
    *,
    t0_surf_c: float = 16.5,
    lapse_k_per_km: float = 6.5,
    rh_const_pct: float = 0.0,
    p0_surf_hpa: float = 750.0,
    micro_enabled: bool = False,
) -> sim.GPUCloudObservatory:
    """Construye un motor con terreno plano, perfil analítico exacto y sin forzamientos ni amortiguamientos."""
    s_path, l_path = generate_synthetic_dataset(str(tmp_path / "ideal_data"), grid_n=32, reg_n=16)
    terrain_rgba, biomes_rgba, valley_asl, _ = sim.load_static_gis(s_path)
    terrain_rgba[..., 0] = 0.0  # terreno plano h = 0

    atmos = sim.load_live_atmos(valley_asl, l_path)
    z = np.linspace(0.0, 12_000.0, 61, dtype=np.float64)
    t_c = t0_surf_c - lapse_k_per_km * (z / 1000.0)
    t_k = t_c + 273.15
    p_hpa = np.empty_like(z)
    p_hpa[0] = p0_surf_hpa
    for i in range(1, len(z)):
        dz = z[i] - z[i - 1]
        p_hpa[i] = p_hpa[i - 1] * math.exp(-sim.G_ACCEL * dz / (sim.RD * 0.5 * (t_k[i] + t_k[i - 1])))

    atmos.z_agl = z
    atmos.p_hpa = p_hpa
    atmos.t_c = t_c
    atmos.rh_pct = np.full_like(z, rh_const_pct)
    atmos.td_c = t_c - 30.0
    atmos.u_east = np.zeros_like(z)
    atmos.w_south = np.zeros_like(z)
    atmos.low = atmos.mid = atmos.high = 0.0
    atmos.precip_mm = 0.0
    atmos.cape = 0.0
    atmos.goes_local_rgba[...] = 0.0

    eng = sim.GPUCloudObservatory(ctx, terrain_rgba, biomes_rgba, valley_asl, 0.0, atmos)
    eng.use_goes = False
    eng.forcing_enabled = False
    eng.damping_enabled = False
    eng.sponge_enabled = False
    eng.microphysics_enabled = micro_enabled
    eng.set_atmos(atmos, reinit=True)
    return eng


def test_base_state_dtheta0_dz_and_unclipped_qv0(tmp_path: Path) -> None:
    """Verifica diferencias centradas/unilaterales de d(theta0)/dz y qv0_base sin recorte 0.81."""
    ctx = sim.create_headless_context()
    try:
        eng = _make_ideal_engine(ctx, tmp_path, t0_surf_c=16.5, lapse_k_per_km=6.5, rh_const_pct=90.0)
        th0 = eng.th0_prof
        dth0 = eng.dth0_dz_prof
        # Interior: centradas de 2o orden
        expected_int = (th0[2:] - th0[:-2]) / (2.0 * sim.DY)
        assert np.allclose(dth0[1:-1], expected_int, rtol=1e-12, atol=1e-12)
        # Extremos: unilaterales
        assert dth0[0] == pytest.approx((th0[1] - th0[0]) / sim.DY, rel=1e-12)
        assert dth0[-1] == pytest.approx((th0[-1] - th0[-2]) / sim.DY, rel=1e-12)
        # qv0_base usa RH=0.90 (no recortado a 0.81)
        env = eng.read_fields_3d()["env"]
        qvs0 = env[0, :, 3]
        qv0_base = env[2, :, 1]
        assert np.allclose(qv0_base / qvs0, 0.90, atol=1e-4)
    finally:
        ctx.release()


def test_quiescent_homogeneous_atmosphere_remains_at_rest(tmp_path: Path) -> None:
    """Aceptación 1: atmósfera en reposo y horizontalmente homogénea mantiene |w| ~ 0."""
    ctx = sim.create_headless_context()
    try:
        eng = _make_ideal_engine(ctx, tmp_path, t0_surf_c=16.5, lapse_k_per_km=6.5, rh_const_pct=70.0)
        for _ in range(20):
            eng.step_physics(0.0)
        diag = eng.compute_diagnostics()
        assert diag["has_nan"] is False
        assert diag["max_abs_w_ms"] < 1e-5, f"max|w|={diag['max_abs_w_ms']:.3e} m/s"
        assert diag["max_speed_ms"] < 1e-5
    finally:
        ctx.release()


def test_dry_parcel_brunt_vaisala_oscillation(tmp_path: Path) -> None:
    """Aceptación 2: parcela seca desplazada en perfil estable oscila con periodo 2*pi/N (< 10% error)."""
    ctx = sim.create_headless_context()
    try:
        # Perfil isotérmico T0 = 280 K -> d(theta0)/dz = (g/cp)*theta0/T0 -> N = g/sqrt(cp*T0) ~ 0.0185 s^-1
        # Periodo teórico T_BV = 2*pi/N ~ 339.6 s (~52.2 pasos de 6.5 s)
        eng = _make_ideal_engine(ctx, tmp_path, t0_surf_c=6.85, lapse_k_per_km=0.0, rh_const_pct=0.0)
        j_mid = sim.NY // 2
        n_bv = math.sqrt(sim.G_ACCEL * float(eng.dth0_dz_prof[j_mid]) / float(eng.th0_prof[j_mid]))
        t_bv_theory = 2.0 * math.pi / n_bv

        # Modo verticalmente alto (k_z << k_h) para que omega = N * k_h / sqrt(k_h^2 + k_z^2) ~ N:
        # perturbación cosenoidal en x (longitud de onda = LX/6 = 4 km -> k_h = 2*pi/4000)
        # y perfil vertical suave sin(pi * y / LY) (k_z = pi / 6400 -> k_h/sqrt(k_h^2+k_z^2) = 0.954)
        fields = eng.read_fields_3d()
        th = np.zeros_like(fields["thermo"])
        vel = np.zeros_like(fields["vel"])
        x = (np.arange(sim.NX) + 0.5) * sim.DX
        y = (np.arange(sim.NY) + 0.5) * sim.DY
        kx = 2.0 * math.pi / (sim.LX / 8.0)  # lambda_x = 3000 m -> k_h / sqrt(k_h^2 + k_z^2) = 0.973
        mode_x = np.cos(kx * x)
        mode_y = np.sin(math.pi * y / sim.LY)
        th[:, :, :, 0] = (0.5 * mode_y[None, :, None] * mode_x[None, None, :]).astype(np.float32)
        eng.thermo[eng.ti].write(th.tobytes())
        eng.vel[eng.vi].write(vel.tobytes())

        # Integrar ~1.5 periodos (80 pasos = 520 s) y medir cruces por cero de w en (z_mid, y_mid, x=0)
        ix0 = int(np.argmax(mode_x))
        w_series = []
        t_series = []
        for step in range(1, 81):
            eng.step_physics(0.0)
            f = eng.read_fields_3d()
            w_series.append(float(f["vel"][sim.NZ // 2, j_mid, ix0, 1]))
            t_series.append(step * sim.DT_SIM)

        # Detectar cruces por cero con interpolación lineal
        zeros: list[float] = []
        for i in range(len(w_series) - 1):
            w0, w1 = w_series[i], w_series[i + 1]
            if w0 * w1 < 0.0:
                frac = abs(w0) / (abs(w0) + abs(w1))
                zeros.append(t_series[i] + frac * sim.DT_SIM)

        assert len(zeros) >= 2, f"Se esperaban >=2 cruces por cero, obtenidos {len(zeros)}"
        t_measured = 2.0 * (zeros[1] - zeros[0])
        rel_err = abs(t_measured - t_bv_theory) / t_bv_theory
        print(f"[BV] T_theory={t_bv_theory:.1f} s, T_meas={t_measured:.1f} s, rel_err={100*rel_err:.2f}%")
        assert rel_err < 0.10, f"Error de periodo BV {100*rel_err:.2f}% >= 10%"
    finally:
        ctx.release()


def test_dry_rising_parcel_adiabatic_cooling_rate(tmp_path: Path) -> None:
    """Aceptación 3: parcela seca ascendente se enfría a ~9.8 K/km (g/cp = 9.767 K/km)."""
    ctx = sim.create_headless_context()
    try:
        # Atmósfera moderadamente estable seca (lapse = 6.5 K/km -> d(theta0)/dz ~ 3.5 K/km)
        eng = _make_ideal_engine(ctx, tmp_path, t0_surf_c=20.0, lapse_k_per_km=6.5, rh_const_pct=0.0)
        # Inyectar parcela caliente (theta' = +6 K, sigma_h = 800 m, sigma_z = 500 m) centrada en z = 1200 m
        fields = eng.read_fields_3d()
        th = np.zeros_like(fields["thermo"])
        x = (np.arange(sim.NX) + 0.5 - sim.NX / 2) * sim.DX
        y = (np.arange(sim.NY) + 0.5) * sim.DY
        z = (np.arange(sim.NZ) + 0.5 - sim.NZ / 2) * sim.DZ
        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
        r2 = (xx / 800.0) ** 2 + ((yy - 1200.0) / 500.0) ** 2 + (zz / 800.0) ** 2
        th[..., 0] = (6.0 * np.exp(-0.5 * r2)).astype(np.float32)
        eng.thermo[eng.ti].write(th.tobytes())

        env = eng.read_fields_3d()["env"]
        exner = env[0, :, 1].astype(np.float64)
        th0 = env[0, :, 2].astype(np.float64)

        # Temperatura inicial en el núcleo de la parcela (máximo de theta')
        j0 = int(np.argmax(th[sim.NZ // 2, :, sim.NX // 2, 0]))
        z0 = (j0 + 0.5) * sim.DY
        t_parcel_0 = (th0[j0] + float(th[sim.NZ // 2, j0, sim.NX // 2, 0])) * exner[j0]

        # Avanzar 26 pasos (~169 s) mientras la parcela asciende ~600-1000 m
        for _ in range(26):
            eng.step_physics(0.0)

        f = eng.read_fields_3d()
        col_thp = f["thermo"][sim.NZ // 2, :, sim.NX // 2, 0].astype(np.float64)
        col_theta = th0 + col_thp
        # Seguir el núcleo de mayor temperatura potencial total (con theta' > 0 en la zona de ascenso)
        j1 = int(np.argmax(col_thp))
        z1 = (j1 + 0.5) * sim.DY
        t_parcel_1 = col_theta[j1] * exner[j1]

        dz_km = (z1 - z0) / 1000.0
        assert dz_km > 0.3, f"La parcela no ascendió suficiente: dz={dz_km:.3f} km"
        cooling_rate_k_per_km = -(t_parcel_1 - t_parcel_0) / dz_km
        gamma_d = (sim.G_ACCEL / sim.CP) * 1000.0  # 9.7676 K/km
        print(f"[Adiabática] dz={dz_km:.3f} km, -dT/dz={cooling_rate_k_per_km:.2f} K/km (teórico {gamma_d:.2f} K/km)")
        assert abs(cooling_rate_k_per_km - gamma_d) < 1.2, (
            f"Tasa de enfriamiento {cooling_rate_k_per_km:.2f} K/km lejos de {gamma_d:.2f} K/km"
        )
    finally:
        ctx.release()


def test_neutral_atmosphere_thermal_bubble_rises_symmetrically(tmp_path: Path) -> None:
    """Aceptación 4: burbuja térmica en atmósfera neutra asciende de forma aproximadamente simétrica."""
    ctx = sim.create_headless_context()
    try:
        # Atmósfera neutra exacta: dT/dz = -g/cp = -9.7676 K/km -> d(theta0)/dz = 0
        gamma_d_k_per_km = (sim.G_ACCEL / sim.CP) * 1000.0
        eng = _make_ideal_engine(ctx, tmp_path, t0_surf_c=25.0, lapse_k_per_km=gamma_d_k_per_km, rh_const_pct=0.0)
        assert np.max(np.abs(eng.dth0_dz_prof)) < 1e-4

        fields = eng.read_fields_3d()
        th = np.zeros_like(fields["thermo"])
        x = (np.arange(sim.NX) + 0.5 - sim.NX / 2) * sim.DX
        y = (np.arange(sim.NY) + 0.5) * sim.DY
        z = (np.arange(sim.NZ) + 0.5 - sim.NZ / 2) * sim.DZ
        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
        r2 = (xx / 800.0) ** 2 + ((yy - 1400.0) / 500.0) ** 2 + (zz / 800.0) ** 2
        th[..., 0] = (4.0 * np.exp(-0.5 * r2)).astype(np.float32)
        eng.thermo[eng.ti].write(th.tobytes())

        def _z_cm(th_p: np.ndarray) -> float:
            pos = np.maximum(th_p, 0.0)
            return float(np.sum(pos * yy) / np.maximum(np.sum(pos), 1e-12))

        z_cm_0 = _z_cm(th[..., 0])
        for _ in range(32):
            eng.step_physics(0.0)

        f = eng.read_fields_3d()
        th_p = f["thermo"][..., 0].astype(np.float64)
        z_cm_1 = _z_cm(th_p)
        rise_m = z_cm_1 - z_cm_0

        # Simetría horizontal espejo en X y Z respecto al centro del dominio
        norm_th = float(np.linalg.norm(th_p))
        sym_err_x = float(np.linalg.norm(th_p - th_p[:, :, ::-1]) / max(norm_th, 1e-12))
        sym_err_z = float(np.linalg.norm(th_p - th_p[::-1, :, :]) / max(norm_th, 1e-12))
        print(f"[Burbuja] ascenso={rise_m:.1f} m, sym_err_x={sym_err_x:.4e}, sym_err_z={sym_err_z:.4e}")

        assert rise_m > 400.0, f"La burbuja apenas ascendió: {rise_m:.1f} m"
        assert sym_err_x < 0.05, f"Asimetría en X demasiado alta: {sym_err_x:.4f}"
        assert sym_err_z < 0.05, f"Asimetría en Z demasiado alta: {sym_err_z:.4f}"
    finally:
        ctx.release()
