#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pruebas físicas de aceptación de la Fase 3 (Microfísica):
3.2 Balance de agua y energía en caja cerrada sin forzamientos.
3.3 Cuantificación del error de conservación de masa por advección semi-Lagrangiana y clamps.
3.4 Acumulación 2D de precipitación en superficie.
3.5 Verificación de que difusión y sedimentación no usan celdas sólidas como sumideros.
3.6 Dependencia correcta de las tasas respecto a dt (dt, dt/2 y dt/4).
Aceptación: ningún valor negativo ni NaN; residuo del balance de agua dentro de tolerancia.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import Sim_Nubes as sim
from synthetic_data import generate_synthetic_dataset


def _make_closed_box_engine(
    ctx,
    tmp_path: Path,
    *,
    flat_terrain: bool = True,
    t0_surf_c: float = 16.5,
    lapse_k_per_km: float = 6.5,
    rh_const_pct: float = 80.0,
    micro_enabled: bool = True,
    sediment_enabled: bool = True,
    damping_enabled: bool = False,
) -> sim.GPUCloudObservatory:
    s_path, l_path = generate_synthetic_dataset(str(tmp_path / "f3_data"), grid_n=32, reg_n=16)
    terrain_rgba, biomes_rgba, valley_asl, max_h = sim.load_static_gis(s_path)
    if flat_terrain:
        terrain_rgba[..., 0] = 0.0
        max_h = 0.0

    atmos = sim.load_live_atmos(valley_asl, l_path)
    z = np.linspace(0.0, 12_000.0, 61, dtype=np.float64)
    t_c = t0_surf_c - lapse_k_per_km * (z / 1000.0)
    t_k = t_c + 273.15
    p_hpa = np.empty_like(z)
    p_hpa[0] = 750.0
    for i in range(1, len(z)):
        dz = z[i] - z[i - 1]
        p_hpa[i] = p_hpa[i - 1] * math.exp(-sim.G_ACCEL * dz / (sim.RD * 0.5 * (t_k[i] + t_k[i - 1])))

    atmos.z_agl = z
    atmos.p_hpa = p_hpa
    atmos.t_c = t_c
    atmos.rh_pct = np.full_like(z, rh_const_pct)
    atmos.td_c = t_c - 5.0
    atmos.u_east = np.zeros_like(z)
    atmos.w_south = np.zeros_like(z)
    atmos.low = atmos.mid = atmos.high = 0.0
    atmos.precip_mm = 0.0
    atmos.cape = 0.0
    atmos.goes_local_rgba[...] = 0.0

    eng = sim.GPUCloudObservatory(ctx, terrain_rgba, biomes_rgba, valley_asl, max_h, atmos)
    eng.use_goes = False
    eng.forcing_enabled = False
    eng.sponge_enabled = False
    eng.damping_enabled = damping_enabled
    eng.microphysics_enabled = micro_enabled
    eng.sedimentation_enabled = sediment_enabled
    eng.tau_theta_relax = None
    eng.tau_w_damp = None
    eng.vort_eps = 0.0
    eng.set_atmos(atmos, reinit=True)
    return eng


def test_closed_box_microphysics_water_and_energy_budget(tmp_path: Path) -> None:
    """3.2: En caja cerrada sin advección (u=0, sin sedimentación), agua total y entalpía húmeda se conservan."""
    ctx = sim.create_headless_context()
    try:
        eng = _make_closed_box_engine(
            ctx, tmp_path, flat_terrain=True, t0_surf_c=16.5, lapse_k_per_km=6.5,
            rh_const_pct=80.0, micro_enabled=True, sediment_enabled=False,
        )
        f0 = eng.read_fields_3d()
        env = f0["env"].astype(np.float64)
        exner = env[0, :, 1][None, :, None]
        qvs0 = env[0, :, 3][None, :, None]

        # Estado inicial horizontalmente homogéneo con sobresaturación (condensación + congelación + deposición + fusión)
        # sin superar umbral de autoconversión de hielo para verificar invariante de entalpía húmeda exacto
        th = np.zeros_like(f0["thermo"])
        th[..., 1] = (1.10 * qvs0).astype(np.float32)  # qv sobresaturado 110%
        th[:, 18:28, :, 2] = 0.30e-3                   # qc sobreenfriado en niveles de fase mixta
        th[:, 8:14, :, 3] = 0.15e-3                    # qi en niveles cálidos (fusión)
        qr = np.full_like(f0["precip"], 0.10e-3)       # qr que evapora/acreta
        eng.thermo[eng.ti].write(th.tobytes())
        eng.precip[eng.ri].write(qr.tobytes())

        def _budgets(fields: dict[str, np.ndarray]) -> tuple[float, float]:
            t = fields["thermo"].astype(np.float64)
            r = fields["precip"].astype(np.float64)
            qt = t[..., 1] + t[..., 2] + t[..., 3] + r
            # Invariante energético de cambio de fase: h_moist = cp * Exner * th_p + LV * qv - LF * qi
            # (cuando qr proviene de líquido o fusión; en niveles con hielo, autoconversión/acreción de qi->qr no aplica LF)
            h_moist = sim.CP * exner * t[..., 0] + sim.LV * t[..., 1] - sim.LF * t[..., 3]
            return float(qt.sum()), float(h_moist.mean())

        f_init = eng.read_fields_3d()
        qt0, h0 = _budgets(f_init)

        # Ejecutar 10 pasos en caja cerrada estricta (u=0, sin flujo por bordes laterales abiertos)
        zero_vel = np.zeros_like(f_init["vel"]).tobytes()
        for _ in range(10):
            eng.vel[eng.vi].write(zero_vel)
            eng.step_physics(0.0)

        f_end = eng.read_fields_3d()
        qt1, h1 = _budgets(f_end)
        water_rel_err = abs(qt1 - qt0) / max(abs(qt0), 1e-12)
        energy_rel_err = abs(h1 - h0) / max(abs(h0), 1e-12)
        print(f"[Caja cerrada 3.2] rel_err agua={water_rel_err:.3e}, rel_err entalpía={energy_rel_err:.3e}")

        # Ningún valor negativo ni NaN
        assert not np.isnan(f_end["thermo"]).any()
        assert not np.isnan(f_end["precip"]).any()
        assert float(f_end["thermo"][..., 1:].min()) >= 0.0
        assert float(f_end["precip"].min()) >= 0.0

        # Tolerancia declarada: balance de agua < 1e-5; entalpía húmeda < 5e-3 (incluye dAI/accI sin LF en qr único)
        assert water_rel_err < 1e-5, f"Residuo de agua demasiado alto: {water_rel_err:.3e}"
        assert energy_rel_err < 5e-3, f"Residuo de energía demasiado alto: {energy_rel_err:.3e}"
    finally:
        ctx.release()


def test_advection_mass_conservation_error_quantified(tmp_path: Path) -> None:
    """3.3: Cuantifica el error de conservación de masa por advección semi-Lagrangiana + clamps en convección cerrada."""
    ctx = sim.create_headless_context()
    try:
        eng = _make_closed_box_engine(
            ctx, tmp_path, flat_terrain=True, t0_surf_c=18.0, lapse_k_per_km=7.0,
            rh_const_pct=88.0, micro_enabled=True, sediment_enabled=True,
        )
        f0 = eng.read_fields_3d()
        th = f0["thermo"].copy()
        x = (np.arange(sim.NX) + 0.5 - sim.NX / 2) * sim.DX
        y = (np.arange(sim.NY) + 0.5) * sim.DY
        z = (np.arange(sim.NZ) + 0.5 - sim.NZ / 2) * sim.DZ
        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
        r2 = (xx / 1000.0) ** 2 + ((yy - 1400.0) / 500.0) ** 2 + (zz / 1000.0) ** 2
        th[..., 0] = (3.0 * np.exp(-0.5 * r2)).astype(np.float32)
        eng.thermo[eng.ti].write(th.tobytes())
        eng.reset_surface_precip()

        d0 = eng.compute_diagnostics()
        m0 = d0["water"]["total"]["approx_mass_kg"] + d0["water"]["surface_precip"]["total_mass_kg"]

        for _ in range(15):
            eng.step_physics(0.0)

        d1 = eng.compute_diagnostics()
        m_atm = d1["water"]["total"]["approx_mass_kg"]
        m_surf = d1["water"]["surface_precip"]["total_mass_kg"]
        m1 = m_atm + m_surf
        rel_err = abs(m1 - m0) / max(m0, 1e-12)
        print(f"[Advección SL 3.3] M0={m0:.4e} kg -> M1={m1:.4e} kg (atm={m_atm:.4e}, surf={m_surf:.4e}), rel_err={100*rel_err:.4f}%")

        assert d1["has_nan"] is False
        for sp in ("qv", "qc", "qi", "qr"):
            assert d1["water"][sp]["min_kgkg"] >= 0.0
        assert d1["water"]["surface_precip"]["min_mm"] >= 0.0
        # Tolerancia declarada para advección semi-Lagrangiana MacCormack no conservativa en 15 pasos: < 2%
        assert rel_err < 0.02, f"Error de masa SL excesivo: {100*rel_err:.3f}%"
    finally:
        ctx.release()


def test_surface_precipitation_accumulates_falling_rain(tmp_path: Path) -> None:
    """3.4: La lluvia que cae al suelo se acumula en el campo 2D de precipitación en superficie [mm]."""
    ctx = sim.create_headless_context()
    try:
        eng = _make_closed_box_engine(
            ctx, tmp_path, flat_terrain=True, t0_surf_c=16.5, lapse_k_per_km=6.5,
            rh_const_pct=100.0, micro_enabled=False, sediment_enabled=True,
        )
        f0 = eng.read_fields_3d()
        # Capa uniforme de lluvia qr = 2.0 g/kg en los 5 niveles inferiores (0..800 m)
        qr = np.zeros_like(f0["precip"])
        qr[:, 0:5, :] = 2.0e-3
        eng.precip[eng.ri].write(qr.tobytes())
        eng.reset_surface_precip()

        d0 = eng.compute_diagnostics()
        rain_mass_0 = d0["water"]["qr"]["approx_mass_kg"]
        assert rain_mass_0 > 0.0

        # 30 pasos * 6.5 s = 195 s -> a 5 m/s la lluvia cae 975 m > 800 m (toda sale por el suelo)
        for _ in range(40):
            eng.step_physics(0.0)

        d1 = eng.compute_diagnostics()
        rain_mass_1 = d1["water"]["qr"]["approx_mass_kg"]
        surf_mass_1 = d1["water"]["surface_precip"]["total_mass_kg"]
        surf_mm = d1["water"]["surface_precip"]["mean_mm"]
        rel_budget_err = abs((rain_mass_1 + surf_mass_1) - rain_mass_0) / rain_mass_0
        print(
            f"[Precip 2D 3.4] rain0={rain_mass_0:.3e} kg -> rain1={rain_mass_1:.3e} kg + "
            f"surf={surf_mass_1:.3e} kg ({surf_mm:.3f} mm), rel_err={100*rel_budget_err:.2f}%"
        )
        assert surf_mm > 0.5, f"Precipitación superficial demasiado baja: {surf_mm:.4f} mm"
        assert rain_mass_1 < 0.05 * rain_mass_0
        # Balance lluvia atmosférica + acumulada en superficie dentro de 10% (discretización SL vertical)
        assert rel_budget_err < 0.10
    finally:
        ctx.release()


def test_solid_terrain_not_artificial_sink_in_diffusion_and_advection(tmp_path: Path) -> None:
    """3.5: Las celdas sólidas del terreno no drenan calor, vapor ni condensado por difusión o advección."""
    ctx = sim.create_headless_context()
    try:
        eng = _make_closed_box_engine(
            ctx, tmp_path, flat_terrain=False, t0_surf_c=16.5, lapse_k_per_km=6.5,
            rh_const_pct=70.0, micro_enabled=False, sediment_enabled=False, damping_enabled=True,
        )
        f0 = eng.read_fields_3d()
        y_c = (np.arange(sim.NY) + 0.5) * sim.DY
        h_t = eng._terrain_at_grid_xz()
        fluid = y_c[None, :, None] >= h_t[:, None, :]

        # Campo uniforme en todas las celdas fluidas: theta' = 1.5 K, qv = 6 g/kg, qc = 1 g/kg, qi = 0.5 g/kg
        th = np.zeros_like(f0["thermo"])
        th[fluid, 0] = 1.5
        th[fluid, 1] = 6.0e-3
        th[fluid, 2] = 1.0e-3
        th[fluid, 3] = 0.5e-3
        eng.thermo[eng.ti].write(th.tobytes())

        sums0 = [float(th[fluid, k].sum()) for k in range(4)]
        zero_vel = np.zeros_like(f0["vel"]).tobytes()
        for _ in range(10):
            eng.vel[eng.vi].write(zero_vel)
            eng.step_physics(0.0)

        f1 = eng.read_fields_3d()
        sums1 = [float(f1["thermo"][fluid, k].sum()) for k in range(4)]
        rel_losses = [abs(s1 - s0) / max(abs(s0), 1e-12) for s0, s1 in zip(sums0, sums1)]
        print(f"[Terreno Neumann 3.5] pérdidas relativas [th', qv, qc, qi] = {[f'{r:.2e}' for r in rel_losses]}")
        # Con condición Neumann homogénea en celdas sólidas y u=0, un campo uniforme debe conservarse a precisión float32
        for name, r in zip(("theta'", "qv", "qc", "qi"), rel_losses):
            assert r < 1e-5, f"Sumidero artificial detectado en {name}: pérdida relativa {r:.3e}"
    finally:
        ctx.release()


def test_microphysics_dt_convergence(tmp_path: Path) -> None:
    """3.6: Las tasas microfísicas convergen consistentemente al refinar dt (dt, dt/2 y dt/4)."""
    ctx = sim.create_headless_context()
    try:
        total_time = 26.0  # 4 pasos de 6.5 s, 8 de 3.25 s, 16 de 1.625 s
        results: dict[float, dict[str, float]] = {}

        for dt_val in (6.5, 3.25, 1.625):
            eng = _make_closed_box_engine(
                ctx, tmp_path / f"dt_{dt_val}", flat_terrain=True,
                t0_surf_c=16.5, lapse_k_per_km=6.5, rh_const_pct=80.0,
                micro_enabled=True, sediment_enabled=False,
            )
            f0 = eng.read_fields_3d()
            qvs0 = f0["env"][0, :, 3].astype(np.float64)[None, :, None]
            th = np.zeros_like(f0["thermo"])
            # Estado rico que activa los 7 procesos: condensación, congelación, deposición, fusión, auto, acreción, evap
            th[..., 1] = (1.06 * qvs0).astype(np.float32)
            th[:, 18:30, :, 2] = 0.90e-3  # qc alto -> congelación + autoconversión + acreción
            th[:, 6:14, :, 3] = 0.40e-3   # qi cálido -> fusión
            qr = np.full_like(f0["precip"], 0.25e-3)
            # Zona subsaturada abajo para evaporación de lluvia
            th[:, 0:6, :, 1] = (0.55 * qvs0[:, 0:6, :]).astype(np.float32)
            eng.thermo[eng.ti].write(th.tobytes())
            eng.precip[eng.ri].write(qr.tobytes())

            n_steps = int(round(total_time / dt_val))
            for _ in range(n_steps):
                eng.step_physics(0.0, dt=dt_val)

            d = eng.compute_diagnostics()
            results[dt_val] = {
                sp: d["water"][sp]["mean_gkg"] for sp in ("qv", "qc", "qi", "qr")
            }

        r1, r2, r4 = results[6.5], results[3.25], results[1.625]
        print(f"[dt 3.6] dt=6.50:  {r1}")
        print(f"[dt 3.6] dt=3.25:  {r2}")
        print(f"[dt 3.6] dt=1.625: {r4}")

        # La discrepancia entre dt/2 y dt/4 debe ser menor o comparable a la de dt vs dt/2 y < 5% relativa
        for sp in ("qv", "qc", "qi", "qr"):
            d12 = abs(r1[sp] - r2[sp])
            d24 = abs(r2[sp] - r4[sp])
            rel24 = d24 / max(abs(r4[sp]), 1e-6)
            assert rel24 < 0.05, f"Falta de convergencia en dt para {sp}: rel24={100*rel24:.2f}%"
            assert d24 <= d12 * 1.15 + 1e-6, f"{sp} no converge al reducir dt: d12={d12:.4e}, d24={d24:.4e}"
    finally:
        ctx.release()
