"""Pruebas de regresión del balance de humedad en modo asimilación:
- Cierre aditivo y carácter no destructivo del presupuesto por nivel y por término.
- Preservación de HR y depresión de punto de rocío (T - Td) en capas secas 2-6 km.
- Seguimiento de cobertura baja/media (26 % / 40 %) sin saturación masiva.
- Ausencia de lluvia intensa espuria con entrada traza (0.05 mm/h) frente a régimen lluvioso (5.0 mm/h).
"""

from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

import Sim_Nubes as sn
from synthetic_data import generate_synthetic_dataset


def _tetens_es(t_c: np.ndarray) -> np.ndarray:
    return 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))


def _dewpoint_from_t_rh(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    rh_c = np.clip(rh, 1e-4, 1.0)
    gamma = np.log(rh_c) + 17.67 * t_c / (t_c + 243.5)
    return 243.5 * gamma / (17.67 - gamma)


def _build_dry_mid_scenario(tmp_path, *, precip_mm: float = 0.05, low: float = 0.26, mid: float = 0.40):
    sp, lp = generate_synthetic_dataset(str(tmp_path))
    th, bn, v_asl, h_max = sn.load_static_gis(sp)
    base_atmos = sn.load_live_atmos(v_asl, lp)

    z_src = np.array([0.0, 200.0, 600.0, 1200.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7500.0, 9000.0], dtype=np.float32)
    t_src = np.array([17.0, 15.5, 12.8, 8.8, 3.6, -2.5, -8.5, -14.8, -21.2, -31.0, -40.5], dtype=np.float32)
    rh_src = np.array([74.0, 72.0, 70.0, 68.0, 48.0, 42.0, 40.0, 44.0, 45.0, 35.0, 25.0], dtype=np.float32)

    z_agl = base_atmos.z_agl.astype(np.float32)
    t_c = np.interp(z_agl, z_src, t_src).astype(np.float32)
    rh_pct = np.interp(z_agl, z_src, rh_src).astype(np.float32)
    td_c = _dewpoint_from_t_rh(t_c, rh_pct / 100.0).astype(np.float32)
    p_hpa = (745.0 * (1.0 - 0.0065 * z_agl / 288.15) ** 5.256).astype(np.float32)
    u_east = np.linspace(1.5, 5.0, len(z_agl)).astype(np.float32)
    w_south = np.linspace(-0.5, 1.5, len(z_agl)).astype(np.float32)

    n = base_atmos.goes_local_rgba.shape[0]
    y_g, x_g = np.mgrid[0:n, 0:n].astype(np.float32) / n
    mask = ((x_g - 0.5) ** 2 + (y_g - 0.5) ** 2 < 0.46 ** 2).astype(np.float32)
    goes = np.zeros((n, n, 4), dtype=np.float32)
    goes[..., 0] = 0.25 + 0.50 * mask
    goes[..., 1] = mask
    goes[..., 2] = mask * (4800.0 + 400.0 * np.sin(2.0 * np.pi * x_g))
    goes[..., 3] = mask * 0.55

    atmos = replace(
        base_atmos,
        p_hpa=p_hpa,
        t_c=t_c,
        td_c=td_c,
        rh_pct=rh_pct,
        u_east=u_east,
        w_south=w_south,
        low=low,
        mid=mid,
        high=0.10,
        precip_mm=precip_mm,
        cape=180.0,
        lcl_m=1100.0,
        goes_local_rgba=goes.astype(base_atmos.goes_local_rgba.dtype),
    )
    return th, bn, v_asl, h_max, atmos


def test_moisture_budget_additive_closure_and_non_destructive(tmp_path):
    """El diagnóstico measure_moisture_budget cierra aditivamente por nivel sin alterar el estado GPU."""
    th, bn, v_asl, h_max, atmos = _build_dry_mid_scenario(tmp_path)
    ctx = sn.create_headless_context()
    try:
        with sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos, grid_dim=(48, 28, 48)) as obs:
            obs.set_mode("assimilation", reinit=True)
            for i in range(30):
                obs.step_physics(sun_up=0.7)
                if (i + 1) % 6 == 0:
                    obs.update_cover_feedback()

            before = obs.read_fields_3d()
            budget = obs.measure_moisture_budget(sun_up=0.7)
            after = obs.read_fields_3d()

            # No destructivo: los campos 3D quedan idénticos
            assert np.array_equal(before["thermo"], after["thermo"])
            assert np.array_equal(before["precip"], after["precip"])
            assert np.array_equal(before["vel"], after["vel"])

            pl = budget["per_level"]
            term_sum = (
                np.array(pl["advection_qt_gkg"])
                + np.array(pl["diffusion_qt_gkg"])
                + np.array(pl["micro_evap_net_qt_gkg"])
                + np.array(pl["nudge_env_gkg"])
                + np.array(pl["nudge_patterns_gkg"])
                + np.array(pl["nudge_goes_mask_gkg"])
                + np.array(pl["nudge_cover_ctrl_gkg"])
            )
            total = np.array(pl["total_step_qt_gkg"])
            assert np.allclose(term_sum, total, atol=1e-4), (
                f"Cierre aditivo roto: max diff = {np.max(np.abs(term_sum - total)):.6f} g/kg"
            )
            # La máscara GOES no debe inyectar humedad masiva (+0.18 g/kg/paso antes del fix)
            assert abs(budget["domain_mean_gkg_per_step"]["nudge_goes_mask_gkg"]) < 0.05
    finally:
        ctx.release()


def test_assimilation_preserves_dry_mid_level_rh_and_t_td_spread(tmp_path):
    """Entre 2 y 6 km con perfil seco (~40-48 % HR), la simulación preserva T - Td y no satura el cielo despejado."""
    th, bn, v_asl, h_max, atmos = _build_dry_mid_scenario(tmp_path, precip_mm=0.05, low=0.26, mid=0.40)
    ctx = sn.create_headless_context()
    try:
        with sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos, grid_dim=(48, 28, 48)) as obs:
            obs.set_mode("assimilation", reinit=True)
            for i in range(60):
                obs.step_physics(sun_up=0.7)
                if (i + 1) % 6 == 0:
                    obs.update_cover_feedback()

            d = obs.read_fields_3d()
            th3 = d["thermo"]
            th_p, qv, qc, qi = th3[..., 0], th3[..., 1], th3[..., 2], th3[..., 3]
            z_levels = (np.arange(obs.ny, dtype=np.float32) + 0.5) * obs.dy
            t_in = np.interp(z_levels, atmos.z_agl, atmos.t_c)
            rh_in = np.interp(z_levels, atmos.z_agl, atmos.rh_pct / 100.0)
            p_lvl = np.interp(z_levels, atmos.z_agl, atmos.p_hpa)
            exner = (p_lvl / 1000.0) ** 0.2854
            th0 = (t_in + 273.15) / exner

            for j, z in enumerate(z_levels):
                if not (2000.0 <= z <= 6000.0):
                    continue
                t_c_sim = (th0[j] + th_p[:, j, :]) * exner[j] - 273.15
                es = _tetens_es(t_c_sim)
                qvs = 0.622 * es / np.maximum(p_lvl[j] - 0.378 * es, 10.0)
                rh_field = np.clip(qv[:, j, :] / np.maximum(qvs, 1e-6), 0.0, 1.5)
                rh_mean = float(rh_field.mean())
                td_mean = float(_dewpoint_from_t_rh(np.array(t_c_sim.mean()), np.array(min(rh_mean, 1.0))))
                spread = float(t_c_sim.mean()) - td_mean

                # En 2-6 km la media de dominio no puede colapsar a saturación (~90-100 % antes del fix)
                assert rh_mean < 0.70, f"Sobre-humidificación en z={z:.0f} m: RH_sim={rh_mean*100:.1f}%"
                assert spread > 4.5, f"Depresión T-Td colapsada en z={z:.0f} m: {spread:.2f} °C"

                # En la banda seca 2.2-3.6 km (debajo del techo GOES), debe seguir de cerca la HR de entrada
                if 2200.0 <= z <= 3600.0:
                    assert abs(rh_mean - rh_in[j]) < 0.08, (
                        f"Capa seca 2.2-3.6 km contaminada en z={z:.0f} m: RH_sim={rh_mean*100:.1f}% vs RH_in={rh_in[j]*100:.1f}%"
                    )

                # Celdas despejadas (sin condensado) deben conservar la HR ambiental
                clear = (qc[:, j, :] + qi[:, j, :]) < 1e-5
                if np.any(clear):
                    rh_clear = float(rh_field[clear].mean())
                    assert abs(rh_clear - rh_in[j]) < 0.08, (
                        f"Cielo despejado humedecido en z={z:.0f} m: RH_clear={rh_clear*100:.1f}% vs RH_in={rh_in[j]*100:.1f}%"
                    )
    finally:
        ctx.release()


@pytest.mark.parametrize("use_goes", [True, False])
def test_assimilation_cover_tracks_low_mid_targets_without_overcoverage(tmp_path, use_goes):
    """Con entrada baja/media 26 % / 40 %, la cobertura simulada sigue el objetivo sin dispararse a 67-100 %."""
    th, bn, v_asl, h_max, atmos = _build_dry_mid_scenario(tmp_path, precip_mm=0.05, low=0.26, mid=0.40)
    ctx = sn.create_headless_context()
    try:
        with sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos, grid_dim=(48, 28, 48)) as obs:
            obs.set_mode("assimilation", reinit=False)
            obs.use_goes = use_goes
            obs._init_fields_gpu()
            for i in range(60):
                obs.step_physics(sun_up=0.7)
                if (i + 1) % 6 == 0:
                    obs.update_cover_feedback()

            low_sim, mid_sim = obs.sim_cover
            assert 0.12 <= low_sim <= 0.40, f"Cobertura baja fuera de rango (use_goes={use_goes}): {low_sim*100:.1f}%"
            assert 0.25 <= mid_sim <= 0.52, f"Cobertura media fuera de rango (use_goes={use_goes}): {mid_sim*100:.1f}%"
    finally:
        ctx.release()


def test_assimilation_trace_precip_no_heavy_rain_vs_rainy_regime(tmp_path):
    """Entrada traza (0.05 mm/h) no genera lluvia intensa; entrada lluviosa (5.0 mm/h) sí produce precipitación."""
    ctx = sn.create_headless_context()
    try:
        # 1. Régimen traza (0.05 mm/h)
        th, bn, v_asl, h_max, atmos_dry = _build_dry_mid_scenario(tmp_path / "dry", precip_mm=0.05, low=0.26, mid=0.40)
        with sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos_dry, grid_dim=(48, 28, 48)) as obs:
            obs.set_mode("assimilation", reinit=True)
            for i in range(60):
                obs.step_physics(sun_up=0.7)
                if (i + 1) % 6 == 0:
                    obs.update_cover_feedback()
            d = obs.read_fields_3d()
            qr = d["precip"][..., 0] if d["precip"].ndim == 4 else d["precip"]
            surf = np.frombuffer(obs.t_surf_precip.read(), dtype=np.float32)
            dt_h = (60 * obs.dt_sim) / 3600.0
            assert float(qr.mean()) * 1e3 < 0.005, f"qr medio excesivo en régimen traza: {qr.mean()*1e3:.4f} g/kg"
            assert float(qr.max()) * 1e3 < 0.05, f"qr máximo excesivo en régimen traza: {qr.max()*1e3:.4f} g/kg"
            assert float(surf.mean()) / dt_h < 0.05, f"Tasa media de lluvia excesiva: {surf.mean()/dt_h:.4f} mm/h"

        # 2. Régimen lluvioso (5.0 mm/h)
        th2, bn2, v_asl2, h_max2, atmos_wet = _build_dry_mid_scenario(tmp_path / "wet", precip_mm=5.0, low=0.65, mid=0.75)
        with sn.GPUCloudObservatory(ctx, th2, bn2, v_asl2, h_max2, atmos_wet, grid_dim=(48, 28, 48)) as obs_w:
            obs_w.set_mode("assimilation", reinit=True)
            for i in range(60):
                obs_w.step_physics(sun_up=0.7)
                if (i + 1) % 6 == 0:
                    obs_w.update_cover_feedback()
            d_w = obs_w.read_fields_3d()
            qr_w = d_w["precip"][..., 0] if d_w["precip"].ndim == 4 else d_w["precip"]
            surf_w = np.frombuffer(obs_w.t_surf_precip.read(), dtype=np.float32)
            dt_h_w = (60 * obs_w.dt_sim) / 3600.0
            assert float(qr_w.max()) * 1e3 > 0.15, f"Sin lluvia en régimen 5.0 mm/h: qr_max={qr_w.max()*1e3:.4f} g/kg"
            assert float(surf_w.max()) / dt_h_w > 0.5, f"Sin precipitación superficial en régimen 5.0 mm/h"
    finally:
        ctx.release()
