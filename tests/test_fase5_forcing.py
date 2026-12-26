"""Pruebas de la Fase 5: modos libre/asimilación/artístico, perfil sin recortes artificiales,
formación autónoma de nubes en capas saturadas, interpolación temporal, eliminación de parámetros
sin uso y etiquetas de procedencia en la interfaz HUD.
"""

from __future__ import annotations

from dataclasses import replace
import os
import numpy as np
import pytest

import Sim_Nubes as sn
from synthetic_data import generate_synthetic_dataset


def test_three_explicit_modes_and_free_mode_stability(tmp_path):
    """5.1 + 5.2 + Aceptación:
    - Valida modos explícitos 'free', 'assimilation', 'artistic' y rechazo de modo inválido.
    - En modo libre: sin nudging, sin máscara GOES, bias del controlador CS_COVER en 0,
      y ejecución estable durante 25 pasos sin NaN ni explosión de velocidades.
    """
    sp, lp = generate_synthetic_dataset(str(tmp_path))
    th, bn, v_asl, h_max = sn.load_static_gis(sp)
    atmos = sn.load_live_atmos(v_asl, lp)

    ctx = sn.create_headless_context()
    obs = sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos, grid_dim=(48, 24, 48))

    with pytest.raises(ValueError):
        obs.set_mode("invalid_mode")

    # Modo artístico: nudging ON, GOES OFF
    obs.set_mode("artistic", reinit=False)
    assert obs.sim_mode == "artistic"
    assert obs.nudge_enabled is True
    assert obs.use_goes is False
    assert obs.cover_feedback_enabled is True

    # Modo asimilación: nudging ON, GOES ON
    obs.set_mode("assimilation", reinit=False)
    assert obs.sim_mode == "assimilation"
    assert obs.nudge_enabled is True
    assert obs.use_goes is True

    # Modo libre: nudging OFF, GOES OFF, controlador CS_COVER OFF
    obs.set_mode("free", reinit=True)
    assert obs.sim_mode == "free"
    assert obs.nudge_enabled is False
    assert obs.use_goes is False
    assert obs.cover_feedback_enabled is False

    for _ in range(25):
        obs.step_physics(0.75)

    diag = obs.compute_diagnostics()
    assert diag["has_nan"] is False
    assert diag["forcing"]["mode"] == "free"
    assert diag["forcing"]["nudge_enabled"] is False
    assert diag["forcing"]["use_goes"] is False
    assert diag["forcing"]["cover_feedback_enabled"] is False
    assert diag["forcing"]["bias"] == [0.0, 0.0]
    assert diag["max_abs_w_ms"] < sn.W_CLAMP
    assert diag["cfl_max"] < 1.0
    assert abs(diag["forcing"]["sim_time_s"] - 25.0 * sn.DT_SIM) < 1e-4
    ctx.release()


def test_saturated_profile_layer_forms_clouds_autonomously_in_free_mode():
    """5.3 + 5.4:
    - Sin recortes artificiales de HR (0.93 / 0.81), una capa saturada (RH=102%) en el perfil
      forma y mantiene nubes por sí misma en modo libre sin GOES ni nudging.
    - La base de nube media se deriva del perfil (no fija en 3350 m) cuando hay banda húmeda en 4200 m.
    """
    n = 32
    terr = np.zeros((n, n, 4), dtype=np.float32)
    biomes = np.zeros((n, n, 4), dtype=np.float16)
    biomes[..., 3] = np.float16(0.2)

    z = np.linspace(0.0, sn.LY, 33, dtype=np.float64)
    p0_sfc = 750.0
    t_c = 16.0 - 0.0065 * z
    p_hpa = p0_sfc * np.power((t_c + 273.15) / (16.0 + 273.15), sn.G_ACCEL / (sn.RD * 0.0065))
    # Perfil seco abajo y capa saturada/sobresaturada centrada en 4200 m (RH=102%)
    rh = np.full_like(z, 35.0)
    rh[(z >= 3800.0) & (z <= 4600.0)] = 102.0

    atmos = sn.AtmosDataset(
        stamp="15:00", source="Perfil_Saturado", goes_file="NONE",
        z_agl=z, p_hpa=p_hpa, t_c=t_c, td_c=t_c - 1.0, rh_pct=rh,
        u_east=np.zeros_like(z), w_south=np.zeros_like(z),
        precip_mm=0.0, low=0.0, mid=0.0, high=0.0,
        lcl_m=600.0, freeze_m=2400.0, cape=0.0, cin=0.0, cirrus_alt_m=8000.0,
        goes_local_rgba=np.zeros((32, 32, 4), dtype=np.float16),
        goes_reg_rg=np.zeros((16, 16, 2), dtype=np.float16),
    )

    ctx = sn.create_headless_context()
    obs = sn.GPUCloudObservatory(ctx, terr, biomes, 2550.0, 0.0, atmos, grid_dim=(32, 24, 32))

    # 5.3: sin recorte a 0.93/0.81, base_low < 750 m permitida y base_mid derivada del perfil (~3800-4000 m, != 3350 m)
    assert obs.rh_profile.max() > 0.99, f"Perfil HR fue recortado artificialmente: max={obs.rh_profile.max()}"
    assert obs.low_layer[0] == pytest.approx(600.0, abs=1.0)
    assert obs.mid_layer[0] > 3600.0, f"base_mid no se derivó de la banda húmeda a ~4000 m: {obs.mid_layer[0]}"
    assert obs.layer_derivation["mid_source"] == "perfil_banda_húmeda"

    # 5.4: en modo libre (cero nudging, cero GOES, cero cobertura prescrita), la capa saturada forma nube
    obs.set_mode("free", reinit=True)
    obs.damping_enabled = False
    obs.sponge_enabled = False
    for _ in range(6):
        obs.step_physics(0.0)
    diag = obs.compute_diagnostics()
    q_cond_mean_gkg = diag["water"]["qc"]["mean_gkg"] + diag["water"]["qi"]["mean_gkg"]
    assert q_cond_mean_gkg > 1e-3, f"La capa saturada no formó nubes por sí misma en modo libre: {q_cond_mean_gkg}"
    assert diag["has_nan"] is False
    ctx.release()


def test_temporal_interpolation_and_atmos_time_series(tmp_path):
    """5.5: Verifica interpolate_atmos() y avance automático de AtmosTimeSeries con sim_time_s."""
    sp, lp = generate_synthetic_dataset(str(tmp_path))
    th, bn, v_asl, h_max = sn.load_static_gis(sp)
    a0 = sn.load_live_atmos(v_asl, lp)
    a1 = replace(
        a0,
        stamp="16:00",
        t_c=a0.t_c + 4.0,
        p_hpa=a0.p_hpa * 0.98,
        low=0.85,
        mid=0.75,
        lcl_m=a0.lcl_m + 400.0,
    )

    mid = sn.interpolate_atmos(a0, a1, 0.5)
    assert np.allclose(mid.t_c, a0.t_c + 2.0, atol=1e-6)
    assert np.allclose(mid.p_hpa, np.sqrt(a0.p_hpa * a1.p_hpa), rtol=1e-6)
    assert mid.low == pytest.approx(0.5 * (a0.low + a1.low), abs=1e-6)
    assert mid.lcl_m == pytest.approx(a0.lcl_m + 200.0, abs=1e-6)

    series = sn.AtmosTimeSeries([(0.0, a0), (26.0, a1)])
    ctx = sn.create_headless_context()
    obs = sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, a0, grid_dim=(32, 16, 32))
    obs.set_atmos_series(series)
    # Avanzar 2 pasos de 6.5 s = 13.0 s -> alpha = 0.5
    obs.step_physics(0.5, dt=6.5)
    obs.step_physics(0.5, dt=6.5)
    assert obs.sim_time_s == pytest.approx(13.0, abs=1e-6)
    assert obs.atmos.low == pytest.approx(0.5 * (a0.low + a1.low), abs=1e-5)
    ctx.release()


def test_unused_parameters_removed_and_hud_provenance_labels(tmp_path):
    """5.6 + Aceptación HUD:
    - TAU_THETA, TAU_W eliminados; uCapeNorm eliminado de CS_THERMO_FORCES.
    - ObservatoryHUD renderiza en headless y distingue modo, velocidad (91x) y origen (MOD/OM/SAT/MANUAL).
    """
    assert not hasattr(sn, "TAU_THETA")
    assert not hasattr(sn, "TAU_W")
    glsl_header = sn.prep_glsl("")
    assert "#define TAU_THETA " not in glsl_header
    assert "#define TAU_W " not in glsl_header
    assert "uCapeNorm" not in sn.CS_THERMO_FORCES

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.init()
    sp, lp = generate_synthetic_dataset(str(tmp_path))
    th, bn, v_asl, h_max = sn.load_static_gis(sp)
    atmos = sn.load_live_atmos(v_asl, lp)

    ctx = sn.create_headless_context()
    obs = sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos)
    hud = sn.ObservatoryHUD(ctx)
    probe = obs.read_column_probe(None)

    hud.update(probe, atmos, obs.sim_cover, "CENTRO", False, "free", 130.0, 91.0)
    assert "LIBRE" in hud.last_header and "91x" in hud.last_header
    assert "MOD" in hud.last_subheader and "OM" in hud.last_subheader and "SAT:OFF" in hud.last_subheader

    hud.update(probe, atmos, obs.sim_cover, "CENTRO", False, "assimilation", 130.0, 30.0)
    assert "ASIMILACIÓN" in hud.last_header and "30x" in hud.last_header
    assert "SAT:" in hud.last_subheader and "SAT:OFF" not in hud.last_subheader

    hud.update(probe, atmos, obs.sim_cover, "CENTRO", False, "artistic", 130.0, 1.0)
    assert "ARTÍSTICO" in hud.last_header and "1x" in hud.last_header
    assert "MANUAL" in hud.last_subheader
    ctx.release()
