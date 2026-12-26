"""Pruebas de la Fase 4: dinámica anelástica, Rhie-Chow, multigrid adaptativo,
terreno consistente sin mezcla forzada, viscosidad física en m^2/s y estudio de convergencia.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

import Sim_Nubes as sn
from synthetic_data import generate_synthetic_dataset


def _flat_terrain(n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    terr = np.zeros((n, n, 4), dtype=np.float32)
    biomes = np.zeros((n, n, 4), dtype=np.float16)
    biomes[..., 3] = np.float16(0.2)
    return terr, biomes


def _ridge_terrain(n: int = 64, height_m: float = 1200.0, half_width_m: float = 2800.0) -> tuple[np.ndarray, np.ndarray]:
    """Cresta suave N-S centrada en x=0 para probar ascenso orográfico con viento del Oeste."""
    xs = (np.linspace(-0.5, 0.5, n, dtype=np.float64)) * sn.TERRAIN_SPAN
    profile_x = height_m * np.exp(-(xs / half_width_m) ** 2)
    h = np.broadcast_to(profile_x[None, :], (n, n)).astype(np.float32).copy()
    terr = np.zeros((n, n, 4), dtype=np.float32)
    terr[..., 0] = h
    biomes = np.zeros((n, n, 4), dtype=np.float16)
    biomes[..., 3] = np.float16(0.2)
    return terr, biomes


def _neutral_dry_atmos(u_wind_ms: float = 0.0, t_sfc_c: float = 18.0) -> sn.AtmosDataset:
    z = np.linspace(0.0, sn.LY, 33, dtype=np.float64)
    p0_sfc = 750.0
    th_const = (t_sfc_c + 273.15) / ((p0_sfc / 1000.0) ** (sn.RD / sn.CP))
    # Perfil isoentrópico (adiabático seco, d(theta0)/dz = 0)
    exner = (p0_sfc / 1000.0) ** (sn.RD / sn.CP) - (sn.G_ACCEL / (sn.CP * th_const)) * z
    p_hpa = 1000.0 * np.power(np.maximum(exner, 0.3), sn.CP / sn.RD)
    t_c = th_const * exner - 273.15
    rh = np.full_like(z, 10.0)
    u = np.full_like(z, u_wind_ms)
    w_s = np.zeros_like(z)
    goes_local = np.zeros((64, 64, 4), dtype=np.float16)
    goes_reg = np.zeros((32, 32, 2), dtype=np.float16)
    return sn.AtmosDataset(
        stamp="2026-03-20T15:00:00-05:00", source="SYNTH_NEUTRAL", goes_file="SYNTH_NEUTRAL",
        z_agl=z, p_hpa=p_hpa, t_c=t_c, td_c=t_c - 25.0, rh_pct=rh, u_east=u, w_south=w_s,
        precip_mm=0.0, low=0.0, mid=0.0, high=0.0, lcl_m=1500.0, freeze_m=2200.0,
        cape=0.0, cin=0.0, cirrus_alt_m=8000.0,
        goes_local_rgba=goes_local, goes_reg_rg=goes_reg,
    )


def _write_initial_bubble(obs: sn.GPUCloudObservatory, amp_k: float = 2.5, r_m: float = 1600.0) -> None:
    """Inyecta una burbuja térmica gaussiana suave en el centro horizontal a z=1800 m."""
    nx, ny, nz = obs.nx, obs.ny, obs.nz
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * obs.dx - 0.5 * sn.LX
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * obs.dy - 1800.0
    zs = (np.arange(nz, dtype=np.float64) + 0.5) * obs.dz - 0.5 * sn.LZ
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    r2 = (xx ** 2 + yy ** 2 + zz ** 2) / (r_m ** 2)
    th_p = (amp_k * np.exp(-r2)).astype(np.float32)

    fields = obs.read_fields_3d()
    thermo = fields["thermo"].copy()
    thermo[..., 0] = th_p
    thermo[..., 2] = 0.0
    thermo[..., 3] = 0.0
    obs.thermo[obs.ti].write(thermo.tobytes())
    obs.vel[obs.vi].write(np.zeros((nz, ny, nx, 4), dtype=np.float32).tobytes())
    obs.pres.write(np.zeros((nz, ny, nx), dtype=np.float32).tobytes())


def _sample_field_on_grid(field: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Promedia en bloques enteros (para mallas anidadas 2:1 o 4:1) al tamaño target_shape."""
    nz, ny, nx = field.shape
    tz, ty, tx = target_shape
    assert nz % tz == 0 and ny % ty == 0 and nx % tx == 0
    fz, fy, fx = nz // tz, ny // ty, nx // tx
    return field.reshape(tz, fz, ty, fy, tx, fx).mean(axis=(1, 3, 5))


def test_anelastic_density_ratio_multigrid_residual_and_rhie_chow(tmp_path):
    """4.1 + 4.2 + 4.3:
    - Confirma variación de rho0 (~1.8x en 6.4 km) que justifica div(rho0*u)=0.
    - Verifica reducción monótona del residuo multigrid por ciclo V y parada adaptativa.
    - Verifica que la divergencia másica Rhie-Chow se reduce drásticamente respecto a
      la divergencia colocalizada y a la línea base de Fase 0 (5.64e-2).
    """
    sp, lp = generate_synthetic_dataset(str(tmp_path))
    th, tn, v_asl, h_max = sn.load_static_gis(sp)
    atmos = sn.load_live_atmos(v_asl, lp)
    ctx = sn.create_headless_context()
    obs = sn.GPUCloudObservatory(ctx, th, tn, v_asl, h_max, atmos)

    # 4.1: razón de densidades base en 6.4 km
    rho_ratio = float(obs.rho0_prof[0] / obs.rho0_prof[-1])
    assert 1.6 < rho_ratio < 2.2, f"Razón rho0(0)/rho0(6.4km) fuera de rango esperado: {rho_ratio:.3f}"

    # 4.3: forzar 3 ciclos V en el primer paso (tolerancia estricta) para verificar caída monótona
    obs.mg_max_cycles = 3
    obs.mg_tol_rel = 1e-4
    obs.step_physics(0.8)
    hist = obs.last_mg_residuals
    assert len(hist) >= 4, f"Se esperaban 0..3 ciclos en historial, obtenido {len(hist)}"
    assert hist[1]["l2"] < hist[0]["l2"], "Ciclo 1 no redujo residuo L2"
    assert hist[2]["l2"] < hist[1]["l2"], "Ciclo 2 no redujo residuo L2"
    assert hist[3]["l2"] < hist[2]["l2"], "Ciclo 3 no redujo residuo L2"

    # 4.3: parada adaptativa con tolerancia nominal (0.05) se detiene antes de max_cycles
    obs.mg_max_cycles = 5
    obs.mg_tol_rel = 0.05
    for _ in range(10):
        obs.step_physics(0.8)
    diag = obs.compute_diagnostics()
    mg = diag["multigrid"]
    assert mg["cycles_run"] <= 3, f"Parada adaptativa no se detuvo temprano: {mg}"
    assert mg["final_rel"] <= 0.05, f"Residuo relativo final excede tolerancia: {mg['final_rel']}"

    # 4.2: divergencia másica Rhie-Chow << divergencia colocalizada y << línea base Fase 0 (5.64e-2)
    div = diag["divergence"]
    assert div["rhie_chow_mass_l2_kg_m3_s"] < 0.35 * div["mass_l2_kg_m3_s"], (
        f"Rhie-Chow ({div['rhie_chow_mass_l2_kg_m3_s']:.3e}) no redujo significativamente "
        f"la divergencia colocalizada ({div['mass_l2_kg_m3_s']:.3e})"
    )
    assert div["rhie_chow_mass_l2_kg_m3_s"] < 0.025, (
        f"Divergencia másica Rhie-Chow ({div['rhie_chow_mass_l2_kg_m3_s']:.3e}) no mejoró vs Fase 0"
    )
    ctx.release()


def test_consistent_terrain_orographic_lift_without_forced_blend():
    """4.4: Sin mezcla forzada w=u·grad(h), el contorno sólido sin flujo normal
    genera ascenso orográfico natural en barlovento (w > 0) y descenso en sotavento (w < 0),
    con menor divergencia másica que la mezcla forzada.
    """
    th, tn = _ridge_terrain(64, height_m=1200.0, half_width_m=2800.0)
    atmos = _neutral_dry_atmos(u_wind_ms=8.0)

    def _run_case(oro_blend: bool) -> dict:
        ctx = sn.create_headless_context()
        obs = sn.GPUCloudObservatory(ctx, th, tn, 2550.0, 1200.0, atmos, grid_dim=(48, 24, 48))
        obs.forcing_enabled = False
        obs.damping_enabled = False
        obs.sponge_enabled = False
        obs.microphysics_enabled = False
        obs.sedimentation_enabled = False
        obs.orographic_blend_enabled = oro_blend
        obs.mg_max_cycles = 4
        obs.mg_tol_rel = 0.01
        obs._init_fields_gpu()
        for _ in range(8):
            obs.step_physics(0.0)
        f = obs.read_fields_3d()
        diag = obs.compute_diagnostics()
        w = f["vel"][..., 1].astype(np.float64)
        # Franja barlovento (x < 0, cerca de la ladera) y sotavento (x > 0)
        # x_idx en [0..47], cresta en x_idx=23..24; niveles y=2..8 (~500..2200 m)
        w_windward = float(w[:, 2:9, 14:22].mean())
        w_leeward = float(w[:, 2:9, 26:34].mean())
        ctx.release()
        return {
            "w_windward": w_windward,
            "w_leeward": w_leeward,
            "rc_mass_l2": diag["divergence"]["rhie_chow_mass_l2_kg_m3_s"],
            "mass_l2": diag["divergence"]["mass_l2_kg_m3_s"],
        }

    clean = _run_case(oro_blend=False)
    forced = _run_case(oro_blend=True)

    assert clean["w_windward"] > 0.15, f"Sin mezcla forzada no hay ascenso orográfico en barlovento: {clean}"
    assert clean["w_leeward"] < -0.15, f"Sin mezcla forzada no hay descenso en sotavento: {clean}"
    assert clean["rc_mass_l2"] <= forced["rc_mass_l2"] * 1.05, (
        f"Contorno consistente tuvo mayor divergencia que mezcla forzada: {clean} vs {forced}"
    )


def test_physical_viscosity_independent_of_dt():
    """4.5: La difusión térmica con kappa_th_m2s [m^2/s] escala con dt y el laplaciano métrico,
    produciendo resultados consistentes entre dt=6.5 s y dt=3.25 s sobre el mismo tiempo total T=26 s.
    """
    th, tn = _flat_terrain(32)
    atmos = _neutral_dry_atmos(u_wind_ms=0.0)

    def _run_diffusion(dt: float, n_steps: int) -> np.ndarray:
        ctx = sn.create_headless_context()
        obs = sn.GPUCloudObservatory(ctx, th, tn, 2550.0, 0.0, atmos, grid_dim=(32, 16, 32))
        obs.forcing_enabled = False
        obs.damping_enabled = True
        obs.sponge_enabled = False
        obs.microphysics_enabled = False
        obs.sedimentation_enabled = False
        obs.tau_theta_relax = None
        obs.tau_w_damp = None
        obs.vort_eps = 0.0
        obs.nu_vel_m2s = 150.0
        obs.kappa_th_m2s = 120.0
        obs._init_fields_gpu()
        _write_initial_bubble(obs, amp_k=3.0, r_m=1800.0)

        # Ejecutar solo CS_THERMO_FORCES sin advección ni flotabilidad (poniendo vel=0 cada paso)
        # para aislar la ecuación de difusión d(th')/dt = kappa * lap(th')
        for _ in range(n_steps):
            obs.vel[obs.vi].write(np.zeros((obs.nz, obs.ny, obs.nx, 4), dtype=np.float32).tobytes())
            obs.step_physics(0.0, dt=dt)
        th_out = obs.read_fields_3d()["thermo"][..., 0].astype(np.float64)
        ctx.release()
        return th_out

    th_dt = _run_diffusion(dt=6.5, n_steps=4)
    th_dt2 = _run_diffusion(dt=3.25, n_steps=8)
    th_dt4 = _run_diffusion(dt=1.625, n_steps=16)

    # Debe haber difusión real (pico < 3.0 K)
    assert th_dt4.max() < 2.98, f"No se observó difusión física: max={th_dt4.max()}"
    err_12 = float(np.linalg.norm(th_dt - th_dt2) / np.linalg.norm(th_dt4))
    err_24 = float(np.linalg.norm(th_dt2 - th_dt4) / np.linalg.norm(th_dt4))
    assert err_12 < 0.05, f"Difusión depende demasiado de dt: err(dt, dt/2)={err_12:.4f}"
    assert err_24 < err_12, f"Error temporal no decrece al reducir dt: {err_24:.4f} >= {err_12:.4f}"


def test_convergence_study_3_resolutions_and_3_timesteps():
    """4.6: Estudio de convergencia en 3 resoluciones (24x12x24, 48x24x48, 96x48x96)
    y 3 pasos de tiempo (6.5, 3.25, 1.625 s) para una burbuja térmica suave en atmósfera neutra.
    Reporta número CFL y orden de convergencia observado.
    """
    th, tn = _flat_terrain(32)
    atmos = _neutral_dry_atmos(u_wind_ms=0.0)
    t_total = 26.0

    def _run_bubble(grid_dim: tuple[int, int, int], dt: float) -> tuple[np.ndarray, float]:
        n_steps = int(round(t_total / dt))
        ctx = sn.create_headless_context()
        obs = sn.GPUCloudObservatory(ctx, th, tn, 2550.0, 0.0, atmos, grid_dim=grid_dim)
        obs.forcing_enabled = False
        obs.damping_enabled = False
        obs.sponge_enabled = False
        obs.microphysics_enabled = False
        obs.sedimentation_enabled = False
        obs.dt_sim = dt
        obs.mg_max_cycles = 5
        obs.mg_tol_rel = 1e-3
        obs._init_fields_gpu()
        _write_initial_bubble(obs, amp_k=2.0, r_m=1800.0)
        cfl_peak = 0.0
        for _ in range(n_steps):
            obs.step_physics(0.0, dt=dt)
        diag = obs.compute_diagnostics()
        cfl_peak = diag["cfl_max"]
        w_field = obs.read_fields_3d()["vel"][..., 1].astype(np.float64)
        ctx.release()
        return w_field, cfl_peak

    # 1. Convergencia espacial en 3 resoluciones anidadas 2:1 (dt fijo = 6.5 s)
    w_24, cfl_24 = _run_bubble((24, 12, 24), dt=6.5)
    w_48, cfl_48 = _run_bubble((48, 24, 48), dt=6.5)
    w_96, cfl_96 = _run_bubble((96, 48, 96), dt=6.5)

    w_48_on_24 = _sample_field_on_grid(w_48, w_24.shape)
    w_96_on_24 = _sample_field_on_grid(w_96, w_24.shape)
    e_24_48 = float(np.linalg.norm(w_24 - w_48_on_24) / max(np.linalg.norm(w_96_on_24), 1e-9))
    e_48_96 = float(np.linalg.norm(w_48_on_24 - w_96_on_24) / max(np.linalg.norm(w_96_on_24), 1e-9))
    order_spatial = math.log2(e_24_48 / max(e_48_96, 1e-12))

    # 2. Convergencia conjunta espacio-tiempo a CFL constante: (24,13s), (48,6.5s), (96,3.25s)
    w_j1, cfl_j1 = _run_bubble((24, 12, 24), dt=13.0)
    w_j2, cfl_j2 = w_48, cfl_48
    w_j3, cfl_j3 = _run_bubble((96, 48, 96), dt=3.25)
    w_j2_c = _sample_field_on_grid(w_j2, w_j1.shape)
    w_j3_c = _sample_field_on_grid(w_j3, w_j1.shape)
    e_j12 = float(np.linalg.norm(w_j1 - w_j2_c) / max(np.linalg.norm(w_j3_c), 1e-9))
    e_j23 = float(np.linalg.norm(w_j2_c - w_j3_c) / max(np.linalg.norm(w_j3_c), 1e-9))
    order_joint = math.log2(e_j12 / max(e_j23, 1e-12))

    # 3. Refinamiento temporal en malla fija 48x24x48 (dt = 6.5, 3.25, 1.625 s)
    # Nota: en semi-Lagrangiano + proyección colocalizada, refinar solo dt con dx fijo
    # exhibe el piso teórico O(dx^2 / dt) de interpolación/splitting.
    w_t1, cfl_t1 = w_48, cfl_48
    w_t2, cfl_t2 = _run_bubble((48, 24, 48), dt=3.25)
    w_t4, cfl_t4 = _run_bubble((48, 24, 48), dt=1.625)

    e_t12 = float(np.linalg.norm(w_t1 - w_t2) / max(np.linalg.norm(w_t4), 1e-9))
    e_t24 = float(np.linalg.norm(w_t2 - w_t4) / max(np.linalg.norm(w_t4), 1e-9))
    order_temporal_fixed_dx = math.log2(e_t12 / max(e_t24, 1e-12))

    print(
        f"\n[Convergencia Espacial] e(24-48)={e_24_48:.4e}, e(48-96)={e_48_96:.4e}, "
        f"p_x={order_spatial:.2f} | CFL: 24={cfl_24:.4f}, 48={cfl_48:.4f}, 96={cfl_96:.4f}"
    )
    print(
        f"[Convergencia Conjunta (CFL~const)] e(24/13s-48/6.5s)={e_j12:.4e}, "
        f"e(48/6.5s-96/3.25s)={e_j23:.4e}, p_xt={order_joint:.2f} | "
        f"CFL: {cfl_j1:.4f}, {cfl_j2:.4f}, {cfl_j3:.4f}"
    )
    print(
        f"[Refinamiento Temporal dx fijo] e(6.5-3.25)={e_t12:.4e}, e(3.25-1.625)={e_t24:.4e}, "
        f"p_t={order_temporal_fixed_dx:.2f} | CFL: 6.5s={cfl_t1:.4f}, 3.25s={cfl_t2:.4f}, 1.625s={cfl_t4:.4f}"
    )

    assert e_48_96 < e_24_48, f"Sin convergencia espacial: e(48-96)={e_48_96} >= e(24-48)={e_24_48}"
    assert order_spatial > 1.5, f"Orden espacial observado bajo: {order_spatial:.2f}"
    assert e_j23 < e_j12 and order_joint > 1.5, f"Orden conjunto bajo: {order_joint:.2f}"
    assert e_t24 < e_t12 and e_t12 < 0.05, f"Refinamiento temporal en malla fija fuera de cota: {e_t12}, {e_t24}"
    assert cfl_96 < 1.0 and cfl_t1 < 1.0, f"CFL excedió 1.0: cfl_96={cfl_96}, cfl_t1={cfl_t1}"
