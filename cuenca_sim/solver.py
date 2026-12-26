"""Solver 3D GPU (advección MacCormack, microfísica, proyección anelástica multigrid y diagnóstico)."""
from __future__ import annotations

import math
import time

import moderngl
import numpy as np

from .config import SIM_MODE_LABELS, SIM_MODES
from .errors import OpenGLRequirementError
from .constants import (
    BUOY_CLAMP,
    CLOUD_VISIBLE,
    CP,
    DEFAULT_TIME_SCALE,
    DT_SIM,
    G_ACCEL,
    KAPPA_TH_M2S,
    LX,
    LY,
    LZ,
    MG_COARSE_SMOOTH,
    MG_MAX_CYCLES,
    MG_POST_SMOOTH,
    MG_PRE_SMOOTH,
    MG_TOL_ABS,
    MG_TOL_REL,
    NOISE_N,
    NU_VEL_M2S,
    NX,
    NY,
    NZ,
    PATTERN_N,
    RD,
    TAU_THETA_RELAX,
    TAU_W_DAMP,
    TERRAIN_SPAN,
    THETA_P_CLAMP,
    UV_CLAMP,
    VORT_EPS,
    W_CLAMP,
    WG_X,
    WG_Y,
    WG_Z,
)
from .data import (
    AtmosDataset,
    AtmosTimeSeries,
    bake_noise_3d,
    build_cloud_patterns_rgba,
    inv_normal_cdf,
    qsat_water_np,
    smoothstep_np,
)
from .render import ObservatoryRenderMixin, set_uniforms
from .shaders import (
    CS_ADVECT_FWD,
    CS_ADVECT_MACCORMACK,
    CS_COLUMN_PROBE,
    CS_COVER,
    CS_INIT,
    CS_MG_PROLONG,
    CS_MG_RESIDUAL,
    CS_MG_RESTRICT,
    CS_PROJECT_PACK,
    CS_RBGS,
    CS_THERMO_FORCES,
    CS_VORT_DIV,
    CS_VORTICITY,
    prep_glsl,
)

def validate_opengl_context(ctx: moderngl.Context, min_version: int = 430) -> None:
    """Verifica que el contexto OpenGL cumpla el mínimo requerido (4.3 Core para compute shaders)."""
    ver = int(getattr(ctx, "version_code", 0) or 0)
    if ver < min_version:
        info = getattr(ctx, "info", {}) or {}
        renderer = info.get("GL_RENDERER", "desconocido")
        gl_ver = info.get("GL_VERSION", f"{ver // 100}.{(ver % 100) // 10}")
        raise OpenGLRequirementError(
            f"Se requiere OpenGL {min_version // 100}.{(min_version % 100) // 10}+ Core para compute shaders, "
            f"pero se detectó OpenGL {ver} ({gl_ver}) en '{renderer}'. "
            "Actualiza el driver gráfico o ejecuta con un backend compatible con OpenGL 4.3+."
        )


def create_headless_context() -> moderngl.Context:
    """Crea un contexto OpenGL 4.3+ standalone sin ventana (EGL preferido en Linux)."""
    errors: list[str] = []
    for kwargs in ({"require": 430, "backend": "egl"}, {"require": 430}):
        try:
            ctx = moderngl.create_standalone_context(**kwargs)
            validate_opengl_context(ctx, min_version=430)
            return ctx
        except OpenGLRequirementError:
            raise
        except Exception as exc:
            errors.append(f"{kwargs}: {exc}")
    raise OpenGLRequirementError(
        "No se pudo crear un contexto OpenGL 4.3+ headless (requerido para compute shaders): "
        + " | ".join(errors)
    )


class GPUCloudObservatory(ObservatoryRenderMixin):
    def __init__(self, ctx: moderngl.Context, terrain_rgba: np.ndarray, biomes_rgba: np.ndarray,
                 valley_asl: float, max_h: float, atmos: AtmosDataset,
                 grid_dim: tuple[int, int, int] = (NX, NY, NZ)):
        validate_opengl_context(ctx, min_version=430)
        self.ctx = ctx
        self._released = False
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

        self._init_render_pipeline()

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
        self.last_mg_residuals: list[dict[str, float]] = []
        self.atmos = atmos
        self.set_atmos(atmos, reinit=True)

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

    def _precip_boost(self) -> float:
        """Factor [0, 1] de refuerzo de autoconversión y condensado: 0 en régimen seco/traza (<= 0.10 mm/h)."""
        return float(np.clip((self.atmos.precip_mm - 0.10) / 1.5, 0.0, 1.0))

    def _init_fields_gpu(self) -> None:
        self.t_env.use(0); self.t_terrain.use(1); self.t_pattern.use(2); self.t_goes.use(3)
        set_uniforms(self.cs_init, {
            "uEnvTex": 0, "uTerrainTex": 1, "uPatternTex": 2, "uGoesTex": 3,
            "uLowLayer": self.low_layer, "uMidLayer": self.mid_layer, "uCapeNorm": self.cape_norm,
            "uPrecipBoost": self._precip_boost(),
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
            self.bias[0] = float(np.clip(self.bias[0] + 0.18 * (self.atmos.low - low_now), -1.2, 1.2))
            self.bias[1] = float(np.clip(self.bias[1] + 0.18 * (self.atmos.mid - mid_now), -1.2, 1.2))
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
        p_boost = self._precip_boost()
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


    def measure_moisture_budget(self, sun_up: float = 0.5, dt: float | None = None) -> dict:
        """Mide por nivel vertical y por término cuánta agua [g/kg por paso] añade o quita:
        advección, difusión, microfísica/evaporación, nudging ambiental (rh_env),
        patrones 2D, máscara GOES-19 y controlador de cobertura (uBias).

        No altera el estado vivo del solver (restaura t_surf_precip y no conmuta índices).
        """
        dt_step = float(self.dt_sim if dt is None else dt)
        f0 = self.read_fields_3d()
        th0_arr = f0["thermo"].astype(np.float64)
        qr0_arr = f0["precip"].astype(np.float64)
        surf_backup = f0["surf_precip_mm"].copy()

        # Máscara de celdas fluidas (NZ, NY, NX)
        th_h, th_w = self.terrain_h.shape
        gx = (np.arange(self.nx) + 0.5) / self.nx - 0.5
        gz = (np.arange(self.nz) + 0.5) / self.nz - 0.5
        u_idx = np.clip((gx[None, :] * LX) / TERRAIN_SPAN + 0.5, 0.001, 0.999) * (th_w - 1)
        v_idx = np.clip((gz[:, None] * LZ) / TERRAIN_SPAN + 0.5, 0.001, 0.999) * (th_h - 1)
        h_col = self.terrain_h[v_idx.astype(int), u_idx.astype(int)]
        yc = (np.arange(self.ny) + 0.5) * self.dy
        fluid = yc[None, :, None] >= h_col[:, None, :]

        def _level_mean_gkg(arr3d: np.ndarray) -> np.ndarray:
            out = np.zeros(self.ny, dtype=np.float64)
            for j in range(self.ny):
                m = fluid[:, j, :]
                if m.any():
                    out[j] = float(np.mean(arr3d[:, j, :][m])) * 1000.0
            return out

        qt0 = th0_arr[..., 1] + th0_arr[..., 2] + th0_arr[..., 3]

        # 1. Advección + sedimentación hacia buffers alternos (sin modificar vi/ti/ri)
        vn, tn, rn = 1 - self.vi, 1 - self.ti, 1 - self.ri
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

        self.vel[self.vi].use(0); self.vel_star.use(1); self.thermo[self.ti].use(2)
        self.thermo_star.use(3); self.t_terrain.use(4)
        set_uniforms(self.cs_adv_mc, {
            "uVelOrig": 0, "uVelStar": 1, "uThermoOrig": 2, "uThermoStar": 3, "uTerrainTex": 4, "uDt": dt_step,
        })
        self.vel[vn].bind_to_image(0, read=False, write=True)
        self.thermo[tn].bind_to_image(1, read=False, write=True)
        self._run_fine(self.cs_adv_mc)
        self.ctx.finish()

        # Restaurar t_surf_precip inmediatamente
        self.t_surf_precip.write(surf_backup.tobytes())

        th_adv = np.frombuffer(self.thermo[tn].read(), dtype=np.float32).reshape(self.nz, self.ny, self.nx, 4).astype(np.float64)
        qr_adv = np.frombuffer(self.precip[rn].read(), dtype=np.float32).reshape(self.nz, self.ny, self.nx).astype(np.float64)
        qt_adv = th_adv[..., 1] + th_adv[..., 2] + th_adv[..., 3]

        adv_qt_lvl = _level_mean_gkg(qt_adv - qt0)
        adv_qr_lvl = _level_mean_gkg(qr_adv - qr0_arr)

        # 2. Evaluar cs_forces desde el estado post-advección (vn, tn, rn) escribiendo en vel_star / thermo_star / precip_tmp
        # Guardamos copia de thermo[ti] y precip[ri] para poder usarlos como salida temporal y restaurar al final
        vel_orig_bytes = self.vel[self.vi].read()
        th_orig_bytes = self.thermo[self.ti].read()
        qr_orig_bytes = self.precip[self.ri].read()

        p_boost = self._precip_boost()
        base_u = {
            "uVelIn": 0, "uThermoIn": 1, "uPrecipIn": 2, "uEnvTex": 3, "uTerrainTex": 4,
            "uPatternTex": 5, "uGoesTex": 6,
            "uLowLayer": self.low_layer, "uMidLayer": self.mid_layer,
            "uShiftLow": tuple(self.shift_low), "uShiftMid": tuple(self.shift_mid),
            "uBias": (0.0, 0.0), "uPhase": self.phase,
            "uSunUp": float(sun_up), "uPrecipBoost": float(p_boost),
            "uLift": float(self.lift),
            "uUseGoes": 0,
            "uForcingEnable": 1 if self.forcing_enabled else 0,
            "uNudgeEnable": 0,
            "uSpongeEnable": 1 if self.sponge_enabled else 0,
            "uMicroEnable": 0,
            "uThetaRelaxRate": float(1.0 / self.tau_theta_relax) if (self.damping_enabled and self.tau_theta_relax and self.tau_theta_relax > 0.0) else 0.0,
            "uWDampRate": float(1.0 / self.tau_w_damp) if (self.damping_enabled and self.tau_w_damp and self.tau_w_damp > 0.0) else 0.0,
            "uNuVel": float(self.nu_vel_m2s) if self.damping_enabled else 0.0,
            "uKappaTh": 0.0,
            "uOroBlendEnable": 1 if self.orographic_blend_enabled else 0,
            "uDt": dt_step,
        }

        def _eval_forces(overrides: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            self.vel[vn].use(0); self.thermo[tn].use(1); self.precip[rn].use(2)
            self.t_env.use(3); self.t_terrain.use(4); self.t_pattern.use(5); self.t_goes.use(6)
            u = dict(base_u)
            u.update(overrides)
            set_uniforms(self.cs_forces, u)
            self.vel[self.vi].bind_to_image(0, read=False, write=True)
            self.thermo[self.ti].bind_to_image(1, read=False, write=True)
            self.precip[self.ri].bind_to_image(2, read=False, write=True)
            self._run_fine(self.cs_forces)
            self.ctx.finish()
            th_o = np.frombuffer(self.thermo[self.ti].read(), dtype=np.float32).reshape(self.nz, self.ny, self.nx, 4).astype(np.float64)
            qr_o = np.frombuffer(self.precip[self.ri].read(), dtype=np.float32).reshape(self.nz, self.ny, self.nx).astype(np.float64)
            return th_o[..., 1], th_o[..., 1] + th_o[..., 2] + th_o[..., 3], qr_o

        try:
            kappa_eff = float(self.kappa_th_m2s) if self.damping_enabled else 0.0
            nudge_on = 1 if (self.forcing_enabled and self.nudge_enabled) else 0
            goes_on = 1 if (self.forcing_enabled and self.nudge_enabled and self.use_goes) else 0

            _, qt_base, _ = _eval_forces({"uKappaTh": 0.0, "uMicroEnable": 0, "uNudgeEnable": 0})
            qv_diff, qt_diff, qr_diff = _eval_forces({"uKappaTh": kappa_eff, "uMicroEnable": 0, "uNudgeEnable": 0})
            qv_mic, qt_mic, qr_mic = _eval_forces({
                "uKappaTh": kappa_eff, "uMicroEnable": 1 if self.microphysics_enabled else 0, "uNudgeEnable": 0,
            })

            no_low = (self.low_layer[0], self.low_layer[1], 0.0, 4.0)
            no_mid = (self.mid_layer[0], self.mid_layer[1], 0.0, 4.0)
            _, qt_env, _ = _eval_forces({
                "uKappaTh": kappa_eff, "uMicroEnable": 1 if self.microphysics_enabled else 0,
                "uNudgeEnable": nudge_on, "uUseGoes": 0,
                "uLowLayer": no_low, "uMidLayer": no_mid, "uBias": (0.0, 0.0),
            })
            _, qt_pat, _ = _eval_forces({
                "uKappaTh": kappa_eff, "uMicroEnable": 1 if self.microphysics_enabled else 0,
                "uNudgeEnable": nudge_on, "uUseGoes": 0,
                "uLowLayer": self.low_layer, "uMidLayer": self.mid_layer, "uBias": (0.0, 0.0),
            })
            _, qt_goes, _ = _eval_forces({
                "uKappaTh": kappa_eff, "uMicroEnable": 1 if self.microphysics_enabled else 0,
                "uNudgeEnable": nudge_on, "uUseGoes": goes_on,
                "uLowLayer": self.low_layer, "uMidLayer": self.mid_layer, "uBias": (0.0, 0.0),
            })
            _, qt_full, _ = _eval_forces({
                "uKappaTh": kappa_eff, "uMicroEnable": 1 if self.microphysics_enabled else 0,
                "uNudgeEnable": nudge_on, "uUseGoes": goes_on,
                "uLowLayer": self.low_layer, "uMidLayer": self.mid_layer, "uBias": (self.bias[0], self.bias[1]),
            })
        finally:
            self.vel[self.vi].write(vel_orig_bytes)
            self.thermo[self.ti].write(th_orig_bytes)
            self.precip[self.ri].write(qr_orig_bytes)

        terms = {
            "advection_qt_gkg": adv_qt_lvl.tolist(),
            "advection_qr_gkg": adv_qr_lvl.tolist(),
            "diffusion_qt_gkg": _level_mean_gkg(qt_diff - qt_base).tolist(),
            "micro_evap_net_qt_gkg": _level_mean_gkg(qt_mic - qt_diff).tolist(),
            "micro_qv_change_gkg": _level_mean_gkg(qv_mic - qv_diff).tolist(),
            "micro_qr_prod_gkg": _level_mean_gkg(qr_mic - qr_diff).tolist(),
            "nudge_env_gkg": _level_mean_gkg(qt_env - qt_mic).tolist(),
            "nudge_patterns_gkg": _level_mean_gkg(qt_pat - qt_env).tolist(),
            "nudge_goes_mask_gkg": _level_mean_gkg(qt_goes - qt_pat).tolist(),
            "nudge_cover_ctrl_gkg": _level_mean_gkg(qt_full - qt_goes).tolist(),
            "total_step_qt_gkg": (adv_qt_lvl + _level_mean_gkg(qt_full - qt_adv)).tolist(),
        }
        totals = {k: float(np.mean(v)) for k, v in terms.items()}
        return {
            "dt_s": dt_step,
            "z_m": yc.tolist(),
            "per_level": terms,
            "domain_mean_gkg_per_step": totals,
        }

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

    def release(self) -> None:
        """Libera todos los recursos GPU (texturas 2D/3D, shaders, PBOs, FBOs y malla)."""
        if self._released:
            return
        self._released = True
        self._release_render_resources()

        objs = [
            self.t_terrain, self.t_biomes, self.t_goes, self.t_goes_reg,
            self.t_pattern, self.t_noise, self.t_env, self.t_probe,
            self.t_cover, self.t_mg_res, self.t_surf_precip, self.t_dummy_hud,
            *self.vel, self.vel_star, *self.thermo, self.thermo_star,
            *self.precip, self.vort, self.rhs, self.pres, self.c_rhs, self.c_err,
            *self.cloud_snap,
            self.cs_init, self.cs_adv_fwd, self.cs_adv_mc, self.cs_forces,
            self.cs_vort, self.cs_vort_div, self.cs_rbgs, self.cs_mg_res,
            self.cs_mg_pro, self.cs_mg_resid, self.cs_proj, self.cs_probe, self.cs_cover,
            *self.async_pbo_cover, *self.async_pbo_probe,
        ]
        for obj in objs:
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass

    def __enter__(self) -> "GPUCloudObservatory":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
