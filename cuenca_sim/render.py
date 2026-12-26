"""Pipeline de renderizado OpenGL 4.3 (LUT, cielo, terreno, nubes, temporal, composición) y cámara."""
from __future__ import annotations

import logging
import math
import os
import time
from typing import TYPE_CHECKING

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import moderngl
import numpy as np
import pygame

from .constants import FOV_Y, TERRAIN_MESH_N, TERRAIN_SPAN, Z_FAR, Z_NEAR
from .data import build_terrain_mesh
from .shaders import (
    CLOUD_FRAG,
    COMPOSITE_FRAG,
    FULLSCREEN_VERT,
    LUT_FRAG,
    SKY_BG_FRAG,
    TEMPORAL_RESOLVE_FRAG,
    TERRAIN_FRAG,
    TERRAIN_VERT,
    prep_glsl,
)

if TYPE_CHECKING:
    from .solver import GPUCloudObservatory


logger = logging.getLogger("cuenca_sim.gl")
_WARNED_MISSING_UNIFORMS: set[tuple[int, str]] = set()


def reset_uniform_warning_cache() -> None:
    """Limpia la caché de advertencias deduplicadas de `set_uniforms` (útil en pruebas)."""
    _WARNED_MISSING_UNIFORMS.clear()


def set_uniforms(
    prog,
    values: dict,
    *,
    warn_missing: bool = True,
    prog_name: str | None = None,
    ignore_missing: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Asigna uniforms a un programa o compute shader de ModernGL.

    Fase 8.3: en lugar de ignorar en silencio nombres inexistentes, registra una
    advertencia (deduplicada por programa y nombre) y devuelve la lista de
    uniforms ausentes.
    """
    missing: list[str] = []
    for name, val in values.items():
        u = prog.get(name, None)
        if u is None:
            missing.append(name)
            if warn_missing and (ignore_missing is None or name not in ignore_missing):
                key = (id(prog), name)
                if key not in _WARNED_MISSING_UNIFORMS:
                    _WARNED_MISSING_UNIFORMS.add(key)
                    label = prog_name or getattr(prog, "label", None) or type(prog).__name__
                    logger.warning("Uniform '%s' no existe o fue optimizado en shader '%s'", name, label)
            continue
        if isinstance(val, np.ndarray):
            if val.size in (9, 16):
                u.write(np.ascontiguousarray(val, dtype="f4").tobytes())
                continue
            val = tuple(float(v) for v in val)
        u.value = val
    return missing


class ObservatoryRenderMixin:
    """Mixin con los recursos y pasadas de renderizado de `GPUCloudObservatory`."""

    def _init_render_pipeline(self) -> None:
        ctx = self.ctx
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
        self.last_render_profile: dict[str, float] = {}

    def _fs_prog(self, frag: str):
        prog = self.ctx.program(vertex_shader=prep_glsl(FULLSCREEN_VERT), fragment_shader=prep_glsl(frag))
        return prog, self.ctx.vertex_array(prog, [])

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
        shared_keys = frozenset(common) | frozenset(uniforms)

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
        }, prog_name="sky_bg", ignore_missing=shared_keys)
        self.v_sky.render(vertices=3)
        t2 = _t_mark()
        if profile_passes:
            prof["sky_ms"] = (t2 - t1) * 1000.0

        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.depth_func = "<"
        self.t_biomes.use(6)
        set_uniforms(self.p_terr, {**common, **uniforms, "uBiomes": 6, "uViewProj": view_proj.T}, prog_name="terrain", ignore_missing=shared_keys)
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
        }, prog_name="cloud", ignore_missing=shared_keys)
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
            }, prog_name="temporal_resolve", ignore_missing=shared_keys)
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

    def _release_render_resources(self) -> None:
        """Libera FBOs, texturas LUT, malla de terreno, VAOs y programas de renderizado."""
        for obj in getattr(self, "fb_objs", ()):
            try:
                obj.release()
            except Exception:
                pass
        self.fb_objs = []
        self.fb_key = None

        render_objs = [
            getattr(self, "f_lut", None),
            *getattr(self, "t_lut", ()),
            getattr(self, "vao_terr", None),
            getattr(self, "vbo_terr", None),
            getattr(self, "ibo_terr", None),
            getattr(self, "p_terr", None),
            getattr(self, "v_lut", None), getattr(self, "p_lut", None),
            getattr(self, "v_sky", None), getattr(self, "p_sky", None),
            getattr(self, "v_cloud", None), getattr(self, "p_cloud", None),
            getattr(self, "v_res", None), getattr(self, "p_res", None),
            getattr(self, "v_comp", None), getattr(self, "p_comp", None),
        ]
        for obj in render_objs:
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass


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
