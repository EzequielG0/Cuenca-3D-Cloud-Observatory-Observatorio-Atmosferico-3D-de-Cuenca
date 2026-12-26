#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pruebas de verificación de la Fase 7 (Renderizado y Panel).

Verifica:
- 7.1: sampleHyd desvanece suavemente fuera del dominio de 24 km (sin reflexión en espejo).
- 7.2: Constantes ópticas EXT_LIQ_PHYS / 0.27 / 0.34 documentadas y separación físico vs estético.
- 7.3: Ecuación lidar elástica documentada en ObservatoryHUD y etiqueta de cielómetro sintético.
- 7.4: Ejes, tiempo y etiqueta no-validación en el panel HUD.
- 7.5: Perfilado por pasada (LUT, cielo, terreno, nubes, temporal, composición), fps_p1 y reproyección al mover cámara.
- 7.6: Reducción de lecturas síncronas GPU->CPU mediante PBO asíncrono y cadencia mg_check_every.
"""
from __future__ import annotations

import math
import os
import numpy as np
import pytest

import Sim_Nubes as sn
from synthetic_data import generate_synthetic_dataset


def test_sample_hyd_no_mirror_and_physical_vs_aesthetic_modes():
    """7.1 & 7.2: Verifica eliminación del espejo en sampleHyd y separación físico vs estético."""
    assert "uMir" not in sn.RENDER_COMMON
    assert "mod(rXZ, 2.0)" not in sn.RENDER_COMMON
    assert "edgeDist >= 0.5" in sn.RENDER_COMMON
    assert "latFade" in sn.RENDER_COMMON

    # Constantes ópticas documentadas
    assert sn.EXT_LIQ_AESTHETIC_SCALE == pytest.approx(0.27, abs=1e-9)
    assert sn.EXT_LIQ == pytest.approx(0.27 * sn.EXT_LIQ_PHYS, rel=1e-9)
    assert sn.SCULPT_QL_FLOOR_GKG == pytest.approx(0.34, abs=1e-9)
    assert "uRenderMode == 1" in sn.RENDER_COMMON
    assert "EXT_LIQ_PHYS" in sn.RENDER_COMMON


def test_lidar_equation_and_hud_axis_non_validation_labels(tmp_path):
    """7.3 & 7.4: Verifica la ecuación lidar elástica y las etiquetas explícitas del HUD."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    pygame.init()
    sp, lp = generate_synthetic_dataset(str(tmp_path))
    th, bn, v_asl, h_max = sn.load_static_gis(sp)
    atmos = sn.load_live_atmos(v_asl, lp)

    ctx = sn.create_headless_context()
    try:
        obs = sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos, grid_dim=(32, 16, 32))
        hud = sn.ObservatoryHUD(ctx)

        # Verificación analítica exacta de la ecuación lidar en una capa homogénea
        n = 16
        qc = np.zeros(n, dtype=np.float64)
        qi = np.zeros(n, dtype=np.float64)
        qr = np.zeros(n, dtype=np.float64)
        qc[4] = 0.25  # g/kg en nivel 4
        dy_m = 200.0
        beta_att = hud._attenuated_backscatter_phys(qc, qi, qr, dy_m=dy_m)
        sig4 = 0.25 * sn.EXT_LIQ_PHYS
        expected_4 = (sig4 / hud.LIDAR_S_LIQ_SR) * math.exp(-2.0 * hud.LIDAR_ETA_MS * sig4 * dy_m)
        assert beta_att[4] == pytest.approx(expected_4, rel=1e-9)
        assert beta_att[0] == 0.0
        # Atenuación fuerte: una segunda capa idéntica arriba debe atenuarse exponencialmente
        qc[5] = 0.25
        beta_att2 = hud._attenuated_backscatter_phys(qc, qi, qr, dy_m=dy_m)
        assert beta_att2[5] < beta_att2[4]

        probe = obs.read_column_probe(None)
        hud.update(probe, atmos, obs.sim_cover, "CENTRO", False, "assimilation", 180.0, 91.0)
        assert "sintético" in hud.last_ceilometer_caption.lower()
        assert "lidar" in hud.last_ceilometer_caption.lower()
        assert "t_sim" in hud.last_ceilometer_caption
        assert "no valid" in hud.last_profile_caption.lower()
    finally:
        ctx.release()


def test_render_pass_profiling_camera_motion_reprojection_and_render_modes(tmp_path):
    """7.2 & 7.5: Perfila las 6 pasadas de renderizado, valida reproyección con movimiento de cámara
    y comprueba que physical vs aesthetic producen imágenes distintas y finitas.
    """
    sp, lp = generate_synthetic_dataset(str(tmp_path))
    th, bn, v_asl, h_max = sn.load_static_gis(sp)
    atmos = sn.load_live_atmos(v_asl, lp)

    ctx = sn.create_headless_context()
    try:
        obs = sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos, grid_dim=(48, 24, 48))
        env = sn.compute_environment(sn.parse_fixed_datetime("2026-03-20T15:00:00-05:00"), v_asl, atmos.cirrus_alt_m)
        for _ in range(4):
            obs.step_physics(float(env["sun_y"]))

        w, h = 160, 90
        color_out = ctx.texture((w, h), 4, dtype="f1")
        out_fbo = ctx.framebuffer(color_attachments=[color_out])
        cam = sn.Camera()
        cam.pos[1] = max(cam.pos[1], obs.terrain_height_at(cam.pos[0], cam.pos[2]) + 200.0)
        aspect = w / float(h)
        tan_y = math.tan(math.radians(sn.FOV_Y) * 0.5)

        def _render_once(render_mode_int: int, yaw_delta: float = 0.0, prev_vp=None):
            cam.yaw += yaw_delta
            vp = cam.view_proj(aspect)
            if prev_vp is None:
                prev_vp = vp.copy()
            right, up, fwd = cam.basis()
            u = dict(env["uniforms"])
            u.update({
                "uDomain": (sn.LX, sn.LY, sn.LZ), "uCamPos": cam.pos,
                "uCamRot": np.vstack((right, up, -fwd)), "uTan": (tan_y * aspect, tan_y),
                "uBlend": 1.0, "uDetail": 1, "uRenderMode": render_mode_int,
                "uDrift": np.zeros(3), "uCirrusDrift": np.zeros(2),
                "uCirrusCover": float(atmos.high), "uCirrusThr": float(obs.cirrus_thr),
                "uTime": 10.0,
            })
            obs.render((w, h), 0.75, True, u, vp, prev_vp, float(env["sun_y"]),
                       v_asl + cam.pos[1], None, False, target_fbo=out_fbo, profile_passes=True)
            img = np.frombuffer(out_fbo.read(components=3), dtype=np.uint8).reshape(h, w, 3)
            return img, vp

        img_aes, vp0 = _render_once(0, 0.0, None)
        prof = obs.last_render_profile
        for key in ("lut_ms", "sky_ms", "terrain_ms", "clouds_ms", "temporal_ms", "composite_ms", "total_ms"):
            assert key in prof and prof[key] >= 0.0
        assert prof["total_ms"] > 0.0

        # Simular giro rápido de cámara para ejercitar reproyección temporal adaptativa
        img_moved, vp1 = _render_once(0, 12.0, vp0)
        assert np.isfinite(img_moved).all() and img_moved.std() > 1.0

        # Reiniciar historial y renderizar en modo físico puro
        obs.hist_valid = False
        img_phys, _ = _render_once(1, 0.0, vp1)
        assert np.isfinite(img_phys).all()
        assert not np.array_equal(img_moved, img_phys)

        out_fbo.release()
        color_out.release()
    finally:
        ctx.release()


def test_async_pbo_and_mg_cadence_reduce_sync_readbacks(tmp_path):
    """7.6: PBO asíncrono + mg_check_every > 1 reducen drásticamente las lecturas síncronas GPU->CPU."""
    sp, lp = generate_synthetic_dataset(str(tmp_path))
    th, bn, v_asl, h_max = sn.load_static_gis(sp)
    atmos = sn.load_live_atmos(v_asl, lp)

    ctx = sn.create_headless_context()
    try:
        # Modo síncrono (baseline tests)
        obs_sync = sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos, grid_dim=(32, 16, 32))
        obs_sync.sync_readback_count = 0
        for _ in range(12):
            obs_sync.step_physics(0.5)
        _ = obs_sync.read_column_probe(None)
        sync_reads = obs_sync.sync_readback_count

        # Modo asíncrono + cadencia MG cada 8 pasos (como en bucle interactivo)
        obs_async = sn.GPUCloudObservatory(ctx, th, bn, v_asl, h_max, atmos, grid_dim=(32, 16, 32))
        obs_async.async_readback = True
        obs_async.mg_check_every = 8
        obs_async.sync_readback_count = 0
        for _ in range(12):
            obs_async.step_physics(0.5)
        probe_a = obs_async.read_column_probe(None)
        probe_b = obs_async.read_column_probe(None)
        async_reads = obs_async.sync_readback_count

        assert np.isfinite(probe_a).all() and np.isfinite(probe_b).all()
        assert async_reads < sync_reads * 0.35
    finally:
        ctx.release()
