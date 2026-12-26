"""Punto de entrada CLI: modo headless reproducible y visor interactivo pygame/ModernGL."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import moderngl
import numpy as np
import pygame

from .config import (
    BASE_DIR,
    CARDINALS,
    LIVE_NPZ,
    PIPELINE_SCRIPT,
    RENDER_MODES,
    SIM_MODE_LABELS,
    SIM_MODES,
    STATIC_NPZ,
    WIN_SIZE,
)
from .constants import (
    DEFAULT_TIME_SCALE,
    DT_SIM,
    DY,
    FOV_Y,
    LX,
    LY,
    LZ,
    NOISE_TILE_M,
    NX,
    NY,
    NZ,
    PHYS_HZ,
    TZ_EC,
    WARMUP_STEPS,
)
from .data import (
    compute_environment,
    describe_atmos,
    ensure_npz_exist,
    load_live_atmos,
    load_static_gis,
    parse_fixed_datetime,
    sun_direction,
)
from .hud import ObservatoryHUD
from .render import Camera
from .errors import OpenGLRequirementError
from .solver import GPUCloudObservatory, create_headless_context, validate_opengl_context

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
        if engine is not None:
            engine.release()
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
    try:
        ctx = moderngl.create_context(require=430)
        validate_opengl_context(ctx, min_version=430)
    except Exception as exc:
        pygame.quit()
        raise OpenGLRequirementError(
            f"No se pudo inicializar OpenGL 4.3 Core en la ventana gráfica: {exc}"
        ) from exc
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

    hud.release()
    engine.release()
    ctx.release()
    pygame.quit()
