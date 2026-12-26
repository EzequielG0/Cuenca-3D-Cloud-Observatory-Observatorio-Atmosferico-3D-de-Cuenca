"""Panel diagnóstico HUD (cielómetro lidar sintético + perfil Open-Meteo NWP vs GPU)."""
from __future__ import annotations

import os
from collections import deque

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import moderngl
import numpy as np
import pygame

from .config import SIM_MODE_LABELS
from .constants import DEFAULT_TIME_SCALE, DY, EXT_ICE_PHYS, EXT_LIQ_PHYS, EXT_RAIN, HUD_H, HUD_W, LY
from .data import AtmosDataset

class ObservatoryHUD:
    def __init__(self, ctx: moderngl.Context):
        self.surf = pygame.Surface((HUD_W, HUD_H), pygame.SRCALPHA)
        self.font_s = pygame.font.SysFont("consolas,dejavusansmono,monospace", 11)
        self.font_b = pygame.font.SysFont("consolas,dejavusansmono,monospace", 12, bold=True)
        self.history: deque[np.ndarray] = deque(maxlen=108)
        self.tex = ctx.texture((HUD_W, HUD_H), 4)
        self.tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.cbh_m: float | None = None
        self._released = False

    # Fase 7.3: Ecuación lidar elástica de retrodispersión atenuada (Platt 1973; O'Connor et al. 2004):
    #   beta_att(z) = beta(z) * exp(-2 * eta * integral_0^z sigma(z') dz')   [m^-1 sr^-1]
    # con razones lidar S_k = sigma_k / beta_k [sr]:
    #   S_c = 18.8 sr (nubes líquidas, rango 18-20 sr a 905-1064 nm),
    #   S_i = 25.0 sr (cristales de hielo, rango 20-35 sr),
    #   S_r = 12.0 sr (lluvia), eta = 0.70 (factor de dispersión múltiple en FOV de cielómetro).
    LIDAR_S_LIQ_SR = 18.8
    LIDAR_S_ICE_SR = 25.0
    LIDAR_S_RAIN_SR = 12.0
    LIDAR_ETA_MS = 0.70
    LIDAR_LOG10_MIN = -6.0   # log10(m^-1 sr^-1) piso de detección
    LIDAR_LOG10_MAX = -2.5   # log10(m^-1 sr^-1) techo de saturación

    def _attenuated_backscatter_phys(self, qc: np.ndarray, qi: np.ndarray, qr: np.ndarray,
                                     dy_m: float = DY) -> np.ndarray:
        """Calcula beta_att(z) [m^-1 sr^-1] mediante la ecuación lidar elástica documentada."""
        qc_p = np.maximum(np.asarray(qc, dtype=np.float64), 0.0)
        qi_p = np.maximum(np.asarray(qi, dtype=np.float64), 0.0)
        qr_p = np.maximum(np.asarray(qr, dtype=np.float64), 0.0)
        sig_c = qc_p * EXT_LIQ_PHYS
        sig_i = qi_p * EXT_ICE_PHYS
        sig_r = qr_p * EXT_RAIN
        sigma = sig_c + sig_i + sig_r
        beta = (sig_c / self.LIDAR_S_LIQ_SR) + (sig_i / self.LIDAR_S_ICE_SR) + (sig_r / self.LIDAR_S_RAIN_SR)
        tau_cum = np.cumsum(sigma * float(dy_m))
        return (beta * np.exp(-2.0 * self.LIDAR_ETA_MS * np.minimum(tau_cum, 12.0))).astype(np.float64)

    def _attenuated_backscatter(self, qc: np.ndarray, qi: np.ndarray, qr: np.ndarray,
                                dy_m: float = DY) -> np.ndarray:
        """Mapea log10(beta_att) en [-6.0, -2.5] m^-1 sr^-1 al rango normalizado [0, 1] del panel."""
        att = self._attenuated_backscatter_phys(qc, qi, qr, dy_m=dy_m)
        with np.errstate(divide="ignore"):
            log_att = np.where(att > 10.0 ** self.LIDAR_LOG10_MIN, np.log10(np.maximum(att, 1e-12)), self.LIDAR_LOG10_MIN)
        norm = (log_att - self.LIDAR_LOG10_MIN) / (self.LIDAR_LOG10_MAX - self.LIDAR_LOG10_MIN)
        return np.clip(norm, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def _cmap_lidar(v: float) -> tuple[int, int, int]:
        if v < 0.04:
            return (12, 18, 30)
        if v < 0.35:
            t = (v - 0.04) / 0.31
            return (int(12 + 25 * t), int(35 + 145 * t), int(75 + 145 * t))
        if v < 0.72:
            t = (v - 0.35) / 0.37
            return (int(37 + 210 * t), int(180 + 60 * t), int(220 - 150 * t))
        t = (v - 0.72) / 0.28
        return (255, int(240 + 15 * t), int(70 + 185 * t))

    def update(self, probe_2xny: np.ndarray, atmos: AtmosDataset, sim_cov: tuple[float, float],
               probe_label: str = "CENTRO", refreshing: bool = False,
               sim_mode: str = "assimilation", sim_time_s: float = 0.0,
               time_scale: float = DEFAULT_TIME_SCALE) -> None:
        tc, td, w_ms, qc = probe_2xny[0, :, 0], probe_2xny[0, :, 1], probe_2xny[0, :, 2], probe_2xny[0, :, 3]
        qi, qr = probe_2xny[1, :, 0], probe_2xny[1, :, 1]
        n_y = len(tc)
        dy_local = LY / float(n_y)

        self.history.append(self._attenuated_backscatter(qc, qi, qr, dy_m=dy_local))
        cloudy = np.where((qc + qi) > 0.06)[0]
        self.cbh_m = float((cloudy[0] + 0.5) * dy_local) if len(cloudy) > 0 else None

        s = self.surf
        s.fill((10, 15, 24, 214))
        pygame.draw.rect(s, (75, 110, 150, 230), (0, 0, HUD_W, HUD_H), 1)

        mode_lbl = SIM_MODE_LABELS.get(sim_mode, sim_mode.upper())
        tag = "ACTUALIZANDO..." if refreshing else f"{mode_lbl} | {time_scale:.0f}x (+{sim_time_s/60.0:.1f}m)"
        hdr = f"CUENCA 3D [{probe_label}] | {tag}"
        self.last_header = hdr
        s.blit(self.font_b.render(hdr[:68], True, (215, 235, 255)), (8, 5))
        cbh_txt = f"{self.cbh_m:.0f}m" if self.cbh_m is not None else "Desp."
        goes_txt = f"SAT:{atmos.cirrus_alt_m/1000:.1f}km" if sim_mode == "assimilation" else "SAT:OFF"
        man_txt = " [MANUAL]" if sim_mode == "artistic" else ""
        sub = (f"MOD CBH:{cbh_txt} | OM LCL:{atmos.lcl_m:.0f}m 0°C:{atmos.freeze_m:.0f}m | "
               f"{goes_txt}{man_txt}")
        self.last_subheader = sub
        s.blit(self.font_s.render(sub[:70], True, (150, 210, 230)), (8, 22))

        lx, ly, lw, lh = 34, 43, 216, 204
        pygame.draw.rect(s, (12, 18, 30, 255), (lx, ly, lw, lh))
        col_w, row_h = max(1, lw // 108), lh / float(n_y)
        for idx, col_arr in enumerate(self.history):
            x0 = lx + idx * col_w
            for j in range(min(n_y, len(col_arr))):
                v = float(col_arr[j])
                if v > 0.04:
                    y0 = int(ly + lh - (j + 1) * row_h)
                    pygame.draw.rect(s, self._cmap_lidar(v), (x0, y0, col_w, max(1, int(row_h) + 1)))

        y_frz = int(ly + lh - (atmos.freeze_m / LY) * lh)
        if ly <= y_frz <= ly + lh:
            for xx in range(lx, lx + lw, 8):
                pygame.draw.line(s, (100, 215, 255), (xx, y_frz), (min(xx + 4, lx + lw), y_frz), 1)
        pygame.draw.rect(s, (90, 125, 160), (lx, ly, lw, lh), 1)
        prov_short = "Asim" if sim_mode == "assimilation" else ("Man" if sim_mode == "artistic" else "Libre")
        ceil_cap = f"Cielóm. sintético (lidar) | t_sim +{sim_time_s/60.0:.1f}m ({prov_short})"
        self.last_ceilometer_caption = ceil_cap
        s.blit(self.font_s.render(ceil_cap[:39], True, (185, 205, 225)), (lx, ly + lh + 5))
        s.blit(self.font_s.render("z(km)", True, (140, 165, 190)), (2, ly - 1))
        for km in (0, 2, 4, 6):
            yy = int(ly + lh - (km * 1000.0 / LY) * lh)
            s.blit(self.font_s.render(f"{km}k", True, (140, 165, 190)), (8, yy - 6))
        s.blit(self.font_s.render(f"B/M:{100*sim_cov[0]:.0f}/{100*sim_cov[1]:.0f}%", True, (150, 185, 210)), (lx + 4, ly + 3))

        rx, ry, rw, rh_px = 266, 43, 208, 204
        pygame.draw.rect(s, (14, 20, 32, 255), (rx, ry, rw, rh_px))
        t_min, t_max = -32.0, 24.0
        tx_fn = lambda tv: int(rx + np.clip((tv - t_min) / (t_max - t_min), 0.0, 1.0) * rw)
        ty_z = lambda zm: int(ry + rh_px - np.clip(zm / LY, 0.0, 1.0) * rh_px)
        ty_j = lambda j: int(ry + rh_px - ((j + 0.5) / n_y) * rh_px)

        for t_ref, col_g in ((-20, (42, 56, 76)), (0, (70, 145, 195)), (15, (42, 56, 76))):
            pygame.draw.line(s, col_g, (tx_fn(t_ref), ry), (tx_fn(t_ref), ry + rh_px), 1)

        obs_m = atmos.z_agl <= LY * 1.05
        if obs_m.sum() >= 2:
            pygame.draw.lines(s, (120, 55, 55), False, [(tx_fn(float(t)), ty_z(float(z))) for z, t in zip(atmos.z_agl[obs_m], atmos.t_c[obs_m])], 1)
            pygame.draw.lines(s, (45, 110, 70), False, [(tx_fn(float(t)), ty_z(float(z))) for z, t in zip(atmos.z_agl[obs_m], atmos.td_c[obs_m])], 1)

        for j in range(n_y):
            yy = ty_j(j)
            ql_px = int(min(qc[j] * 48.0, 48.0))
            qi_px = int(min(qi[j] * 48.0, 48.0))
            qr_px = int(min(qr[j] * 55.0, 44.0))
            if ql_px > 0:
                pygame.draw.line(s, (70, 150, 245), (rx + 1, yy), (rx + 1 + ql_px, yy), 2)
            if qi_px > 0:
                pygame.draw.line(s, (185, 235, 255), (rx + 1 + ql_px, yy), (rx + 1 + ql_px + qi_px, yy), 2)
            if qr_px > 0:
                pygame.draw.line(s, (55, 215, 210), (rx + 1, yy + 1), (rx + 1 + qr_px, yy + 1), 1)
            if abs(w_ms[j]) > 0.12:
                w_px = int(np.clip(w_ms[j] * 14.0, -24.0, 24.0))
                w_col = (245, 185, 70) if w_px > 0 else (175, 110, 235)
                pygame.draw.line(s, w_col, (rx + rw - 26, yy), (rx + rw - 26 + w_px, yy), 2)

        pygame.draw.lines(s, (245, 95, 85), False, [(tx_fn(float(tc[j])), ty_j(j)) for j in range(n_y)], 2)
        pygame.draw.lines(s, (85, 225, 130), False, [(tx_fn(float(td[j])), ty_j(j)) for j in range(n_y)], 2)
        pygame.draw.rect(s, (90, 125, 160), (rx, ry, rw, rh_px), 1)
        for t_lbl in (-20, 0, 15):
            s.blit(self.font_s.render(f"{t_lbl}°", True, (135, 165, 190)), (tx_fn(t_lbl) - 8, ry + rh_px - 13))
        prof_cap = "GPU vs Entrada NWP (no valid.) T/Td°C"
        self.last_profile_caption = prof_cap
        s.blit(self.font_s.render(prof_cap[:38], True, (185, 205, 225)), (rx, ry + rh_px + 5))

        self.tex.write(pygame.image.tobytes(s, "RGBA", True))

    def release(self) -> None:
        """Libera la textura GPU del panel HUD de forma idempotente."""
        if self._released:
            return
        self._released = True
        tex = getattr(self, "tex", None)
        if tex is not None:
            try:
                tex.release()
            except Exception:
                pass

    def __enter__(self) -> "ObservatoryHUD":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
