"""Carga de datos reales (.npz), interpolación temporal, astronomía y geometría/ruido procedural."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, replace
from datetime import datetime, timezone

import numpy as np

from .config import CARDINALS, LIVE_NPZ, PIPELINE_SCRIPT, STATIC_NPZ
from .errors import InvalidDatasetError, NetworkDataError
from .constants import (
    EPS_GAS,
    ES_A_HPA,
    ES_B_WATER,
    ES_C_WATER,
    LAT,
    LON,
    MOON_INTENSITY,
    NOISE_N,
    PATTERN_N,
    SUN_INTENSITY,
    TERRAIN_MESH_N,
    TERRAIN_SPAN,
    TZ_EC,
)

@dataclass
class AtmosDataset:
    stamp: str
    source: str
    goes_file: str
    z_agl: np.ndarray
    p_hpa: np.ndarray
    t_c: np.ndarray
    td_c: np.ndarray
    rh_pct: np.ndarray
    u_east: np.ndarray
    w_south: np.ndarray
    precip_mm: float
    low: float
    mid: float
    high: float
    lcl_m: float
    freeze_m: float
    cape: float
    cin: float
    cirrus_alt_m: float
    goes_local_rgba: np.ndarray
    goes_reg_rg: np.ndarray


def interpolate_atmos(a0: AtmosDataset, a1: AtmosDataset, alpha: float) -> AtmosDataset:
    """Interpola linealmente (y log-linealmente en presión) entre dos estados AtmosDataset (Fase 5.5)."""
    w = float(np.clip(alpha, 0.0, 1.0))
    if w <= 0.0:
        return a0
    if w >= 1.0:
        return a1
    z = a0.z_agl.astype(np.float64)
    same_z = (a0.z_agl.shape == a1.z_agl.shape) and np.allclose(a0.z_agl, a1.z_agl)
    p1 = a1.p_hpa if same_z else np.exp(np.interp(z, a1.z_agl, np.log(np.maximum(a1.p_hpa, 1.0))))
    t1 = a1.t_c if same_z else np.interp(z, a1.z_agl, a1.t_c)
    td1 = a1.td_c if same_z else np.interp(z, a1.z_agl, a1.td_c)
    rh1 = a1.rh_pct if same_z else np.interp(z, a1.z_agl, a1.rh_pct)
    u1 = a1.u_east if same_z else np.interp(z, a1.z_agl, a1.u_east)
    w1 = a1.w_south if same_z else np.interp(z, a1.z_agl, a1.w_south)

    p_hpa = np.exp((1.0 - w) * np.log(np.maximum(a0.p_hpa, 1.0)) + w * np.log(np.maximum(p1, 1.0)))
    gl = ((1.0 - w) * a0.goes_local_rgba.astype(np.float32) + w * a1.goes_local_rgba.astype(np.float32)).astype(np.float16)
    gr = ((1.0 - w) * a0.goes_reg_rg.astype(np.float32) + w * a1.goes_reg_rg.astype(np.float32)).astype(np.float16)
    return AtmosDataset(
        stamp=f"{a0.stamp}->{a1.stamp}({w:.2f})",
        source=a0.source if a0.source == a1.source else f"{a0.source}/{a1.source}",
        goes_file=a0.goes_file if w < 0.5 else a1.goes_file,
        z_agl=z.copy(),
        p_hpa=p_hpa,
        t_c=(1.0 - w) * a0.t_c + w * t1,
        td_c=(1.0 - w) * a0.td_c + w * td1,
        rh_pct=(1.0 - w) * a0.rh_pct + w * rh1,
        u_east=(1.0 - w) * a0.u_east + w * u1,
        w_south=(1.0 - w) * a0.w_south + w * w1,
        precip_mm=float((1.0 - w) * a0.precip_mm + w * a1.precip_mm),
        low=float((1.0 - w) * a0.low + w * a1.low),
        mid=float((1.0 - w) * a0.mid + w * a1.mid),
        high=float((1.0 - w) * a0.high + w * a1.high),
        lcl_m=float((1.0 - w) * a0.lcl_m + w * a1.lcl_m),
        freeze_m=float((1.0 - w) * a0.freeze_m + w * a1.freeze_m),
        cape=float((1.0 - w) * a0.cape + w * a1.cape),
        cin=float((1.0 - w) * a0.cin + w * a1.cin),
        cirrus_alt_m=float((1.0 - w) * a0.cirrus_alt_m + w * a1.cirrus_alt_m),
        goes_local_rgba=gl,
        goes_reg_rg=gr,
    )


class AtmosTimeSeries:
    """Serie temporal de snapshots AtmosDataset interpolados al reloj simulado (Fase 5.5)."""
    def __init__(self, samples: list[tuple[float, AtmosDataset]]):
        if not samples:
            raise ValueError("AtmosTimeSeries requiere al menos un snapshot.")
        self.samples = sorted(samples, key=lambda x: x[0])

    def at(self, sim_time_s: float) -> AtmosDataset:
        if len(self.samples) == 1 or sim_time_s <= self.samples[0][0]:
            return self.samples[0][1]
        if sim_time_s >= self.samples[-1][0]:
            return self.samples[-1][1]
        for i in range(len(self.samples) - 1):
            t0, a0 = self.samples[i]
            t1, a1 = self.samples[i + 1]
            if t0 <= sim_time_s <= t1:
                alpha = (sim_time_s - t0) / max(t1 - t0, 1e-9)
                return interpolate_atmos(a0, a1, alpha)
        return self.samples[-1][1]


def smoothstep_np(a: float, b: float, x):
    d = b - a
    if abs(d) < 1e-12:
        res = np.where(np.asarray(x) >= a, 1.0, 0.0)
        return float(res) if np.ndim(x) == 0 else res
    t = np.clip((x - a) / d, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def inv_normal_cdf(p: float) -> float:
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    a = (-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.3577518672690, -30.66479806614716, 2.506628277459239)
    b = (-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572)
    c = (-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783)
    d = (0.007784695709041462, 0.3224671290700398, 2.445134137142996, 3.754408661907416)
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= 0.97575:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)



def es_water_hpa_np(temp_c: np.ndarray) -> np.ndarray:
    tc = np.clip(np.asarray(temp_c, dtype=np.float64), -75.0, 55.0)
    return ES_A_HPA * np.exp((ES_B_WATER * tc) / (tc + ES_C_WATER))


def qsat_water_np(temp_k: np.ndarray, p_hpa: np.ndarray) -> np.ndarray:
    es = es_water_hpa_np(np.asarray(temp_k, dtype=np.float64) - 273.15)
    return (EPS_GAS * es) / np.maximum(np.asarray(p_hpa, dtype=np.float64) - es, 1.5)


def dewpoint_c_np(temp_c: np.ndarray, rh_frac: np.ndarray) -> np.ndarray:
    """Punto de rocío [°C] como inversa exacta de es_water_hpa_np (Alduchov-Eskridge 1996)."""
    tc = np.clip(np.asarray(temp_c, dtype=np.float64), -75.0, 55.0)
    rh = np.clip(np.asarray(rh_frac, dtype=np.float64), 0.01, 1.0)
    gam = np.log(rh) + (ES_B_WATER * tc) / (ES_C_WATER + tc)
    return (ES_C_WATER * gam) / np.maximum(ES_B_WATER - gam, 0.5)


def parse_fixed_datetime(dt_str: str) -> datetime:
    """Parsea una fecha/hora ISO-8601 y la normaliza a TZ_EC (UTC-5)."""
    dt = datetime.fromisoformat(dt_str)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=TZ_EC)
    return dt.astimezone(TZ_EC)


def ensure_npz_exist(
    refresh: bool = False,
    static_path: str = STATIC_NPZ,
    live_path: str = LIVE_NPZ,
) -> None:
    if refresh or not (os.path.exists(static_path) and os.path.exists(live_path)):
        if static_path != STATIC_NPZ or live_path != LIVE_NPZ:
            missing = [p for p in (static_path, live_path) if not os.path.exists(p)]
            raise FileNotFoundError(f"No se encontraron los archivos .npz especificados: {missing}")
        if not os.path.exists(PIPELINE_SCRIPT):
            raise FileNotFoundError(
                f"Faltan los .npz y no se encontró {PIPELINE_SCRIPT}. "
                "Coloca cuenca_data_pipeline.py en la misma carpeta y ejecútalo."
            )
        print("[Datos] Ejecutando cuenca_data_pipeline.py...")
        try:
            subprocess.run([sys.executable, PIPELINE_SCRIPT], check=True)
        except (subprocess.CalledProcessError, OSError) as exc:
            raise NetworkDataError(
                f"Falló la actualización de datos en '{PIPELINE_SCRIPT}' (posible falta de red o servicio caído): {exc}. "
                "Puedes ejecutar en modo offline con `--synthetic` o pasando `--static-npz` y `--live-npz` locales."
            ) from exc


def describe_npz_age(path: str, d=None, now_utc: datetime | None = None) -> tuple[float | None, str]:
    """Fase 6.5: Calcula la antigüedad [min] de un .npz usando generated_utc / goes_c13_time_utc / mtime."""
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    ts_utc = None
    source_lbl = "mtime"
    if d is not None:
        for key in ("goes_c13_time_utc", "generated_utc"):
            if key in d:
                raw = str(d[key].item() if hasattr(d[key], "item") else d[key]).strip()
                if raw:
                    try:
                        s = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
                        dt = datetime.fromisoformat(s)
                        ts_utc = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
                        source_lbl = key
                        break
                    except ValueError:
                        pass
    if ts_utc is None and os.path.exists(path):
        ts_utc = datetime.fromtimestamp(os.path.getmtime(path), tz=timezone.utc)
    if ts_utc is None:
        return None, "desconocida"
    age_min = (now_utc - ts_utc).total_seconds() / 60.0
    if abs(age_min) < 120.0:
        return age_min, f"{age_min:.0f} min ({source_lbl})"
    return age_min, f"{age_min / 60.0:.1f} h ({source_lbl})"


REQUIRED_STATIC_KEYS = (
    "elevation_agl", "urban_mask", "water_mask", "heat_weight",
    "forest_mask", "paramo_mask", "albedo",
)
REQUIRED_LIVE_KEYS = (
    "stamp", "goes_c13_file", "goes_cloud_mask", "goes_cth_agl_m", "goes_tau_opt",
    "goes_tb_reg_k", "goes_ht_reg_asl_m", "goes_bcm_reg",
    "z_agl_m", "p_hpa", "t_c", "td_c", "rh_pct", "u_ms", "v_ms",
    "precip_mm", "cloud_low", "cloud_mid", "cloud_high",
    "lcl_agl_m", "freeze_agl_m", "cape_jkg", "cin_jkg",
)


def _open_npz_checked(path: str, kind: str):
    if not os.path.isfile(path):
        raise InvalidDatasetError(f"Archivo {kind} no encontrado: '{path}'.")
    try:
        return np.load(path, allow_pickle=False)
    except (OSError, zipfile.BadZipFile, ValueError, EOFError) as exc:
        raise InvalidDatasetError(
            f"Archivo {kind} inválido o corrupto ('{path}'): {exc}. "
            "Regenera el archivo con cuenca_data_pipeline.py o synthetic_data.py."
        ) from exc


def load_static_gis(path: str = STATIC_NPZ) -> tuple[np.ndarray, np.ndarray, float, float]:
    d = _open_npz_checked(path, "GIS estático")
    missing = [k for k in REQUIRED_STATIC_KEYS if k not in d]
    if missing:
        raise InvalidDatasetError(f"Archivo GIS estático '{path}' incompleto; faltan claves: {missing}.")
    if "z_ref_asl" not in d and "valley_asl" not in d:
        raise InvalidDatasetError(f"Archivo GIS estático '{path}' sin cota de referencia ('z_ref_asl' o 'valley_asl').")
    h_agl = d["elevation_agl"].astype(np.float32)
    if h_agl.ndim != 2 or h_agl.size == 0 or not np.isfinite(h_agl).all():
        raise InvalidDatasetError(f"Archivo GIS estático '{path}': 'elevation_agl' debe ser 2D y finito (shape={h_agl.shape}).")
    urban = d["urban_mask"].astype(np.float32)
    water = d["water_mask"].astype(np.float32)
    heat_w = d["heat_weight"].astype(np.float32)
    forest = d["forest_mask"].astype(np.float32)
    paramo = d["paramo_mask"].astype(np.float32)
    crop = (d["crop_mask"] + d["shrub_mask"]).astype(np.float32) if "crop_mask" in d else np.zeros_like(h_agl)
    albedo = d["albedo"].astype(np.float32)

    terrain_rgba = np.stack((h_agl, urban, water, heat_w), axis=-1).astype(np.float32)
    biomes_rgba = np.stack((forest, paramo, np.clip(crop, 0.0, 1.0), albedo), axis=-1).astype(np.float16)
    z_ref_asl = float(d["z_ref_asl"]) if "z_ref_asl" in d else float(d["valley_asl"])
    return terrain_rgba, biomes_rgba, z_ref_asl, float(h_agl.max())


def load_live_atmos(valley_asl: float, path: str = LIVE_NPZ) -> AtmosDataset:
    d = _open_npz_checked(path, "atmosférico live")
    missing = [k for k in REQUIRED_LIVE_KEYS if k not in d]
    if missing:
        raise InvalidDatasetError(f"Archivo atmosférico '{path}' incompleto; faltan claves: {missing}.")
    z_agl_check = np.asarray(d["z_agl_m"], dtype=np.float64)
    p_check = np.asarray(d["p_hpa"], dtype=np.float64)
    t_check = np.asarray(d["t_c"], dtype=np.float64)
    if z_agl_check.ndim != 1 or z_agl_check.size < 2 or not np.isfinite(z_agl_check).all():
        raise InvalidDatasetError(f"Archivo atmosférico '{path}': 'z_agl_m' inválido (shape={z_agl_check.shape}).")
    if not (p_check.shape == z_agl_check.shape == t_check.shape):
        raise InvalidDatasetError(f"Archivo atmosférico '{path}': longitudes inconsistentes en perfil vertical.")
    if not (np.isfinite(p_check).all() and np.isfinite(t_check).all()):
        raise InvalidDatasetError(f"Archivo atmosférico '{path}': 'p_hpa' o 't_c' contienen valores NaN/Inf.")
    stamp = str(d["stamp"].item())[-5:]
    goes_file = str(d["goes_c13_file"].item())

    cm = d["goes_cloud_mask"].astype(np.float32)
    lm = d["goes_low_mid_mask"].astype(np.float32) if "goes_low_mid_mask" in d else cm
    cth_agl = np.clip(np.nan_to_num(d["goes_cth_agl_m"], nan=0.0), 0.0, 12_000.0).astype(np.float32)
    tau_n = np.clip(d["goes_tau_opt"] / 35.0, 0.0, 1.0).astype(np.float32)
    goes_local = np.stack((cm, lm, cth_agl, tau_n), axis=-1).astype(np.float16)

    tb_reg = d["goes_tb_reg_k"].astype(np.float32)
    ht_reg_agl = d["goes_ht_reg_asl_m"].astype(np.float32) - valley_asl
    bcm_reg = np.nan_to_num(d["goes_bcm_reg"].astype(np.float32), nan=0.0)
    cold = np.clip((260.0 - np.nan_to_num(tb_reg, nan=280.0)) / 48.0, 0.0, 1.0)
    is_high = np.where(np.isfinite(ht_reg_agl), smoothstep_np(5600.0, 6800.0, ht_reg_agl), smoothstep_np(258.0, 242.0, tb_reg))
    high_op = np.clip(is_high * np.maximum(bcm_reg, smoothstep_np(266.0, 248.0, tb_reg)) * (0.45 + 0.55 * cold), 0.0, 1.0)
    goes_reg = np.stack((high_op, cold), axis=-1).astype(np.float16)

    hm = d["goes_high_mask"] > 0.5 if "goes_high_mask" in d else (cth_agl > 6200.0)
    valid_hi = hm & (cth_agl > 6200.0)
    cirrus_alt = float(np.clip(np.nanmedian(cth_agl[valid_hi]), 7200.0, 10_500.0)) if valid_hi.any() else 8600.0

    is_synth = "SYNTHETIC" in goes_file.upper()
    age_min, age_desc = describe_npz_age(path, d)
    schema_v = int(d["schema_ver"]) if "schema_ver" in d else 2
    tag_src = "Sintético" if is_synth else "Live"
    print(f"[Datos][{tag_src}] {os.path.basename(path)} (v{schema_v}) | Antigüedad: {age_desc}")
    if (not is_synth) and (age_min is not None) and (age_min > 60.0):
        print(f"[Datos][Aviso] {os.path.basename(path)} tiene {age_min:.0f} min (>60 min); considera ejecutar --refresh.")

    return AtmosDataset(
        stamp=stamp, source="GOES19+OM(NWP)", goes_file=goes_file,
        z_agl=d["z_agl_m"].astype(np.float64), p_hpa=d["p_hpa"].astype(np.float64),
        t_c=d["t_c"].astype(np.float64), td_c=d["td_c"].astype(np.float64),
        rh_pct=d["rh_pct"].astype(np.float64),
        u_east=d["u_ms"].astype(np.float64), w_south=-d["v_ms"].astype(np.float64),
        precip_mm=float(d["precip_mm"]),
        low=float(d["cloud_low"]), mid=float(d["cloud_mid"]), high=float(d["cloud_high"]),
        lcl_m=float(d["lcl_agl_m"]), freeze_m=float(d["freeze_agl_m"]),
        cape=float(d["cape_jkg"]), cin=float(d["cin_jkg"]),
        cirrus_alt_m=cirrus_alt, goes_local_rgba=goes_local, goes_reg_rg=goes_reg,
    )


def describe_atmos(a: AtmosDataset) -> str:
    spd = math.hypot(float(a.u_east[0]), float(a.w_south[0]))
    deg = (math.degrees(math.atan2(-a.u_east[0], a.w_south[0])) + 360.0) % 360.0
    card = CARDINALS[int((deg + 11.25) // 22.5) % 16]
    return (
        f"{a.t_c[0]:.1f}°C HR {a.rh_pct[0]:.0f}% | B/M/A "
        f"{100*a.low:.0f}/{100*a.mid:.0f}/{100*a.high:.0f}% | "
        f"{card} {3.6*spd:.0f} km/h | {a.precip_mm:.2f} mm"
    )


J2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
RE, RTOP = 6360e3, 6460e3
BETA_R = np.array((5.802e-6, 13.558e-6, 33.1e-6))
BETA_ME = 4.44e-6
BETA_O = np.array((0.650e-6, 1.881e-6, 0.085e-6))


def _ecliptic_to_world(lon: float, lat: float, days: float) -> np.ndarray:
    eps = math.radians(23.439 - 4e-7 * days)
    x = math.cos(lat) * math.cos(lon)
    y = math.cos(eps) * math.cos(lat) * math.sin(lon) - math.sin(eps) * math.sin(lat)
    z = math.sin(eps) * math.cos(lat) * math.sin(lon) + math.cos(eps) * math.sin(lat)
    ra, dec = math.atan2(y, x), math.asin(max(-1.0, min(1.0, z)))
    hour = math.radians((280.46061837 + 360.98564736629 * days + LON) % 360.0) - ra
    phi = math.radians(LAT)
    east = -math.cos(dec) * math.sin(hour)
    north = math.cos(phi) * math.sin(dec) - math.sin(phi) * math.cos(dec) * math.cos(hour)
    up = math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(hour)
    v = np.array((east, up, -north), dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def sun_direction(when: datetime) -> np.ndarray:
    d = (when - J2000).total_seconds() / 86400.0
    g = math.radians(357.528 + 0.9856003 * d)
    lon = 280.460 + 0.9856474 * d + 1.915 * math.sin(g) + 0.020 * math.sin(2.0 * g)
    return _ecliptic_to_world(math.radians(lon % 360.0), 0.0, d)


def moon_direction(when: datetime) -> np.ndarray:
    d = (when - J2000).total_seconds() / 86400.0
    T = d / 36525.0
    s = lambda a, b: math.sin(math.radians(a + b * T))
    lon = (
        218.32 + 481267.881*T + 6.29*s(134.9, 477198.85) - 1.27*s(259.2, -413335.38)
        + 0.66*s(235.7, 890534.23) + 0.21*s(269.9, 954397.70)
        - 0.19*s(357.5, 35999.05) - 0.11*s(186.6, 966404.05)
    )
    lat = (
        5.13*s(93.3, 483202.03) + 0.28*s(228.2, 960400.87)
        - 0.28*s(318.3, 6003.18) - 0.17*s(217.6, -407332.20)
    )
    return _ecliptic_to_world(math.radians(lon % 360.0), math.radians(lat), d)


def sun_transmittance(sin_el: float, alt_asl: float) -> np.ndarray:
    r0 = RE + alt_asl
    closest = r0 * math.sqrt(max(1.0 - sin_el * sin_el, 0.0)) if sin_el < 0.0 else r0
    vis = float(smoothstep_np(RE - 600.0, RE + 2600.0, closest))
    if vis <= 0.0:
        return np.zeros(3)
    length = -r0 * sin_el + math.sqrt(max((r0 * sin_el)**2 + RTOP*RTOP - r0*r0, 0.0))
    s = length * np.linspace(0.0, 1.0, 97) ** 2
    mid, ds = 0.5 * (s[1:] + s[:-1]), np.diff(s)
    h = np.maximum(np.sqrt(r0*r0 + mid*mid + 2.0*r0*mid*sin_el) - RE, 0.0)
    tau = (
        BETA_R * np.sum(np.exp(-h / 8000.0) * ds)
        + BETA_ME * np.sum(np.exp(-h / 1200.0) * ds)
        + BETA_O * np.sum(np.maximum(0.0, 1.0 - np.abs(h - 25e3) / 15e3) * ds)
    )
    return np.exp(-tau) * vis


def compute_environment(when: datetime, valley_asl: float, cirrus_alt_m: float) -> dict:
    sun, moon = sun_direction(when), moon_direction(when)
    el_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(sun[1])))))
    moon_illum = 0.5 * (1.0 - float(np.dot(sun, moon)))
    lights = [SUN_INTENSITY * sun_transmittance(float(sun[1]), valley_asl + h) for h in (200, 1100, 5000, cirrus_alt_m)]
    moon_vis = float(smoothstep_np(-0.04, 0.16, float(moon[1])))
    moonlight = MOON_INTENSITY * (0.25 + 0.75 * moon_illum) * moon_vis * np.array((0.56, 0.70, 1.0))

    light_dir, sun_disk = sun, 1.6 * lights[0]
    if lights[2].sum() < moonlight.sum():
        light_dir, lights = moon, [moonlight] * 4

    night = float(smoothstep_np(1.5, -7.5, el_deg))
    night_sky = np.array((0.0018, 0.0026, 0.0052)) * night * (1.0 + 1.8 * moon_illum * max(float(moon[1]), 0.0))
    exposure = float(np.interp(el_deg, (-14, -6, -2, 3, 14, 90), (6.4, 4.1, 2.3, 1.35, 1.0, 0.82)))
    return {
        "sun_y": float(sun[1]),
        "uniforms": {
            "uSunDir": sun, "uMoonDir": moon, "uLightDir": light_dir,
            "uGroundLight": lights[0], "uSunLow": lights[1], "uSunHigh": lights[2],
            "uCirrusLight": lights[3], "uSunDisk": sun_disk,
            "uNight": night, "uNightSky": night_sky, "uExposure": exposure,
        },
    }


# =============================================================================
# 3. MALLA DE TERRENO, PATRONES DE TURBULENCIA Y RUIDO 3D PERLIN-WORLEY
# =============================================================================

def build_terrain_mesh(grid_n: int = TERRAIN_MESH_N) -> tuple[np.ndarray, np.ndarray]:
    lin = np.linspace(-0.5 * TERRAIN_SPAN, 0.5 * TERRAIN_SPAN, grid_n, dtype=np.float32)
    gx, gz = np.meshgrid(lin, lin)
    verts = np.stack((gx, gz), axis=-1).reshape(-1, 2).astype(np.float32)
    r, c = np.arange(grid_n - 1, dtype=np.uint32)[:, None], np.arange(grid_n - 1, dtype=np.uint32)[None, :]
    v00 = r * grid_n + c
    tris = np.stack((v00, v00 + grid_n, v00 + 1, v00 + 1, v00 + grid_n, v00 + grid_n + 1), axis=-1).reshape(-1)
    return verts, tris.astype(np.uint32)


def _periodic_fbm_2d(n: int, k_min: int, k_max: int, slope: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    k = np.hypot(np.fft.fftfreq(n)[None, :] * n, np.fft.fftfreq(n)[:, None] * n)
    spec = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    filt = np.where((k >= k_min) & (k <= k_max), np.power(np.maximum(k, 1.0), -slope), 0.0)
    f = np.fft.ifft2(spec * filt).real
    return ((f - f.mean()) / (f.std() + 1e-8)).astype(np.float32)


def build_cloud_patterns_rgba(n: int = PATTERN_N) -> np.ndarray:
    return np.stack((
        _periodic_fbm_2d(n, 2, 11, 1.35, 101), _periodic_fbm_2d(n, 2, 11, 1.35, 202),
        _periodic_fbm_2d(n, 2, 9, 1.45, 303), _periodic_fbm_2d(n, 2, 9, 1.45, 404),
    ), axis=-1).astype(np.float32)


def _norm_pct(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, (1.0, 99.0))
    return np.clip((a - lo) / (hi - lo + 1e-8), 0.0, 1.0).astype(np.float32)


def _lattice3(n: int, freq: int):
    c = (np.arange(n, dtype=np.float32) + 0.5) * freq / n
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    ci = [a.astype(np.int32) for a in (x, y, z)]
    return ci, [a - i for a, i in zip((x, y, z), ci)]


def _perlin3(n: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    grad = rng.standard_normal((freq, freq, freq, 3)).astype(np.float32)
    grad /= np.linalg.norm(grad, axis=-1, keepdims=True) + 1e-8
    (xi, yi, zi), (xf, yf, zf) = _lattice3(n, freq)
    u, v, w = (t * t * t * (t * (t * 6.0 - 15.0) + 10.0) for t in (xf, yf, zf))
    out = np.zeros_like(xf)
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                g = grad[(zi + dz) % freq, (yi + dy) % freq, (xi + dx) % freq]
                dot = g[..., 0]*(xf - dx) + g[..., 1]*(yf - dy) + g[..., 2]*(zf - dz)
                out += dot * (u if dx else 1.0 - u) * (v if dy else 1.0 - v) * (w if dz else 1.0 - w)
    return out


def _worley3(n: int, freq: int, rng: np.random.Generator) -> np.ndarray:
    pts = rng.random((freq, freq, freq, 3), dtype=np.float32)
    (xi, yi, zi), (xf, yf, zf) = _lattice3(n, freq)
    best = np.full(xf.shape, 9.0, dtype=np.float32)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                p = pts[(zi + dz) % freq, (yi + dy) % freq, (xi + dx) % freq]
                np.minimum(best, (p[..., 0]+dx-xf)**2 + (p[..., 1]+dy-yf)**2 + (p[..., 2]+dz-zf)**2, out=best)
    return 1.0 - np.clip(np.sqrt(best), 0.0, 1.0)


def bake_noise_3d(n: int = NOISE_N, seed: int = 7) -> np.ndarray:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    perlin = _norm_pct(_perlin3(n, 4, rng) + 0.5 * _perlin3(n, 8, rng) + 0.25 * _perlin3(n, 16, rng))
    w4, w8, w16 = _worley3(n, 4, rng), _worley3(n, 8, rng), _worley3(n, 16, rng)
    billow = _norm_pct(0.625 * w4 + 0.25 * w8 + 0.125 * w16)
    pw = _norm_pct(billow + perlin * (1.0 - billow))
    erode = _norm_pct(0.65 * w8 + 0.35 * w16)
    print(f"[GPU] Ruido 3D Perlin-Worley {n}³ horneado en {(time.perf_counter()-t0)*1000:.0f} ms")
    return (np.stack((pw, erode, perlin, w16), axis=-1) * 255.0 + 0.5).astype(np.uint8)
