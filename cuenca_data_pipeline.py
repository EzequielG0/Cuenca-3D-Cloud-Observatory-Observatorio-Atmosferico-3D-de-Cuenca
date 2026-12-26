#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cuenca_data_pipeline.py (v2)
Ingesta observacional real para la simulación 3D de nubes en Cuenca, Ecuador.

Genera dos artefactos en proyección UTM 17S (EPSG:32717, 40 km × 40 km, 512×512):
  1. cuenca_static_gis.npz  : Copernicus DEM GLO-30 (30 m) + fracciones exactas desde
                              ESA WorldCover 2021 nativo (10 m -> bloques 8×8) +
                              parámetros superficiales físicos (albedo, z0, calor sensible).
  2. cuenca_live_atmos.npz  : Perfil vertical de modelo numérico Open-Meteo NWP
                              (10 m, 80 m .. 200 hPa; no es un radiosondeo) + NetCDF4 reales
                              de GOES-19 (CMIPF C13, ACHAF, ACMF, CODF diurno) proyectados
                              en malla local (40 km) y contexto regional (240 km).

Uso:
    python cuenca_data_pipeline.py             # actualiza datos en vivo y genera diagnóstico PNG
    python cuenca_data_pipeline.py --rebuild   # fuerza redescarga de DEM y ESA WorldCover
"""
from __future__ import annotations

import argparse
import io
import math
import os
import re
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

try:
    import h5py
except ImportError:
    h5py = None
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize
from matplotlib.patches import Rectangle
import numpy as np
try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject
except ImportError:
    rasterio = None
    Resampling = None
    from_bounds = None
    reproject = None
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator
import requests


# =============================================================================
# 1. CONFIGURACIÓN GEOGRÁFICA Y DOMINIOS MÉTRICOS (UTM 17S)
# =============================================================================

LAT, LON = -2.9001, -79.0059
TZ_EC = timezone(timedelta(hours=-5))
CRS_WGS84 = "EPSG:4326"
CRS_UTM17S = "EPSG:32717"

SPAN_M = 40_000.0        # Dominio de simulación local: 40 km × 40 km
GRID_N = 512             # ~78.1 m/píxel en la malla unificada
LC_SUB = 8               # 512 * 8 = 4096 (~9.76 m/px: resolución nativa de ESA WorldCover)
LC_HI_N = GRID_N * LC_SUB
DX_M = SPAN_M / GRID_N

REG_SPAN_M = 240_000.0   # Contexto mesoescalar GOES-19: 240 km × 240 km
REG_N = 240              # 1 km/píxel

SCHEMA_VER = 3
# Fase 6.5 / 6.6: umbrales documentados de frescura, desfase GOES y reintentos HTTP
MAX_GOES_SKEW_MIN = 20.0   # min; cadencia Full Disk GOES-19 = 10 min (desfase > 20 min rechaza auxiliar)
WARN_GOES_AGE_MIN = 45.0   # min; aviso si el producto GOES más reciente supera 45 min
MAX_GOES_AGE_MIN = 180.0   # min; rechazo en modo estricto o degradación con alerta
HTTP_MAX_RETRIES = 3       # intentos totales ante errores transitorios (red, 429, 5xx)
HTTP_BACKOFF_BASE_S = 1.0  # s; espera exponencial 1s, 2s, 4s

# Parámetros nominales GRS80 / GOES-19 East (-75.2° W) para evaluación offline de paralaje
GOES19_DEFAULT_PROJ = {
    "semi_major_axis": 6378137.0,
    "semi_minor_axis": 6356752.31414,
    "perspective_point_height": 35786023.0,
    "longitude_of_projection_origin": -75.2,
}

# Especificaciones físicas por variable GOES-19 ABI L2 (unidades esperadas, rango válido, DQF)
GOES_PRODUCT_SPECS = {
    "CMI": {"units": ("k", "kelvin"), "valid_range": (160.0, 340.0), "dqf_var": "DQF", "dqf_good": (0,)},
    "HT":  {"units": ("m", "meter", "meters"), "valid_range": (0.0, 22000.0), "dqf_var": "DQF", "dqf_good": (0,)},
    "BCM": {"units": ("1", "", "none", "dimensionless"), "valid_range": (0.0, 1.0), "dqf_var": "DQF", "dqf_good": (0,)},
    "COD": {"units": ("1", "", "none", "dimensionless"), "valid_range": (0.0, 160.0), "dqf_var": "DQF", "dqf_good": (0,)},
}

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_NPZ = os.path.join(OUT_DIR, "cuenca_static_gis.npz")
LIVE_NPZ = os.path.join(OUT_DIR, "cuenca_live_atmos.npz")
DIAG_PNG = os.path.join(OUT_DIR, "cuenca_data_check.png")

G_ACCEL, CP, RD, RV, LV = 9.80665, 1004.0, 287.05, 461.50, 2.501e6
EPS_GAS = RD / RV

# Propiedades físicas por clase ESA WorldCover 2021: (albedo, z0 [m], peso calor sensible)
ESA_PHYSICS = {
    10: (0.14, 1.000, 0.85),   # Bosque / arbolado
    20: (0.18, 0.250, 0.95),   # Matorral
    30: (0.20, 0.080, 0.90),   # Pastizal / páramo andino
    40: (0.20, 0.120, 0.92),   # Cultivos
    50: (0.16, 0.850, 1.35),   # Urbano (isla de calor de Cuenca)
    60: (0.26, 0.020, 1.15),   # Suelo desnudo / roca
    70: (0.70, 0.005, 0.20),   # Nieve / hielo
    80: (0.07, 0.0005, 0.15),  # Agua permanente (ríos / lagunas del Cajas)
    90: (0.14, 0.060, 0.45),   # Humedales / bofedales
    95: (0.14, 0.800, 0.50),   # Manglar
    100: (0.22, 0.030, 0.70),  # Musgo / líquenes
}

# Puntos de referencia reales para verificar alineación sobre el valle y el Cajas
LANDMARKS = [
    ("Cuenca", -2.8974, -79.0045),
    ("Turi", -2.9255, -79.0056),
    ("Llaviucu", -2.8435, -79.1460),
    ("Azogues", -2.7395, -78.8480),
]


def build_utm_grid(span_m: float, n: int) -> dict:
    """Construye malla cartesiana UTM 17S y coordenadas WGS84 (fila 0 = Norte, col 0 = Oeste)."""
    to_utm = Transformer.from_crs(CRS_WGS84, CRS_UTM17S, always_xy=True)
    to_wgs = Transformer.from_crs(CRS_UTM17S, CRS_WGS84, always_xy=True)
    cx, cy = to_utm.transform(LON, LAT)

    half = 0.5 * span_m
    xmin, xmax = cx - half, cx + half
    ymin, ymax = cy - half, cy + half
    dx = span_m / n
    dst_transform = from_bounds(xmin, ymin, xmax, ymax, n, n) if from_bounds is not None else None

    xs_utm = xmin + (np.arange(n, dtype=np.float64) + 0.5) * dx
    ys_utm = ymax - (np.arange(n, dtype=np.float64) + 0.5) * dx
    XX, YY = np.meshgrid(xs_utm, ys_utm)
    LON_G, LAT_G = to_wgs.transform(XX, YY)

    return {
        "n": n, "span_m": span_m, "dx": dx, "cx": cx, "cy": cy,
        "bounds_utm": (xmin, ymin, xmax, ymax),
        "bounds_wgs": (float(LON_G.min()), float(LAT_G.min()), float(LON_G.max()), float(LAT_G.max())),
        "transform": dst_transform,
        "x_rel_m": (XX - cx).astype(np.float32),
        "z_rel_m": (cy - YY).astype(np.float32),  # +Z hacia el Sur
        "lon": LON_G.astype(np.float32),
        "lat": LAT_G.astype(np.float32),
    }


def landmarks_km(grid: dict) -> list[tuple[str, float, float]]:
    to_utm = Transformer.from_crs(CRS_WGS84, CRS_UTM17S, always_xy=True)
    out = []
    for name, la, lo in LANDMARKS:
        x, y = to_utm.transform(lo, la)
        out.append((name, (x - grid["cx"]) / 1000.0, (y - grid["cy"]) / 1000.0))
    return out


def verify_grid_orientation(grid: dict) -> dict:
    """Fase 6.8: Verifica orientación de malla (fila 0 = Norte, col 0 = Oeste)
    usando gradientes lat/lon y cuadrantes relativos de los hitos conocidos de Cuenca.
    """
    lat = np.asarray(grid["lat"], dtype=np.float64)
    lon = np.asarray(grid["lon"], dtype=np.float64)
    dlat_drow = float(np.mean(np.diff(lat, axis=0)))
    dlon_dcol = float(np.mean(np.diff(lon, axis=1)))
    if not (dlat_drow < 0.0 and dlon_dcol > 0.0):
        raise ValueError(
            f"Orientación de malla inválida: dlat/drow={dlat_drow:.3e} (esperado <0), "
            f"dlon/dcol={dlon_dcol:.3e} (esperado >0)."
        )

    lm = {name: (xk, yk) for name, xk, yk in landmarks_km(grid)}
    # yk = (y_utm - cy)/1000 (+Norte); xk = (x_utm - cx)/1000 (+Este)
    cx_k, cy_k = lm["Cuenca"]
    checks = {
        "turi_south_of_cuenca": lm["Turi"][1] < cy_k,
        "llaviucu_nw_of_cuenca": (lm["Llaviucu"][0] < cx_k) and (lm["Llaviucu"][1] > cy_k),
        "azogues_ne_of_cuenca": (lm["Azogues"][0] > cx_k) and (lm["Azogues"][1] > cy_k),
    }
    if not all(checks.values()):
        raise ValueError(f"Verificación de hitos falló: {checks} | landmarks={lm}")
    return {"dlat_drow": dlat_drow, "dlon_dcol": dlon_dcol, "checks": checks, "landmarks_km": lm}


def atomic_savez_compressed(path: str, **arrays) -> None:
    """Fase 6.7: Escritura atómica de .npz mediante archivo temporal + fsync + os.replace."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".npz", dir=parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _http_get_with_retry(
    url: str,
    params: dict | None = None,
    timeout: float = 15.0,
    max_retries: int = HTTP_MAX_RETRIES,
    backoff_base: float = HTTP_BACKOFF_BASE_S,
    sleep_fn=time.sleep,
    get_fn=requests.get,
) -> requests.Response:
    """Fase 6.6: Petición HTTP GET con reintentos y backoff exponencial ante fallos transitorios."""
    last_exc: Exception | None = None
    for attempt in range(max(1, int(max_retries))):
        try:
            resp = get_fn(url, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {resp.status_code} transitorio en {url}", response=resp)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                delay = backoff_base * (2 ** attempt)
                sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


# =============================================================================
# 2. CAPA ESTÁTICA GIS: COPERNICUS DEM 30 m + ESA WORLDCOVER 10 m FRACCIONAL
# =============================================================================

def _copernicus_tile_urls(bounds_wgs: tuple[float, float, float, float]) -> list[str]:
    lon0, lat0, lon1, lat1 = bounds_wgs
    urls = []
    for la in range(math.floor(lat0), math.floor(lat1) + 1):
        for lo in range(math.floor(lon0), math.floor(lon1) + 1):
            ns, ew = ("N" if la >= 0 else "S"), ("E" if lo >= 0 else "W")
            tag = f"Copernicus_DSM_COG_10_{ns}{abs(la):02d}_00_{ew}{abs(lo):03d}_00_DEM"
            urls.append(f"https://copernicus-dem-30m.s3.amazonaws.com/{tag}/{tag}.tif")
    return urls


def _worldcover_tile_urls(bounds_wgs: tuple[float, float, float, float]) -> list[str]:
    lon0, lat0, lon1, lat1 = bounds_wgs
    urls = []
    for la in range(math.floor(lat0 / 3.0) * 3, math.floor(lat1 / 3.0) * 3 + 1, 3):
        for lo in range(math.floor(lon0 / 3.0) * 3, math.floor(lon1 / 3.0) * 3 + 1, 3):
            ns, ew = ("N" if la >= 0 else "S"), ("E" if lo >= 0 else "W")
            tag = f"{ns}{abs(la):02d}{ew}{abs(lo):03d}"
            urls.append(f"https://esa-worldcover.s3.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tag}_Map.tif")
    return urls


def _stream_cog_mosaic(urls: list[str], bounds_utm: tuple[float, float, float, float],
                       out_n: int, dtype, nodata, resampling) -> np.ndarray:
    if rasterio is None or from_bounds is None:
        raise ImportError("rasterio es necesario para descargar COG (Copernicus DEM / ESA WorldCover).")
    dst_tf = from_bounds(*bounds_utm, out_n, out_n)
    out = np.full((out_n, out_n), nodata, dtype=dtype)
    env_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
        "AWS_NO_SIGN_REQUEST": "YES",
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    }
    with rasterio.Env(**env_opts):
        for url in urls:
            print(f"  -> COG ({out_n}×{out_n}): {os.path.basename(url)}")
            with rasterio.open(url) as src:
                buf = np.full((out_n, out_n), nodata, dtype=dtype)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=buf,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=dst_tf,
                    dst_crs=CRS_UTM17S,
                    resampling=resampling,
                    dst_nodata=nodata,
                    init_dest_nodata=True,
                )
                valid = np.isfinite(buf) if np.issubdtype(dtype, np.floating) else (buf != nodata)
                out[valid] = buf[valid]
    return out


def _block_fraction(lc_hi: np.ndarray, codes: tuple[int, ...]) -> np.ndarray:
    """Fracción exacta [0, 1] de píxeles 10 m dentro de cada celda de 78 m (bloques 8×8)."""
    m = np.isin(lc_hi, codes) if len(codes) > 1 else (lc_hi == codes[0])
    return m.reshape(GRID_N, LC_SUB, GRID_N, LC_SUB).mean(axis=(1, 3), dtype=np.float32)


def build_or_load_static_gis(grid: dict, rebuild: bool = False) -> dict:
    if os.path.exists(STATIC_NPZ) and not rebuild:
        cached = dict(np.load(STATIC_NPZ))
        if int(cached.get("schema_ver", 1)) >= SCHEMA_VER:
            print(f"[GIS] Cargando caché estático v{SCHEMA_VER}: {STATIC_NPZ}")
            return cached
        print("[GIS] Caché v1 detectado -> actualizando a fracciones nativas 10 m (v2)...")

    t0 = time.perf_counter()
    print("[GIS] Descargando Copernicus DEM GLO-30 (30 m)...")
    dem_asl = _stream_cog_mosaic(
        _copernicus_tile_urls(grid["bounds_wgs"]), grid["bounds_utm"], GRID_N,
        dtype=np.float32, nodata=np.nan, resampling=Resampling.bilinear,
    )
    if np.isnan(dem_asl).any():
        dem_asl = np.where(np.isnan(dem_asl), np.nanmedian(dem_asl), dem_asl)

    print("[GIS] Descargando ESA WorldCover 2021 a resolución nativa 10 m (4096×4096)...")
    lc_hi = _stream_cog_mosaic(
        _worldcover_tile_urls(grid["bounds_wgs"]), grid["bounds_utm"], LC_HI_N,
        dtype=np.uint8, nodata=0, resampling=Resampling.nearest,
    )

    # Cota del valle central de Cuenca (percentil 5 en radio 4 km, para referencia urbana/Open-Meteo)
    r_center = np.hypot(grid["x_rel_m"], grid["z_rel_m"])
    valley_asl = float(np.percentile(dem_asl[r_center < 4000.0], 5.0))
    # Fase 6.1: referencia vertical en el punto más bajo del dominio para no aplanar valles bajos
    # (ej. cañón del río Paute al NE). Toda la topografía queda >= 0 sin recorte artificial.
    domain_min_asl = float(np.nanmin(dem_asl))
    dem_agl = (dem_asl - domain_min_asl).astype(np.float32)

    # Fracciones continuas exactas desde 10 m (conserva ríos estrechos y bordes urbanos)
    forest_frac = _block_fraction(lc_hi, (10,))
    shrub_frac = _block_fraction(lc_hi, (20,))
    grass_frac = _block_fraction(lc_hi, (30,))
    crop_frac = _block_fraction(lc_hi, (40,))
    urban_frac = _block_fraction(lc_hi, (50,))
    bare_frac = _block_fraction(lc_hi, (60, 70, 100))
    water_frac = _block_fraction(lc_hi, (80,))
    wetland_frac = _block_fraction(lc_hi, (90, 95))

    # Parámetros físicos promediados por área real (albedo y calor lineal; z0 media geométrica)
    albedo = np.zeros((GRID_N, GRID_N), dtype=np.float32)
    log_z0 = np.zeros((GRID_N, GRID_N), dtype=np.float32)
    heat_w = np.zeros((GRID_N, GRID_N), dtype=np.float32)
    cov_sum = np.zeros((GRID_N, GRID_N), dtype=np.float32)

    for cls, (alb, rough, hw) in ESA_PHYSICS.items():
        fr = _block_fraction(lc_hi, (cls,))
        albedo += fr * alb
        log_z0 += fr * math.log(max(rough, 1e-4))
        heat_w += fr * hw
        cov_sum += fr

    miss = cov_sum < 0.01
    norm = np.where(miss, 1.0, cov_sum)
    albedo = np.where(miss, 0.18, albedo / norm).astype(np.float32)
    z0 = np.where(miss, 0.15, np.exp(log_z0 / norm)).astype(np.float32)
    heat_w = np.where(miss, 0.90, heat_w / norm).astype(np.float32)

    # Clase mayoritaria aproximada para referencia rápida
    lc_512 = lc_hi[LC_SUB // 2::LC_SUB, LC_SUB // 2::LC_SUB].copy()
    del lc_hi

    paramo_frac = ((grass_frac + shrub_frac + wetland_frac) * (dem_asl > 3200.0)).astype(np.float32)

    static = {
        "schema_ver": np.int32(SCHEMA_VER),
        "elevation_asl": dem_asl,
        "elevation_agl": dem_agl,
        "valley_asl": np.float32(valley_asl),
        "domain_min_asl": np.float32(domain_min_asl),
        "z_ref_asl": np.float32(domain_min_asl),
        "landcover": lc_512,
        "urban_mask": urban_frac,
        "water_mask": water_frac,
        "forest_mask": forest_frac,
        "shrub_mask": shrub_frac,
        "grass_mask": grass_frac,
        "crop_mask": crop_frac,
        "bare_mask": bare_frac,
        "wetland_mask": wetland_frac,
        "paramo_mask": paramo_frac,
        "albedo": albedo,
        "z0_m": z0,
        "heat_weight": heat_w,
        "x_rel_m": grid["x_rel_m"],
        "z_rel_m": grid["z_rel_m"],
        "lat": grid["lat"],
        "lon": grid["lon"],
        "span_m": np.float32(SPAN_M),
        "generated_utc": np.array(datetime.now(timezone.utc).isoformat()),
    }
    atomic_savez_compressed(STATIC_NPZ, **static)
    print(
        f"[GIS] Guardado {STATIC_NPZ} en {time.perf_counter()-t0:.1f} s | "
        f"Valle: {valley_asl:.0f} m ASL | Cima máx: {dem_asl.max():.0f} m ASL | "
        f"Urbano: {100*urban_frac.mean():.2f}% | Agua: {100*water_frac.mean():.2f}% "
        f"(celdas con agua: {100*(water_frac > 0.01).mean():.2f}%)"
    )
    return static


# =============================================================================
# 3. PERFIL VERTICAL DE MODELO NUMÉRICO (OPEN-METEO NWP) + CURVA DE PARCELA
# =============================================================================
# Constantes de presión de saturación sobre agua líquida: Alduchov & Eskridge (1996),
# J. Appl. Meteor., 35, 601-609 (error relativo < 0.4% en [-40, 50] °C).
# Unificadas entre pipeline, CPU (Sim_Nubes.py) y GPU (CS_COMMON / CS_COLUMN_PROBE).
ES_A_HPA = 6.1094     # hPa, presión de saturación a 0 °C
ES_B_WATER = 17.625   # adimensional
ES_C_WATER = 243.04   # °C


def es_water_hpa(temp_c: np.ndarray) -> np.ndarray:
    """Presión de vapor de saturación sobre agua líquida [hPa] (Alduchov-Eskridge 1996)."""
    tc = np.clip(np.asarray(temp_c, dtype=np.float64), -75.0, 55.0)
    return ES_A_HPA * np.exp((ES_B_WATER * tc) / (tc + ES_C_WATER))


def qsat_water(temp_k: np.ndarray, p_hpa: np.ndarray) -> np.ndarray:
    """Razón de mezcla de saturación sobre agua [kg/kg] usando Alduchov-Eskridge (1996)."""
    es = es_water_hpa(np.asarray(temp_k, dtype=np.float64) - 273.15)
    return (EPS_GAS * es) / np.maximum(np.asarray(p_hpa, dtype=np.float64) - es, 1.5)


def dewpoint_c(temp_c: np.ndarray, rh_frac: np.ndarray) -> np.ndarray:
    """Punto de rocío [°C] como inversa analítica exacta de es_water_hpa (Alduchov-Eskridge 1996)."""
    tc = np.clip(np.asarray(temp_c, dtype=np.float64), -75.0, 55.0)
    rh = np.clip(np.asarray(rh_frac, dtype=np.float64), 0.01, 1.0)
    gam = np.log(rh) + (ES_B_WATER * tc) / (ES_C_WATER + tc)
    return (ES_C_WATER * gam) / np.maximum(ES_B_WATER - gam, 0.5)


def solar_elevation_deg(when_utc: datetime) -> float:
    j2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
    d = (when_utc - j2000).total_seconds() / 86400.0
    g = math.radians(357.528 + 0.9856003 * d)
    lon = math.radians((280.460 + 0.9856474 * d + 1.915 * math.sin(g) + 0.020 * math.sin(2.0 * g)) % 360.0)
    eps = math.radians(23.439 - 4e-7 * d)
    ra = math.atan2(math.cos(eps) * math.sin(lon), math.cos(lon))
    dec = math.asin(math.sin(eps) * math.sin(lon))
    hour = math.radians((280.46061837 + 360.98564736629 * d + LON) % 360.0) - ra
    phi = math.radians(LAT)
    sin_el = math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(hour)
    return math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))


def fetch_open_meteo_profile(
    valley_asl: float,
    z_ref_asl: float | None = None,
    payload: dict | None = None,
    now_ec: datetime | None = None,
) -> dict:
    """Obtiene y procesa el perfil vertical del modelo numérico Open-Meteo (no radiosondeo).

    Parámetros:
        valley_asl: cota de superficie [m ASL] para solicitar a Open-Meteo.
        z_ref_asl: cota base [m ASL] del dominio 3D (por defecto domain_min_asl o valley_asl).
        payload: dict JSON pre-cargado opcional para pruebas offline reproducibles.
        now_ec: datetime local opcional para seleccionar el índice horario.
    """
    if z_ref_asl is None:
        z_ref_asl = valley_asl
    if now_ec is None:
        now_ec = datetime.now(TZ_EC)
    h_idx = min(max(now_ec.hour, 0), 23)
    levels = (700, 600, 500, 400, 300, 250, 200)

    hr_vars = ["wind_speed_80m", "wind_direction_80m"]
    for p in levels:
        hr_vars.extend([
            f"temperature_{p}hPa", f"relative_humidity_{p}hPa",
            f"wind_speed_{p}hPa", f"wind_direction_{p}hPa", f"geopotential_height_{p}hPa",
        ])

    params = {
        "latitude": LAT, "longitude": LON, "elevation": valley_asl,
        "timezone": "America/Guayaquil", "wind_speed_unit": "ms", "forecast_days": 1,
        "current": (
            "temperature_2m,relative_humidity_2m,precipitation,surface_pressure,"
            "cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,"
            "wind_speed_10m,wind_direction_10m"
        ),
        "hourly": ",".join(hr_vars),
    }
    if payload is not None:
        data = payload
    else:
        resp = _http_get_with_retry("https://api.open-meteo.com/v1/forecast", params=params, timeout=10.0)
        data = resp.json()
    if not isinstance(data, dict) or "current" not in data or "hourly" not in data:
        raise ValueError("Respuesta Open-Meteo corrupta: faltan claves 'current' u 'hourly'.")
    cur, hr = data["current"], data["hourly"]

    def p_hr(k: str) -> float | None:
        arr = hr.get(k)
        if not (isinstance(arr, list) and len(arr) > h_idx and arr[h_idx] is not None):
            return None
        val = float(arr[h_idx])
        return val if math.isfinite(val) else None

    t0 = float(cur["temperature_2m"])
    rh0 = float(cur["relative_humidity_2m"])
    p0 = float(cur["surface_pressure"])
    w10s, w10d = float(cur["wind_speed_10m"]), float(cur["wind_direction_10m"])
    if not all(math.isfinite(v) for v in (t0, rh0, p0, w10s, w10d)):
        raise ValueError("Datos superficiales Open-Meteo contienen NaN/Inf.")
    if not (-60.0 <= t0 <= 55.0 and 0.0 <= rh0 <= 105.0 and 400.0 <= p0 <= 1080.0 and 0.0 <= w10s <= 120.0):
        raise ValueError(
            f"Datos superficiales Open-Meteo fuera de rango físico: "
            f"T={t0}°C, HR={rh0}%, p={p0} hPa, w10={w10s} m/s."
        )

    z_asl_list, p_list, t_list, rh_list = [valley_asl], [p0], [t0], [rh0]
    u_list = [-w10s * math.sin(math.radians(w10d))]
    v_list = [-w10s * math.cos(math.radians(w10d))]

    # Niveles isobáricos por encima de la superficie + 80 m
    iso_levels = []
    for p_lvl in levels:
        gh = p_hr(f"geopotential_height_{p_lvl}hPa")
        tc = p_hr(f"temperature_{p_lvl}hPa")
        rh = p_hr(f"relative_humidity_{p_lvl}hPa")
        ws = p_hr(f"wind_speed_{p_lvl}hPa")
        wd = p_hr(f"wind_direction_{p_lvl}hPa")
        if None in (gh, tc, rh, ws, wd) or gh <= valley_asl + 80.0:
            continue
        if not (-95.0 <= tc <= 55.0 and 0.0 <= rh <= 105.0 and 0.0 <= ws <= 150.0 and 0.0 <= gh <= 25000.0):
            continue
        iso_levels.append((gh, float(p_lvl), tc, rh, ws, wd))

    # Fase 6.2: integrar viento a 80 m AGL solicitado a Open-Meteo (interpolando p log-lineal, T y HR lineal)
    w80s = p_hr("wind_speed_80m")
    w80d = p_hr("wind_direction_80m")
    wind_80m_integrated = False
    if w80s is not None and w80d is not None and math.isfinite(w80s) and math.isfinite(w80d):
        z80 = valley_asl + 80.0
        if iso_levels and iso_levels[0][0] > z80 + 10.0:
            gh1, p1, t1, rh1, _, _ = iso_levels[0]
            frac = 80.0 / max(gh1 - valley_asl, 80.0)
            p80 = math.exp(math.log(max(p0, 50.0)) + frac * (math.log(max(p1, 50.0)) - math.log(max(p0, 50.0))))
            t80 = t0 + frac * (t1 - t0)
            rh80 = rh0 + frac * (rh1 - rh0)
        else:
            p80 = p0 * math.exp(-G_ACCEL * 80.0 / (RD * (t0 + 273.15)))
            t80 = t0 - 0.0065 * 80.0
            rh80 = rh0
        z_asl_list.append(z80)
        p_list.append(p80)
        t_list.append(t80)
        rh_list.append(rh80)
        u_list.append(-w80s * math.sin(math.radians(w80d)))
        v_list.append(-w80s * math.cos(math.radians(w80d)))
        wind_80m_integrated = True

    for gh, p_lvl_f, tc, rh, ws, wd in iso_levels:
        z_asl_list.append(gh); p_list.append(p_lvl_f); t_list.append(tc); rh_list.append(rh)
        u_list.append(-ws * math.sin(math.radians(wd)))
        v_list.append(-ws * math.cos(math.radians(wd)))

    z_asl = np.array(z_asl_list, dtype=np.float32)
    z_agl = (z_asl - float(z_ref_asl)).astype(np.float32)
    p_hpa = np.array(p_list, dtype=np.float32)
    t_c = np.array(t_list, dtype=np.float32)
    rh_pct = np.array(rh_list, dtype=np.float32)
    u_ms = np.array(u_list, dtype=np.float32)
    v_ms = np.array(v_list, dtype=np.float32)

    rh_frac = np.clip(rh_pct / 100.0, 0.01, 1.0)
    td_c = dewpoint_c(t_c, rh_frac).astype(np.float32)
    t_k = t_c + 273.15
    qv = (qsat_water(t_k, p_hpa) * rh_frac).astype(np.float32)
    theta = (t_k * np.power(1000.0 / p_hpa, RD / CP)).astype(np.float32)

    # Perfil fino cada 100 m para curva de parcela exacta, CAPE, CIN e isoterma 0 °C
    lcl_agl = float(np.clip(125.0 * (t_c[0] - td_c[0]), 150.0, 3500.0))
    z_fine = np.arange(0.0, min(float(z_agl[-1]), 11_000.0) + 1.0, 100.0, dtype=np.float64)
    t_f = np.interp(z_fine, z_agl, t_k)
    p_f = np.exp(np.interp(z_fine, z_agl, np.log(p_hpa)))
    rh_f = np.interp(z_fine, z_agl, rh_frac)
    qv_f = qsat_water(t_f, p_f) * rh_f
    tv_f = t_f * (1.0 + 0.608 * qv_f)

    idx_frz = np.where(t_f <= 273.15)[0]
    freeze_agl = float(z_fine[idx_frz[0]]) if len(idx_frz) else float(z_fine[-1])

    tp_arr = np.empty_like(z_fine)
    tp, qp = float(t_f[0]), float(qv_f[0])
    tp_arr[0] = tp
    cape, cin = 0.0, 0.0
    saturated = False
    for j in range(1, len(z_fine)):
        dz = float(z_fine[j] - z_fine[j - 1])
        p_mid = math.sqrt(float(p_f[j - 1]) * float(p_f[j]))
        if not saturated:
            tp_dry = tp - (G_ACCEL / CP) * dz
            qsp_dry = float(qsat_water(np.array([tp_dry]), np.array([p_f[j]]))[0])
            if qp < qsp_dry:
                tp = tp_dry
            else:
                saturated = True
                qsp = float(qsat_water(np.array([tp]), np.array([p_mid]))[0])
                gm = (G_ACCEL / CP) * (1.0 + LV * qsp / (RD * tp)) / (1.0 + LV * LV * qsp / (CP * RV * tp * tp))
                tp -= gm * dz
                qp = float(qsat_water(np.array([tp]), np.array([p_f[j]]))[0])
        else:
            qsp = float(qsat_water(np.array([tp]), np.array([p_mid]))[0])
            gm = (G_ACCEL / CP) * (1.0 + LV * qsp / (RD * tp)) / (1.0 + LV * LV * qsp / (CP * RV * tp * tp))
            t_mid = tp - 0.5 * gm * dz
            qs_mid = float(qsat_water(np.array([t_mid]), np.array([p_mid]))[0])
            gm_mid = (G_ACCEL / CP) * (1.0 + LV * qs_mid / (RD * t_mid)) / (1.0 + LV * LV * qs_mid / (CP * RV * t_mid * t_mid))
            tp -= gm_mid * dz
            qp = float(qsat_water(np.array([tp]), np.array([p_f[j]]))[0])

        tp_arr[j] = tp
        buoy = G_ACCEL * (tp * (1.0 + 0.608 * qp) - float(tv_f[j])) / float(tv_f[j]) * dz
        if buoy > 0.0:
            cape += buoy
        elif z_fine[j] < 4000.0 and cape < 10.0:
            cin += buoy

    print(
        f"[Open-Meteo {str(cur.get('time', ''))[-5:]}] {t0:.1f}°C | HR {rh0:.0f}% | "
        f"B/M/A {cur.get('cloud_cover_low',0):.0f}/{cur.get('cloud_cover_mid',0):.0f}/{cur.get('cloud_cover_high',0):.0f}% | "
        f"LCL {lcl_agl:.0f}m | 0°C {freeze_agl:.0f}m | CAPE {cape:.0f} J/kg"
    )
    return {
        "stamp": str(cur.get("time", "")),
        "z_asl_m": z_asl, "z_agl_m": z_agl, "p_hpa": p_hpa,
        "t_c": t_c, "td_c": td_c, "rh_pct": rh_pct, "qv": qv, "theta_k": theta,
        "u_ms": u_ms, "v_ms": v_ms,
        "z_fine_m": z_fine.astype(np.float32),
        "t_fine_c": (t_f - 273.15).astype(np.float32),
        "t_parcel_c": (tp_arr - 273.15).astype(np.float32),
        "rh_fine_pct": (rh_f * 100.0).astype(np.float32),
        "precip_mm": np.float32(cur.get("precipitation", 0.0)),
        "cloud_total": np.float32(cur.get("cloud_cover", 0.0) / 100.0),
        "cloud_low": np.float32(cur.get("cloud_cover_low", 0.0) / 100.0),
        "cloud_mid": np.float32(cur.get("cloud_cover_mid", 0.0) / 100.0),
        "cloud_high": np.float32(cur.get("cloud_cover_high", 0.0) / 100.0),
        "lcl_agl_m": np.float32(lcl_agl),
        "freeze_agl_m": np.float32(freeze_agl),
        "cape_jkg": np.float32(cape),
        "cin_jkg": np.float32(cin),
        "profile_source": "Open-Meteo NWP (modelo numérico, no radiosondeo)",
        "wind_80m_integrated": np.bool_(wind_80m_integrated),
        "z_ref_asl": np.float32(z_ref_asl),
    }


# Alias de compatibilidad retroactiva
fetch_open_meteo_sounding = fetch_open_meteo_profile


# =============================================================================
# 4. SATÉLITE GOES-19 ABI NETCDF4 (PROYECCIÓN LOCAL 40 km + REGIONAL 240 km)
# =============================================================================

GOES_BUCKET = "https://noaa-goes19.s3.amazonaws.com"
_GOES_TIME_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})")


def parse_goes_filename_time_utc(fname: str) -> datetime | None:
    """Extrae la marca temporal UTC de inicio de escaneo (_sYYYYJJJHHMMSS) de un archivo GOES-R."""
    m = _GOES_TIME_RE.search(str(fname))
    if not m:
        return None
    year, doy, hh, mm, ss = (int(g) for g in m.groups())
    try:
        base = datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(days=doy - 1)
        return base.replace(hour=hh, minute=mm, second=ss)
    except ValueError:
        return None


def _parse_iso_utc(text: str | bytes | None) -> datetime | None:
    if text is None:
        return None
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="ignore")
    s = str(text).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _find_latest_goes_key(product: str, must_contain: str = "", lookback_hours: int = 3,
                          now_utc: datetime | None = None) -> str | None:
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    for dh in range(lookback_hours + 1):
        t = now_utc - timedelta(hours=dh)
        prefix = f"{product}/{t.year:04d}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/"
        try:
            r = _http_get_with_retry(GOES_BUCKET, params={"list-type": "2", "prefix": prefix}, timeout=10.0)
        except Exception:
            continue
        root = ET.fromstring(r.content)
        keys = [
            el.text for el in root.findall(".//s3:Contents/s3:Key", ns)
            if el.text and el.text.endswith(".nc") and (not must_contain or must_contain in el.text)
        ]
        if keys:
            keys.sort()
            return keys[-1]
    return None


def _unpack_h5_slice(ds, slc=None) -> np.ndarray:
    raw = ds[()] if slc is None else ds[slc]
    attrs = ds.attrs
    uns = attrs.get("_Unsigned", b"false")
    if isinstance(uns, bytes):
        uns = uns.decode("utf-8", errors="ignore")
    if str(uns).lower() == "true":
        if raw.dtype == np.int16:
            raw = raw.view(np.uint16)
        elif raw.dtype == np.int8:
            raw = raw.view(np.uint8)

    fill = attrs.get("_FillValue", None)
    if fill is not None:
        fv = np.asarray(fill).ravel()[0]
        if raw.dtype == np.uint16 and np.asarray(fill).dtype == np.int16:
            fv = np.int16(fv).view(np.uint16)
        elif raw.dtype == np.uint8 and np.asarray(fill).dtype == np.int8:
            fv = np.int8(fv).view(np.uint8)
        mask = (raw == fv)
    else:
        mask = np.zeros(raw.shape, dtype=bool)

    arr = raw.astype(np.float64)
    scale = float(np.asarray(attrs.get("scale_factor", 1.0)).ravel()[0])
    offset = float(np.asarray(attrs.get("add_offset", 0.0)).ravel()[0])
    arr = arr * scale + offset
    arr[mask] = np.nan
    return arr


def _validate_and_clean_goes_array(
    arr: np.ndarray,
    attrs,
    var_name: str,
    dqf_arr: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Fase 6.6: Valida unidades, rangos físicos y bandera de calidad DQF de un producto GOES-19."""
    spec = GOES_PRODUCT_SPECS.get(var_name)
    out = np.asarray(arr, dtype=np.float64).copy()
    units_raw = attrs.get("units", "")
    if isinstance(units_raw, bytes):
        units_raw = units_raw.decode("utf-8", errors="ignore")
    units_norm = str(units_raw).strip().lower()

    converted = False
    if spec is not None and units_norm:
        if var_name == "CMI" and units_norm in ("c", "degc", "celsius", "°c"):
            out = out + 273.15
            converted = True
        elif var_name == "HT" and units_norm in ("km", "kilometer", "kilometers"):
            out = out * 1000.0
            converted = True
        elif units_norm not in spec["units"]:
            raise ValueError(f"Unidades incompatibles para {var_name}: '{units_raw}' (esperadas {spec['units']}).")

    dqf_valid_frac = 1.0
    if dqf_arr is not None:
        dqf = np.asarray(dqf_arr)
        good_codes = spec["dqf_good"] if spec is not None else (0,)
        dqf_ok = np.isfinite(dqf) & np.isin(np.rint(dqf).astype(np.int64, copy=False), good_codes)
        dqf_valid_frac = float(np.mean(dqf_ok))
        out[~dqf_ok] = np.nan

    out_of_range = 0
    if spec is not None:
        lo, hi = spec["valid_range"]
        bad = np.isfinite(out) & ((out < lo) | (out > hi))
        out_of_range = int(np.sum(bad))
        out[bad] = np.nan

    return out, {
        "units": str(units_raw),
        "units_converted": converted,
        "dqf_valid_frac": dqf_valid_frac,
        "out_of_range_pixels": out_of_range,
        "finite_frac": float(np.mean(np.isfinite(out))),
    }


def _latlon_to_goes_rad(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    proj_attrs,
    elev_m: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Proyecta (lat, lon, elev_m) a ángulos de escaneo GOES-R (x_rad, y_rad).
    Con elev_m = 0 coincide con el elipsoide GRS80 (PUG); con elev_m = CTH_ASL corrige paralaje 3D.
    """
    r_eq = float(np.asarray(proj_attrs["semi_major_axis"]).ravel()[0])
    r_pol = float(np.asarray(proj_attrs["semi_minor_axis"]).ravel()[0])
    h_persp = float(np.asarray(proj_attrs["perspective_point_height"]).ravel()[0])
    lon_0 = math.radians(float(np.asarray(proj_attrs["longitude_of_projection_origin"]).ravel()[0]))

    H = r_eq + h_persp
    e2 = (r_eq * r_eq - r_pol * r_pol) / (r_eq * r_eq)
    phi = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lam = np.radians(np.asarray(lon_deg, dtype=np.float64))
    h = np.asarray(elev_m, dtype=np.float64)

    sin_phi = np.sin(phi)
    cos_phi = np.cos(phi)
    N_phi = r_eq / np.sqrt(1.0 - e2 * sin_phi * sin_phi)
    X = (N_phi + h) * cos_phi * np.cos(lam - lon_0)
    Y = (N_phi + h) * cos_phi * np.sin(lam - lon_0)
    Z = (N_phi * (1.0 - e2) + h) * sin_phi

    sx = H - X
    sy = -Y
    sz = Z
    return np.arcsin(-sy / np.sqrt(sx * sx + sy * sy + sz * sz)), np.arctan(sz / sx)


def compute_parallax_shift_m(
    lat_deg: float = LAT,
    lon_deg: float = LON,
    height_asl_m: float = 10_000.0,
    proj_attrs: dict | None = None,
) -> tuple[float, float, float]:
    """Fase 6.8: Calcula el desplazamiento aparente de paralaje (dx_este_m, dy_norte_m, total_m)
    de una nube a altura height_asl_m vista desde GOES-19 respecto a su proyección en el elipsoide.
    """
    pa = GOES19_DEFAULT_PROJ if proj_attrs is None else proj_attrs
    r_eq = float(np.asarray(pa["semi_major_axis"]).ravel()[0])
    r_pol = float(np.asarray(pa["semi_minor_axis"]).ravel()[0])
    h_persp = float(np.asarray(pa["perspective_point_height"]).ravel()[0])
    lon_0 = math.radians(float(np.asarray(pa["longitude_of_projection_origin"]).ravel()[0]))

    H = r_eq + h_persp
    e2 = (r_eq * r_eq - r_pol * r_pol) / (r_eq * r_eq)
    phi = math.radians(lat_deg)
    lam = math.radians(lon_deg)
    sin_p, cos_p = math.sin(phi), math.cos(phi)
    N = r_eq / math.sqrt(1.0 - e2 * sin_p * sin_p)

    # Vector desde la nube (a altura h) hacia el satélite (H, 0, 0) en ECEF centrado en lon_0
    dl = lam - lon_0
    cx = (N + height_asl_m) * cos_p * math.cos(dl)
    cy = (N + height_asl_m) * cos_p * math.sin(dl)
    cz = (N * (1.0 - e2) + height_asl_m) * sin_p
    vx, vy, vz = H - cx, -cy, -cz

    # Base local ENU en (phi, dl)
    e_hat = (-math.sin(dl), math.cos(dl), 0.0)
    n_hat = (-sin_p * math.cos(dl), -sin_p * math.sin(dl), cos_p)
    u_hat = (cos_p * math.cos(dl), cos_p * math.sin(dl), sin_p)

    v_e = vx * e_hat[0] + vy * e_hat[1] + vz * e_hat[2]
    v_n = vx * n_hat[0] + vy * n_hat[1] + vz * n_hat[2]
    v_u = vx * u_hat[0] + vy * u_hat[1] + vz * u_hat[2]
    # La línea de visión desde el satélite pasa por la nube y corta el elipsoide en sentido opuesto a (v_e, v_n)
    dx_east_m = -height_asl_m * (v_e / max(v_u, 1e-6))
    dy_north_m = -height_asl_m * (v_n / max(v_u, 1e-6))
    return dx_east_m, dy_north_m, math.hypot(dx_east_m, dy_north_m)


def _decode_goes_h5_file(
    f,
    fname: str,
    var_name: str,
    local_grid: dict,
    reg_grid: dict,
    linear: bool = True,
    elev_loc_m: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Decodifica un objeto HDF5/NetCDF4 abierto de GOES-19, valida DQF/unidades/rangos y proyecta."""
    if var_name not in f or "x" not in f or "y" not in f or "goes_imager_projection" not in f:
        raise ValueError(f"Archivo GOES {fname} corrupto o incompleto (falta {var_name}/x/y/proyección).")
    x_rad_1d = _unpack_h5_slice(f["x"])
    y_rad_1d = _unpack_h5_slice(f["y"])
    proj_attrs = dict(f["goes_imager_projection"].attrs)
    scan_utc = _parse_iso_utc(f.attrs.get("time_coverage_start")) or parse_goes_filename_time_utc(fname)

    xr_reg, yr_reg = _latlon_to_goes_rad(reg_grid["lat"], reg_grid["lon"], proj_attrs, elev_m=0.0)
    xr_loc, yr_loc = _latlon_to_goes_rad(local_grid["lat"], local_grid["lon"], proj_attrs, elev_m=elev_loc_m)

    ix = np.where((x_rad_1d >= xr_reg.min() - 0.0005) & (x_rad_1d <= xr_reg.max() + 0.0005))[0]
    iy = np.where((y_rad_1d >= yr_reg.min() - 0.0005) & (y_rad_1d <= yr_reg.max() + 0.0005))[0]
    if len(ix) == 0 or len(iy) == 0:
        raise ValueError(f"Dominio de Cuenca fuera de la cobertura espacial de {fname}.")
    ix0, ix1 = max(int(ix[0]) - 3, 0), min(int(ix[-1]) + 4, len(x_rad_1d))
    iy0, iy1 = max(int(iy[0]) - 3, 0), min(int(iy[-1]) + 4, len(y_rad_1d))

    slc = (slice(iy0, iy1), slice(ix0, ix1))
    sub_raw = _unpack_h5_slice(f[var_name], slc)
    sub_dqf = _unpack_h5_slice(f["DQF"], slc) if "DQF" in f else None
    sub_data, val_meta = _validate_and_clean_goes_array(sub_raw, f[var_name].attrs, var_name, sub_dqf)
    sub_x, sub_y = x_rad_1d[ix0:ix1], y_rad_1d[iy0:iy1]

    if sub_y[0] > sub_y[-1]:
        sub_y = sub_y[::-1]
        sub_data = sub_data[::-1, :]

    nn = RegularGridInterpolator((sub_y, sub_x), sub_data, method="nearest", bounds_error=False, fill_value=np.nan)
    lin = RegularGridInterpolator((sub_y, sub_x), sub_data, method="linear", bounds_error=False, fill_value=np.nan) if linear else None

    def interp_grid(xt, yt, n):
        pts = np.stack((yt.ravel(), xt.ravel()), axis=-1)
        out_nn = nn(pts).reshape(n, n)
        if lin is not None:
            out_lin = lin(pts).reshape(n, n)
            return np.where(np.isfinite(out_lin), out_lin, out_nn).astype(np.float32)
        return out_nn.astype(np.float32)

    meta = {
        "file": fname,
        "time_utc": scan_utc.isoformat() if scan_utc is not None else "",
        "proj_attrs": {k: float(np.asarray(v).ravel()[0]) for k, v in proj_attrs.items()
                       if k in GOES19_DEFAULT_PROJ},
        **val_meta,
    }
    return interp_grid(xr_loc, yr_loc, local_grid["n"]), interp_grid(xr_reg, yr_reg, reg_grid["n"]), meta


def _decode_goes_h5_bytes(
    raw_or_h5,
    fname: str,
    var_name: str,
    local_grid: dict,
    reg_grid: dict,
    linear: bool = True,
    elev_loc_m: np.ndarray | float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    if isinstance(raw_or_h5, (bytes, bytearray, memoryview)):
        if h5py is None:
            raise ImportError("h5py es necesario para leer archivos binarios NetCDF4/HDF5 de GOES-19.")
        with h5py.File(io.BytesIO(raw_or_h5), "r") as f:
            return _decode_goes_h5_file(f, fname, var_name, local_grid, reg_grid, linear=linear, elev_loc_m=elev_loc_m)
    return _decode_goes_h5_file(raw_or_h5, fname, var_name, local_grid, reg_grid, linear=linear, elev_loc_m=elev_loc_m)


def fetch_goes19_dual(
    product: str,
    var_name: str,
    local_grid: dict,
    reg_grid: dict,
    must_contain: str = "",
    linear: bool = True,
    now_utc: datetime | None = None,
    goes_loader=None,
    elev_loc_m: np.ndarray | float = 0.0,
) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """Descarga (o carga vía goes_loader offline) un NetCDF4 GOES-19, valida DQF/rangos y proyecta."""
    empty_meta = {"file": "no_encontrado", "time_utc": "", "dqf_valid_frac": 0.0, "finite_frac": 0.0}
    try:
        if goes_loader is not None:
            loaded = goes_loader(product, var_name, must_contain)
            if loaded is None:
                return None, None, empty_meta
            fname, raw_bytes = loaded
        else:
            key = _find_latest_goes_key(product, must_contain=must_contain, now_utc=now_utc)
            if key is None:
                return None, None, empty_meta
            fname = os.path.basename(key)
            print(f"[GOES-19] Descargando {product}: {fname}")
            r = _http_get_with_retry(f"{GOES_BUCKET}/{key}", timeout=25.0)
            raw_bytes = r.content
        return _decode_goes_h5_bytes(raw_bytes, fname, var_name, local_grid, reg_grid,
                                     linear=linear, elev_loc_m=elev_loc_m)
    except Exception as exc:
        print(f"[GOES-19][Aviso] Fallo recuperando/validando {product} ({var_name}): {exc}")
        return None, None, {**empty_meta, "file": "error", "error": str(exc)}


def _degraded_no_goes(local_n: int, reg_n: int, sol_el: float, reason: str,
                      px5: float, px12: float) -> dict:
    print(f"[GOES-19][Degradado] {reason} -> continuando solo con perfil NWP Open-Meteo.")
    z_loc = np.zeros((local_n, local_n), dtype=np.float32)
    nan_loc = np.full((local_n, local_n), np.nan, dtype=np.float32)
    nan_reg = np.full((reg_n, reg_n), np.nan, dtype=np.float32)
    return {
        "goes_available": np.bool_(False),
        "goes_c13_file": "no_disponible", "goes_acha_file": "no_disponible",
        "goes_acm_file": "no_disponible", "goes_cod_file": "no_disponible",
        "goes_c13_time_utc": "", "goes_acha_time_utc": "",
        "goes_acm_time_utc": "", "goes_cod_time_utc": "",
        "goes_max_skew_min": np.float32(np.nan),
        "goes_age_min": np.float32(np.nan),
        "goes_stale_warning": np.bool_(True),
        "goes_parallax_shift_5km_m": np.float32(px5),
        "goes_parallax_shift_12km_m": np.float32(px12),
        "goes_parallax_applied": np.bool_(False),
        "solar_el_deg": np.float32(sol_el),
        "goes_tb_k": nan_loc, "goes_tb_reg_k": nan_reg,
        "goes_ht_reg_asl_m": nan_reg,
        "goes_bcm_reg": np.zeros((reg_n, reg_n), dtype=np.float32),
        "goes_delta_t_k": z_loc,
        "goes_cloud_mask": z_loc,
        "goes_low_mid_mask": z_loc,
        "goes_high_mask": z_loc,
        "goes_cth_asl_m": nan_loc,
        "goes_cth_agl_m": nan_loc,
        "goes_tau_opt": z_loc,
    }


def retrieve_cuenca_clouds_from_goes(
    static: dict,
    sounding: dict,
    local_grid: dict,
    reg_grid: dict,
    now_utc: datetime | None = None,
    goes_loader=None,
    strict_age: bool = False,
    apply_parallax: bool = True,
) -> dict:
    if now_utc is None:
        now_utc = datetime.now(timezone.utc)
    sol_el = solar_elevation_deg(now_utc)
    _, _, px5 = compute_parallax_shift_m(LAT, LON, 5000.0)
    _, _, px12 = compute_parallax_shift_m(LAT, LON, 12000.0)

    elev_surface = static["elevation_asl"] if apply_parallax else 0.0
    tb_loc, tb_reg, m_c13 = fetch_goes19_dual(
        "ABI-L2-CMIPF", "CMI", local_grid, reg_grid, must_contain="C13_",
        linear=True, now_utc=now_utc, goes_loader=goes_loader, elev_loc_m=elev_surface,
    )
    if tb_loc is None or not np.isfinite(tb_loc).any():
        return _degraded_no_goes(local_grid["n"], reg_grid["n"], sol_el,
                                 "Sin datos válidos de GOES-19 Banda 13 (CMIPF C13)", px5, px12)

    t_c13 = _parse_iso_utc(m_c13.get("time_utc"))
    age_min = (now_utc - t_c13).total_seconds() / 60.0 if t_c13 is not None else float("nan")
    stale_warn = False
    if math.isfinite(age_min):
        if age_min > MAX_GOES_AGE_MIN:
            msg = f"GOES-19 C13 demasiado antiguo ({age_min:.1f} min > {MAX_GOES_AGE_MIN:.0f} min)."
            if strict_age:
                return _degraded_no_goes(local_grid["n"], reg_grid["n"], sol_el, msg, px5, px12)
            print(f"[GOES-19][Aviso] {msg}")
            stale_warn = True
        elif age_min > WARN_GOES_AGE_MIN:
            print(f"[GOES-19][Aviso] Datos GOES-19 atrasados ({age_min:.1f} min > {WARN_GOES_AGE_MIN:.0f} min).")
            stale_warn = True

    ht_loc, ht_reg, m_acha = fetch_goes19_dual(
        "ABI-L2-ACHAF", "HT", local_grid, reg_grid, linear=True, now_utc=now_utc, goes_loader=goes_loader
    )
    bcm_loc, bcm_reg, m_acm = fetch_goes19_dual(
        "ABI-L2-ACMF", "BCM", local_grid, reg_grid, linear=False, now_utc=now_utc, goes_loader=goes_loader
    )
    cod_loc, m_cod = None, {"file": "noche", "time_utc": ""}
    if sol_el > 15.0:
        cod_loc, _, m_cod = fetch_goes19_dual(
            "ABI-L2-CODF", "COD", local_grid, reg_grid, linear=True, now_utc=now_utc, goes_loader=goes_loader
        )

    # Fase 6.5: exigir cercanía temporal entre productos GOES (<= MAX_GOES_SKEW_MIN respecto a C13)
    skews_min = [0.0]

    def _check_skew(name: str, meta: dict, arr_loc, arr_reg=None):
        t_p = _parse_iso_utc(meta.get("time_utc"))
        if arr_loc is None or t_c13 is None or t_p is None:
            return arr_loc, arr_reg, meta
        skew = abs((t_p - t_c13).total_seconds()) / 60.0
        if skew > MAX_GOES_SKEW_MIN:
            print(f"[GOES-19][Aviso] {name} desfasado {skew:.1f} min respecto a C13 (> {MAX_GOES_SKEW_MIN:.0f} min) -> descartado.")
            return None, None, {**meta, "file": f"descartado_desfase_{skew:.0f}m"}
        skews_min.append(skew)
        return arr_loc, arr_reg, meta

    ht_loc, ht_reg, m_acha = _check_skew("ACHAF", m_acha, ht_loc, ht_reg)
    bcm_loc, bcm_reg, m_acm = _check_skew("ACMF", m_acm, bcm_loc, bcm_reg)
    cod_loc, _, m_cod = _check_skew("CODF", m_cod, cod_loc, None)
    max_skew_min = float(max(skews_min))

    z_ref_asl = float(static.get("z_ref_asl", static["valley_asl"]))
    valley_asl = float(static["valley_asl"])
    # Referencia térmica superficial respecto a valley_asl (donde se consulta T_2m de Open-Meteo)
    t_surf_clear_k = (float(sounding["t_c"][0]) + 273.15) - 0.0064 * (static["elevation_asl"] - valley_asl)
    delta_t_k = (t_surf_clear_k - tb_loc).astype(np.float32)

    z_prof = sounding["z_asl_m"].astype(np.float64)
    t_mono = np.minimum.accumulate((sounding["t_c"] + 273.15).astype(np.float64))
    z_top_tb = np.interp(tb_loc, t_mono[::-1], z_prof[::-1]).astype(np.float32)

    if bcm_loc is not None and np.isfinite(bcm_loc).any():
        cloud_mask = ((np.nan_to_num(bcm_loc, nan=0.0) >= 0.5) | (delta_t_k > 8.0)).astype(np.float32)
    else:
        cloud_mask = (delta_t_k > 6.0).astype(np.float32)

    if ht_loc is not None and np.isfinite(ht_loc).any():
        valid_ht = np.isfinite(ht_loc) & (ht_loc > static["elevation_asl"] + 150.0)
        cth_asl = np.where(valid_ht, 0.55 * ht_loc + 0.45 * z_top_tb, z_top_tb)
    else:
        cth_asl = z_top_tb
    cth_asl = np.where(cloud_mask > 0.5, np.maximum(cth_asl, static["elevation_asl"] + 200.0), np.nan).astype(np.float32)
    cth_agl = (cth_asl - z_ref_asl).astype(np.float32)

    low_mid_mask = ((cloud_mask > 0.5) & (cth_agl <= 6200.0)).astype(np.float32)
    high_mask = ((cloud_mask > 0.5) & (cth_agl > 6200.0)).astype(np.float32)

    lcl_agl = float(sounding["lcl_agl_m"])
    if cod_loc is not None and np.isfinite(cod_loc).sum() > 100:
        tau_opt = np.where(np.isfinite(cod_loc) & (cloud_mask > 0.5), np.clip(cod_loc, 0.0, 100.0), 0.0).astype(np.float32)
    else:
        thick_km = np.clip((np.nan_to_num(cth_agl, nan=0.0) - lcl_agl) / 1000.0, 0.0, 10.0)
        tau_opt = np.where(cloud_mask > 0.5, np.clip(3.2 * thick_km ** 1.3 + 0.12 * np.maximum(delta_t_k, 0.0), 0.5, 65.0), 0.0).astype(np.float32)

    cth_str = f"{np.nanmedian(cth_asl):.0f} m ASL" if np.isfinite(cth_asl).any() else "N/A"
    age_str = f"{age_min:.0f} min" if math.isfinite(age_min) else "N/A"
    print(
        f"[GOES-19] Sol: {sol_el:.1f}° | Edad: {age_str} (desfase máx {max_skew_min:.1f} min) | "
        f"Paralaje Cuenca: {px5:.0f} m @5km / {px12:.0f} m @12km | "
        f"Cob. 40 km: {100*cloud_mask.mean():.1f}% "
        f"(Baja/Med {100*low_mid_mask.mean():.0f}%, Alta>6.2km {100*high_mask.mean():.0f}%) | "
        f"T_b med: {np.nanmedian(tb_loc)-273.15:.1f}°C | Tope med: {cth_str}"
    )
    return {
        "goes_available": np.bool_(True),
        "goes_c13_file": m_c13["file"], "goes_acha_file": m_acha["file"],
        "goes_acm_file": m_acm["file"], "goes_cod_file": m_cod["file"],
        "goes_c13_time_utc": m_c13.get("time_utc", ""),
        "goes_acha_time_utc": m_acha.get("time_utc", ""),
        "goes_acm_time_utc": m_acm.get("time_utc", ""),
        "goes_cod_time_utc": m_cod.get("time_utc", ""),
        "goes_max_skew_min": np.float32(max_skew_min),
        "goes_age_min": np.float32(age_min),
        "goes_stale_warning": np.bool_(stale_warn),
        "goes_parallax_shift_5km_m": np.float32(px5),
        "goes_parallax_shift_12km_m": np.float32(px12),
        "goes_parallax_applied": np.bool_(apply_parallax),
        "solar_el_deg": np.float32(sol_el),
        "goes_tb_k": tb_loc, "goes_tb_reg_k": tb_reg,
        "goes_ht_reg_asl_m": ht_reg if ht_reg is not None else np.full((reg_grid["n"], reg_grid["n"]), np.nan, dtype=np.float32),
        "goes_bcm_reg": bcm_reg if bcm_reg is not None else np.zeros((reg_grid["n"], reg_grid["n"]), dtype=np.float32),
        "goes_delta_t_k": delta_t_k,
        "goes_cloud_mask": cloud_mask,
        "goes_low_mid_mask": low_mid_mask,
        "goes_high_mask": high_mask,
        "goes_cth_asl_m": cth_asl,
        "goes_cth_agl_m": cth_agl,
        "goes_tau_opt": tau_opt,
    }


# =============================================================================
# 5. DIAGNÓSTICO VISUAL DE 4 PANELES (ALTA FIDELIDAD CIENTÍFICA)
# =============================================================================

def save_diagnostic_figure(static: dict, sounding: dict, goes: dict, local_grid: dict) -> None:
    ext = [-SPAN_M / 2000.0, SPAN_M / 2000.0, -SPAN_M / 2000.0, SPAN_M / 2000.0]
    reg_ext = [-REG_SPAN_M / 2000.0, REG_SPAN_M / 2000.0, -REG_SPAN_M / 2000.0, REG_SPAN_M / 2000.0]
    lms = landmarks_km(local_grid)

    fig, axs = plt.subplots(2, 2, figsize=(13.6, 10.6), dpi=150)
    fig.patch.set_facecolor("#f8f9fb")
    fig.suptitle(
        f"Cuenca, Ecuador — Ingesta NWP Open-Meteo + GOES-19 ({sounding['stamp']} local | UTM 17S)\n"
        f"GOES-19 C13: {goes['goes_c13_file']}",
        fontsize=11.5, fontweight="bold", y=0.985,
    )

    # --- Panel 1: Copernicus DEM 30 m con sombreado de relieve (hillshade) ---
    ax0 = axs[0, 0]
    dem = static["elevation_asl"]
    vmin_d, vmax_d = float(np.percentile(dem, 0.5)), float(np.percentile(dem, 99.8))
    cmap_d = plt.get_cmap("terrain")
    ls = LightSource(azdeg=315, altdeg=38)
    shaded = ls.shade(dem, cmap=cmap_d, blend_mode="soft", vert_exag=2.4, dx=DX_M, dy=DX_M, vmin=vmin_d, vmax=vmax_d)
    ax0.imshow(shaded, extent=ext)
    for name, xk, yk in lms:
        ax0.plot(xk, yk, "o", ms=4.5, mfc="#ff3b30", mec="white", mew=0.9)
        align_r = xk > 11.0
        ax0.text(
        xk - 0.6 if align_r else xk + 0.6, yk + 0.4, name,
        ha="right" if align_r else "left", fontsize=7.8, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.14", fc=(0, 0, 0, 0.52), ec="none"),
    )
    ax0.set_title("Copernicus DEM GLO-30 (30 m, relieve sombreado)", fontsize=10, pad=6)
    ax0.set_xlabel("Este (km)", fontsize=9); ax0.set_ylabel("Norte (km)", fontsize=9)
    sm0 = ScalarMappable(norm=Normalize(vmin=vmin_d, vmax=vmax_d), cmap=cmap_d)
    fig.colorbar(sm0, ax=ax0, fraction=0.046, pad=0.03, label="Altitud (m ASL)")

    # --- Panel 2: ESA WorldCover 10 m fraccional (ríos + ciudad + biomas) ---
    ax1 = axs[0, 1]
    u = static["urban_mask"]
    w = static["water_mask"]
    f = static["forest_mask"]
    sh = static["shrub_mask"]
    g = static["grass_mask"]
    cr = static["crop_mask"]
    ba = static["bare_mask"]
    wt = static["wetland_mask"]

    # Mezcla continua ponderada por área real + realce visual suave de cauces estrechos
    rgb = (
        f[..., None] * np.array([0.11, 0.36, 0.15])
        + sh[..., None] * np.array([0.44, 0.52, 0.22])
        + g[..., None] * np.array([0.64, 0.72, 0.35])
        + cr[..., None] * np.array([0.82, 0.76, 0.42])
        + ba[..., None] * np.array([0.62, 0.58, 0.54])
        + wt[..., None] * np.array([0.18, 0.62, 0.55])
        + u[..., None] * np.array([0.88, 0.22, 0.16])
    )
    water_vis = np.clip(w * 3.8, 0.0, 1.0)[..., None]
    rgb = rgb * (1.0 - water_vis) + water_vis * np.array([0.07, 0.42, 0.92])
    # Sombreado topográfico muy sutil para dar contexto de valle
    hill = ls.hillshade(dem, vert_exag=1.5, dx=DX_M, dy=DX_M)[..., None]
    rgb = np.clip(rgb * (0.76 + 0.34 * hill), 0.0, 1.0)

    ax1.imshow(rgb, extent=ext)
    for name, xk, yk in lms:
        ax1.plot(xk, yk, "+", ms=6, mew=1.3, color="white")
    ax1.set_title("ESA WorldCover 10 m (Rojo: Urbano, Azul: Ríos/Lagunas, Verde: Bosque/Páramo)", fontsize=9.2, pad=6)
    ax1.set_xlabel("Este (km)", fontsize=9); ax1.set_ylabel("Norte (km)", fontsize=9)

    # --- Panel 3: GOES-19 Banda 13 Regional (240×240 km) sin fuga topográfica ---
    ax2 = axs[1, 0]
    tb_reg_c = goes["goes_tb_reg_k"] - 273.15
    vmin_tb = min(float(np.nanpercentile(tb_reg_c, 1.0)) - 2.0, -55.0)
    vmax_tb = max(float(np.nanpercentile(tb_reg_c, 99.0)) + 2.0, 18.0)
    im2 = ax2.imshow(tb_reg_c, extent=reg_ext, cmap="inferno_r", vmin=vmin_tb, vmax=vmax_tb)

    # Isotermas reales de temperatura de brillo (nubes puras, cero contaminación del DEM)
    xs_r = np.linspace(-REG_SPAN_M / 2000.0, REG_SPAN_M / 2000.0, REG_N)
    ys_r = np.linspace(REG_SPAN_M / 2000.0, -REG_SPAN_M / 2000.0, REG_N)
    iso_lvls = [v for v in (-60, -45, -30, -15, 0) if vmin_tb < v < vmax_tb]
    if iso_lvls:
        cs = ax2.contour(xs_r, ys_r, tb_reg_c, levels=iso_lvls, colors="white", linewidths=0.7, alpha=0.72)
        ax2.clabel(cs, fmt="%d°C", fontsize=7, inline=True)

    # Recuadro del dominio de simulación de Cuenca (40×40 km)
    rect = Rectangle((-SPAN_M / 2000.0, -SPAN_M / 2000.0), SPAN_M / 1000.0, SPAN_M / 1000.0,
                     fill=False, edgecolor="#00e5ff", lw=1.6, ls="--", label="Dominio Cuenca (40 km)")
    ax2.add_patch(rect)
    ax2.plot(0, 0, "+", color="#00e5ff", ms=8, mew=1.5)
    ax2.set_title(
        f"GOES-19 B13 Regional 240 km — T_b (°C) | Cob. Cuenca: {100*goes['goes_cloud_mask'].mean():.0f}%",
        fontsize=9.6, pad=6,
    )
    ax2.set_xlabel("Este (km)", fontsize=9); ax2.set_ylabel("Norte (km)", fontsize=9)
    ax2.legend(loc="lower right", fontsize=8, framealpha=0.75)
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03, label="T_b (°C)")

    # --- Panel 4: Sondeo Vertical (T, Td, Parcela, Capas Húmedas, Presión y Viento) ---
    ax3 = axs[1, 1]
    z_km = sounding["z_agl_m"] / 1000.0
    zf_km = sounding["z_fine_m"] / 1000.0
    t_env_f = sounding["t_fine_c"]
    t_par_f = sounding["t_parcel_c"]
    rh_f = sounding["rh_fine_pct"]

    # Sombrear capas húmedas (HR >= 80%, zonas propensas a condensación)
    ax3.fill_betweenx(zf_km, -55, 30, where=(rh_f >= 80.0), color="#4fc3f7", alpha=0.14, label="Capa húmeda (HR≥80%)")
    # Sombrear CAPE (positivo) y CIN (negativo) entre parcela y ambiente
    ax3.fill_betweenx(zf_km, t_env_f, t_par_f, where=(t_par_f > t_env_f), color="#ff5252", alpha=0.18)
    ax3.fill_betweenx(zf_km, t_env_f, t_par_f, where=(t_par_f < t_env_f) & (zf_km < 5.0), color="#448aff", alpha=0.10)

    ax3.plot(sounding["t_c"], z_km, color="#d32f2f", marker="o", lw=2.0, ms=4, label="T ambiente (°C)")
    ax3.plot(sounding["td_c"], z_km, color="#2e7d32", marker="o", lw=2.0, ms=4, label="Td rocío (°C)")
    ax3.plot(t_par_f, zf_km, color="#ef6c00", ls="--", lw=1.4, label="Parcela ascendente")

    ax3.axvline(0.0, color="#0288d1", ls="--", lw=1.0, alpha=0.85)
    ax3.text(0.6, 0.25, "0°C", color="#0288d1", fontsize=7.8, fontweight="bold")
    ax3.axhline(float(sounding["lcl_agl_m"]) / 1000.0, color="#fb8c00", ls=":", lw=1.3,
                label=f"LCL ({sounding['lcl_agl_m']:.0f} m)")
    ax3.axhline(6.4, color="#546e7a", ls="-.", lw=1.0, alpha=0.8, label="Techo malla 3D (6.4 km)")
    if np.isfinite(goes["goes_cth_agl_m"]).any():
        cth_med_km = float(np.nanmedian(goes["goes_cth_agl_m"])) / 1000.0
        ax3.axhline(cth_med_km, color="#7b1fa2", ls="-", lw=1.3, alpha=0.85,
                    label=f"Tope GOES med ({cth_med_km:.1f} km)")

    # Barbas de viento (en nudos: 1 m/s = 1.94384 kt) en la columna derecha
    u_kt = sounding["u_ms"] * 1.94384
    v_kt = sounding["v_ms"] * 1.94384
    x_barbs = np.full_like(z_km, 23.0)
    ax3.barbs(x_barbs, z_km, u_kt, v_kt, length=5.8, linewidth=0.85, color="#263238", flip_barb=(LAT < 0.0), zorder=5)
    ax3.text(23.0, 10.95, "Viento (kt)", ha="center", va="top", fontsize=7.5, color="#37474f")
    ax3.set_ylim(0.0, 11.1)
    ax3.set_xlim(-52.0, 29.0)
    ax3.grid(True, alpha=0.30)
    ax3.set_title(
        f"Perfil NWP Open-Meteo (no radiosondeo) | CAPE {sounding['cape_jkg']:.0f} / CIN {sounding['cin_jkg']:.0f} J/kg",
        fontsize=9.6, pad=6,
    )
    ax3.set_xlabel("Temperatura (°C)", fontsize=9)
    ax3.set_ylabel("Altitud sobre Cuenca (km AGL)", fontsize=9)
    ax3.legend(loc="lower left", fontsize=7.2, framealpha=0.85)

    # Eje derecho con niveles reales de presión (hPa)
    ax3_p = ax3.twinx()
    ax3_p.set_ylim(ax3.get_ylim())
    mask_p = z_km <= 10.4
    ax3_p.set_yticks(z_km[mask_p])
    ax3_p.set_yticklabels([f"{p:.0f}" for p in sounding["p_hpa"][mask_p]], fontsize=7.8, color="#37474f")
    ax3_p.set_ylabel("Presión (hPa)", fontsize=8.5, color="#37474f")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    plt.savefig(DIAG_PNG)
    plt.close(fig)
    print(f"[Diagnóstico] Figura guardada en: {DIAG_PNG}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline de datos reales v2 (GIS 10m + Open-Meteo + GOES-19) para Cuenca")
    ap.add_argument("--rebuild", action="store_true", help="Redescargar DEM y ESA WorldCover")
    args = ap.parse_args()

    local_grid = build_utm_grid(SPAN_M, GRID_N)
    reg_grid = build_utm_grid(REG_SPAN_M, REG_N)
    verify_grid_orientation(local_grid)
    verify_grid_orientation(reg_grid)

    static = build_or_load_static_gis(local_grid, rebuild=args.rebuild)
    valley_asl = float(static["valley_asl"])
    z_ref_asl = float(static.get("z_ref_asl", valley_asl))

    sounding = fetch_open_meteo_profile(valley_asl, z_ref_asl=z_ref_asl)
    goes = retrieve_cuenca_clouds_from_goes(static, sounding, local_grid, reg_grid)

    live_payload = {
        "schema_ver": np.int32(SCHEMA_VER),
        "generated_utc": np.array(datetime.now(timezone.utc).isoformat()),
        **sounding,
        **goes,
    }
    atomic_savez_compressed(LIVE_NPZ, **live_payload)
    print(f"[Live] Guardado atómicamente v{SCHEMA_VER}: {LIVE_NPZ}")

    save_diagnostic_figure(static, sounding, goes, local_grid)


if __name__ == "__main__":
    main()