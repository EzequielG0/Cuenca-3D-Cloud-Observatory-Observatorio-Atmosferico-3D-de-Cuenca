"""Marco de validación independiente (Fase 9): separación forzado/evaluación,
parser METAR SECU (Cuenca), catálogo de fuentes independientes con licencias,
métricas estadísticas y evaluación multi-régimen.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np

from .constants import TZ_EC
from .data import es_water_hpa_np, load_live_atmos, load_static_gis, parse_fixed_datetime
from .solver import GPUCloudObservatory, create_headless_context

# =============================================================================
# 9.2 CATÁLOGO VERIFICADO DE OBSERVACIONES INDEPENDIENTES EN CUENCA, ECUADOR
# =============================================================================

INDEPENDENT_SOURCES_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "metar_secu_aviationweather",
        "name": "METAR Aeropuerto Mariscal La Mar (SECU / CUE) — AviationWeather.gov API",
        "url": "https://aviationweather.gov/data/api/",
        "variables": "T_2m, Td_2m, viento 10m, QNH, visibilidad, capas nubosas (FEW/SCT/BKN/OVC) y CBH [ft AGL], tiempo presente",
        "cadence": "Horaria (SPECI cuando hay cambios bruscos)",
        "license": "Dominio público / servicio público gratuito US NWS (límite 100 req/min, sin SLA comercial)",
        "availability": "Online abierto sin clave API (requiere red; no accesible en VM offline)",
        "independent_of_forcing": "Sí (independiente de Open-Meteo NWP y GOES-19 ABI)",
    },
    {
        "id": "metar_secu_iem",
        "name": "Archivo histórico METAR SECU (red EC__ASOS) — Iowa Environmental Mesonet (IEM)",
        "url": "https://mesonet.agron.iastate.edu/request/download.phtml?network=EC__ASOS",
        "variables": "Series históricas multi-anuales de METAR SECU (T, Td, HR, viento, presión, cobertura y base de nubes)",
        "cadence": "Horaria (sincronizado cada 10 min desde ingesta tiempo real)",
        "license": "Acceso abierto académico (as-is, se solicita citación a IEM)",
        "availability": "Descarga CSV/HTTP abierta (requiere red)",
        "independent_of_forcing": "Sí (permite validación multi-día histórica por regímenes)",
    },
    {
        "id": "metar_secu_dgac",
        "name": "IFIS METAR SECU — Dirección General de Aviación Civil del Ecuador (DGAC)",
        "url": "https://www.ais.aviacioncivil.gob.ec/metar/SECU",
        "variables": "METAR oficial SECU decodificado y crudo (T, Td, HR, QNH, nubes)",
        "cadence": "Horaria",
        "license": "Información pública aeronáutica DGAC Ecuador (uso informativo)",
        "availability": "Portal web público (sin API JSON formal documentada)",
        "independent_of_forcing": "Sí",
    },
    {
        "id": "ierse_uda_cuenca",
        "name": "Red de Monitoreo Meteorológico Continuo — IERSE (Universidad del Azuay)",
        "url": "https://ierse.uazuay.edu.ec/proyectos/meteorologia-continua/",
        "variables": "T, HR y presión barométrica en 9 estaciones urbanas de Cuenca (Calle Larga, Remigio Crespo, Parque Industrial, etc.)",
        "cadence": "~5-10 min en tiempo casi real",
        "license": "Licencia abierta no declarada explícitamente en portal (requiere atribución/permiso académico para redistribución)",
        "availability": "Visualización web pública; sin endpoint API abierto documentado",
        "independent_of_forcing": "Sí (observaciones in situ de superficie en la ciudad)",
    },
    {
        "id": "ucuenca_etapa_hidromet",
        "name": "Observatorio Ecohidrológico UCuenca (iDRHICA) + Red Hidrometeorológica ETAPA EP",
        "url": "https://www.ucuenca.edu.ec/departamentos/recursos-hidricos-y-ciencias-ambientales/",
        "variables": "Pluviómetros y estaciones meteorológicas en gradiente altitudinal 2600-4450 m s.n.m. (valle de Cuenca hasta Cajas)",
        "cadence": "Sub-horaria / diaria según estación",
        "license": "Institucional / académica (solicitud o convenio con UCuenca / ETAPA EP)",
        "availability": "Acceso restringido a solicitud institucional (no descarga abierta directa)",
        "independent_of_forcing": "Sí (pluviómetros de alta montaña críticos para validar precipitación orográfica)",
    },
    {
        "id": "datosabiertos_inamhi_iige",
        "name": "Estaciones Meteorológicas INAMHI e IIGE (incl. Baños Cuenca) — Datos Abiertos Ecuador",
        "url": "https://www.datosabiertos.gob.ec/dataset/registro-de-las-estaciones-metereologicas",
        "variables": "Temperatura, precipitación y metadatos geográficos (CSV/ODS históricos)",
        "cadence": "Histórica (diaria/mensual según dataset)",
        "license": "Creative Commons Attribution (CC-BY) en portal Datos Abiertos Ecuador",
        "availability": "Descarga abierta CSV/ODS (requiere red; no tiempo real)",
        "independent_of_forcing": "Sí (referencia climatológica y validación histórica)",
    },
    {
        "id": "nasa_gpm_imerg",
        "name": "NASA GPM IMERG v07 (3IMERGHH / 3IMERGDF) — Precipitación Satelital",
        "url": "https://gpm.nasa.gov/data/imerg",
        "variables": "Tasa de precipitación [mm/h] global a 0.1° x 0.1° (~11 km) cada 30 min",
        "cadence": "30 min (Early Run ~4 h latencia; Final Run ~3.5 meses calibrado con pluviómetros)",
        "license": "NASA Open Data / CC BY 1.0 (requiere registro gratuito Earthdata/PPS)",
        "availability": "Abierta con cuenta NASA Earthdata (requiere red)",
        "independent_of_forcing": "Sí (sensor microondas/IR independiente de GOES-19 ABI y Open-Meteo)",
    },
    {
        "id": "goes19_holdout_future",
        "name": "GOES-19 ABI L2 (BCM / ACHT / COD) en ventana temporal futura t0 + Δt (hold-out)",
        "url": "https://registry.opendata.aws/noaa-goes/",
        "variables": "Máscara nubosa (BCM), tope de nubes (ACHT) y espesor óptico (COD) a t0 + 10..60 min",
        "cadence": "10 min Full Disk",
        "license": "Dominio público NOAA / AWS Open Data",
        "availability": "Abierta sin autenticación en S3 (requiere red)",
        "independent_of_forcing": "Solo en modo 'free' o cuando el instante t0 + Δt no se usa en asimilación",
    },
)


# =============================================================================
# 9.1 SEPARACIÓN ESTRICTA ENTRE FORZADO Y EVALUACIÓN (ANTI-FUGA DE DATOS)
# =============================================================================

@dataclass(frozen=True)
class ForcingSpec:
    """Describe exactamente qué datos y modo fuerzan la corrida del simulador."""

    sim_mode: str
    forcing_sources: frozenset[str]
    init_timestamp_utc: str
    eval_lead_minutes: float = 0.0


@dataclass(frozen=True)
class EvaluationObs:
    """Observación independiente usada exclusivamente para evaluar el simulador."""

    source_id: str
    timestamp_utc: str
    regime: str = "unknown"
    t_2m_c: float | None = None
    td_2m_c: float | None = None
    rh_2m_pct: float | None = None
    wind_speed_ms: float | None = None
    wind_dir_deg: float | None = None
    cloud_cover_frac: float | None = None
    cbh_agl_m: float | None = None
    precip_mm_hr: float | None = None
    raw_report: str = ""
    metadata: dict[str, str] = field(default_factory=dict)


def validate_forcing_eval_split(forcing: ForcingSpec, obs: EvaluationObs) -> None:
    """Verifica que no exista fuga de datos entre el forzado y la observación de evaluación.

    Reglas:
    1. `obs.source_id` no puede pertenecer a `forcing.forcing_sources` en el mismo instante
       (`eval_lead_minutes <= 0`).
    2. Si el modo es `assimilation` o `artistic`, no se permite evaluar contra fuentes
       `goes19*` salvo que sea un hold-out futuro (`eval_lead_minutes > 0`) claramente separado.
    """
    if obs.source_id in forcing.forcing_sources and forcing.eval_lead_minutes <= 0.0:
        raise ValueError(
            f"Fuga de datos (data leakage): la fuente de evaluación '{obs.source_id}' "
            f"también está en forcing_sources={sorted(forcing.forcing_sources)} con lead={forcing.eval_lead_minutes} min."
        )
    if forcing.sim_mode != "free" and obs.source_id.startswith("goes19") and forcing.eval_lead_minutes <= 0.0:
        raise ValueError(
            f"Evaluación no independiente: modo '{forcing.sim_mode}' asimila GOES-19; "
            "usa modo 'free' o un escaneo hold-out futuro (eval_lead_minutes > 0)."
        )


# =============================================================================
# PARSER METAR ICAO PARA SECU (CUENCA)
# =============================================================================

_CLOUD_OKTAS = {
    "SKC": 0.0,
    "CLR": 0.0,
    "NSC": 0.0,
    "NCD": 0.0,
    "CAVOK": 0.0,
    "FEW": 2.0 / 8.0,
    "SCT": 4.0 / 8.0,
    "BKN": 6.0 / 8.0,
    "OVC": 8.0 / 8.0,
    "VV": 8.0 / 8.0,
}

_RE_WIND = re.compile(r"\b(?P<dir>\d{3}|VRB)(?P<spd>\d{2,3})(?:G(?P<gst>\d{2,3}))?(?P<unit>KT|MPS)\b")
_RE_TEMP = re.compile(r"\b(?P<t>M?\d{2})/(?P<td>M?\d{2})\b")
_RE_CLOUD = re.compile(r"\b(?P<cov>FEW|SCT|BKN|OVC|VV)(?P<h>\d{3})(?:CB|TCU)?\b")
_RE_QNH = re.compile(r"\bQ(?P<qnh>\d{4})\b")
_RE_TIME = re.compile(r"\b(?P<day>\d{2})(?P<hour>\d{2})(?P<minute>\d{2})Z\b")


def _parse_metar_temp(tok: str) -> float:
    return -float(tok[1:]) if tok.startswith("M") else float(tok)


def parse_metar_secu(
    raw_metar: str,
    *,
    ref_year: int = 2026,
    ref_month: int = 12,
    source_id: str = "metar_secu_dgac",
    regime: str = "observed",
) -> EvaluationObs:
    """Decodifica un reporte METAR ICAO de SECU (Cuenca) a `EvaluationObs` en unidades SI.

    Soporta:
    - Viento (`KT` -> m/s con factor 0.514444, o `MPS`)
    - Temperatura y punto de rocío (`T/Td` en °C) y HR derivada vía Alduchov–Eskridge (1996)
    - Capas nubosas (`FEW`/`SCT`/`BKN`/`OVC`/`VV` + altura en cientos de pies -> metros AGL)
    - Tiempo presente de precipitación (`-DZ`, `DZ`, `-RA`, `RA`, `+RA`, `SHRA`, `TSRA`)
    """
    txt = " ".join(raw_metar.strip().rstrip("=").split())
    if "SECU" not in txt:
        raise ValueError(f"El reporte METAR no corresponde a SECU (Cuenca): '{raw_metar}'")

    # Separar RMK para no confundir grupos de observaciones adicionales
    body = txt.split(" RMK ")[0]

    ts_utc = f"{ref_year:04d}-{ref_month:02d}-01T00:00:00+00:00"
    m_time = _RE_TIME.search(body)
    if m_time:
        day = int(m_time.group("day"))
        hour = int(m_time.group("hour"))
        minute = int(m_time.group("minute"))
        ts_utc = datetime(ref_year, ref_month, day, hour, minute, tzinfo=timezone.utc).isoformat()

    wind_dir = None
    wind_spd = None
    m_w = _RE_WIND.search(body)
    if m_w:
        if m_w.group("dir") != "VRB":
            wind_dir = float(m_w.group("dir"))
        spd_raw = float(m_w.group("spd"))
        wind_spd = spd_raw * 0.514444 if m_w.group("unit") == "KT" else spd_raw

    t_c = td_c = rh_pct = None
    m_t = _RE_TEMP.search(body)
    if m_t:
        t_c = _parse_metar_temp(m_t.group("t"))
        td_c = _parse_metar_temp(m_t.group("td"))
        es_t = float(es_water_hpa_np(np.array([t_c]))[0])
        es_td = float(es_water_hpa_np(np.array([td_c]))[0])
        rh_pct = float(np.clip(100.0 * es_td / max(es_t, 1e-6), 0.0, 100.0))

    cloud_frac = None
    cbh_m = None
    layers = list(_RE_CLOUD.finditer(body))
    if layers:
        fracs = [_CLOUD_OKTAS[m.group("cov")] for m in layers]
        heights_m = [int(m.group("h")) * 100.0 * 0.3048 for m in layers]
        cloud_frac = float(max(fracs))
        cbh_m = float(min(heights_m))
    elif any(tok in body.split() for tok in ("CAVOK", "SKC", "CLR", "NSC", "NCD")):
        cloud_frac = 0.0
        cbh_m = None

    # Estimación cualitativa de precipitación solo como indicador binario/tasa nominal documentada
    tokens = set(body.split())
    precip_mm_hr = 0.0
    if any(t in tokens for t in ("+RA", "+SHRA", "TSRA", "+TSRA")):
        precip_mm_hr = 8.0
    elif any(t in tokens for t in ("RA", "SHRA")):
        precip_mm_hr = 2.5
    elif any(t in tokens for t in ("-RA", "-SHRA", "DZ")):
        precip_mm_hr = 0.5
    elif "-DZ" in tokens:
        precip_mm_hr = 0.2

    meta = {}
    m_q = _RE_QNH.search(body)
    if m_q:
        meta["qnh_hpa"] = m_q.group("qnh")

    return EvaluationObs(
        source_id=source_id,
        timestamp_utc=ts_utc,
        regime=regime,
        t_2m_c=t_c,
        td_2m_c=td_c,
        rh_2m_pct=rh_pct,
        wind_speed_ms=wind_spd,
        wind_dir_deg=wind_dir,
        cloud_cover_frac=cloud_frac,
        cbh_agl_m=cbh_m,
        precip_mm_hr=precip_mm_hr,
        raw_report=raw_metar.strip(),
        metadata=meta,
    )


# =============================================================================
# MÉTRICAS ESTADÍSTICAS DE VALIDACIÓN (SESGO, RMSE, MAE, CORRELACIÓN, POD/FAR/CSI)
# =============================================================================

def compute_scalar_metrics(pred: np.ndarray, obs: np.ndarray) -> dict[str, float | int | None]:
    """Calcula n, bias (pred-obs), MAE, RMSE y correlación de Pearson sobre pares finitos."""
    p = np.asarray(pred, dtype=np.float64)
    o = np.asarray(obs, dtype=np.float64)
    mask = np.isfinite(p) & np.isfinite(o)
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "bias": None, "mae": None, "rmse": None, "corr": None}
    diff = p[mask] - o[mask]
    corr = None
    if n >= 2 and float(np.std(p[mask])) > 1e-12 and float(np.std(o[mask])) > 1e-12:
        corr = float(np.corrcoef(p[mask], o[mask])[0, 1])
    return {
        "n": n,
        "bias": float(np.mean(diff)),
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "corr": corr,
    }


def compute_categorical_skill(
    pred_bool: np.ndarray,
    obs_bool: np.ndarray,
) -> dict[str, float | int | None]:
    """Calcula tabla de contingencia binaria (hits, misses, false alarms, POD, FAR, CSI)."""
    p = np.asarray(pred_bool, dtype=bool)
    o = np.asarray(obs_bool, dtype=bool)
    hits = int(np.sum(p & o))
    misses = int(np.sum((~p) & o))
    false_alarms = int(np.sum(p & (~o)))
    correct_neg = int(np.sum((~p) & (~o)))
    pod = hits / (hits + misses) if (hits + misses) > 0 else None
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else None
    csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else None
    return {
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "correct_negatives": correct_neg,
        "pod": float(pod) if pod is not None else None,
        "far": float(far) if far is not None else None,
        "csi": float(csi) if csi is not None else None,
    }


# =============================================================================
# 9.3 EVALUACIÓN MULTI-RÉGIMEN (DESPEJADO, ESTRATIFORME, CONVECTIVO, MAÑANA/NOCHE)
# =============================================================================

VALIDATION_REGIMES = (
    "clear_morning",
    "clear_night",
    "stratiform_morning",
    "convective_afternoon",
    "stratiform_night",
)


def run_multi_regime_validation(
    out_dir: str,
    *,
    steps: int = 16,
    grid_dim: tuple[int, int, int] = (48, 24, 48),
    report_out: str | None = None,
) -> dict:
    """Ejecuta la batería de validación en modo libre (independiente de GOES) sobre
    los 5 regímenes atmosféricos de Cuenca (despejado, estratiforme, convectivo,
    mañana y noche) y calcula métricas agregadas frente a referencias independientes.
    """
    from synthetic_data import generate_regime_dataset

    os.makedirs(out_dir, exist_ok=True)
    ctx = create_headless_context()
    cases: list[dict] = []
    pred_cov, obs_cov = [], []
    pred_prec, obs_prec = [], []

    try:
        for regime in VALIDATION_REGIMES:
            reg_dir = os.path.join(out_dir, regime)
            static_p, live_p, target_obs = generate_regime_dataset(reg_dir, regime=regime)

            forcing = ForcingSpec(
                sim_mode="free",
                forcing_sources=frozenset({"open_meteo_nwp_initial_profile"}),
                init_timestamp_utc=target_obs.timestamp_utc,
                eval_lead_minutes=float(steps * 6.5 / 60.0),
            )
            validate_forcing_eval_split(forcing, target_obs)

            terrain_rgba, biomes_rgba, valley_asl, max_h = load_static_gis(static_p)
            atmos = load_live_atmos(valley_asl, live_p)
            when = parse_fixed_datetime(target_obs.metadata["local_datetime_iso"])

            from .data import sun_direction
            sun_dir = sun_direction(when)
            sun_y = float(sun_dir[1])

            with GPUCloudObservatory(
                ctx, terrain_rgba, biomes_rgba, valley_asl, max_h, atmos, grid_dim=grid_dim
            ) as engine:
                engine.set_mode("free", reinit=True)
                for _ in range(steps):
                    engine.step_physics(sun_y)
                ctx.finish()
                diag = engine.compute_diagnostics()

            cov_mod = float(diag["coverage"]["domain_cover_total"])
            qc_mean = float(diag["water"]["qc"]["mean_gkg"])
            qi_mean = float(diag["water"]["qi"]["mean_gkg"])
            qr_mean = float(diag["water"]["qr"]["mean_gkg"])
            surf_prec_mm = float(diag["water"]["surface_precip"]["mean_mm"])
            sim_hours = max(engine.sim_time_s / 3600.0, 1e-6)
            prec_rate_mm_hr = surf_prec_mm / sim_hours

            pred_cov.append(cov_mod)
            obs_cov.append(target_obs.cloud_cover_frac if target_obs.cloud_cover_frac is not None else np.nan)
            pred_prec.append(prec_rate_mm_hr)
            obs_prec.append(target_obs.precip_mm_hr if target_obs.precip_mm_hr is not None else np.nan)

            cases.append({
                "regime": regime,
                "local_datetime_iso": target_obs.metadata["local_datetime_iso"],
                "sun_y": sun_y,
                "is_night": bool(sun_y < 0.0),
                "forcing_mode": forcing.sim_mode,
                "eval_source_id": target_obs.source_id,
                "has_nan": bool(diag["has_nan"]),
                "max_abs_w_ms": float(diag["max_abs_w_ms"]),
                "cfl_max": float(diag["cfl_max"]),
                "mass_div_l2_kg_m3_s": float(diag["divergence"]["mass_l2_kg_m3_s"]),
                "qc_mean_gkg": qc_mean,
                "qi_mean_gkg": qi_mean,
                "qr_mean_gkg": qr_mean,
                "surf_precip_mean_mm": surf_prec_mm,
                "precip_rate_mm_hr": prec_rate_mm_hr,
                "domain_cover_total": cov_mod,
                "target_cloud_cover": target_obs.cloud_cover_frac,
                "target_precip_mm_hr": target_obs.precip_mm_hr,
            })
    finally:
        ctx.release()

    cov_metrics = compute_scalar_metrics(np.array(pred_cov), np.array(obs_cov))
    prec_metrics = compute_scalar_metrics(np.array(pred_prec), np.array(obs_prec))
    cloud_skill = compute_categorical_skill(
        np.array(pred_cov) >= 0.15,
        np.array(obs_cov) >= 0.15,
    )

    report = {
        "meta": {
            "grid_dim": list(grid_dim),
            "steps": int(steps),
            "forcing_mode": "free",
            "evaluation_type": "offline_synthetic_independent_regimes",
            "note": (
                "Evaluación ejecutada offline sin red usando perfiles de forzado separados de "
                "las observaciones objetivo; para validación con datos reales de Cuenca usar "
                "el catálogo INDEPENDENT_SOURCES_CATALOG (SECU METAR / IEM / GPM IMERG)."
            ),
        },
        "independent_sources_catalog": list(INDEPENDENT_SOURCES_CATALOG),
        "cases": cases,
        "summary_metrics": {
            "cloud_cover_frac": cov_metrics,
            "precip_rate_mm_hr": prec_metrics,
            "cloud_detection_skill_thr_015": cloud_skill,
        },
    }

    if report_out:
        os.makedirs(os.path.dirname(os.path.abspath(report_out)), exist_ok=True)
        with open(report_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
    return report
