"""Pruebas de Fase 9: Validación independiente (separación forzado/evaluación,
catálogo de observaciones independientes de Cuenca + parser METAR SECU,
métricas estadísticas y batería multi-régimen despejado/estratiforme/convectivo/mañana/noche).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from cuenca_sim.validation import (
    INDEPENDENT_SOURCES_CATALOG,
    VALIDATION_REGIMES,
    EvaluationObs,
    ForcingSpec,
    compute_categorical_skill,
    compute_scalar_metrics,
    parse_metar_secu,
    run_multi_regime_validation,
    validate_forcing_eval_split,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_forcing_vs_evaluation_separation_blocks_data_leakage():
    """9.1: Bloquea fuga de datos si la fuente de evaluación coincide con el forzado
    o si se evalúa GOES-19 en modo asimilación sin hold-out futuro.
    """
    obs_metar = EvaluationObs(
        source_id="metar_secu_dgac",
        timestamp_utc="2026-12-23T01:00:00+00:00",
        cloud_cover_frac=1.0,
    )
    forcing_free = ForcingSpec(
        sim_mode="free",
        forcing_sources=frozenset({"open_meteo_nwp_initial_profile"}),
        init_timestamp_utc="2026-12-23T00:00:00+00:00",
        eval_lead_minutes=60.0,
    )
    # Válido: fuentes disjuntas
    validate_forcing_eval_split(forcing_free, obs_metar)

    # Inválido: misma fuente en forzado y evaluación con lead == 0
    obs_leak = EvaluationObs(
        source_id="open_meteo_nwp_initial_profile",
        timestamp_utc="2026-12-23T00:00:00+00:00",
    )
    with pytest.raises(ValueError, match="Fuga de datos"):
        validate_forcing_eval_split(
            ForcingSpec(
                sim_mode="free",
                forcing_sources=frozenset({"open_meteo_nwp_initial_profile"}),
                init_timestamp_utc="2026-12-23T00:00:00+00:00",
                eval_lead_minutes=0.0,
            ),
            obs_leak,
        )

    # Inválido: evaluar contra GOES-19 en modo assimilation en el mismo instante
    obs_goes = EvaluationObs(
        source_id="goes19_abi_bcm",
        timestamp_utc="2026-12-23T00:00:00+00:00",
    )
    with pytest.raises(ValueError, match="no independiente"):
        validate_forcing_eval_split(
            ForcingSpec(
                sim_mode="assimilation",
                forcing_sources=frozenset({"open_meteo_nwp", "goes19_abi"}),
                init_timestamp_utc="2026-12-23T00:00:00+00:00",
                eval_lead_minutes=0.0,
            ),
            obs_goes,
        )

    # Válido: GOES-19 hold-out futuro (lead > 0) en modo free
    validate_forcing_eval_split(forcing_free, obs_goes)


def test_independent_sources_catalog_and_secu_metar_parser():
    """9.2: Catálogo documentado con licencias/disponibilidad y parser METAR SECU
    probado con reportes reales del aeropuerto Mariscal La Mar (Cuenca).
    """
    ids = {entry["id"] for entry in INDEPENDENT_SOURCES_CATALOG}
    assert {"metar_secu_aviationweather", "metar_secu_iem", "ierse_uda_cuenca",
            "ucuenca_etapa_hidromet", "datosabiertos_inamhi_iige", "nasa_gpm_imerg"}.issubset(ids)
    for entry in INDEPENDENT_SOURCES_CATALOG:
        for req_field in ("url", "variables", "license", "availability", "independent_of_forcing"):
            assert entry[req_field].strip(), f"Campo '{req_field}' vacío en {entry['id']}"

    # Reportes reales SECU (DGAC Ecuador)
    obs1 = parse_metar_secu(
        "METAR SECU 230100Z 30003KT 9999 -DZ SCT020 OVC030 16/12 Q1026 RMK A3030=",
        ref_year=2026,
        ref_month=12,
    )
    assert obs1.t_2m_c == 16.0
    assert obs1.td_2m_c == 12.0
    assert 74.0 < obs1.rh_2m_pct < 80.0
    assert np.isclose(obs1.wind_speed_ms, 3.0 * 0.514444, rtol=1e-5)
    assert obs1.wind_dir_deg == 300.0
    assert obs1.cloud_cover_frac == 1.0  # OVC = 8/8
    assert np.isclose(obs1.cbh_agl_m, 2000.0 * 0.3048, rtol=1e-4)  # SCT020 = 609.6 m AGL
    assert obs1.precip_mm_hr > 0.0  # -DZ
    assert obs1.metadata["qnh_hpa"] == "1026"

    obs2 = parse_metar_secu(
        "METAR SECU 230000Z 18005KT 9999 BKN033 17/11 Q1024 RMK A3026=",
        ref_year=2026,
        ref_month=12,
    )
    assert obs2.t_2m_c == 17.0 and obs2.td_2m_c == 11.0
    assert obs2.cloud_cover_frac == 0.75  # BKN = 6/8
    assert np.isclose(obs2.cbh_agl_m, 3300.0 * 0.3048, rtol=1e-4)
    assert obs2.precip_mm_hr == 0.0

    with pytest.raises(ValueError):
        parse_metar_secu("METAR SEQM 230000Z 00000KT CAVOK 14/08 Q1025=")


def test_validation_scalar_and_categorical_metrics():
    """Métricas estadísticas (bias, MAE, RMSE, correlación) y habilidad categórica (POD/FAR/CSI)."""
    m = compute_scalar_metrics(np.array([0.0, 0.8, 1.0, 0.2]), np.array([0.0, 0.9, 0.8, 0.0]))
    assert m["n"] == 4
    assert np.isclose(m["bias"], 0.075)
    assert np.isclose(m["mae"], 0.125)
    assert np.isclose(m["rmse"], np.sqrt((0.0 + 0.01 + 0.04 + 0.04) / 4.0))
    assert m["corr"] > 0.9

    sk = compute_categorical_skill(
        np.array([False, True, True, False]),
        np.array([False, True, False, True]),
    )
    assert sk["hits"] == 1 and sk["misses"] == 1 and sk["false_alarms"] == 1 and sk["correct_negatives"] == 1
    assert np.isclose(sk["pod"], 0.5)
    assert np.isclose(sk["far"], 0.5)
    assert np.isclose(sk["csi"], 1.0 / 3.0)


def test_multi_regime_validation_free_mode_five_regimes(tmp_path):
    """9.3: Compara 5 regímenes de Cuenca (despejado, estratiforme, convectivo, mañana y noche)
    en modo libre (sin GOES) verificando estabilidad, coherencia física y métricas.
    """
    out_json = tmp_path / "fase9_report.json"
    rep = run_multi_regime_validation(
        str(tmp_path / "regimes"),
        steps=16,
        grid_dim=(48, 24, 48),
        report_out=str(out_json),
    )
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    by_reg = {c["regime"]: c for c in loaded["cases"]}
    assert tuple(by_reg.keys()) == VALIDATION_REGIMES

    # Todos los regímenes corren estables sin NaN y con CFL < 1
    for reg, c in by_reg.items():
        assert c["has_nan"] is False, f"NaN en régimen {reg}"
        assert c["cfl_max"] < 1.0, f"CFL >= 1 en régimen {reg}: {c['cfl_max']}"
        assert c["forcing_mode"] == "free"

    # Diferenciación diurna/nocturna real por posición solar
    assert by_reg["clear_morning"]["is_night"] is False
    assert by_reg["clear_night"]["is_night"] is True
    assert by_reg["stratiform_night"]["is_night"] is True
    assert by_reg["clear_night"]["max_abs_w_ms"] < by_reg["clear_morning"]["max_abs_w_ms"]

    # Separación física entre regímenes despejados vs nubosos/convectivos
    assert by_reg["clear_morning"]["qc_mean_gkg"] == 0.0
    assert by_reg["clear_night"]["qc_mean_gkg"] == 0.0
    assert by_reg["stratiform_morning"]["qc_mean_gkg"] > 0.0
    assert by_reg["stratiform_morning"]["domain_cover_total"] > 0.5
    assert by_reg["convective_afternoon"]["qc_mean_gkg"] > by_reg["stratiform_morning"]["qc_mean_gkg"]
    assert by_reg["convective_afternoon"]["qi_mean_gkg"] > 0.0
    assert by_reg["convective_afternoon"]["qr_mean_gkg"] > 0.0
    assert by_reg["convective_afternoon"]["max_abs_w_ms"] > by_reg["stratiform_morning"]["max_abs_w_ms"]

    # Métricas agregadas finitas y con correlación positiva en cobertura
    sm = loaded["summary_metrics"]
    assert sm["cloud_cover_frac"]["n"] == 5
    assert sm["cloud_cover_frac"]["corr"] > 0.5
    assert sm["cloud_detection_skill_thr_015"]["far"] == 0.0
