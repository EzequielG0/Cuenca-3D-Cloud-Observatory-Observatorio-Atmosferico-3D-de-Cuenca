#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pruebas offline de la Fase 6 (Pipeline de Datos).

Cubre 6.1–6.9 sin acceso a internet, usando respuestas Open-Meteo guardadas
en memoria y archivos GOES-19 HDF5/NetCDF4 simulados (válidos, faltantes,
atrasados/desfasados, DQF inválido, unidades erróneas y corruptos).
"""
from __future__ import annotations

import inspect
import os
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

import cuenca_data_pipeline as cdp
import Sim_Nubes as sn
from synthetic_data import generate_synthetic_dataset


class _MockH5Dataset:
    def __init__(self, data: np.ndarray, attrs: dict | None = None):
        self._data = np.asarray(data)
        self.attrs = dict(attrs or {})

    def __getitem__(self, key):
        return self._data[key] if key != () else self._data.copy()


class _MockH5File:
    def __init__(self, datasets: dict[str, _MockH5Dataset], attrs: dict | None = None):
        self._ds = dict(datasets)
        self.attrs = dict(attrs or {})

    def __contains__(self, key: str) -> bool:
        return key in self._ds

    def __getitem__(self, key: str) -> _MockH5Dataset:
        return self._ds[key]


def _make_sample_open_meteo_payload(corrupt_surface: bool = False, corrupt_level_500: bool = False) -> dict:
    """Payload JSON equivalente a Open-Meteo para Cuenca (24 horas, índice 15 = 15:00 local)."""
    hours = [f"2026-03-20T{h:02d}:00" for h in range(24)]
    hourly = {
        "time": hours,
        "wind_speed_80m": [6.2] * 24,
        "wind_direction_80m": [110.0] * 24,
        "geopotential_height_700hPa": [3150.0] * 24,
        "temperature_700hPa": [11.2] * 24,
        "relative_humidity_700hPa": [74.0] * 24,
        "wind_speed_700hPa": [8.0] * 24,
        "wind_direction_700hPa": [95.0] * 24,
        "geopotential_height_600hPa": [4420.0] * 24,
        "temperature_600hPa": [3.0] * 24,
        "relative_humidity_600hPa": [68.0] * 24,
        "wind_speed_600hPa": [9.5] * 24,
        "wind_direction_600hPa": [85.0] * 24,
        "geopotential_height_500hPa": [5880.0] * 24,
        "temperature_500hPa": [-5.4] * 24,
        "relative_humidity_500hPa": [55.0] * 24,
        "wind_speed_500hPa": [11.0] * 24,
        "wind_direction_500hPa": [80.0] * 24,
        "geopotential_height_400hPa": [7580.0] * 24,
        "temperature_400hPa": [-16.0] * 24,
        "relative_humidity_400hPa": [42.0] * 24,
        "wind_speed_400hPa": [13.0] * 24,
        "wind_direction_400hPa": [75.0] * 24,
        "geopotential_height_300hPa": [9680.0] * 24,
        "temperature_300hPa": [-31.0] * 24,
        "relative_humidity_300hPa": [30.0] * 24,
        "wind_speed_300hPa": [15.0] * 24,
        "wind_direction_300hPa": [70.0] * 24,
    }
    if corrupt_level_500:
        hourly["temperature_500hPa"] = [-999.0] * 24
    return {
        "current": {
            "time": "2026-03-20T15:00",
            "temperature_2m": 999.0 if corrupt_surface else 16.5,
            "relative_humidity_2m": 62.0,
            "precipitation": 0.2,
            "surface_pressure": 752.0,
            "cloud_cover": 55.0,
            "cloud_cover_low": 40.0,
            "cloud_cover_mid": 30.0,
            "cloud_cover_high": 20.0,
            "wind_speed_10m": 3.5,
            "wind_direction_10m": 90.0,
        },
        "hourly": hourly,
    }


def _make_mock_goes_file(
    var_name: str,
    val_grid: np.ndarray,
    scan_utc: datetime,
    units: str = "K",
    dqf_grid: np.ndarray | None = None,
    fill_value: int | None = None,
    scale_factor: float = 1.0,
    add_offset: float = 0.0,
    local_grid: dict | None = None,
    reg_grid: dict | None = None,
) -> tuple[str, _MockH5File]:
    """Construye un objeto HDF5 simulado compatible con _decode_goes_h5_file sobre Cuenca."""
    if reg_grid is None:
        reg_grid = cdp.build_utm_grid(cdp.REG_SPAN_M, 16)
    xr, yr = cdp._latlon_to_goes_rad(reg_grid["lat"], reg_grid["lon"], cdp.GOES19_DEFAULT_PROJ)
    nx_g, ny_g = val_grid.shape[1], val_grid.shape[0]
    x_1d = np.linspace(float(xr.min()) - 0.002, float(xr.max()) + 0.002, nx_g)
    y_1d = np.linspace(float(yr.max()) + 0.002, float(yr.min()) - 0.002, ny_g)  # descendente como GOES ABI

    ds_attrs = {"units": units, "scale_factor": scale_factor, "add_offset": add_offset}
    if fill_value is not None:
        ds_attrs["_FillValue"] = fill_value

    datasets = {
        "x": _MockH5Dataset(x_1d),
        "y": _MockH5Dataset(y_1d),
        "goes_imager_projection": _MockH5Dataset(np.int32(0), attrs=cdp.GOES19_DEFAULT_PROJ),
        var_name: _MockH5Dataset(val_grid, attrs=ds_attrs),
    }
    if dqf_grid is not None:
        datasets["DQF"] = _MockH5Dataset(dqf_grid)

    doy = scan_utc.timetuple().tm_yday
    fname = f"OR_ABI-L2-TEST-{var_name}_G19_s{scan_utc.year:04d}{doy:03d}{scan_utc.hour:02d}{scan_utc.minute:02d}{scan_utc.second:02d}0.nc"
    return fname, _MockH5File(datasets, attrs={"time_coverage_start": scan_utc.strftime("%Y-%m-%dT%H:%M:%SZ")})


def test_domain_min_reference_80m_wind_and_nwp_labels():
    """6.1, 6.2, 6.4:
    - Referencia vertical en domain_min_asl no aplana valles bajo valley_asl.
    - El viento a 80 m se integra al perfil vertical.
    - Open-Meteo se etiqueta como modelo numérico NWP (no radiosondeo).
    """
    valley_asl = 2550.0
    domain_min_asl = 2120.0  # ej. cañón del río Paute < valley_asl
    dem_asl = np.array([[2120.0, 2550.0], [2400.0, 3800.0]], dtype=np.float32)
    dem_agl = (dem_asl - domain_min_asl).astype(np.float32)
    assert float(dem_agl.min()) == 0.0
    # El punto de 2400 m NO queda aplanado a 0 (a diferencia de max(dem - valley_asl, 0))
    assert float(dem_agl[1, 0]) == pytest.approx(280.0, abs=1e-4)

    payload = _make_sample_open_meteo_payload()
    prof = cdp.fetch_open_meteo_profile(
        valley_asl=valley_asl,
        z_ref_asl=domain_min_asl,
        payload=payload,
        now_ec=datetime(2026, 3, 20, 15, 0, tzinfo=cdp.TZ_EC),
    )
    assert bool(prof["wind_80m_integrated"]) is True
    # Nivel 0 en valley_asl (z_agl = 430 m), nivel 1 en valley_asl + 80 m (z_agl = 510 m)
    assert float(prof["z_asl_m"][0]) == pytest.approx(valley_asl, abs=1e-3)
    assert float(prof["z_asl_m"][1]) == pytest.approx(valley_asl + 80.0, abs=1e-3)
    assert float(prof["z_agl_m"][0]) == pytest.approx(valley_asl - domain_min_asl, abs=1e-3)
    spd80 = float(np.hypot(prof["u_ms"][1], prof["v_ms"][1]))
    assert spd80 == pytest.approx(6.2, abs=1e-3)
    assert "NWP" in str(prof["profile_source"]) and "no radiosondeo" in str(prof["profile_source"]).lower()


def test_unified_saturation_and_dewpoint_pipeline_cpu_gpu():
    """6.3: Presión de saturación y punto de rocío idénticos (Alduchov-Eskridge 1996)
    en pipeline, CPU (Sim_Nubes) y GPU (CS_COMMON / CS_COLUMN_PROBE).
    """
    t_c = np.array([-30.0, -10.0, 0.0, 15.0, 30.0], dtype=np.float64)
    p_hpa = np.array([300.0, 500.0, 700.0, 750.0, 1000.0], dtype=np.float64)
    rh = np.array([0.35, 0.60, 0.85, 0.72, 0.95], dtype=np.float64)

    q_pipe = cdp.qsat_water(t_c + 273.15, p_hpa)
    q_cpu = sn.qsat_water_np(t_c + 273.15, p_hpa)
    assert np.allclose(q_pipe, q_cpu, rtol=1e-12, atol=1e-15)

    td_pipe = cdp.dewpoint_c(t_c, rh)
    td_cpu = sn.dewpoint_c_np(t_c, rh)
    assert np.allclose(td_pipe, td_cpu, rtol=1e-12, atol=1e-12)
    # Consistencia inversa exacta: es(Td) / es(T) == RH
    es_ratio = cdp.es_water_hpa(td_pipe) / cdp.es_water_hpa(t_c)
    assert np.allclose(es_ratio, rh, rtol=1e-10, atol=1e-10)

    # GPU CS_COLUMN_PROBE usa exactamente las mismas constantes (17.625, 243.04) y ya no 17.27/237.3
    probe_glsl = sn.prep_glsl(sn.CS_COLUMN_PROBE)
    assert "17.625" in probe_glsl and "243.04" in probe_glsl
    assert "17.27" not in probe_glsl and "237.3" not in probe_glsl


def test_goes_offline_dqf_units_skew_stale_missing_and_corrupt():
    """6.5, 6.6: Pruebas offline con datos GOES válidos, DQF malo, unidades erróneas,
    desfase temporal entre productos, datos atrasados/viejos, faltantes y corruptos.
    """
    local_grid = cdp.build_utm_grid(cdp.SPAN_M, 16)
    reg_grid = cdp.build_utm_grid(cdp.REG_SPAN_M, 16)
    static = {
        "elevation_asl": np.full((16, 16), 2550.0, dtype=np.float32),
        "elevation_agl": np.zeros((16, 16), dtype=np.float32),
        "valley_asl": np.float32(2550.0),
        "z_ref_asl": np.float32(2550.0),
    }
    now_utc = datetime(2026, 3, 20, 20, 0, 0, tzinfo=timezone.utc)  # 15:00 local (sol alto)
    prof = cdp.fetch_open_meteo_profile(
        2550.0, payload=_make_sample_open_meteo_payload(corrupt_level_500=True),
        now_ec=datetime(2026, 3, 20, 15, 0, tzinfo=cdp.TZ_EC),
    )
    # Nivel 500 hPa corrupto (-999 °C) fue descartado sin romper el perfil
    assert 500.0 not in prof["p_hpa"]

    # Superficie corrupta debe lanzar ValueError explícito
    with pytest.raises(ValueError, match="fuera de rango"):
        cdp.fetch_open_meteo_profile(2550.0, payload=_make_sample_open_meteo_payload(corrupt_surface=True))

    # --- Caso A: Datos válidos + DQF filtra mitad de píxeles + ACHAF desfasado (>20 min) ---
    t_c13 = now_utc - timedelta(minutes=10)
    t_acha_skewed = now_utc - timedelta(minutes=55)  # 45 min de desfase respecto a C13 -> descartado
    t_acm = now_utc - timedelta(minutes=12)

    cmi_arr = np.full((24, 24), 255.0, dtype=np.float32)
    dqf_arr = np.zeros((24, 24), dtype=np.uint8)
    dqf_arr[:, :12] = 2  # DQF != 0 -> mala calidad

    def loader_a(product, var_name, must_contain):
        if product == "ABI-L2-CMIPF":
            return _make_mock_goes_file("CMI", cmi_arr, t_c13, units="K", dqf_grid=dqf_arr, reg_grid=reg_grid)
        if product == "ABI-L2-ACHAF":
            return _make_mock_goes_file("HT", np.full((24, 24), 6000.0), t_acha_skewed, units="m", reg_grid=reg_grid)
        if product == "ABI-L2-ACMF":
            return _make_mock_goes_file("BCM", np.ones((24, 24), dtype=np.float32), t_acm, units="1", reg_grid=reg_grid)
        return None  # CODF faltante -> degradación controlada

    res_a = cdp.retrieve_cuenca_clouds_from_goes(
        static, prof, local_grid, reg_grid, now_utc=now_utc, goes_loader=loader_a, apply_parallax=True
    )
    assert bool(res_a["goes_available"]) is True
    assert bool(res_a["goes_stale_warning"]) is False
    assert "descartado_desfase" in str(res_a["goes_acha_file"])
    assert float(res_a["goes_max_skew_min"]) == pytest.approx(2.0, abs=0.1)
    # DQF malo en la mitad oeste debe producir NaN en parte de goes_tb_k
    assert np.isnan(res_a["goes_tb_k"]).any() and np.isfinite(res_a["goes_tb_k"]).any()

    # --- Caso B: C13 viejo (>180 min) en modo estricto -> rechazo / degradación controlada ---
    t_old = now_utc - timedelta(hours=4)

    def loader_stale(product, var_name, must_contain):
        if product == "ABI-L2-CMIPF":
            return _make_mock_goes_file("CMI", cmi_arr, t_old, units="K", reg_grid=reg_grid)
        return None

    res_stale = cdp.retrieve_cuenca_clouds_from_goes(
        static, prof, local_grid, reg_grid, now_utc=now_utc, goes_loader=loader_stale, strict_age=True
    )
    assert bool(res_stale["goes_available"]) is False
    assert bool(res_stale["goes_stale_warning"]) is True

    # --- Caso C: C13 corrupto (unidades incompatibles) -> degradación controlada sin crash ---
    def loader_corrupt(product, var_name, must_contain):
        if product == "ABI-L2-CMIPF":
            return _make_mock_goes_file("CMI", cmi_arr, t_c13, units="m/s", reg_grid=reg_grid)
        return None

    res_corrupt = cdp.retrieve_cuenca_clouds_from_goes(
        static, prof, local_grid, reg_grid, now_utc=now_utc, goes_loader=loader_corrupt
    )
    assert bool(res_corrupt["goes_available"]) is False


def test_http_retry_backoff_and_atomic_npz_and_age_report(tmp_path):
    """6.5, 6.6, 6.7: Reintentos con backoff exponencial, escritura atómica de .npz con
    esquema versionado y reporte de antigüedad al cargar en Sim_Nubes.
    """
    calls = []
    sleeps = []

    class _FakeResp:
        def __init__(self, code: int):
            self.status_code = code

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    def fake_get(url, params=None, timeout=10.0):
        calls.append(url)
        return _FakeResp(503 if len(calls) < 3 else 200)

    r = cdp._http_get_with_retry(
        "https://example.invalid/test", max_retries=3, backoff_base=0.5,
        sleep_fn=sleeps.append, get_fn=fake_get,
    )
    assert r.status_code == 200
    assert len(calls) == 3
    assert sleeps == [0.5, 1.0]

    # Escritura atómica y sin archivos temporales huérfanos
    out_npz = str(tmp_path / "atomic_test.npz")
    cdp.atomic_savez_compressed(out_npz, schema_ver=np.int32(cdp.SCHEMA_VER), val=np.array([1.0, 2.0]))
    assert os.path.exists(out_npz)
    assert [f for f in os.listdir(tmp_path) if f.startswith(".tmp_")] == []
    loaded = np.load(out_npz)
    assert int(loaded["schema_ver"]) == cdp.SCHEMA_VER

    # Reporte de antigüedad en Sim_Nubes.describe_npz_age
    now_utc = datetime(2026, 3, 20, 20, 0, 0, tzinfo=timezone.utc)
    old_ts = (now_utc - timedelta(minutes=95)).isoformat()
    age_min, desc = sn.describe_npz_age(out_npz, {"generated_utc": np.array(old_ts)}, now_utc=now_utc)
    assert age_min == pytest.approx(95.0, abs=0.1)
    assert "95 min" in desc


def test_parallax_grid_orientation_and_southern_hemisphere_barbs(tmp_path, monkeypatch):
    """6.8, 6.9: Evaluación geométrica de paralaje sobre Cuenca, verificación de
    orientación con hitos conocidos y convención del hemisferio sur (flip_barb).
    """
    grid = cdp.build_utm_grid(cdp.SPAN_M, 32)
    ori = cdp.verify_grid_orientation(grid)
    assert all(ori["checks"].values())

    # Malla invertida norte-sur debe ser rechazada
    bad_grid = {**grid, "lat": grid["lat"][::-1, :]}
    with pytest.raises(ValueError, match="Orientación"):
        cdp.verify_grid_orientation(bad_grid)

    # Cuenca (-2.9001, -79.0059) vista desde GOES-19 (-75.2 W): paralaje hacia OSO (dx < 0, dy < 0)
    dx5, dy5, tot5 = cdp.compute_parallax_shift_m(cdp.LAT, cdp.LON, 5000.0)
    dx12, dy12, tot12 = cdp.compute_parallax_shift_m(cdp.LAT, cdp.LON, 12000.0)
    assert dx5 < 0.0 and dy5 < 0.0
    assert 400.0 < tot5 < 600.0
    assert 1000.0 < tot12 < 1400.0

    # 6.9: save_diagnostic_figure usa flip_barb=(LAT < 0.0) y renderiza sin errores en offline
    src_fig = inspect.getsource(cdp.save_diagnostic_figure)
    assert "flip_barb=(LAT < 0.0)" in src_fig

    out_png = str(tmp_path / "diag_test.png")
    monkeypatch.setattr(cdp, "DIAG_PNG", out_png)
    n_loc, n_reg = 16, 16
    local_g = cdp.build_utm_grid(cdp.SPAN_M, n_loc)
    reg_g = cdp.build_utm_grid(cdp.REG_SPAN_M, n_reg)
    z = np.zeros((n_loc, n_loc), dtype=np.float32)
    static_mock = {
        "elevation_asl": np.full((n_loc, n_loc), 2550.0, dtype=np.float32),
        "elevation_agl": z,
        "valley_asl": np.float32(2550.0),
        "z_ref_asl": np.float32(2550.0),
        "urban_mask": z, "water_mask": z, "forest_mask": z, "shrub_mask": z,
        "grass_mask": z, "crop_mask": z, "bare_mask": z, "wetland_mask": z,
    }
    prof = cdp.fetch_open_meteo_profile(
        2550.0, payload=_make_sample_open_meteo_payload(),
        now_ec=datetime(2026, 3, 20, 15, 0, tzinfo=cdp.TZ_EC),
    )
    goes_mock = {
        "goes_c13_file": "MOCK_C13.nc",
        "goes_tb_reg_k": np.full((n_reg, n_reg), 265.0, dtype=np.float32),
        "goes_cloud_mask": np.full((n_loc, n_loc), 0.4, dtype=np.float32),
        "goes_cth_agl_m": np.full((n_loc, n_loc), 4200.0, dtype=np.float32),
    }
    monkeypatch.setattr(cdp, "REG_N", n_reg)
    cdp.save_diagnostic_figure(static_mock, prof, goes_mock, local_g)
    assert os.path.exists(out_png) and os.path.getsize(out_png) > 10_000
