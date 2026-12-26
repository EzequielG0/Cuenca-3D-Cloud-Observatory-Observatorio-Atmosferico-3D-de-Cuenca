#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pruebas de aceptación de la Fase 0: línea base y reproducibilidad headless.

Tolerancia declarada entre dos ejecuciones independientes en la misma GPU/renderer
con la misma entrada y fecha/hora fijas:
- Métricas físicas escalares y perfiles verticales: rtol=1e-6, atol=1e-6
- Captura de referencia PNG (RGB uint8): diferencia máxima de píxel <= 1 (esperado 0)
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import Sim_Nubes as sim
from synthetic_data import DEFAULT_DATETIME_ISO, generate_synthetic_dataset

REL_TOL = 1e-6
ABS_TOL = 1e-6
PIXEL_MAX_DIFF_TOL = 1


def _assert_nested_close(a, b, path: str = "") -> None:
    if isinstance(a, dict):
        assert set(a.keys()) == set(b.keys()), f"Claves distintas en {path}"
        for k in a:
            _assert_nested_close(a[k], b[k], f"{path}.{k}" if path else k)
    elif isinstance(a, list):
        assert len(a) == len(b), f"Longitud distinta en {path}"
        for i, (va, vb) in enumerate(zip(a, b)):
            _assert_nested_close(va, vb, f"{path}[{i}]")
    elif isinstance(a, bool):
        assert a == b, f"Bool distinto en {path}: {a} != {b}"
    elif isinstance(a, (int, float)):
        assert math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL), (
            f"Desviación en {path}: {a} vs {b} (diff={abs(a - b):.3e})"
        )
    else:
        assert a == b, f"Valor distinto en {path}: {a} != {b}"


def test_synthetic_npz_deterministic(tmp_path: Path) -> None:
    s1, l1 = generate_synthetic_dataset(str(tmp_path / "run1"), grid_n=64, reg_n=32)
    s2, l2 = generate_synthetic_dataset(str(tmp_path / "run2"), grid_n=64, reg_n=32)

    for p1, p2 in ((s1, s2), (l1, l2)):
        d1, d2 = np.load(p1), np.load(p2)
        assert list(d1.files) == list(d2.files)
        for key in d1.files:
            assert np.array_equal(d1[key], d2[key]), f"Diferencia en clave {key}"


def test_fixed_datetime_and_custom_npz_validation(tmp_path: Path) -> None:
    dt_aware = sim.parse_fixed_datetime("2026-03-20T15:00:00-05:00")
    dt_naive = sim.parse_fixed_datetime("2026-03-20T15:00:00")
    dt_utc = sim.parse_fixed_datetime("2026-03-20T20:00:00+00:00")
    assert dt_aware == dt_naive == dt_utc

    with pytest.raises(FileNotFoundError):
        sim.ensure_npz_exist(
            refresh=False,
            static_path=str(tmp_path / "missing_static.npz"),
            live_path=str(tmp_path / "missing_live.npz"),
        )


def test_headless_two_runs_reproducible(tmp_path: Path) -> None:
    s_path, l_path = generate_synthetic_dataset(str(tmp_path / "data"), grid_n=64, reg_n=32)
    when = sim.parse_fixed_datetime(DEFAULT_DATETIME_ISO)

    cap1 = str(tmp_path / "ref1.png")
    cap2 = str(tmp_path / "ref2.png")

    r1 = sim.run_headless(
        static_path=s_path,
        live_path=l_path,
        when=when,
        steps=6,
        render_frames=4,
        size=(320, 180),
        temporal=True,
        capture_out=cap1,
    )
    r2 = sim.run_headless(
        static_path=s_path,
        live_path=l_path,
        when=when,
        steps=6,
        render_frames=4,
        size=(320, 180),
        temporal=True,
        capture_out=cap2,
    )

    for r in (r1, r2):
        d = r["diagnostics"]
        assert d["has_nan"] is False
        assert d["step_count"] == 6
        assert d["grid"]["n_fluid"] > 0
        for sp in ("qv", "qc", "qi", "qr", "total"):
            assert math.isfinite(d["water"][sp]["min_kgkg"])

    # Todas las métricas físicas y perfiles deben coincidir dentro de la tolerancia declarada
    _assert_nested_close(r1["diagnostics"], r2["diagnostics"], "diagnostics")

    # Las capturas de referencia deben coincidir dentro de la tolerancia de píxel
    img1 = np.asarray(Image.open(cap1), dtype=np.int16)
    img2 = np.asarray(Image.open(cap2), dtype=np.int16)
    assert img1.shape == (180, 320, 3)
    assert img2.shape == (180, 320, 3)
    max_px_diff = int(np.max(np.abs(img1 - img2)))
    assert max_px_diff <= PIXEL_MAX_DIFF_TOL, f"max_px_diff={max_px_diff}"
