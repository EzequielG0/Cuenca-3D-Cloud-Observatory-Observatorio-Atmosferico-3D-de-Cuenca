"""Pruebas de Fase 8: Arquitectura modular, fuente única de constantes,
advertencias en set_uniforms, manejo claro de errores, liberación de recursos
GPU, empaquetado/CI y cero deriva física respecto a Fase 7.
"""
from __future__ import annotations

import json
import logging
import pathlib
import subprocess
import types
from unittest import mock

import numpy as np
import pygame
import pytest

import cuenca_data_pipeline as cdp
import cuenca_sim
import Sim_Nubes as sn
import synthetic_data as sd
from cuenca_sim import config, constants, data, errors, hud, render, shaders, solver

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_modular_package_structure_and_external_glsl_shaders():
    """8.1: Separación en módulos (config, constants, data, solver, shaders .glsl, render, hud, app)."""
    expected_modules = [
        "__init__.py", "config.py", "constants.py", "data.py",
        "errors.py", "hud.py", "render.py", "shaders.py", "solver.py", "app.py",
    ]
    for mod in expected_modules:
        assert (REPO_ROOT / "cuenca_sim" / mod).is_file(), f"Falta módulo cuenca_sim/{mod}"

    compute_glsl = sorted((REPO_ROOT / "shaders" / "compute").glob("*.glsl"))
    render_glsl = sorted((REPO_ROOT / "shaders" / "render").glob("*.glsl"))
    assert len(compute_glsl) == 15, f"Esperados 15 compute shaders .glsl, encontrados {len(compute_glsl)}"
    assert len(render_glsl) == 9, f"Esperados 9 render shaders .glsl, encontrados {len(render_glsl)}"

    # Sim_Nubes.py debe ser una fachada ligera retrocompatible (<260 líneas), no un monolito de 3850 líneas
    facade_lines = (REPO_ROOT / "Sim_Nubes.py").read_text(encoding="utf-8").splitlines()
    assert len(facade_lines) < 260
    assert sn.GPUCloudObservatory is solver.GPUCloudObservatory
    assert sn.ObservatoryHUD is hud.ObservatoryHUD
    assert sn.Camera is render.Camera
    assert sn.set_uniforms is render.set_uniforms
    assert sn.load_static_gis is data.load_static_gis
    assert isinstance(config.SimConfig(), config.SimConfig)


def test_single_source_of_truth_constants_python_glsl_pipeline():
    """8.2: Fuente única de constantes compartidas entre Python, pipeline y GLSL."""
    # Python <-> pipeline <-> synthetic_data
    assert cdp.LAT == constants.LAT and cdp.LON == constants.LON
    assert cdp.G_ACCEL == constants.G_ACCEL and sd.G_ACCEL == constants.G_ACCEL
    assert cdp.CP == constants.CP and cdp.RD == constants.RD and sd.RD == constants.RD
    assert cdp.EPS_GAS == constants.EPS_GAS and sd.EPS_GAS == constants.EPS_GAS
    assert cdp.ES_A_HPA == constants.ES_A_HPA and cdp.ES_B_WATER == constants.ES_B_WATER and cdp.ES_C_WATER == constants.ES_C_WATER
    assert cdp.SCHEMA_VER == constants.SCHEMA_VER

    # GLSL macros inyectadas desde constants.build_glsl_defines()
    defs = constants.build_glsl_defines()
    for key in (
        "G_ACCEL", "CP", "RD", "RV", "EPS_GAS",
        "ES_A_HPA", "ES_B_WATER", "ES_C_WATER", "ES_B_ICE", "ES_C_ICE",
        "EXT_LIQ_PHYS", "EXT_ICE_PHYS", "SCULPT_QL_FLOOR_GKG", "SCULPT_QI_FLOOR_GKG",
    ):
        assert key in defs, f"Falta macro GLSL {key} en build_glsl_defines()"

    # Los archivos .glsl usan las macros en vez de duplicar literales Alduchov-Eskridge o pisos de esculpido
    cs_common_src = (REPO_ROOT / "shaders" / "compute" / "common.glsl").read_text(encoding="utf-8")
    cs_probe_src = (REPO_ROOT / "shaders" / "compute" / "column_probe.glsl").read_text(encoding="utf-8")
    r_common_src = (REPO_ROOT / "shaders" / "render" / "common.glsl").read_text(encoding="utf-8")
    assert "ES_A_HPA" in cs_common_src and "6.1094" not in cs_common_src
    assert "ES_B_WATER" in cs_probe_src and "17.625" not in cs_probe_src
    assert "SCULPT_QL_FLOOR_GKG" in r_common_src and "SCULPT_QI_FLOOR_GKG" in r_common_src

    # Preprocesado contiene los valores numéricos exactos
    pre = shaders.prep_glsl(shaders.CS_COMMON)
    assert f"#define ES_A_HPA {constants.ES_A_HPA:.4f}" in pre
    assert f"#define ES_B_WATER {constants.ES_B_WATER:.3f}" in pre


def test_set_uniforms_warns_on_missing_uniform_and_deduplicates(caplog):
    """8.3: set_uniforms registra advertencia al recibir nombres inexistentes (y deduplica)."""
    render.reset_uniform_warning_cache()

    class _DummyUniform:
        def __init__(self):
            self.value = None

    class _DummyProg(dict):
        label = "dummy_shader"

    u_ok = _DummyUniform()
    prog = _DummyProg(uOk=u_ok)

    with caplog.at_level(logging.WARNING, logger="cuenca_sim.gl"):
        missing1 = render.set_uniforms(prog, {"uOk": 42.0, "uTypoUniform": 1.0}, prog_name="dummy_shader")
        missing2 = render.set_uniforms(prog, {"uTypoUniform": 2.0}, prog_name="dummy_shader")

    assert u_ok.value == 42.0
    assert missing1 == ["uTypoUniform"]
    assert missing2 == ["uTypoUniform"]
    # Advertencia emitida exactamente una vez (deduplicada por programa y nombre)
    warn_msgs = [r.getMessage() for r in caplog.records if "uTypoUniform" in r.getMessage()]
    assert len(warn_msgs) == 1

    # Al limpiar la caché vuelve a advertir
    render.reset_uniform_warning_cache()
    with caplog.at_level(logging.WARNING, logger="cuenca_sim.gl"):
        render.set_uniforms(prog, {"uTypoUniform": 3.0}, prog_name="dummy_shader")
    warn_msgs_after = [r.getMessage() for r in caplog.records if "uTypoUniform" in r.getMessage()]
    assert len(warn_msgs_after) == 2


def test_error_handling_opengl_version_invalid_npz_and_network(tmp_path):
    """8.4: Errores claros para OpenGL < 4.3, archivos .npz inválidos/corruptos y fallo de red."""
    # 1. OpenGL < 4.3
    fake_ctx = types.SimpleNamespace(
        version_code=330,
        info={"GL_RENDERER": "Old Integrated GPU", "GL_VERSION": "3.3 Core"},
    )
    with pytest.raises(errors.OpenGLRequirementError) as exc_gl:
        solver.validate_opengl_context(fake_ctx, min_version=430)
    assert "4.3" in str(exc_gl.value)
    assert "Old Integrated GPU" in str(exc_gl.value)

    # 2. Archivo .npz inexistente
    with pytest.raises(errors.InvalidDatasetError):
        data.load_static_gis(str(tmp_path / "no_existe.npz"))

    # 3. Archivo .npz corrupto (bytes aleatorios)
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"esto no es un archivo npz valido")
    with pytest.raises(errors.InvalidDatasetError):
        data.load_static_gis(str(corrupt))
    with pytest.raises(errors.InvalidDatasetError):
        data.load_live_atmos(2550.0, str(corrupt))

    # 4. Archivo .npz con claves faltantes
    incomplete = tmp_path / "incomplete.npz"
    np.savez(incomplete, elevation_agl=np.zeros((8, 8), dtype=np.float32))
    with pytest.raises(errors.InvalidDatasetError) as exc_inc:
        data.load_static_gis(str(incomplete))
    assert "faltan claves" in str(exc_inc.value).lower()

    # 5. Archivo atmosférico con NaN en p_hpa
    static_p, live_p = sd.generate_synthetic_dataset(str(tmp_path / "synth"))
    raw = dict(np.load(live_p, allow_pickle=False))
    raw["p_hpa"] = raw["p_hpa"].copy()
    raw["p_hpa"][0] = np.nan
    bad_live = tmp_path / "bad_live.npz"
    np.savez(bad_live, **raw)
    with pytest.raises(errors.InvalidDatasetError) as exc_nan:
        data.load_live_atmos(2550.0, str(bad_live))
    assert "nan" in str(exc_nan.value).lower()

    # 6. Error de red / subproceso al refrescar pipeline
    with mock.patch("cuenca_sim.data.subprocess.run", side_effect=subprocess.CalledProcessError(1, "cmd")):
        with pytest.raises(errors.NetworkDataError) as exc_net:
            data.ensure_npz_exist(refresh=True, static_path=config.STATIC_NPZ, live_path=config.LIVE_NPZ)
    assert "--synthetic" in str(exc_net.value)


def test_gpu_and_hud_resource_release_idempotent_and_context_manager(tmp_path):
    """8.4: Liberación explícita e idempotente de recursos GPU en GPUCloudObservatory y ObservatoryHUD."""
    static_p, live_p = sd.generate_synthetic_dataset(str(tmp_path / "synth"))
    terrain_rgba, biomes_rgba, valley_asl, max_h = data.load_static_gis(static_p)
    atmos = data.load_live_atmos(valley_asl, live_p)

    pygame.init()
    ctx = solver.create_headless_context()
    try:
        with solver.GPUCloudObservatory(ctx, terrain_rgba, biomes_rgba, valley_asl, max_h, atmos, grid_dim=(32, 20, 32)) as eng:
            assert eng._released is False
            with hud.ObservatoryHUD(ctx) as panel:
                assert panel._released is False
            assert panel._released is True
            # Idempotente
            panel.release()
        assert eng._released is True
        # Idempotente
        eng.release()
    finally:
        ctx.release()
        pygame.quit()


def test_ci_config_and_pinned_dependencies_present():
    """8.5: pyproject.toml, .github/workflows/ci.yml y dependencias fijadas en requirements.txt."""
    assert (REPO_ROOT / "pyproject.toml").is_file()
    assert (REPO_ROOT / ".github" / "workflows" / "ci.yml").is_file()
    req_lines = [
        ln.strip()
        for ln in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(req_lines) >= 8
    assert all("==" in ln for ln in req_lines), f"Dependencias sin fijar versión exacta: {req_lines}"


def test_zero_physics_drift_vs_fase7_baseline(tmp_path):
    """8.6: La modularización no introduce ningún cambio físico respecto a la línea base de Fase 7."""
    baseline_path = REPO_ROOT / "baseline" / "fase7_metrics.json"
    assert baseline_path.is_file(), "Falta baseline/fase7_metrics.json para verificar cero deriva física"
    ref = json.loads(baseline_path.read_text(encoding="utf-8"))

    static_p, live_p = sd.generate_synthetic_dataset(str(tmp_path / "synth"), stamp_iso=sd.DEFAULT_DATETIME_ISO)
    when = data.parse_fixed_datetime(sd.DEFAULT_DATETIME_ISO)
    res = cuenca_sim.run_headless(
        static_path=static_p,
        live_path=live_p,
        when=when,
        steps=ref["meta"]["steps"],
        render_frames=1,
        size=(320, 180),
        mode=ref["meta"]["sim_mode"],
        render_mode=ref["timing"]["render_mode"],
    )

    d_ref = ref["diagnostics"]
    d_now = res["diagnostics"]
    assert d_now["has_nan"] is False
    assert np.isclose(d_now["max_abs_w_ms"], d_ref["max_abs_w_ms"], rtol=1e-5, atol=1e-6)
    assert np.isclose(
        d_now["divergence"]["mass_l2_kg_m3_s"],
        d_ref["divergence"]["mass_l2_kg_m3_s"],
        rtol=1e-5,
        atol=1e-6,
    )
    for k in ("qv", "qc", "qi", "qr", "total"):
        assert np.isclose(
            d_now["water"][k]["mean_gkg"],
            d_ref["water"][k]["mean_gkg"],
            rtol=1e-5,
            atol=1e-6,
        ), f"Deriva física detectada en water.{k}"
    assert np.isclose(
        d_now["coverage"]["sim_cover_low"],
        d_ref["coverage"]["sim_cover_low"],
        rtol=1e-5,
        atol=1e-6,
    )
