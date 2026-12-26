#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pruebas unitarias de la Fase 1: umbrales de temperatura invertidos en sstep,
casos degenerados a == b, smoothstep_np y llamadas GLSL smoothstep(e0 >= e1).
"""
from __future__ import annotations

import re

import numpy as np
import pytest

import Sim_Nubes as sim

TEMPS_C = np.array([0.0, -4.0, -14.0, -24.0, -34.0, -40.0], dtype=np.float32)


def _eval_glsl_temp_functions(temps_c: np.ndarray) -> np.ndarray:
    """Evalúa en GPU/OpenGL 4.3 las expresiones exactas de CS_COMMON/CS_INIT/CS_THERMO_FORCES."""
    ctx = sim.create_headless_context()
    try:
        src = sim.prep_glsl(
            sim.CS_COMMON
            + """
            layout(std430, binding = 0) readonly buffer InTemps { float temps[]; };
            layout(std430, binding = 1) writeonly buffer OutVals { vec4 outv[]; };
            uniform int uCount;
            void main() {
                int i = int(gl_GlobalInvocationID.x);
                if (i >= uCount) return;
                float tc = temps[i];
                float iceF = sstep(-4.0, -24.0, tc);
                float frz  = sstep(-4.0, -34.0, tc);
                float act  = clamp(0.18 + 0.82 * sstep(-6.0, -25.0, tc), 0.0, 1.0);
                float eq   = sstep(-10.0, -10.0, tc);
                outv[i] = vec4(iceF, frz, act, eq);
            }
            """
        )
        cs = ctx.compute_shader(src)
        buf_in = ctx.buffer(temps_c.astype(np.float32).tobytes())
        buf_out = ctx.buffer(reserve=len(temps_c) * 16)
        buf_in.bind_to_storage_buffer(0)
        buf_out.bind_to_storage_buffer(1)
        sim.set_uniforms(cs, {"uCount": len(temps_c)})
        cs.run((len(temps_c) + sim.WG_X - 1) // sim.WG_X, 1, 1)
        ctx.memory_barrier()
        ctx.finish()
        return np.frombuffer(buf_out.read(), dtype=np.float32).reshape(len(temps_c), 4)
    finally:
        ctx.release()


def test_glsl_sstep_temperature_thresholds_and_monotonicity() -> None:
    res = _eval_glsl_temp_functions(TEMPS_C)
    ice_f = res[:, 0]
    frz = res[:, 1]
    act = res[:, 2]
    eq = res[:, 3]

    assert np.all(np.isfinite(res))

    # Puntos exactos solicitados en Fase 1: 0, -4, -14, -24, -34, -40 °C
    assert ice_f[0] == pytest.approx(0.0, abs=1e-6)  # 0 °C
    assert ice_f[1] == pytest.approx(0.0, abs=1e-6)  # -4 °C
    assert ice_f[2] == pytest.approx(0.5, abs=1e-6)  # -14 °C (punto medio)
    assert ice_f[3] == pytest.approx(1.0, abs=1e-6)  # -24 °C
    assert ice_f[4] == pytest.approx(1.0, abs=1e-6)  # -34 °C
    assert ice_f[5] == pytest.approx(1.0, abs=1e-6)  # -40 °C

    # Congelación sstep(-4, -34, tc)
    assert frz[0] == pytest.approx(0.0, abs=1e-6)
    assert frz[1] == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < frz[2] < frz[3] < 1.0
    assert frz[4] == pytest.approx(1.0, abs=1e-6)
    assert frz[5] == pytest.approx(1.0, abs=1e-6)

    # Activación de deposición 0.18 + 0.82 * sstep(-6, -25, tc)
    assert act[0] == pytest.approx(0.18, abs=1e-6)
    assert act[1] == pytest.approx(0.18, abs=1e-6)
    assert 0.18 < act[2] < act[3] < 1.0
    assert act[4] == pytest.approx(1.0, abs=1e-6)
    assert act[5] == pytest.approx(1.0, abs=1e-6)

    # Las tres funciones deben ser monótonas crecientes al enfriar (índice creciente)
    assert np.all(np.diff(ice_f) >= -1e-7)
    assert np.all(np.diff(frz) >= -1e-7)
    assert np.all(np.diff(act) >= -1e-7)

    # Caso degenerado a == b (escalón en -10 °C: 1 si tc >= -10, 0 si tc < -10)
    assert eq[0] == pytest.approx(1.0, abs=1e-6)  # 0 >= -10
    assert eq[1] == pytest.approx(1.0, abs=1e-6)  # -4 >= -10
    assert eq[2] == pytest.approx(0.0, abs=1e-6)  # -14 < -10
    assert eq[3] == pytest.approx(0.0, abs=1e-6)


def test_smoothstep_np_both_directions_and_equal_edges() -> None:
    assert float(sim.smoothstep_np(0.0, 10.0, 5.0)) == pytest.approx(0.5)
    assert float(sim.smoothstep_np(10.0, 0.0, 10.0)) == pytest.approx(0.0)
    assert float(sim.smoothstep_np(10.0, 0.0, 5.0)) == pytest.approx(0.5)
    assert float(sim.smoothstep_np(10.0, 0.0, 0.0)) == pytest.approx(1.0)
    # Caso a == b sin división por cero
    assert float(sim.smoothstep_np(5.0, 5.0, 4.9)) == pytest.approx(0.0)
    assert float(sim.smoothstep_np(5.0, 5.0, 5.0)) == pytest.approx(1.0)
    arr = sim.smoothstep_np(5.0, 5.0, np.array([4.0, 5.0, 6.0]))
    assert np.allclose(arr, [0.0, 1.0, 1.0])


def test_no_inverted_numeric_glsl_smoothstep() -> None:
    """Verifica que ningún shader GLSL llame a smoothstep(e0, e1, x) con literales e0 >= e1."""
    shader_vars = [
        name for name in dir(sim)
        if name.startswith("CS_") or name.endswith(("_VERT", "_FRAG"))
    ]
    pat = re.compile(r"\bsmoothstep\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,")
    bad: list[tuple[str, float, float]] = []
    for name in shader_vars:
        val = getattr(sim, name)
        if not isinstance(val, str):
            continue
        for m in pat.finditer(val):
            e0, e1 = float(m.group(1)), float(m.group(2))
            if e0 >= e1:
                bad.append((name, e0, e1))
    assert not bad, f"Llamadas GLSL smoothstep con edge0 >= edge1 encontradas: {bad}"
