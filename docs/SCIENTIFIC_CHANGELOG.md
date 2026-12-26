# Registro Científico de Refactorización (Fases 0–9)

Resumen técnico de los cambios verificados sobre el commit base `f4ab968` en la rama `refactor-fase0`, con todas las ecuaciones, constantes documentadas, pruebas de regresión y limitaciones conocidas.

## Resumen por Fase

| Fase | Objetivo principal | Commits | Pruebas (`pytest`) |
| :--- | :--- | :--- | :--- |
| **0** | Modo headless reproducible, datos sintéticos deterministas `.npz` y línea base | `2404375`, `e4ac19e`, `0927039` | `tests/test_fase0_baseline.py` (3/3) |
| **1** | Corrección crítica de `sstep(a, b, x)` y `smoothstep` invertidos en GLSL/NumPy | `53ec11e`, `234ac8b` | `tests/test_fase1_sstep.py` (3/3) |
| **2** | Termodinámica: término $-w\,\partial\theta_0/\partial z$, $q_{v0}$ sin recorte, relajación `1800 s`, telemetría de clamps | `7dc9bb2`, `28a754e` | `tests/test_fase2_thermo.py` (5/5) |
| **3** | Microfísica: 7 funciones documentadas invariantes en `dt`, precipitación superficial 2D, paredes sólidas Neumann | `23e7e04`, `a6e619b`, `9c6e6fa` | `tests/test_fase3_microphysics.py` (5/5) |
| **4** | Dinámica: proyección anelástica $\nabla\cdot(\rho_0\mathbf{u})=0$, Rhie–Chow, MG adaptativo, terreno sin flujo normal, viscosidad física y estudio de convergencia | `14d84c9`, `e998043`, `5a99c2d`, `5f14115` | `tests/test_fase4_dynamics.py` (4/4) |
| **5** | Forzamiento: modos `free`/`assimilation`/`artistic`, condensación autónoma en capas saturadas, `AtmosTimeSeries`, escala `91×` configurable | `3b7eea2`, `da10c81`, `ef6c339` | `tests/test_fase5_forcing.py` (4/4) |
| **6** | Pipeline: cota mínima `domain_min_asl`, viento a 80 m, Alduchov–Eskridge unificado, etiquetas NWP, reintentos/DQF/desfase GOES, escritura atómica v3, paralaje y barbas HS | `6cdbd0f`, `be29d44`, `c5d0624` | `tests/test_fase6_pipeline.py` (5/5) |
| **7** | Render/HUD: borde sin espejo fuera de 24 km, modos ópticos `aesthetic`/`physical`, ecuación lidar elástica, perfilado 6 pasadas, reproyección adaptativa y PBO asíncrono | `ef2b383`, `8f72e6e`, `3a69c3c` | `tests/test_fase7_render_hud.py` (4/4) |
| **8** | Arquitectura: paquete `cuenca_sim/`, 24 archivos `shaders/**/*.glsl`, fuente única de constantes, advertencias en `set_uniforms`, errores tipados, `release()`, CI y dependencias fijadas | `564db45`, `af2c769`, `6b5529d` | `tests/test_fase8_architecture.py` (7/7) |
| **9** | Validación: guardia anti-fuga forzado/evaluación, catálogo de fuentes independientes de Cuenca + licencias, parser METAR `SECU` y batería multi-régimen (5 regímenes) | `e8c0f05`, `69911b1` | `tests/test_fase9_validation.py` (4/4) |

## Constantes Físicas y Ópticas Clave (`cuenca_sim/constants.py`)

| Constante | Valor | Unidades | Justificación / Rango |
| :--- | :--- | :--- | :--- |
| `G_ACCEL`, `CP`, `RD`, `RV` | `9.80665`, `1004.0`, `287.05`, `461.50` | SI | Aire seco y vapor estándar |
| `LV`, `LF`, `LS` | `2.501e6`, `3.337e5`, `2.8347e6` | J kg⁻¹ | Calores latentes de cambio de fase |
| `ES_A_HPA`, `ES_B_WATER`, `ES_C_WATER` | `6.1094`, `17.625`, `243.04` | hPa, –, °C | Alduchov & Eskridge (1996) unificado CPU/GPU/pipeline |
| `TAU_THETA_RELAX` | `1800.0` | s | >3× periodo Brunt–Väisälä típico (~550 s); rango `[600, ∞)` |
| `NU_VEL_M2S`, `KAPPA_TH_M2S` | `150.0`, `120.0` | m² s⁻¹ | Sub-malla LES/mesoescala para `dx ~ 250 m` (`Pr_t = 1.25`) |
| `EXT_LIQ_PHYS`, `EXT_ICE_PHYS` | `0.1588`, `0.0731` | m⁻¹/(g/kg) | Límite óptico de Mie ($\rho_{\text{air}}\approx 0.9$, $r_{\text{eff}}=8.5\,\mu\text{m}$) |
| `EXT_LIQ_AESTHETIC_SCALE` | `0.27` | – | Compensación empírica en modo `aesthetic` (rango `0.20–0.40`) |
| `SCULPT_QL_FLOOR_GKG`, `SCULPT_QI_FLOOR_GKG` | `0.34`, `0.24` | g/kg | Piso de esculpido Perlin–Worley solo en modo `aesthetic` |

## Limitaciones Conocidas y Trabajo Futuro
1. **Radiación infrarroja nocturna:** el solver en modo `free` no incluye enfriamiento radiativo de onda larga en el tope de nubes, por lo que capas estratiformes nocturnas tienden a adelgazarse más rápido que lo observado (`baseline/fase9_validation_report.json`).
2. **Conservación de masa en advección:** MacCormack semi-Lagrangiano acotado introduce un error residual de masa cuantificado en `tests/test_fase3_microphysics.py`; una advección conservativa en volumen finito (FVM) sería el siguiente paso natural.
3. **Hardware y red en pruebas:** la suite completa (44/44 `pytest`) se verificó offline sobre Mesa `llvmpipe` OpenGL 4.5. Queda pendiente ejecutar en la GPU objetivo (GTX 1050 Ti) el perfilado final a `1280×720` y correr `cuenca_sim/validation.py` con series históricas reales de `SECU` (IEM/AviationWeather) y `NASA GPM IMERG` con acceso a internet.
