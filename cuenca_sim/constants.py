"""Constantes físicas, termodinámicas, microfísicas, ópticas y de malla compartidas.

Fuente única de verdad (Fase 8.2) consumida por:
- Python (simulador `cuenca_sim`, pipeline `cuenca_data_pipeline.py`, datos sintéticos `synthetic_data.py`)
- Shaders GLSL 430 (`shaders/**/*.glsl`) mediante `build_glsl_defines()`.
"""
from __future__ import annotations

from datetime import timedelta, timezone

# ---------------------------------------------------------------------------
# Ubicación geográfica y zona horaria (Cuenca, Ecuador)
# ---------------------------------------------------------------------------
LAT, LON = -2.9001, -79.0059
TZ_EC = timezone(timedelta(hours=-5))

# ---------------------------------------------------------------------------
# Dominio físico 3D centrado en Cuenca (x=Este, y=Arriba AGL, z=Sur)
# ---------------------------------------------------------------------------
NX, NY, NZ = 96, 40, 96
CNX, CNY, CNZ = NX // 2, NY // 2, NZ // 2
WG_X, WG_Y, WG_Z = 8, 4, 8
LX, LY, LZ = 24_000.0, 6_400.0, 24_000.0
DX, DY, DZ = LX / NX, LY / NY, LZ / NZ

TERRAIN_N = 512
TERRAIN_MESH_N = 256
TERRAIN_SPAN = 40_000.0
REG_SPAN = 240_000.0

# ---------------------------------------------------------------------------
# Paso temporal y solver multigrid de Poisson
# ---------------------------------------------------------------------------
PHYS_HZ = 14.0
DT_SIM = 6.5
# Fase 5.5: aceleración temporal por defecto (14 pasos/s * 6.5 s = 91x tiempo real), configurable en [1, 240]
DEFAULT_TIME_SCALE = PHYS_HZ * DT_SIM
WARMUP_STEPS = 22
MG_PRE_SMOOTH, MG_COARSE_SMOOTH, MG_POST_SMOOTH = 4, 12, 4
# Fase 4.3: parada adaptativa del solver multigrid de Poisson por tolerancia de residuo
# MG_MAX_CYCLES: tope de ciclos V por paso (rango [1, 8]; 2-3 ciclos mantienen presupuesto <1.5 ms en GTX 1050 Ti)
# MG_TOL_REL: tolerancia relativa ||r||_2 / ||b||_2 (adimensional; rango [1e-4, 0.2])
# MG_TOL_ABS: tolerancia absoluta ||r||_2 [kg/(m^3*s)] para estados casi en reposo
MG_MAX_CYCLES = 3
MG_TOL_REL = 0.05
MG_TOL_ABS = 1e-6

# ---------------------------------------------------------------------------
# Constantes termodinámicas fundamentales (SI)
# ---------------------------------------------------------------------------
G_ACCEL = 9.80665   # [m s^-2] aceleración gravitatoria estándar
CP = 1004.0         # [J kg^-1 K^-1] calor específico aire seco a presión constante
RD = 287.05         # [J kg^-1 K^-1] constante específica del aire seco
RV = 461.50         # [J kg^-1 K^-1] constante específica del vapor de agua
LV = 2.501e6        # [J kg^-1] calor latente de vaporización
LF = 3.337e5        # [J kg^-1] calor latente de fusión
LS = LV + LF        # [J kg^-1] calor latente de sublimación
EPS_GAS = RD / RV   # [adim.] razón de masas molares R_d / R_v (~0.62199)

# Constantes unificadas de presión de saturación (Alduchov & Eskridge 1996, J. Appl. Meteor. 35, 601-609)
ES_A_HPA = 6.1094   # [hPa] presión de saturación a 0 °C
ES_B_WATER = 17.625  # [adim.] coeficiente de Magnus sobre agua líquida
ES_C_WATER = 243.04  # [°C] denominador de Magnus sobre agua líquida
ES_B_ICE = 21.875    # [adim.] coeficiente de Magnus sobre hielo
ES_C_ICE = 265.5     # [°C] denominador de Magnus sobre hielo

# ---------------------------------------------------------------------------
# Dinámica, difusión, asimilación y límites de seguridad
# ---------------------------------------------------------------------------
VORT_EPS = 0.008
# Fase 5.2 + 5.6: tiempos de relajación de asimilación (TAU_THETA y TAU_W eliminados por no tener uso)
TAU_WIND = 260.0        # [s] nudging horizontal hacia perfil Open-Meteo (modos asimilación/artístico)
TAU_Q = 300.0           # [s] nudging de humedad total hacia objetivo GOES/patrón (modos asimilación/artístico)
# Fase 2: relajación térmica interior separada de la esponja (s; >3x periodo BV típico ~550 s; rango [600, inf])
TAU_THETA_RELAX = 1800.0
# Fase 4.5: amortiguamiento vertical y viscosidad/difusividad física de subescala
TAU_W_DAMP = 95.0       # [s]
NU_VEL_M2S = 150.0      # [m^2 s^-1] viscosidad turbulenta LES/mesoescala para dx~250 m (rango [50, 300])
KAPPA_TH_M2S = 120.0    # [m^2 s^-1] difusividad escalar (Pr_t = 1.25; estabilidad explícita r ~ 0.14 << 1)
# Límites de seguridad física (Fase 2.5):
THETA_P_CLAMP = 25.0    # [K] excursión adiabática seca máxima en 6.4 km
BUOY_CLAMP = 0.50       # [m s^-2] g * (15 K / 300 K) ~ 0.49 m/s^2
UV_CLAMP = 40.0         # [m s^-1] cota viento horizontal
W_CLAMP = 15.0          # [m s^-1] cota velocidad vertical
NUDGE_AMP = 0.14

# ---------------------------------------------------------------------------
# Microfísica de nubes (Kessler / hielo heterogéneo)
# ---------------------------------------------------------------------------
Q_AUTO, K_AUTO = 0.48e-3, 1.3e-3  # [kg/kg], [s^-1] umbral y tasa de autoconversión tipo Kessler
K_FREEZE = 0.004                  # [s^-1] tasa de congelación heterogénea (-4 a -34 °C)
K_DEP = 0.092                     # [s^-1] tasa de deposición/sublimación de hielo (-ln(1-0.45)/6.5 s)
K_MELT = 0.025                    # [K^-1 s^-1] tasa de fusión de hielo sobre 0.5 °C
K_ACC_C, K_ACC_I = 1.8, 1.4       # [(kg/kg)^-1 s^-1] tasas de acreción líquido y hielo por lluvia
K_EVAP_R = 0.00058                # [(kg/kg)^0.5 s^-1] coeficiente de evaporación de lluvia tipo Kessler
RAIN_FALL_MS, ICE_FALL_MS = 5.0, 0.55  # [m s^-1] velocidades terminales de precipitación
SURF_HEAT = 1.05e-3               # [K s^-1] tasa base de calentamiento sensible superficial
CLOUD_VISIBLE = 0.08e-3           # [kg/kg] umbral de condensado visible

# ---------------------------------------------------------------------------
# Óptica de nubes y parámetros de renderizado (Fase 7.2)
# ---------------------------------------------------------------------------
MAX_STEPS, LIGHT_STEPS = 128, 6
STEP_M, COARSE_MULT, FAR_M = 80.0, 3.0, 44_000.0
FOV_Y = 66.0
Z_NEAR, Z_FAR = 12.0, 95_000.0

# Límite de óptica geométrica de Mie: sigma_ext = (3 * rho_air * q) / (2 * rho_w * r_eff)
# con rho_air ~ 0.9 kg/m^3 (cota ~3.5 km ASL en Cuenca), rho_w = 1000 kg/m^3, r_eff = 8.5 um (rango 6-14 um).
R_EFF_LIQ = 8.5e-6                                              # [m] radio efectivo gotas nube
EXT_LIQ_PHYS = (3.0 * 0.9 * 1e-3) / (2.0 * 1000.0 * R_EFF_LIQ)  # [m^-1/(g/kg)] ~0.1588 extinción física Mie
EXT_ICE_PHYS = EXT_LIQ_PHYS * 0.46                              # [m^-1/(g/kg)] ~0.0731 hielo (r_eff ~18-25 um)
# Factor estético 0.27: compensa la dispersión múltiple simplificada (dual-lobe) y celdas gruesas de 250 m
# en modo estético para evitar bloques ópticamente opacos (rango empírico 0.20-0.40).
EXT_LIQ_AESTHETIC_SCALE = 0.27
EXT_LIQ = EXT_LIQ_AESTHETIC_SCALE * EXT_LIQ_PHYS                # [m^-1/(g/kg)] ~0.0429 modo estético
EXT_ICE = EXT_LIQ * 0.46                                        # [m^-1/(g/kg)] ~0.0197 modo estético
EXT_RAIN = 0.0028                                               # [m^-1/(g/kg)] lluvia (gotas ~0.5-1 mm)
# Piso mínimo estético del esculpido Perlin-Worley (0.34 g/kg líquido, 0.24 g/kg hielo):
# usado SOLO en modo estético (uRenderMode == 0); desactivado en modo físico (uRenderMode == 1).
SCULPT_QL_FLOOR_GKG = 0.34
SCULPT_QI_FLOOR_GKG = 0.24

SUN_INTENSITY, MOON_INTENSITY = 21.5, 0.36
NOISE_N, NOISE_TILE_M, PATTERN_N = 64, 1350.0, 128
HUD_W, HUD_H = 486, 276

# Versión del esquema .npz compartido con cuenca_data_pipeline.py
SCHEMA_VER = 3


def build_glsl_defines(overrides: dict | None = None) -> dict[str, object]:
    """Construye el diccionario de macros `#define` para GLSL desde esta única fuente."""
    defs: dict[str, object] = {
        "NX": NX, "NY": NY, "NZ": NZ, "CNX": CNX, "CNY": CNY, "CNZ": CNZ,
        "WG_X": WG_X, "WG_Y": WG_Y, "WG_Z": WG_Z,
        "LX": f"{LX:.1f}", "LY": f"{LY:.1f}", "LZ": f"{LZ:.1f}",
        "DX": f"{DX:.4f}", "DY": f"{DY:.4f}", "DZ": f"{DZ:.4f}",
        "TERRAIN_SPAN": f"{TERRAIN_SPAN:.1f}", "REG_SPAN": f"{REG_SPAN:.1f}", "DT_SIM": f"{DT_SIM:.4f}",
        "G_ACCEL": f"{G_ACCEL:.5f}", "CP": f"{CP:.2f}", "RD": f"{RD:.3f}", "RV": f"{RV:.3f}",
        "LV": f"{LV:.1f}", "LF": f"{LF:.1f}", "LS": f"{LS:.1f}", "EPS_GAS": f"{EPS_GAS:.6f}",
        "ES_A_HPA": f"{ES_A_HPA:.4f}",
        "ES_B_WATER": f"{ES_B_WATER:.3f}", "ES_C_WATER": f"{ES_C_WATER:.2f}",
        "ES_B_ICE": f"{ES_B_ICE:.3f}", "ES_C_ICE": f"{ES_C_ICE:.1f}",
        "VORT_EPS": f"{VORT_EPS:.5f}", "TAU_WIND": f"{TAU_WIND:.2f}", "TAU_Q": f"{TAU_Q:.2f}",
        "THETA_P_CLAMP": f"{THETA_P_CLAMP:.2f}", "BUOY_CLAMP": f"{BUOY_CLAMP:.3f}",
        "UV_CLAMP": f"{UV_CLAMP:.2f}", "W_CLAMP": f"{W_CLAMP:.2f}",
        "NUDGE_AMP": f"{NUDGE_AMP:.4f}",
        "Q_AUTO": f"{Q_AUTO:.7f}", "K_AUTO": f"{K_AUTO:.6f}",
        "K_FREEZE": f"{K_FREEZE:.6f}", "K_DEP": f"{K_DEP:.6f}", "K_MELT": f"{K_MELT:.6f}",
        "K_ACC_C": f"{K_ACC_C:.4f}", "K_ACC_I": f"{K_ACC_I:.4f}", "K_EVAP_R": f"{K_EVAP_R:.7f}",
        "RAIN_FALL": f"{RAIN_FALL_MS:.3f}", "ICE_FALL": f"{ICE_FALL_MS:.3f}", "SURF_HEAT": f"{SURF_HEAT:.6f}",
        "CLOUD_VIS": f"{CLOUD_VISIBLE:.7f}",
        "EXT_LIQ": f"{EXT_LIQ:.6f}", "EXT_ICE": f"{EXT_ICE:.6f}", "EXT_RAIN": f"{EXT_RAIN:.6f}",
        "EXT_LIQ_PHYS": f"{EXT_LIQ_PHYS:.6f}", "EXT_ICE_PHYS": f"{EXT_ICE_PHYS:.6f}",
        "SCULPT_QL_FLOOR_GKG": f"{SCULPT_QL_FLOOR_GKG:.2f}",
        "SCULPT_QI_FLOOR_GKG": f"{SCULPT_QI_FLOOR_GKG:.2f}",
        "SUN_I": f"{SUN_INTENSITY:.2f}", "NOISE_TILE": f"{NOISE_TILE_M:.1f}",
        "STEP_M": f"{STEP_M:.2f}", "COARSE": f"{COARSE_MULT:.2f}", "FAR_M": f"{FAR_M:.1f}",
        "MAX_STEPS": MAX_STEPS, "LIGHT_STEPS": LIGHT_STEPS, "HUD_W": HUD_W, "HUD_H": HUD_H,
    }
    if overrides:
        defs.update(overrides)
    return defs


GLSL_DEFINES = build_glsl_defines()
