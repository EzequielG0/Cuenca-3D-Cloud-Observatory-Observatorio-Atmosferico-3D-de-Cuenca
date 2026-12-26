// =============================================================================
// Microfísica bulk documentada (Fase 3.1): todas las razones de mezcla en [kg/kg],
// temperatura potencial th_p, th0 en [K], presión pHpa en [hPa], paso dt en [s].
// =============================================================================

// 1. Condensación / evaporación de agua nubosa por ajuste de saturación (Clausius-Clapeyron).
//    Conserva qv + qc y la entalpía húmeda cp * Exner * th_p + LV * qv.
void microCondensation(inout float th_p, inout float qv, inout float qc,
                       float th0, float exner, float pHpa) {
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float qsw = qsatWater(tempK, pHpa);
    float denom = 1.0 + (LV * LV * qsw) / (CP * RV * tempK * tempK);
    float dqw = clamp((qv - qsw) / denom, -qc, qv);
    qv = max(qv - dqw, 0.0);
    qc = max(qc + dqw, 0.0);
    th_p += (LV / (CP * exner)) * dqw;
}

// 2. Congelación homogénea (T < -38 °C) y heterogénea (-38 <= T < -2 °C).
//    Tasa heterogénea: d(qc)/dt = -K_FREEZE * sstep(-4, -34, Tc) * qc [kg/kg/s].
//    Conserva qc + qi y cp * Exner * th_p - LF * qi.
void microFreezing(inout float th_p, inout float qc, inout float qi,
                   float th0, float exner, float dt) {
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float tc = tempK - 273.15;
    if (tc < -38.0 && qc > 0.0) {
        float dF = qc;
        qc = 0.0;
        qi += dF;
        th_p += (LF / (CP * exner)) * dF;
    } else if (tc < -2.0 && qc > 1e-6) {
        float rate = K_FREEZE * sstep(-4.0, -34.0, tc);
        float dF = qc * (1.0 - exp(-rate * dt));
        qc = max(qc - dF, 0.0);
        qi += dF;
        th_p += (LF / (CP * exner)) * dF;
    }
}

// 3. Deposición / sublimación de vapor sobre hielo (Bergeron-Findeisen, T < -2 °C).
//    Integración exponencial en dt con tasa K_DEP [s^-1] modulada por activación térmica.
//    Conserva qv + qi y cp * Exner * th_p + LV * qv - LF * qi.
void microDeposition(inout float th_p, inout float qv, inout float qi,
                     float th0, float exner, float pHpa, float dt) {
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float tc = tempK - 273.15;
    if (tc >= -2.0) return;
    float qsi = qsatIce(tempK, pHpa);
    if (qi > 1e-6 || qv > qsi * 1.04) {
        float act = clamp(0.18 + 0.82 * sstep(-6.0, -25.0, tc), 0.0, 1.0);
        float depFrac = 1.0 - exp(-K_DEP * act * dt);
        float denom = 1.0 + (LS * LS * qsi) / (CP * RV * tempK * tempK);
        float dqi = clamp(((qv - qsi) / denom) * depFrac, -qi, qv);
        qv = max(qv - dqi, 0.0);
        qi = max(qi + dqi, 0.0);
        th_p += (LS / (CP * exner)) * dqi;
    }
}

// 4. Fusión de hielo nuboso por encima de 0.5 °C (65% a qc, 35% a qr).
//    Tasa: d(qi)/dt = -K_MELT * (Tc - 0.5) * qi [kg/kg/s].
//    Conserva qc + qi + qr y cp * Exner * th_p - LF * qi.
void microMelting(inout float th_p, inout float qc, inout float qi, inout float qr,
                  float th0, float exner, float dt) {
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float tc = tempK - 273.15;
    if (tc > 0.5 && qi > 0.0) {
        float melt = qi * (1.0 - exp(-K_MELT * (tc - 0.5) * dt));
        qi = max(qi - melt, 0.0);
        qc += 0.65 * melt;
        qr += 0.35 * melt;
        th_p -= (LF / (CP * exner)) * melt;
    }
}

// 5. Autoconversión tipo Kessler (condensado qc + 0.75*qi sobre umbral Q_AUTO -> qr).
//    Conserva masa total qc + qi + qr.
void microAutoconversion(inout float qc, inout float qi, inout float qr,
                         float precipBoost, float dt) {
    float qAutoEff = Q_AUTO * mix(1.0, 0.52, clamp(precipBoost, 0.0, 1.0));
    float qTot = qc + 0.75 * qi;
    float autoC = max(qTot - qAutoEff, 0.0) * (1.0 - exp(-K_AUTO * (1.0 + 1.9 * precipBoost) * dt));
    float fLiq = (qTot > 1e-7) ? (qc / qTot) : 1.0;
    float dAC = min(qc, autoC * fLiq);
    float dAI = min(qi, autoC * (1.0 - fLiq));
    qc = max(qc - dAC, 0.0);
    qi = max(qi - dAI, 0.0);
    qr += dAC + dAI;
}

// 6. Acreción de agua nubosa y hielo por precipitación descendente (integración exponencial en dt).
//    Conserva masa total qc + qi + qr.
void microAccretion(inout float qc, inout float qi, inout float qr, float dt) {
    if (qr <= 0.0) return;
    float accC = qc * (1.0 - exp(-K_ACC_C * qr * dt));
    float accI = qi * (1.0 - exp(-K_ACC_I * qr * dt));
    qc = max(qc - accC, 0.0);
    qi = max(qi - accI, 0.0);
    qr += accC + accI;
}

// 7. Evaporación de lluvia en aire subsaturado (tasa Kessler limitada por saturación de bulbo húmedo).
//    Conserva qv + qr y cp * Exner * th_p + LV * qv.
void microRainEvaporation(inout float th_p, inout float qv, inout float qr,
                          float th0, float exner, float pHpa, float dt) {
    if (qr <= 1e-6) return;
    float tempK = clamp((th0 + th_p) * exner, 190.0, 330.0);
    float qsw = qsatWater(tempK, pHpa);
    if (qv < qsw) {
        float denom = 1.0 + (LV * LV * qsw) / (CP * RV * tempK * tempK);
        float maxEvap = (qsw - qv) / denom;
        float rateEvap = K_EVAP_R * sqrt(qr) * (1.0 - qv / max(qsw, 1e-6)) * dt;
        float evap = min(qr, min(maxEvap, max(rateEvap, 0.0)));
        qr = max(qr - evap, 0.0);
        qv += evap;
        th_p -= (LV / (CP * exner)) * evap;
    }
}
