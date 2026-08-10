"""
Analisis Fase 4 - Heterocedasticidad del modelo de potencia: replica el
pipeline de COGENERACION_MODELADO.py (modos FORECAST y EXPLICATIVO) para
identificar cual configuracion se acerca a los valores reportados en la
tesis (R2=0.9597, n_test=3493), confirma Breusch-Pagan, y aplica conformal
prediction ponderado localmente para producir intervalos con cobertura
empirica valida pese a la heterocedasticidad.
"""
import sys
import json
import pickle
import logging
from pathlib import Path
from argparse import Namespace

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tools import add_constant
import lightgbm as lgb
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import COGENERACION_MODELADO as cg  # noqa: E402

EXCEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "COGENERACION.xlsx"

log = logging.getLogger("HET")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler(sys.stdout))

args = Namespace(
    hoja="TREND 700",
    index_col="DATO",
    target="POTENCIA_TOTAL",
    features=["FLUJO_VAPOR_TGM", "FLUJO_VAPOR_TRIVENI",
              "FLUJO_EXTRACCION_TRIVENI", "FLUJO_CONDENSACION",
              "FLUJO_CONDENSADO_FABRICA", "CORRIENTE_MOLINO",
              "VELOCIDAD_MOLINO", "FLUJO_AGUA_IMBIBICION",
              "FLUJO_VAPOR_CALDERA", "FLUJO_JUGO_CLARIFICADO"],
    lags=7,
    potencia_min=3000.0,
    vapor_min=20.0,
    volatilidad_umbral=300.0,
    volatilidad_ventana=20,
    arranque_min=30,
)

reports = []
print("Cargando datos...")
df = cg.load_and_prepare(EXCEL_PATH, args.hoja, args.target, args.features, args.index_col, log)
df = cg.clean_data(df, args.target, args.features, log, reports)

print("Detectando regimenes...")
regime, rolling_std, vapor_col = cg.detect_regimes(df, args.target, args.features, args, log)
df["REGIMEN"] = regime

op_mask = regime == "OPERACION"
df_op = df[op_mask][[args.target] + args.features].copy().reset_index(drop=True)
print(f"Observaciones OPERACION: {len(df_op)}")

results = {}
for mode_name, include_ar in [("FORECAST", True), ("EXPLICATIVO", False)]:
    data, all_feats, ar_names = cg.build_features(
        df_op, args.target, args.features, args.lags, cg.EXTRA_LAGS,
        include_ar=include_ar, log=log)
    mono = cg.build_monotonic(all_feats, ar_names, True, log)

    X = data[all_feats].values
    y = data[args.target].values
    y_strata = pd.qcut(y, 10, labels=False, duplicates="drop")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y_strata)
    split = len(X_tr)

    mono_str = ",".join(str(c) for c in mono) if mono and any(c != 0 for c in mono) else None
    model = lgb.LGBMRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                               random_state=42, verbose=-1, monotone_constraints=mono_str)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    resid = y_te - y_pred
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot
    dw = durbin_watson(resid)

    Xc = add_constant(X_te)
    bp_stat, bp_p, _, _ = het_breuschpagan(resid, Xc)

    print(f"\n[{mode_name}] n_feats={len(all_feats)} n_test={len(y_te)}")
    print(f"  RMSE={rmse:.2f}  R2={r2:.4f}  DW={dw:.4f}")
    print(f"  Breusch-Pagan LM={bp_stat:.2f}  p={bp_p:.4e}")

    results[mode_name] = dict(model=model, X_tr=X_tr, X_te=X_te, y_tr=y_tr, y_te=y_te,
                               y_pred=y_pred, resid=resid, all_feats=all_feats,
                               rmse=rmse, r2=r2, dw=dw, bp_stat=bp_stat, bp_p=bp_p,
                               split=split)

print("\n" + "=" * 70)
print("Comparacion con valores reportados en CAPITULO3.tex:")
print("  Reportado: R2=0.9597 RMSE=160.1kW DW=1.993 BP_p=1.85e-6 n_test=3493")
print("=" * 70)
for name, r in results.items():
    print(f"  {name:<12} R2={r['r2']:.4f}  RMSE={r['rmse']:.1f}  DW={r['dw']:.3f}  "
          f"BP_p={r['bp_p']:.3e}  n_test={len(r['y_te'])}")

# Elegir la config mas cercana al R2 reportado para el analisis de conformal prediction
best = min(results, key=lambda k: abs(results[k]["r2"] - 0.9597))
print(f"\nConfiguracion mas cercana al reporte original: {best}")

# ============================================================================
# CONFORMAL PREDICTION PONDERADO LOCALMENTE (normalized split conformal)
# Aborda la heterocedasticidad construyendo intervalos cuyo ancho se adapta
# a la varianza local estimada, en vez de un ancho constante.
# ============================================================================
print("\n" + "=" * 70)
print(f"CONFORMAL PREDICTION PONDERADO — configuracion {best}")
print("=" * 70)

r = results[best]
X_tr_full, y_tr_full = r["X_tr"], r["y_tr"]
X_te, y_te = r["X_te"], r["y_te"]

# Sub-split del training: fit (75%) + calibracion (25%), ambos aleatorios
X_fit, X_cal, y_fit, y_cal = train_test_split(
    X_tr_full, y_tr_full, test_size=0.25, random_state=42, shuffle=True)

mono_str_best = None  # ya fue aplicado en el mejor modelo re-entrenado abajo
model_fit = lgb.LGBMRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                               random_state=42, verbose=-1)
model_fit.fit(X_fit, y_fit)

# Modelo auxiliar de escala: predice el residuo absoluto (varianza local)
resid_fit_cal = np.abs(y_cal - model_fit.predict(X_cal))
scale_model = lgb.LGBMRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                                 random_state=42, verbose=-1)
# Escala estimada con CV interna simple: usar la mitad de calibracion para
# entrenar el modelo de escala y la otra mitad para los scores de conformal,
# evitando que el mismo punto se use para estimar su propia escala.
X_cal_a, X_cal_b, y_cal_a, y_cal_b = train_test_split(
    X_cal, y_cal, test_size=0.5, random_state=42, shuffle=True)
resid_cal_a = np.abs(y_cal_a - model_fit.predict(X_cal_a))
scale_model.fit(X_cal_a, np.log1p(resid_cal_a))  # log1p: escala > 0, mas estable

def predict_scale(X):
    return np.expm1(np.maximum(scale_model.predict(X), 0))

scale_cal_b = np.clip(predict_scale(X_cal_b), 1e-3, None)
resid_cal_b = np.abs(y_cal_b - model_fit.predict(X_cal_b))
conformity_scores = resid_cal_b / scale_cal_b

alpha = 0.10  # IC 90%, mismo alpha usado en fig_intervalos del pipeline original
n_cal = len(conformity_scores)
q_level = min(1.0, np.ceil((n_cal + 1) * (1 - alpha)) / n_cal)
q_hat = np.quantile(conformity_scores, q_level)

scale_te = np.clip(predict_scale(X_te), 1e-3, None)
y_pred_te = model_fit.predict(X_te)
width_adaptive = q_hat * scale_te
lo_adapt, hi_adapt = y_pred_te - width_adaptive, y_pred_te + width_adaptive
coverage_adapt = float(np.mean((y_te >= lo_adapt) & (y_te <= hi_adapt)))
mean_width_adapt = float(np.mean(2 * width_adaptive))

# Baseline: conformal split NO ponderado (ancho constante), para comparar
resid_cal_b_const = resid_cal_b  # mismos residuos, sin normalizar por escala
q_const = np.quantile(resid_cal_b_const, q_level)
lo_const, hi_const = y_pred_te - q_const, y_pred_te + q_const
coverage_const = float(np.mean((y_te >= lo_const) & (y_te <= hi_const)))
mean_width_const = float(2 * q_const)

print(f"\nCalibracion: n_cal_scale={len(X_cal_a)}  n_cal_conformal={len(X_cal_b)}  n_test={len(X_te)}")
print(f"Nivel objetivo (1-alpha) = {1-alpha:.0%}")
print(f"\n[Conformal PONDERADO (adapta ancho a varianza local)]")
print(f"  Cobertura empirica: {coverage_adapt:.4f}")
print(f"  Ancho medio del intervalo: {mean_width_adapt:.1f} kW")
print(f"  Ancho min/max: {2*width_adaptive.min():.1f} / {2*width_adaptive.max():.1f} kW")

print(f"\n[Conformal CONSTANTE (baseline, ancho fijo, no ponderado)]")
print(f"  Cobertura empirica: {coverage_const:.4f}")
print(f"  Ancho del intervalo (fijo): {mean_width_const:.1f} kW")

# Correlacion entre |residuo real| y escala predicha en test (valida que el
# modelo de escala efectivamente capta la heterocedasticidad)
resid_te_abs = np.abs(y_te - y_pred_te)
corr_scale = float(np.corrcoef(resid_te_abs, scale_te)[0, 1])
print(f"\nCorrelacion |residuo_test| vs escala_predicha: r={corr_scale:.3f}")
print("(r alto y positivo confirma que el modelo de escala capta donde el error es mayor)")

conformal_summary = dict(
    best_config=best, alpha=alpha, n_cal_scale=len(X_cal_a), n_cal_conformal=len(X_cal_b),
    n_test=len(X_te), coverage_adaptive=coverage_adapt, mean_width_adaptive=mean_width_adapt,
    width_min=float(2*width_adaptive.min()), width_max=float(2*width_adaptive.max()),
    coverage_constant=coverage_const, width_constant=mean_width_const,
    corr_resid_vs_scale=corr_scale,
)

outdir = Path("output"); outdir.mkdir(exist_ok=True)
with open(outdir / "conformal_summary.json", "w") as f:
    json.dump(conformal_summary, f, indent=2)
print(f"\nGuardado: {outdir / 'conformal_summary.json'}")

with open(outdir / "het_results.pkl", "wb") as f:
    pickle.dump({k: {kk: vv for kk, vv in v.items() if kk != "model"} for k, v in results.items()}, f)
print(f"Guardado: {outdir / 'het_results.pkl'}")
