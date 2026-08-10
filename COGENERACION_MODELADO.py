"""
cogen_regimes_v4.py — v3 + Block bootstrap + Permutation importance + SHAP
================================================================================
Mejoras respecto a v3 (Q1 hardening):

  1. BLOCK BOOTSTRAP para intervalos de predicción
     Los residuos están autocorrelacionados (Ljung-Box rechaza independencia
     a lag 5/10/20). El IC empírico naïve subestima la incertidumbre por
     ignorar esta estructura. El moving block bootstrap (Künsch 1989; Politis
     & Romano 1994) preserva la autocorrelación al sub-muestrear bloques
     consecutivos de residuos. Se reporta IC naïve Y block bootstrap en
     paralelo para comparación.

  2. PERMUTATION IMPORTANCE (Breiman 2001)
     La importancia nativa (Gini/MSE de RF/XGB/LightGBM) está sesgada a
     variables con alta cardinalidad. Permutation importance mide la caída
     real de R² al permutar cada feature, con barras de error sobre n
     repeticiones — más defendible ante revisor Q1. Reemplaza la importancia
     nativa en la Fig R10 (modelo EXPLICATIVO).

  3. SHAP (Lundberg & Lee 2017) — Nueva Fig R12
     SHAP values descomponen la predicción de forma aditiva por feature,
     capturan interacciones y son físicamente interpretables. Para tree
     models el TreeExplainer es exacto y rápido. Se reporta:
       • Bar chart de mean |SHAP| (importancia global)
       • Scatter SHAP vs feature_value para top-3 features (dirección
         de efecto — pendiente positiva: "subir variable → más POTENCIA")

Uso:
  python cogen_regimes_v4.py COGENERACION.xlsx --no_monotonic
  python cogen_regimes_v4.py COGENERACION.xlsx --no_monotonic --block_len 100
  python cogen_regimes_v4.py COGENERACION.xlsx --no_monotonic --n_boot 1000
"""

import sys, argparse, logging, textwrap
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from scipy import stats
from scipy.stats import shapiro, probplot
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
import xgboost as xgb
import lightgbm as lgb

import warnings
warnings.filterwarnings("ignore")

# SHAP es opcional — el script sigue funcionando si no está instalado
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

OUTPUT = Path("output")
DPI    = 300

REGIME_COLORS = {"PARADA": "#888780", "ARRANQUE": "#E8A838", "OPERACION": "#2166AC"}
MODEL_COLORS = {"Random Forest": "#FDAE61", "XGBoost": "#D7191C", "LightGBM": "#762A83"}
PALETTE = {"target": "#D7191C", "accent": "#2166AC", "neutral": "#888780",
           "good": "#1B7837", "warn": "#E8A838", "bad": "#762A83"}

EXTRA_LAGS = {
    "FLUJO_CONDENSADO_FABRICA": [1],
    "FLUJO_JUGO_CLARIFICADO":   [5],
    "FLUJO_CONDENSACION":       [10],
    "FLUJO_VAPOR_TRIVENI":      [30],
    "FLUJO_EXTRACCION_TRIVENI": [30],
}
MONOTONIC = {"FLUJO_VAPOR_TGM": +1, "FLUJO_VAPOR_CALDERA": +1}

# ==============================================================================
def setup_logging(ts):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT / f"log_{ts}.log"
    fmt = "%(asctime)s  %(levelname)-8s  %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logger = logging.getLogger("cogen_regimes_v4")
    logger.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stdout); ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(fmt, datefmt)); logger.addHandler(ch)
    fh = logging.FileHandler(log_path, encoding="utf-8"); fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(fmt, datefmt)); logger.addHandler(fh)
    logger.info(f"Log guardado en: {log_path}")
    if not SHAP_AVAILABLE:
        logger.warning("SHAP no instalado — Fig R12 se omitirá. "
                       "Instalar con: pip install shap")
    return logger

def set_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
        "lines.linewidth": 1.0, "figure.dpi": DPI,
        "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
    })

def save_fig(fig, name, log):
    p = OUTPUT / f"fig_{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight"); plt.close(fig)
    log.info(f"  Figura guardada: {p.name}")

# ==============================================================================
def load_and_prepare(path, sheet, target, features, index_col, log):
    log.info(f"Cargando: {path}  hoja='{sheet}'")
    df = pd.read_excel(path, sheet_name=sheet)
    log.info(f"  Dimensiones brutas: {df.shape[0]} × {df.shape[1]}")
    missing = [c for c in [target] + features if c not in df.columns]
    if missing: raise ValueError(f"Columnas no encontradas: {missing}")
    cols = ([index_col] if index_col and index_col in df.columns else []) \
           + [target] + features
    sub = df[cols].copy()
    if index_col and index_col in sub.columns:
        sub = sub.sort_values(index_col).reset_index(drop=True)
        sub = sub.drop(columns=[index_col])
    log.info(f"  Observaciones tras filtrado: {len(sub)}")
    return sub.reset_index(drop=True)

def clean_data(df, target, features, log, reports):
    log.info("=" * 70); log.info("LIMPIEZA DE DATOS"); log.info("=" * 70)
    n_total = 0
    for c in features + [target]:
        if any(k in c.upper() for k in ["FLUJO", "CORRIENTE", "POTENCIA"]):
            mask_neg = df[c] < 0
            n_neg = mask_neg.sum()
            if n_neg > 0:
                min_val = df.loc[mask_neg, c].min()
                df.loc[mask_neg, c] = 0
                n_total += n_neg
                log.info(f"  {c:<32} {n_neg:>5} negativos (min={min_val:.3f}) → 0")
                reports.append(f"Limpieza {c}: {n_neg} negativos clipeados")
    if n_total == 0:
        log.info("  Sin valores negativos en flujos/potencia")
    else:
        reports.append(f"Total clipeados: {n_total}")
    return df

# ==============================================================================
def detect_regimes(df, target, features, args, log):
    log.info("=" * 70); log.info("DETECCIÓN DE REGÍMENES"); log.info("=" * 70)
    log.info(f"  potencia_min={args.potencia_min} kW  vapor_min={args.vapor_min}")
    log.info(f"  NOTA: CORRIENTE_MOLINO NO se usa (la cogeneración puede "
             f"operar con molino detenido)")
    n = len(df)
    regime = pd.Series(["OPERACION"] * n, index=df.index)
    pot = df[target].copy()
    parada_pot = pot.isna() | (pot < args.potencia_min)
    log.info(f"  Por POTENCIA < {args.potencia_min} o NaN: {parada_pot.sum()} obs")
    vapor_col = next((f for f in features if "FLUJO_VAPOR_TGM" in f.upper()), None)
    if vapor_col:
        parada_vap = df[vapor_col].isna() | (df[vapor_col] < args.vapor_min)
        log.info(f"  Por {vapor_col} < {args.vapor_min}: {parada_vap.sum()} obs")
    else:
        parada_vap = pd.Series([False] * n, index=df.index)
    parada_mask = parada_pot | parada_vap
    regime[parada_mask] = "PARADA"
    log.info(f"  PARADA total: {parada_mask.sum()} obs "
             f"({parada_mask.sum()/n*100:.1f}%)")
    in_parada = parada_mask.values
    arranque_ext = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if in_parada[i]:
            j = i
            while j < n and in_parada[j]: j += 1
            end = min(j + args.arranque_min, n)
            arranque_ext[j:end] = True
            i = j
        else: i += 1
    pot_filled = pot.ffill().bfill()
    rolling_std = pot_filled.rolling(args.volatilidad_ventana,
                                      min_periods=args.volatilidad_ventana//2).std()
    arranque_mask = (arranque_ext &
                     (rolling_std > args.volatilidad_umbral).values &
                     ~parada_mask.values)
    regime[arranque_mask] = "ARRANQUE"
    counts = regime.value_counts()
    for reg in ["PARADA", "ARRANQUE", "OPERACION"]:
        n_reg = counts.get(reg, 0); pct = n_reg/n*100; h = n_reg/60
        log.info(f"  {reg:<12} {n_reg:>6} obs  ({pct:5.1f}%)  ~ {h:.1f} h")
    return regime, rolling_std, vapor_col

# ==============================================================================
def fig_segmentacion(df, target, regime, rolling_std, vapor_col, log):
    panels = [target] + ([vapor_col] if vapor_col else []) + ["__VOL__"]
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.8 * n), sharex=True)
    if n == 1: axes = [axes]
    for ax_idx, col in enumerate(panels):
        ax = axes[ax_idx]
        if col == "__VOL__":
            ax.plot(df.index, rolling_std, color=PALETTE["accent"], lw=0.5, alpha=0.85)
            ax.axhline(0, color="black", lw=0.5)
            ax.set_ylabel("Std rolling\nPOTENCIA", fontsize=7.5)
            ax.set_title("Volatilidad local POTENCIA", fontsize=9)
        else:
            ax.plot(df.index, df[col].values,
                    color=PALETTE["target"] if col == target else PALETTE["accent"],
                    lw=0.4, alpha=0.85)
            ax.set_ylabel(col.replace("_", "\n"), fontsize=7.5)
            if col == target:
                ax.set_title(f"Serie {target} con regímenes", fontsize=9)
        y_min, y_max = ax.get_ylim()
        for reg, color in REGIME_COLORS.items():
            mask = (regime == reg).values
            ax.fill_between(df.index, y_min, y_max, where=mask, color=color, alpha=0.15)
        ax.set_ylim(y_min, y_max)
    axes[-1].set_xlabel("Observación (min)")
    patches = [mpatches.Patch(color=c, alpha=0.5, label=r)
               for r, c in REGIME_COLORS.items()]
    axes[0].legend(handles=patches, fontsize=7, loc="upper right", ncol=3)
    fig.suptitle("Fig R01 — Segmentación PARADA/ARRANQUE/OPERACION", y=1.005)
    fig.tight_layout()
    save_fig(fig, "R01_segmentacion_serie", log)

def fig_distribucion(df, target, features, regime, log):
    all_vars = [target] + features[:5]
    n = len(all_vars); ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = axes.flatten()
    for ax, col in zip(axes, all_vars):
        for reg in ["PARADA", "ARRANQUE", "OPERACION"]:
            data = df.loc[regime == reg, col].dropna()
            if len(data) < 10: continue
            ax.hist(data, bins=40, color=REGIME_COLORS[reg], alpha=0.55,
                    density=True, label=f"{reg} (n={len(data):,})",
                    edgecolor="white", linewidth=0.3)
        ax.set_title(col.replace("_", "\n"), fontsize=8.5)
        ax.set_xlabel("Valor"); ax.set_ylabel("Densidad"); ax.legend(fontsize=6.5)
    for j in range(n, len(axes)): axes[j].set_visible(False)
    fig.suptitle("Fig R02 — Distribuciones por régimen", y=1.005)
    fig.tight_layout()
    save_fig(fig, "R02_distribucion_por_regimen", log)

def fig_estadisticas(df, target, regime, log, reports):
    log.info("=" * 70); log.info(f"ESTADÍSTICAS {target} POR RÉGIMEN")
    log.info("=" * 70)
    rows = []
    for reg in ["PARADA", "ARRANQUE", "OPERACION"]:
        sub = df.loc[regime == reg, target].dropna()
        if len(sub) < 5: continue
        rows.append({"Régimen": reg, "Media": sub.mean(), "Std": sub.std(),
                     "Max": sub.max()})
        log.info(f"  {reg:<12} N={len(sub):>6}  media={sub.mean():>9.2f}  "
                 f"std={sub.std():>8.2f}  max={sub.max():>8.2f}")
        reports.append(f"Régimen {reg}: N={len(sub)} media={sub.mean():.2f}")
    sdf = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    regs = sdf["Régimen"].tolist()
    cols = [REGIME_COLORS[r] for r in regs]
    for ax, key, ylabel, title in [
        (axes[0], "Media", f"Media {target}", f"Media {target}"),
        (axes[1], "Std",   f"Std {target}",   "Variabilidad"),
    ]:
        vals = sdf[key].tolist()
        bars = ax.bar(regs, vals, color=cols, alpha=0.8, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + max(vals)*0.01,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(title)
    ax = axes[2]
    data_by_reg = [df.loc[regime == r, target].dropna().values
                   for r in ["PARADA", "ARRANQUE", "OPERACION"]]
    bx = ax.boxplot(data_by_reg, patch_artist=True,
                    medianprops=dict(color="black", lw=1.5))
    for patch, reg in zip(bx["boxes"], ["PARADA", "ARRANQUE", "OPERACION"]):
        patch.set_facecolor(REGIME_COLORS[reg]); patch.set_alpha(0.7)
    ax.set_xticklabels(["PARADA", "ARRANQUE", "OPERACION"], fontsize=8)
    ax.set_ylabel(f"{target}")
    ax.set_title(f"Distribución {target}")
    fig.suptitle("Fig R03 — Estadística por régimen", y=1.01)
    fig.tight_layout()
    save_fig(fig, "R03_estadisticas_por_regimen", log)

# ==============================================================================
def build_features(df_clean, target, features, n_lags_ar, extra_lags,
                   include_ar, log):
    data = df_clean[[target] + features].copy()
    ar_names = []; feat_lag_names = []
    if include_ar:
        for lag in range(1, n_lags_ar + 1):
            name = f"{target}_lag{lag}"
            data[name] = data[target].shift(lag)
            ar_names.append(name)
    for var, lags in extra_lags.items():
        if var in features:
            for lag in lags:
                name = f"{var}_lag{lag}"
                data[name] = data[var].shift(lag)
                feat_lag_names.append(name)
    data = data.dropna().reset_index(drop=True)
    all_feats = features + ar_names + feat_lag_names
    mode = "FORECAST (con AR)" if include_ar else "EXPLANATORY (sin AR)"
    log.info(f"  [{mode}] Features: {len(all_feats)} "
             f"({len(features)} exóg + {len(ar_names)} AR + "
             f"{len(feat_lag_names)} lag_feat)")
    return data, all_feats, ar_names

def build_monotonic(all_feats, ar_names, use_monotonic, log):
    if not use_monotonic:
        log.info("  Monotonic constraints: OFF")
        return [0] * len(all_feats)
    cons = []
    for f in all_feats:
        if f in MONOTONIC: cons.append(MONOTONIC[f])
        elif f in ar_names: cons.append(+1)
        else:
            base = f.rsplit("_lag", 1)[0] if "_lag" in f else f
            cons.append(MONOTONIC.get(base, 0))
    n_c = sum(1 for c in cons if c != 0)
    log.info(f"  Monotonic constraints: {n_c}/{len(all_feats)}")
    return cons

def train_models(data, all_feats, target, label, mono, log, reports):
    X = data[all_feats].values; y = data[target].values
    split = int(len(X) * 0.8)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]
    log.info(f"  [{label}] Train: {split}  Test: {len(y_te)}")
    mono_str = None; mono_tup = None
    if mono is not None and any(c != 0 for c in mono):
        mono_str = ",".join(str(c) for c in mono)
        mono_tup = tuple(mono)
    models_def = [
        ("Random Forest", RandomForestRegressor(
            n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)),
        ("XGBoost", xgb.XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            random_state=42, verbosity=0, monotone_constraints=mono_tup)),
        ("LightGBM", lgb.LGBMRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            random_state=42, verbose=-1, monotone_constraints=mono_str)),
    ]
    results = {}
    tscv = TimeSeriesSplit(n_splits=5)
    for name, model in models_def:
        cv_rmse = []
        for tr_idx, te_idx in tscv.split(X):
            model.fit(X[tr_idx], y[tr_idx])
            cv_rmse.append(np.sqrt(mean_squared_error(
                y[te_idx], model.predict(X[te_idx]))))
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te); y_pred_tr = model.predict(X_tr)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        r2 = r2_score(y_te, y_pred)
        rmse_tr = np.sqrt(mean_squared_error(y_tr, y_pred_tr))
        dw_val = durbin_watson(y_te - y_pred)
        cv_mean, cv_std = np.mean(cv_rmse), np.std(cv_rmse)
        ratio = rmse/rmse_tr if rmse_tr > 0 else np.nan
        fi = model.feature_importances_ if hasattr(model, "feature_importances_") else None
        if fi is not None:
            fi = fi/fi.sum() if fi.sum() > 0 else fi
        results[name] = dict(rmse=rmse, r2=r2, dw=dw_val,
                             cv_mean=cv_mean, cv_std=cv_std,
                             y_pred=y_pred, y_te=y_te, split=split,
                             feature_importance=fi, feature_names=all_feats,
                             model=model, X_test=X_te)   # NUEVO: model + X_test
        ovf = "[!]OVF" if ratio > 3 else "OK"
        dw_ok = "[OK]" if 1.5 < dw_val < 2.5 else "[!]"
        log.info(f"  [{label}] {name:<14} RMSE={rmse:>9.3f}  R²={r2:.4f}  "
                 f"DW={dw_val:.4f}{dw_ok}  CV={cv_mean:>9.3f}±{cv_std:.3f}  {ovf}")
        reports.append(f"{label} {name}: RMSE={rmse:.2f} R²={r2:.4f} DW={dw_val:.4f}")
    return results

# ==============================================================================
# BLOCK BOOTSTRAP — MEJORA 1
# ==============================================================================
def block_bootstrap_pi(y_pred, residuals, alpha, block_len, n_boot, rng, log):
    """
    Moving block bootstrap para intervalos de predicción que preservan
    autocorrelación. Referencias: Künsch (1989), Politis & Romano (1994).

    Algoritmo:
      Para cada iteración b en 1..n_boot:
        1. Muestrear con reemplazo bloques contiguos de longitud block_len
           desde la serie de residuos
        2. Concatenarlos hasta cubrir n_test puntos
        3. Calcular cuantiles alpha/2 y 1-alpha/2 de la muestra bootstrap
      Reportar mediana de cuantiles a través de iteraciones (estimador robusto)
      y desviación estándar (SE del cuantile).

    Retorna (lo_bound, hi_bound, q_lo_med, q_hi_med, se_lo, se_hi).
    """
    n_test = len(y_pred)
    n_res = len(residuals)
    n_blocks_possible = n_res - block_len + 1
    if n_blocks_possible <= 0:
        log.warning(f"  block_len={block_len} > n_res={n_res} — usando naïve")
        q_lo = np.percentile(residuals, alpha/2 * 100)
        q_hi = np.percentile(residuals, (1-alpha/2) * 100)
        return y_pred + q_lo, y_pred + q_hi, q_lo, q_hi, np.nan, np.nan

    n_blocks_needed = (n_test + block_len - 1) // block_len
    lo_q_iters = np.zeros(n_boot)
    hi_q_iters = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_blocks_possible, size=n_blocks_needed)
        sample = np.concatenate([residuals[i:i+block_len] for i in idx])[:n_test]
        lo_q_iters[b] = np.percentile(sample, alpha/2 * 100)
        hi_q_iters[b] = np.percentile(sample, (1 - alpha/2) * 100)
    q_lo_med = np.median(lo_q_iters); q_hi_med = np.median(hi_q_iters)
    se_lo = np.std(lo_q_iters); se_hi = np.std(hi_q_iters)
    return y_pred + q_lo_med, y_pred + q_hi_med, q_lo_med, q_hi_med, se_lo, se_hi

# ==============================================================================
# RESTO DE FIGURAS (sin cambios respecto a v3, salvo R10 con permutation y R11/R12 nuevas)
# ==============================================================================
def fig_forecast(results, target, log):
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    split = results["Random Forest"]["split"]
    y_te = results["Random Forest"]["y_te"]
    x_te = np.arange(split, split + len(y_te))
    for ax, name in zip(axes, ["Random Forest", "XGBoost", "LightGBM"]):
        r = results[name]
        ax.plot(x_te, y_te, color="black", lw=0.5, alpha=0.65, label="Real")
        ax.plot(x_te, r["y_pred"], color=MODEL_COLORS[name], lw=0.8, ls="--",
                alpha=0.85, label=name)
        ax.set_ylabel(f"{target}")
        dwf = "[OK]" if 1.5 < r["dw"] < 2.5 else "[!]"
        ax.set_title(f"{name} — RMSE={r['rmse']:.2f}  R²={r['r2']:.4f}  "
                     f"DW={r['dw']:.4f}{dwf}", fontsize=8.5)
        ax.legend(fontsize=7, loc="upper right")
    axes[-1].set_xlabel("Obs. (OPERACION test)")
    fig.suptitle(f"Fig R04 — Modelo FORECAST (con AR) en OPERACION", y=1.005)
    fig.tight_layout()
    save_fig(fig, "R04_modelo_forecast_resultados", log)

def fig_comparacion_bl(results_bl, results_op, log, reports):
    log.info("=" * 70); log.info("COMPARACIÓN BASELINE vs OPERACION (FORECAST)")
    log.info("=" * 70)
    nombres = ["Random Forest", "XGBoost", "LightGBM"]
    for name in nombres:
        dwf, dwo = results_bl[name]["dw"], results_op[name]["dw"]
        rf, ro = results_bl[name]["rmse"], results_op[name]["rmse"]
        log.info(f"  {name:<14} DW: {dwf:.4f}→{dwo:.4f}  RMSE: {rf:.2f}→{ro:.2f}")
        reports.append(f"BL→OP {name}: DW {dwf:.4f}→{dwo:.4f}")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(len(nombres)); w = 0.35
    for ax, key, ylabel, title in [
        (axes[0], "dw", "Durbin-Watson", "DW"),
        (axes[1], "rmse", "RMSE", "RMSE"),
        (axes[2], "r2", "R²", "R²"),
    ]:
        vf = [results_bl[n][key] for n in nombres]
        vo = [results_op[n][key] for n in nombres]
        ax.bar(x-w/2, vf, w, color=PALETTE["neutral"], alpha=0.75,
               label="Baseline", edgecolor="white")
        ax.bar(x+w/2, vo, w,
               color=[MODEL_COLORS[n] for n in nombres], alpha=0.85,
               label="OPERACION", edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels(nombres, rotation=12, fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(fontsize=7)
        for xi, v in zip(x-w/2, vf):
            ax.text(xi, v+max(vf)*0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
        for xi, v in zip(x+w/2, vo):
            ax.text(xi, v+max(vo)*0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[0].axhline(2.0, color=PALETTE["good"], lw=1.0, ls="--", alpha=0.7)
    axes[0].axhline(1.5, color=PALETTE["warn"], lw=1.0, ls="--", alpha=0.7)
    axes[2].set_ylim(0, 1.05)
    fig.suptitle("Fig R05 — Impacto segmentación", y=1.01)
    fig.tight_layout()
    save_fig(fig, "R05_comparacion_baseline_vs_operacion", log)

def fig_rmse_window(results, log, reports):
    window = 200
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    split = results["Random Forest"]["split"]
    x_te = np.arange(split, split + len(results["Random Forest"]["y_te"]))
    ax = axes[0]
    for name in ["Random Forest", "XGBoost", "LightGBM"]:
        r = results[name]
        err2 = (r["y_te"] - r["y_pred"]) ** 2
        roll = pd.Series(err2).rolling(window, min_periods=window//2).apply(
            lambda x: np.sqrt(np.mean(x)), raw=True).values
        ax.plot(x_te, roll, color=MODEL_COLORS[name], lw=0.9,
                label=f"{name} (RMSE={r['rmse']:.2f})")
        bw = np.nanmin(roll); ww = np.nanmax(roll)
        ratio = ww/bw if bw > 0 else np.nan
        log.info(f"  {name:<14} RMSE vent: ratio={ratio:.2f}x")
        reports.append(f"RMSE vent {name}: ratio={ratio:.2f}x")
    ax.set_ylabel(f"RMSE rolling")
    ax.legend(fontsize=7); ax.set_title("RMSE deslizante FORECAST")
    ax2 = axes[1]
    for name in ["Random Forest", "XGBoost", "LightGBM"]:
        r = results[name]
        cum_mae = np.cumsum(np.abs(r["y_te"] - r["y_pred"])) / (np.arange(len(r["y_te"]))+1)
        ax2.plot(x_te, cum_mae, color=MODEL_COLORS[name], lw=0.9, label=name)
    ax2.set_ylabel("|Error| acum. medio"); ax2.set_xlabel("Obs. test")
    ax2.legend(fontsize=7); ax2.set_title("Convergencia MAE")
    fig.suptitle("Fig R06 — Estabilidad temporal", y=1.01)
    fig.tight_layout()
    save_fig(fig, "R06_rmse_deslizante_forecast", log)

def fig_setpoints(df, target, features, regime, alta_pct, log, reports):
    log.info("=" * 70); log.info("SETPOINTS PARA ALTA POTENCIA EN OPERACION")
    log.info("=" * 70)
    op_mask = regime == "OPERACION"
    df_op = df[op_mask].dropna(subset=[target] + features)
    q_hi = df_op[target].quantile(alta_pct / 100)
    q_lo = df_op[target].quantile((100 - alta_pct) / 100)
    hi = df_op[df_op[target] >= q_hi]
    lo = df_op[df_op[target] <= q_lo]
    lbl_hi = f"P{alta_pct:.0f}+"; lbl_lo = f"P{100-alta_pct:.0f}-"
    log.info(f"  n_alta={len(hi)} n_baja={len(lo)} ΔPOT={hi[target].mean()-lo[target].mean():.1f}")
    reports.append(f"Setpoints ΔPOT={hi[target].mean()-lo[target].mean():.1f}")
    rows = []
    log.info(f"  {'Variable':<32} {'media_alta':>11} {'media_baja':>11} "
             f"{'Δ':>10} {'Δ%':>8}")
    for c in features:
        m_hi = hi[c].mean(); m_lo = lo[c].mean()
        delta = m_hi - m_lo
        delta_pct = (delta/m_lo*100) if m_lo != 0 else np.nan
        log.info(f"  {c:<32} {m_hi:>11.3f} {m_lo:>11.3f} {delta:>+10.3f} "
                 f"{delta_pct:>+7.2f}%")
        rows.append({"variable": c, "media_alta": m_hi, "media_baja": m_lo,
                     "delta": delta, "delta_pct": delta_pct})
        reports.append(f"Setpoint {c}: Δ%={delta_pct:+.2f}")
    sdf = pd.DataFrame(rows)
    sdf["abs"] = sdf["delta_pct"].abs()
    sdf = sdf.sort_values("abs", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, 0.5*len(features))))
    y = np.arange(len(sdf)); w = 0.4
    ax = axes[0]
    ax.barh(y-w/2, sdf["media_alta"], w, color=PALETTE["good"], alpha=0.85,
            label=f"{lbl_hi} (n={len(hi)})")
    ax.barh(y+w/2, sdf["media_baja"], w, color=PALETTE["neutral"], alpha=0.85,
            label=f"{lbl_lo} (n={len(lo)})")
    ax.set_yticks(y); ax.set_yticklabels(sdf["variable"], fontsize=8)
    ax.set_xlabel("Media variable")
    ax.set_title(f"Condiciones alta vs baja {target}"); ax.legend(fontsize=7)
    ax2 = axes[1]
    colors = [PALETTE["good"] if v > 0 else PALETTE["target"] for v in sdf["delta_pct"]]
    bars = ax2.barh(y, sdf["delta_pct"], color=colors, alpha=0.85)
    ax2.set_yticks(y); ax2.set_yticklabels(sdf["variable"], fontsize=8)
    ax2.axvline(0, color="black", lw=0.7)
    ax2.set_xlabel(f"Δ% en {lbl_hi} vs {lbl_lo}")
    ax2.set_title("Verde: subir → más POT  |  Rojo: bajar → más POT\n"
                  "[!] Asociación != causalidad")
    for bar, v in zip(bars, sdf["delta_pct"]):
        ax2.text(v + (0.4 if v >= 0 else -0.4),
                 bar.get_y() + bar.get_height()/2, f"{v:+.1f}%",
                 va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
    fig.suptitle(f"Fig R07 — Setpoints empíricos para maximizar {target}", y=1.01)
    fig.tight_layout()
    save_fig(fig, "R07_setpoints_para_alta_potencia", log)

def fig_residuos(results, target, log, reports):
    best = min(results, key=lambda n: results[n]["rmse"])
    r = results[best]
    res = r["y_te"] - r["y_pred"]; y_pred = r["y_pred"]
    dw = r["dw"]
    lb = acorr_ljungbox(res, lags=[5, 10, 20], return_df=True)
    n_sw = min(5000, len(res))
    try: _, sw_p = shapiro(res[:n_sw])
    except: sw_p = np.nan
    bias = res.mean()
    log.info("=" * 70); log.info(f"DIAGNÓSTICO RESIDUOS — {best} FORECAST")
    log.info("=" * 70)
    log.info(f"  Bias={bias:.4f}  DW={dw:.4f}  SW_p={sw_p:.4f}")
    log.info(f"  LB lag5={lb['lb_pvalue'].iloc[0]:.4f} "
             f"lag10={lb['lb_pvalue'].iloc[1]:.4f} "
             f"lag20={lb['lb_pvalue'].iloc[2]:.4f}")
    reports.append(f"Residuos {best}: DW={dw:.4f} bias={bias:.4f} SW={sw_p:.4f}")
    fig = plt.figure(figsize=(13, 9))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(res, color=PALETTE["accent"], lw=0.5, alpha=0.7)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.axhline(2*res.std(), color=PALETTE["warn"], lw=0.8, ls="--", label="±2sigma")
    ax1.axhline(-2*res.std(), color=PALETTE["warn"], lw=0.8, ls="--")
    ax1.set_title(f"Residuos {best} | OPERACION FC (DW={dw:.4f})")
    ax1.set_xlabel("Obs. test"); ax1.set_ylabel(f"Residuo {target}")
    ax1.legend(fontsize=7)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.hist(res, bins=50, color=PALETTE["accent"], alpha=0.75,
             edgecolor="white", density=True)
    xn = np.linspace(res.min(), res.max(), 200)
    ax2.plot(xn, stats.norm.pdf(xn, res.mean(), res.std()), "k-", lw=0.9)
    ax2.set_title(f"Histograma (SW p={sw_p:.4f})")
    ax2.set_xlabel("Residuo"); ax2.set_ylabel("Densidad")
    ax3 = fig.add_subplot(gs[1, 1])
    (osm, osr), (slope, intercept, _) = probplot(res, dist="norm")
    ax3.scatter(osm, osr, s=1, color=PALETTE["accent"], alpha=0.4, rasterized=True)
    ax3.plot(osm, slope*np.array(osm)+intercept, "k-", lw=0.9)
    ax3.set_title("QQ-plot")
    ax4 = fig.add_subplot(gs[1, 2])
    n_lags = min(40, len(res)//5)
    acf_v = acf(res, nlags=n_lags)
    ci = 1.96/np.sqrt(len(res))
    ax4.bar(range(len(acf_v)), acf_v, color=PALETTE["accent"], alpha=0.75, width=0.6)
    ax4.axhline(ci, color="gray", ls="--", lw=0.7)
    ax4.axhline(-ci, color="gray", ls="--", lw=0.7)
    ax4.set_xlabel("Lag"); ax4.set_ylabel("ACF"); ax4.set_title("ACF residuos")
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.scatter(y_pred, res, s=1, alpha=0.2, color=PALETTE["accent"], rasterized=True)
    ax5.axhline(0, color="black", lw=0.8)
    ax5.set_xlabel(f"{target} predicho"); ax5.set_ylabel("Residuo")
    ax5.set_title("Residuos vs Predichos")
    ax6 = fig.add_subplot(gs[2, 1])
    cum_err = np.cumsum(np.abs(res))/(np.arange(len(res))+1)
    ax6.plot(cum_err, color=PALETTE["target"], lw=0.8)
    ax6.set_xlabel("Obs. test"); ax6.set_ylabel("|Error| acum.")
    ax6.set_title("MAE acumulado")
    ax7 = fig.add_subplot(gs[2, 2])
    abs_err = np.abs(res)
    ax7.hist(abs_err, bins=50, color=PALETTE["warn"], alpha=0.75,
             edgecolor="white", cumulative=True, density=True)
    p50 = np.median(abs_err); p90 = np.percentile(abs_err, 90)
    ax7.axvline(p50, color=PALETTE["target"], lw=1.0, ls="--", label=f"P50={p50:.1f}")
    ax7.axvline(p90, color=PALETTE["accent"], lw=1.0, ls="--", label=f"P90={p90:.1f}")
    ax7.set_xlabel("|Error|"); ax7.set_ylabel("F(x)"); ax7.legend(fontsize=7)
    ax7.set_title("CDF |error|")
    fig.suptitle(f"Fig R08 — Diagnóstico residuos {best} | FORECAST",
                 y=1.005, fontsize=11)
    save_fig(fig, "R08_diagnostico_residuos_forecast", log)
    return best

def fig_importancia(results, log, reports, fig_name="R09", suffix="forecast"):
    best = min(results, key=lambda n: results[n]["rmse"])
    r = results[best]
    if r["feature_importance"] is None: return
    fi = pd.DataFrame({"feature": r["feature_names"],
                       "importance": r["feature_importance"]*100}
                      ).sort_values("importance")
    log.info(f"  IMPORTANCIA NATIVA — {best} ({suffix.upper()})")
    for _, row in fi.iloc[::-1].head(15).iterrows():
        log.info(f"    {row['feature']:<40} {row['importance']:>6.2f}%")
    reports.append(f"Top {suffix}: {fi.iloc[-1]['feature']} "
                   f"({fi.iloc[-1]['importance']:.2f}%)")
    fig, ax = plt.subplots(figsize=(10, max(5, 0.3*len(fi))))
    colors = []
    for f in fi["feature"]:
        if "_lag" in f and "POTENCIA" in f: colors.append(PALETTE["target"])
        elif "_lag" in f: colors.append(PALETTE["warn"])
        else: colors.append(PALETTE["accent"])
    ax.barh(range(len(fi)), fi["importance"], color=colors, alpha=0.85)
    ax.set_yticks(range(len(fi)))
    ax.set_yticklabels(fi["feature"], fontsize=7.5)
    ax.set_xlabel("Importancia nativa (%)")
    ax.set_title(f"Fig {fig_name} — Importancia features {suffix.upper()} ({best})\n"
                 "Rojo: lag AR target | Naranja: lag feature | Azul: contemporánea")
    for i, v in enumerate(fi["importance"]):
        ax.text(v + 0.2, i, f"{v:.2f}%", va="center", fontsize=7)
    fig.tight_layout()
    save_fig(fig, f"{fig_name}_importancia_{suffix}", log)

# ==============================================================================
# FIG R10 — MODELO EXPLICATIVO con PERMUTATION IMPORTANCE (Mejora 2a)
# ==============================================================================
def fig_explicativo(results_fc, results_ex, target, log, reports, n_repeats=10):
    log.info("=" * 70); log.info("MODELO EXPLICATIVO — sin lags AR del target")
    log.info("=" * 70)
    nombres = ["Random Forest", "XGBoost", "LightGBM"]
    for name in nombres:
        rfc, rex = results_fc[name]["r2"], results_ex[name]["r2"]
        rmsefc, rmseex = results_fc[name]["rmse"], results_ex[name]["rmse"]
        log.info(f"  {name:<14} R²: {rfc:.4f}→{rex:.4f}  RMSE: {rmsefc:.1f}→{rmseex:.1f}")
        reports.append(f"FC→EX {name}: R² {rfc:.4f}→{rex:.4f}")

    best_ex = min(results_ex, key=lambda n: results_ex[n]["rmse"])
    r = results_ex[best_ex]

    # PERMUTATION IMPORTANCE (Mejora 2a)
    log.info(f"  Calculando PERMUTATION IMPORTANCE ({best_ex}, n_repeats={n_repeats})...")
    perm = permutation_importance(
        r["model"], r["X_test"], r["y_te"],
        n_repeats=n_repeats, random_state=42, n_jobs=-1, scoring="r2")
    imp_df = pd.DataFrame({
        "feature": r["feature_names"],
        "imp_mean": perm.importances_mean,
        "imp_std":  perm.importances_std,
    }).sort_values("imp_mean", ascending=True)
    log.info(f"  PERMUTATION IMPORTANCE — top features (caída en R² al permutar):")
    for _, row in imp_df.iloc[::-1].head(10).iterrows():
        log.info(f"    {row['feature']:<32} ΔR² = {row['imp_mean']:>+.4f} "
                 f"± {row['imp_std']:.4f}")
        reports.append(f"Perm {row['feature']}: ΔR²={row['imp_mean']:+.4f}"
                       f"±{row['imp_std']:.4f}")

    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30)

    # Panel 1: real vs predicho
    ax1 = fig.add_subplot(gs[0, :])
    split = r["split"]; x_te = np.arange(split, split + len(r["y_te"]))
    ax1.plot(x_te, r["y_te"], color="black", lw=0.5, alpha=0.65, label="Real")
    ax1.plot(x_te, r["y_pred"], color=MODEL_COLORS[best_ex], lw=0.8, ls="--",
             alpha=0.85, label=best_ex)
    ax1.set_ylabel(f"{target}"); ax1.set_xlabel("Obs. test")
    ax1.set_title(f"EXPLICATIVO (sin lags AR) — {best_ex}: "
                  f"RMSE={r['rmse']:.2f}  R²={r['r2']:.4f}  DW={r['dw']:.4f}",
                  fontsize=9)
    ax1.legend(fontsize=7)

    # Panel 2: R² FORECAST vs EXPLICATIVO por modelo
    ax2 = fig.add_subplot(gs[1, 0])
    x = np.arange(len(nombres)); w = 0.35
    r2_fc = [results_fc[n]["r2"] for n in nombres]
    r2_ex = [results_ex[n]["r2"] for n in nombres]
    ax2.bar(x-w/2, r2_fc, w, color=PALETTE["accent"], alpha=0.85,
            label="FORECAST (con AR)", edgecolor="white")
    ax2.bar(x+w/2, r2_ex, w, color=PALETTE["warn"], alpha=0.85,
            label="EXPLICATIVO (sin AR)", edgecolor="white")
    ax2.set_xticks(x); ax2.set_xticklabels(nombres, rotation=12, fontsize=8)
    ax2.set_ylabel("R²")
    ax2.set_title("Gap R² = aporte de inercia (lags AR)")
    ax2.legend(fontsize=8); ax2.set_ylim(0, 1.05)
    for xi, v in zip(x-w/2, r2_fc):
        ax2.text(xi, v+0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    for xi, v in zip(x+w/2, r2_ex):
        ax2.text(xi, v+0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    # Panel 3: PERMUTATION IMPORTANCE con error bars
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.barh(range(len(imp_df)), imp_df["imp_mean"],
             xerr=imp_df["imp_std"],
             color=PALETTE["good"], alpha=0.85, error_kw=dict(lw=0.8, capsize=2))
    ax3.set_yticks(range(len(imp_df)))
    ax3.set_yticklabels(imp_df["feature"], fontsize=7.5)
    ax3.set_xlabel("Caída en R² al permutar (mean ± std)")
    ax3.set_title(f"Permutation importance — {best_ex}\n"
                  f"(n_repeats={n_repeats}, n_jobs=-1)")
    ax3.axvline(0, color="black", lw=0.7)
    for i, (mean, std) in enumerate(zip(imp_df["imp_mean"], imp_df["imp_std"])):
        ax3.text(mean + (std if std > 0 else 0) + 0.001, i,
                 f"{mean:+.3f}", va="center", fontsize=6.5)

    fig.suptitle("Fig R10 — Modelo EXPLICATIVO con permutation importance\n"
                 "(Breiman 2001) — drivers exógenos reales con incertidumbre",
                 y=1.005, fontsize=11)
    save_fig(fig, "R10_modelo_explicativo", log)
    return best_ex, imp_df

# ==============================================================================
# FIG R11 — IC EMPÍRICOS naïve vs BLOCK BOOTSTRAP (Mejora 1)
# ==============================================================================
def fig_intervalos(results, target, log, reports,
                   alpha=0.10, block_len=50, n_boot=500):
    best = min(results, key=lambda n: results[n]["rmse"])
    r = results[best]
    res = r["y_te"] - r["y_pred"]
    y_pred = r["y_pred"]; y_te = r["y_te"]; split = r["split"]

    # IC NAÏVE (asume iid)
    lo_q_naive = np.percentile(res, alpha/2 * 100)
    hi_q_naive = np.percentile(res, (1-alpha/2) * 100)
    pi_lo_naive = y_pred + lo_q_naive
    pi_hi_naive = y_pred + hi_q_naive
    cov_naive = np.mean((y_te >= pi_lo_naive) & (y_te <= pi_hi_naive)) * 100
    width_naive = (pi_hi_naive - pi_lo_naive).mean()

    # IC BLOCK BOOTSTRAP (preserva autocorrelación)
    log.info("=" * 70); log.info(f"IC PREDICTIVOS — naïve vs block bootstrap")
    log.info("=" * 70)
    log.info(f"  Modelo: {best}")
    log.info(f"  Block bootstrap: block_len={block_len}, n_boot={n_boot}")
    rng = np.random.default_rng(42)
    pi_lo_bb, pi_hi_bb, q_lo_bb, q_hi_bb, se_lo, se_hi = block_bootstrap_pi(
        y_pred, res, alpha, block_len, n_boot, rng, log)
    cov_bb = np.mean((y_te >= pi_lo_bb) & (y_te <= pi_hi_bb)) * 100
    width_bb = (pi_hi_bb - pi_lo_bb).mean()
    nominal = (1 - alpha) * 100

    log.info(f"  NAÏVE   q_lo={lo_q_naive:+.2f}  q_hi={hi_q_naive:+.2f}  "
             f"ancho={width_naive:.2f}  cobertura={cov_naive:.1f}%")
    log.info(f"  BLOCK   q_lo={q_lo_bb:+.2f}±{se_lo:.2f}  "
             f"q_hi={q_hi_bb:+.2f}±{se_hi:.2f}  "
             f"ancho={width_bb:.2f}  cobertura={cov_bb:.1f}%")
    log.info(f"  Diferencia ancho (BB - naïve): {width_bb-width_naive:+.2f} kW")
    log.info(f"  Cobertura nominal: {nominal:.1f}%")
    reports.append(f"IC naïve {best}: ancho={width_naive:.1f}, cob={cov_naive:.1f}%")
    reports.append(f"IC block-bootstrap {best}: ancho={width_bb:.1f}, "
                   f"cob={cov_bb:.1f}%, SE_lo={se_lo:.2f}, SE_hi={se_hi:.2f}")

    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.22,
                            height_ratios=[1, 1])
    x_te = np.arange(split, split + len(y_te))

    # Panel 1: NAÏVE full test
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.fill_between(x_te, pi_lo_naive, pi_hi_naive, color=PALETTE["accent"],
                     alpha=0.22, label=f"IC {nominal:.0f}% naïve")
    ax1.plot(x_te, y_te, color="black", lw=0.4, alpha=0.7, label="Real")
    ax1.plot(x_te, y_pred, color=MODEL_COLORS[best], lw=0.5, ls="--", alpha=0.8)
    ax1.set_ylabel(f"{target}")
    ax1.set_title(f"IC NAÏVE — cobertura={cov_naive:.1f}% | ancho={width_naive:.0f} kW",
                  fontsize=9)
    ax1.legend(fontsize=7, loc="upper right")

    # Panel 2: BLOCK BOOTSTRAP full test
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax2.fill_between(x_te, pi_lo_bb, pi_hi_bb, color=PALETTE["bad"],
                     alpha=0.22,
                     label=f"IC {nominal:.0f}% block bootstrap (L={block_len})")
    ax2.plot(x_te, y_te, color="black", lw=0.4, alpha=0.7, label="Real")
    ax2.plot(x_te, y_pred, color=MODEL_COLORS[best], lw=0.5, ls="--", alpha=0.8)
    ax2.set_title(f"BLOCK BOOTSTRAP — cobertura={cov_bb:.1f}% | "
                  f"ancho={width_bb:.0f} kW | SE_q~{(se_lo+se_hi)/2:.1f}",
                  fontsize=9)
    ax2.legend(fontsize=7, loc="upper right")

    # Panel 3: Zoom NAÏVE
    zoom = min(500, len(y_te))
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.fill_between(x_te[:zoom], pi_lo_naive[:zoom], pi_hi_naive[:zoom],
                     color=PALETTE["accent"], alpha=0.25)
    ax3.plot(x_te[:zoom], y_te[:zoom], color="black", lw=0.6, alpha=0.85, label="Real")
    ax3.plot(x_te[:zoom], y_pred[:zoom], color=MODEL_COLORS[best], lw=0.6, ls="--")
    fuera_n = ~((y_te[:zoom] >= pi_lo_naive[:zoom]) & (y_te[:zoom] <= pi_hi_naive[:zoom]))
    if fuera_n.any():
        ax3.scatter(x_te[:zoom][fuera_n], y_te[:zoom][fuera_n], s=8,
                    color=PALETTE["target"], alpha=0.8, zorder=5,
                    label=f"Fuera IC ({fuera_n.sum()})")
    ax3.set_ylabel(f"{target}"); ax3.set_xlabel(f"Obs. test (primeras {zoom})")
    ax3.set_title("Zoom NAÏVE", fontsize=9); ax3.legend(fontsize=7)

    # Panel 4: Zoom BLOCK
    ax4 = fig.add_subplot(gs[1, 1], sharey=ax3)
    ax4.fill_between(x_te[:zoom], pi_lo_bb[:zoom], pi_hi_bb[:zoom],
                     color=PALETTE["bad"], alpha=0.25)
    ax4.plot(x_te[:zoom], y_te[:zoom], color="black", lw=0.6, alpha=0.85, label="Real")
    ax4.plot(x_te[:zoom], y_pred[:zoom], color=MODEL_COLORS[best], lw=0.6, ls="--")
    fuera_b = ~((y_te[:zoom] >= pi_lo_bb[:zoom]) & (y_te[:zoom] <= pi_hi_bb[:zoom]))
    if fuera_b.any():
        ax4.scatter(x_te[:zoom][fuera_b], y_te[:zoom][fuera_b], s=8,
                    color=PALETTE["target"], alpha=0.8, zorder=5,
                    label=f"Fuera IC ({fuera_b.sum()})")
    ax4.set_xlabel(f"Obs. test (primeras {zoom})")
    ax4.set_title("Zoom BLOCK BOOTSTRAP", fontsize=9)
    ax4.legend(fontsize=7)

    fig.suptitle(f"Fig R11 — IC predictivos {nominal:.0f}%: "
                 "naïve vs block bootstrap (Künsch 1989)\n"
                 "Block bootstrap respeta autocorrelación residual "
                 "(Ljung-Box p<0.001)", y=1.005, fontsize=10.5)
    save_fig(fig, "R11_intervalos_prediccion", log)

# ==============================================================================
# FIG R12 — SHAP (Mejora 2b)
# ==============================================================================
def fig_shap(results_ex, target, log, reports):
    if not SHAP_AVAILABLE:
        log.warning("SHAP no disponible — Fig R12 omitida.")
        return
    best_ex = min(results_ex, key=lambda n: results_ex[n]["rmse"])
    r = results_ex[best_ex]
    log.info("=" * 70); log.info(f"SHAP — TreeExplainer sobre {best_ex} (EXPLICATIVO)")
    log.info("=" * 70)

    try:
        explainer = shap.TreeExplainer(r["model"])
        # Sub-muestra para acelerar si test es muy grande
        X_test = r["X_test"]
        if len(X_test) > 3000:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(X_test), size=3000, replace=False)
            idx.sort()
            X_explain = X_test[idx]
            log.info(f"  Sub-muestreando 3000 obs de {len(X_test)} para SHAP")
        else:
            X_explain = X_test
        shap_values = explainer.shap_values(X_explain)
    except Exception as e:
        log.error(f"  Error calculando SHAP: {e}")
        log.warning(f"  Fig R12 omitida.")
        return

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature": r["feature_names"],
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=True)
    log.info(f"  SHAP — top features (mean |SHAP value|, en unidades del target):")
    for _, row in shap_df.iloc[::-1].head(10).iterrows():
        log.info(f"    {row['feature']:<32} mean |SHAP| = "
                 f"{row['mean_abs_shap']:>9.2f} kW")
        reports.append(f"SHAP {row['feature']}: |SHAP|={row['mean_abs_shap']:.2f} kW")

    # Top-3 features para scatter de dirección
    top3 = shap_df.iloc[::-1].head(3)["feature"].tolist()
    top3_idx = [r["feature_names"].index(f) for f in top3]

    fig = plt.figure(figsize=(14, 9))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.30)

    # Panel 1: barras mean |SHAP| (todas las features)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.barh(range(len(shap_df)), shap_df["mean_abs_shap"],
             color=PALETTE["accent"], alpha=0.85)
    ax1.set_yticks(range(len(shap_df)))
    ax1.set_yticklabels(shap_df["feature"], fontsize=8)
    ax1.set_xlabel(f"Mean |SHAP value| ({target} units, kW)")
    ax1.set_title(f"Importancia SHAP global ({best_ex}, EXPLICATIVO)\n"
                  f"Magnitud media del impacto de cada feature en la predicción",
                  fontsize=9.5)
    for i, v in enumerate(shap_df["mean_abs_shap"]):
        ax1.text(v + max(shap_df["mean_abs_shap"])*0.005, i, f"{v:.2f}",
                 va="center", fontsize=7)

    # Panel 2-4: SHAP value vs feature value (top-3) — DIRECCIÓN del efecto
    for i, (fname, fidx) in enumerate(zip(top3, top3_idx)):
        ax = fig.add_subplot(gs[1, i])
        feat_vals = X_explain[:, fidx]
        shap_vals = shap_values[:, fidx]
        ax.scatter(feat_vals, shap_vals, s=2, alpha=0.25, color=PALETTE["accent"],
                   rasterized=True)
        ax.axhline(0, color="black", lw=0.7, alpha=0.6)
        # Línea de tendencia (regresión local simple — slope OLS)
        try:
            slope, intercept, rval, _, _ = stats.linregress(feat_vals, shap_vals)
            xs = np.linspace(feat_vals.min(), feat_vals.max(), 100)
            ax.plot(xs, slope*xs + intercept, color=PALETTE["target"], lw=1.0,
                    label=f"slope={slope:+.3f}\nr={rval:+.3f}")
            ax.legend(fontsize=7, loc="best")
        except Exception:
            pass
        ax.set_xlabel(fname.replace("_", "\n"), fontsize=8)
        ax.set_ylabel("SHAP value (kW)" if i == 0 else "")
        direction = "↑ subir → +POTENCIA" if slope > 0 else "↓ bajar → +POTENCIA"
        ax.set_title(f"#{i+1}: {fname}\n{direction}", fontsize=8.5)

    fig.suptitle(f"Fig R12 — SHAP TreeExplainer (Lundberg & Lee 2017) | "
                 f"Modelo EXPLICATIVO ({best_ex})\n"
                 "Bottom panels: dirección del efecto en top-3 drivers",
                 y=1.005, fontsize=10.5)
    save_fig(fig, "R12_shap", log)

# ==============================================================================
def write_report(reports, target, best_fc, best_ex, ts, log):
    path = OUTPUT / "reporte_regimenes_v4.txt"
    header = textwrap.dedent(f"""
    +==================================================================+
    |   REPORTE v4 — FORECAST + EXPLICATIVO + BLOCK BOOTSTRAP + SHAP  |
    |   Target: {target:<54}|
    |   Mejor FORECAST:    {best_fc:<42}|
    |   Mejor EXPLICATIVO: {best_ex:<42}|
    |   Generado: {ts}                              |
    +===================================================================
    """)
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for i, line in enumerate(reports, 1):
            f.write(f"  {i:>3}. {line}\n")
    log.info(f"Reporte guardado: {path}")

def parse_args():
    p = argparse.ArgumentParser(
        description="cogen_regimes_v4.py — v3 + block bootstrap + perm "
                    "importance + SHAP.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Ejemplos (la corrida recomendada según diagnóstico previo):
          python cogen_regimes_v4.py COGENERACION.xlsx --no_monotonic
          python cogen_regimes_v4.py COGENERACION.xlsx --no_monotonic --block_len 100
          python cogen_regimes_v4.py COGENERACION.xlsx --no_monotonic --n_boot 1000 --n_perm 20
        """))
    p.add_argument("excel")
    p.add_argument("--hoja",      default="TREND 700")
    p.add_argument("--index_col", default="DATO")
    p.add_argument("--target",    default="POTENCIA_TOTAL")
    p.add_argument("--features", nargs="+",
                   default=["FLUJO_VAPOR_TGM", "FLUJO_VAPOR_TRIVENI",
                            "FLUJO_EXTRACCION_TRIVENI", "FLUJO_CONDENSACION",
                            "FLUJO_CONDENSADO_FABRICA",
                            "FLUJO_VAPOR_CALDERA", "FLUJO_JUGO_CLARIFICADO"])
    p.add_argument("--lags",         type=int,   default=7)
    p.add_argument("--potencia_min", type=float, default=3000.0)
    p.add_argument("--vapor_min",    type=float, default=20.0)
    p.add_argument("--volatilidad_umbral",  type=float, default=300.0)
    p.add_argument("--volatilidad_ventana", type=int,   default=20)
    p.add_argument("--arranque_min", type=int,   default=30)
    p.add_argument("--alta_pct",     type=float, default=75.0)
    p.add_argument("--alpha_ic",     type=float, default=0.10,
                   help="alpha para IC (default 0.10 → IC 90%%)")
    p.add_argument("--block_len",    type=int,   default=50,
                   help="Longitud de bloque para block bootstrap (default 50)")
    p.add_argument("--n_boot",       type=int,   default=500,
                   help="Iteraciones de bootstrap (default 500)")
    p.add_argument("--n_perm",       type=int,   default=10,
                   help="Repeticiones de permutation importance (default 10)")
    p.add_argument("--no_monotonic", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = setup_logging(ts)
    set_style()
    log.info("+==============================================================+")
    log.info("|  cogen_regimes_v4.py — v3 + block bootstrap + perm + SHAP   |")
    log.info("+===============================================================")
    log.info(f"Excel:       {args.excel}")
    log.info(f"Features ({len(args.features)}): {args.features}")
    log.info(f"Monotonic:   {'OFF' if args.no_monotonic else 'ON'}")
    log.info(f"IC alpha:        {args.alpha_ic}  (cobertura nominal "
             f"{(1-args.alpha_ic)*100:.0f}%)")
    log.info(f"Bootstrap:   block_len={args.block_len}, n_boot={args.n_boot}")
    log.info(f"Permutation: n_repeats={args.n_perm}")
    log.info(f"SHAP:        {'disponible' if SHAP_AVAILABLE else 'NO disponible'}")

    reports = []
    df = load_and_prepare(args.excel, args.hoja, args.target,
                          args.features, args.index_col, log)
    df = clean_data(df, args.target, args.features, log, reports)
    reports.append(f"Dataset: {len(df)} obs")

    regime, rolling_std, vapor_col = detect_regimes(
        df, args.target, args.features, args, log)
    df["REGIMEN"] = regime
    for reg in ["PARADA", "ARRANQUE", "OPERACION"]:
        n = (regime == reg).sum()
        reports.append(f"Régimen {reg}: {n} obs ({n/len(regime)*100:.1f}%)")

    fig_segmentacion(df, args.target, regime, rolling_std, vapor_col, log)
    fig_distribucion(df, args.target, args.features, regime, log)
    fig_estadisticas(df, args.target, regime, log, reports)

    # BASELINE
    log.info("=" * 70); log.info("MODELADO BASELINE — DATASET COMPLETO (FORECAST)")
    log.info("=" * 70)
    df_full = df[[args.target] + args.features].copy().reset_index(drop=True)
    data_bl, feats_bl, ar_bl = build_features(
        df_full, args.target, args.features, args.lags, EXTRA_LAGS,
        include_ar=True, log=log)
    mono_bl = build_monotonic(feats_bl, ar_bl, not args.no_monotonic, log)
    results_bl = train_models(data_bl, feats_bl, args.target,
                              "BASELINE-FC", mono_bl, log, reports)

    # OPERACION FC
    log.info("=" * 70); log.info("MODELADO — OPERACION FORECAST")
    log.info("=" * 70)
    op_mask = regime == "OPERACION"
    df_op = df[op_mask][[args.target] + args.features].copy().reset_index(drop=True)
    log.info(f"  Observaciones OPERACION: {len(df_op)}")
    if len(df_op) < 200:
        log.error("Muy pocas obs."); return
    data_fc, feats_fc, ar_fc = build_features(
        df_op, args.target, args.features, args.lags, EXTRA_LAGS,
        include_ar=True, log=log)
    mono_fc = build_monotonic(feats_fc, ar_fc, not args.no_monotonic, log)
    results_fc = train_models(data_fc, feats_fc, args.target,
                               "OPERACION-FC", mono_fc, log, reports)

    # OPERACION EX
    log.info("=" * 70); log.info("MODELADO — OPERACION EXPLICATIVO")
    log.info("=" * 70)
    data_ex, feats_ex, ar_ex = build_features(
        df_op, args.target, args.features, args.lags, EXTRA_LAGS,
        include_ar=False, log=log)
    mono_ex = build_monotonic(feats_ex, ar_ex, not args.no_monotonic, log)
    results_ex = train_models(data_ex, feats_ex, args.target,
                               "OPERACION-EX", mono_ex, log, reports)

    # Figuras finales
    fig_forecast(results_fc, args.target, log)
    fig_comparacion_bl(results_bl, results_fc, log, reports)
    fig_rmse_window(results_fc, log, reports)
    fig_setpoints(df, args.target, args.features, regime, args.alta_pct,
                  log, reports)
    best_fc = fig_residuos(results_fc, args.target, log, reports)
    fig_importancia(results_fc, log, reports, fig_name="R09", suffix="forecast")
    best_ex, _ = fig_explicativo(results_fc, results_ex, args.target, log, reports,
                                  n_repeats=args.n_perm)
    fig_intervalos(results_fc, args.target, log, reports,
                   alpha=args.alpha_ic, block_len=args.block_len,
                   n_boot=args.n_boot)
    fig_shap(results_ex, args.target, log, reports)

    write_report(reports, args.target, best_fc, best_ex, ts, log)

    r_fc = results_fc[best_fc]; r_ex = results_ex[best_ex]
    log.info("=" * 70); log.info("ANÁLISIS v4 COMPLETADO")
    log.info(f"  FORECAST   {best_fc}: RMSE={r_fc['rmse']:.2f} R²={r_fc['r2']:.4f} "
             f"DW={r_fc['dw']:.4f}")
    log.info(f"  EXPLICATIVO {best_ex}: RMSE={r_ex['rmse']:.2f} R²={r_ex['r2']:.4f} "
             f"DW={r_ex['dw']:.4f}")
    log.info(f"  Gap R² (inercia): {r_fc['r2']-r_ex['r2']:.4f}")
    log.info(f"  Salidas: {OUTPUT.resolve()}")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
