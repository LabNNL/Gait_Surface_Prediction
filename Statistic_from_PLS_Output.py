# -*- coding: utf-8 -*-
"""
CLEAN prediction statistics for PLS predictions vs true values
MAIN analysis = mean-across-splits file

Outputs:
1) per-target metrics table
2) global summary table
3) Bland–Altman plots
4) Observed-vs-predicted plots with MAE and R²
5) target-domain-color map

Domain colors:
- pace = red
- rhythm = orange
- dynamic stability = purple
- variability = blue
- asymmetry = green
- unmatched/other = gray

Input file:
mean_predictions_PLS_tuned_across_splits_long.csv

Required columns:
- participant
- target
- y_true
- y_pred_PLS

pip install pandas numpy scipy matplotlib openpyxl

Per-target ICC 95% CIs: 2000 participant-level paired bootstrap resamples,
percentile method, fixed seed. ICC point estimates and other metrics unchanged.
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import pearsonr, spearmanr


# =========================================================
# SETTINGS
# =========================================================

# INPUT FILE USED BY THIS CODE
PATH_MEAN = str(Path(__file__).resolve().parent / 'PLS_Output' / 'mean_predictions_PLS_tuned_across_splits_long.csv')

# OUTPUT FOLDER WHERE RESULTS ARE SAVED
OUT_DIR = str(Path(__file__).resolve().parent / 'Statisic')
os.makedirs(OUT_DIR, exist_ok=True)

MAKE_PLOTS = True
STRIP_PREFIX_HIGH = False


# =========================================================
# BASIC METRIC FUNCTIONS
# =========================================================

def safe_numeric(x):
    return pd.to_numeric(x, errors="coerce")


def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean(np.abs(y_pred - y_true))


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.sqrt(np.mean((y_pred - y_true) ** 2))


def bias(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.mean(y_pred - y_true)


def r2_obs_pred(y_true, y_pred):
    """
    Classical prediction R² = 1 - SSE/SST using observed values as reference.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) < 2:
        return np.nan

    sse = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)

    if sst == 0:
        return np.nan

    return 1 - sse / sst


def bland_altman_loa(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    diff = y_pred - y_true
    b = np.mean(diff)

    if len(diff) < 2:
        return np.nan, np.nan

    sd = np.std(diff, ddof=1)
    loa_low = b - 1.96 * sd
    loa_high = b + 1.96 * sd

    return loa_low, loa_high


def icc_a1_absolute_agreement(y_true, y_pred):
    """
    ICC(A,1): two-way mixed, absolute agreement, single measurement.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) < 2:
        return np.nan

    X = np.column_stack([y_true, y_pred])
    n, k = X.shape

    grand_mean = np.mean(X)
    row_means = np.mean(X, axis=1)
    col_means = np.mean(X, axis=0)

    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_total = np.sum((X - grand_mean) ** 2)
    ss_error = ss_total - ss_rows - ss_cols

    df_rows = n - 1
    df_cols = k - 1
    df_error = (n - 1) * (k - 1)

    if df_rows <= 0 or df_cols <= 0 or df_error <= 0:
        return np.nan

    ms_rows = ss_rows / df_rows
    ms_cols = ss_cols / df_cols
    ms_error = ss_error / df_error

    denom = ms_rows + (k - 1) * ms_error + (k * (ms_cols - ms_error) / n)

    if denom == 0:
        return np.nan

    return (ms_rows - ms_error) / denom


# Participant-level paired bootstrap 95% confidence intervals for ICC(A,1).
# Each row is one participant's observed/predicted pair for a given target.
ICC_BOOTSTRAP_REPS = 2000
ICC_BOOTSTRAP_SEED = 20261022


def icc_a1_bootstrap_ci(y_true, y_pred, n_boot=ICC_BOOTSTRAP_REPS, seed=ICC_BOOTSTRAP_SEED):
    """Percentile 95% CI, resampling paired participant observations."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    n = len(y_true)
    if n < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, size=n)
        val = icc_a1_absolute_agreement(y_true[ix], y_pred[ix])
        if np.isfinite(val):
            estimates.append(val)
    if not estimates:
        return np.nan, np.nan
    return tuple(float(v) for v in np.percentile(estimates, [2.5, 97.5]))


# =========================================================
# DOMAIN CLASSIFICATION AND COLORS
# =========================================================

DOMAIN_COLORS = {
    "pace": "red",
    "rhythm": "orange",
    "dynamic_stability": "purple",
    "variability": "blue",
    "asymmetry": "green",
    "other": "gray",
}


def clean_target_name(target_name):
    """
    Clean names like:
    irregular_CV_GaitSpeed -> CV_GaitSpeed
    irregular_Cadence -> Cadence
    """
    t = str(target_name).strip()

    if t.startswith("irregular_"):
        t = t.replace("irregular_", "", 1)

    return t


TARGET_TO_DOMAIN = {
    # Pace domain
    "GaitSpeed": "pace",
    "StrideLength": "pace",
    "StepLength": "pace",
    "WalkRatio": "pace",

    # Rhythm domain
    "Cadence": "rhythm",
    "DoubleSupportTime": "rhythm",
    "SingleSupportTime": "rhythm",
    "StanceTime": "rhythm",
    "SwingTime": "rhythm",
    "StepTime": "rhythm",
    "StrideTime": "rhythm",
    "SPARC": "rhythm",

    # Dynamic stability domain
    "StepWidth": "dynamic_stability",
    "MoS_AP": "dynamic_stability",
    "MoS_ML": "dynamic_stability",

    # Variability domain
    "GVI": "variability",
    "CV_GaitSpeed": "variability",
    "CV_StepWidth": "variability",

    # Asymmetry domain
    "SI_DoubleSupportTime": "asymmetry",
    "SI_StrideLength": "asymmetry",
    "SI_StepWidth": "asymmetry",
}


def get_gait_domain(target_name):
    clean_name = clean_target_name(target_name)
    return TARGET_TO_DOMAIN.get(clean_name, "other")


# =========================================================
# PLOTTING FUNCTIONS
# =========================================================

def make_bland_altman_plot(y_true, y_pred, title, out_png, color=None):
    """
    Bland–Altman plot.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    diff = y_pred - y_true
    avg = (y_pred + y_true) / 2.0

    b = np.mean(diff)
    sd = np.std(diff, ddof=1) if len(diff) > 1 else np.nan

    loa_low = b - 1.96 * sd if np.isfinite(sd) else np.nan
    loa_high = b + 1.96 * sd if np.isfinite(sd) else np.nan

    plt.figure(figsize=(6, 5))

    plt.scatter(
        avg,
        diff,
        alpha=0.85,
        color=color,
        edgecolor="black",
        linewidth=0.4
    )

    plt.axhline(b, linestyle="--", color="black", linewidth=1.2)
    plt.axhline(loa_low, linestyle=":", color="black", linewidth=1.2)
    plt.axhline(loa_high, linestyle=":", color="black", linewidth=1.2)

    plt.xlabel("Mean of observed and predicted")
    plt.ylabel("Predicted - observed")
    plt.title(title)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def make_obs_pred_plot(y_true, y_pred, title, out_png, color=None):
    """
    Observed-vs-predicted plot with MAE and R² displayed.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    vmin = np.nanmin([np.nanmin(y_true), np.nanmin(y_pred)])
    vmax = np.nanmax([np.nanmax(y_true), np.nanmax(y_pred)])

    # Add small padding so points and text box are not too close to the border
    padding = 0.05 * (vmax - vmin) if vmax > vmin else 1
    axis_min = vmin - padding
    axis_max = vmax + padding

    # Calculate metrics for this target
    plot_mae = mae(y_true, y_pred)
    plot_r2 = r2_obs_pred(y_true, y_pred)

    if np.isfinite(plot_r2):
        metrics_text = f"MAE = {plot_mae:.2f}\nR² = {plot_r2:.2f}"
    else:
        metrics_text = f"MAE = {plot_mae:.2f}\nR² = NA"

    plt.figure(figsize=(6, 5))

    plt.scatter(
        y_true,
        y_pred,
        alpha=0.85,
        color=color,
        edgecolor="black",
        linewidth=0.4
    )

    plt.plot(
        [axis_min, axis_max],
        [axis_min, axis_max],
        linestyle="--",
        color="black",
        linewidth=1.2
    )

    plt.xlim(axis_min, axis_max)
    plt.ylim(axis_min, axis_max)

    # Text box in upper-left corner
    # plt.text(
    #     0.05,
    #     0.95,
    #     metrics_text,
    #     transform=plt.gca().transAxes,
    #     fontsize=25,
    #     verticalalignment="top",
    #     horizontalalignment="left",
    #     # bbox=dict(
    #     #     boxstyle="round",
    #     #     facecolor="white",
    #     #     edgecolor="black",
    #     #     alpha=0.85
    #     # )
    # )

    plt.xlabel("Observed")
    plt.ylabel("Predicted")
    plt.title(title)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


# =========================================================
# SUMMARY FUNCTION
# =========================================================

def summarize_one_table(df_long):
    """
    df_long must contain:
    - participant
    - target
    - y_true
    - y_pred_PLS
    """
    df_long = df_long.copy()

    for c in ["y_true", "y_pred_PLS"]:
        df_long[c] = safe_numeric(df_long[c])

    df_long = df_long.dropna(
        subset=["target", "y_true", "y_pred_PLS"]
    ).reset_index(drop=True)

    if STRIP_PREFIX_HIGH:
        df_long["target"] = df_long["target"].astype(str).str.replace(
            r"^irregular_",
            "",
            regex=True
        )

    per_target_rows = []
    targets = list(pd.unique(df_long["target"]))

    for target in targets:
        d = df_long[df_long["target"] == target].copy()

        y_true = d["y_true"].to_numpy(dtype=float)
        y_pred = d["y_pred_PLS"].to_numpy(dtype=float)
        n = len(d)

        if n >= 3 and np.std(y_true, ddof=1) > 0 and np.std(y_pred, ddof=1) > 0:
            try:
                pr = pearsonr(y_true, y_pred)[0]
            except Exception:
                pr = np.nan
        else:
            pr = np.nan

        try:
            sr = spearmanr(y_true, y_pred)[0]
        except Exception:
            sr = np.nan

        loa_low, loa_high = bland_altman_loa(y_true, y_pred)

        icc_ci_low, icc_ci_high = icc_a1_bootstrap_ci(
            y_true, y_pred, seed=ICC_BOOTSTRAP_SEED + len(per_target_rows)
        )

        per_target_rows.append({
            "target": target,
            "n": n,
            "MAE": mae(y_true, y_pred),
            "RMSE": rmse(y_true, y_pred),
            "Bias_pred_minus_true": bias(y_true, y_pred),
            "Pearson_r": pr,
            "Spearman_rho": sr,
            "R2_obs_pred": r2_obs_pred(y_true, y_pred),
            "ICC_A1_absolute_agreement": icc_a1_absolute_agreement(y_true, y_pred),
            "ICC_95CI_Lower": icc_ci_low,
            "ICC_95CI_Upper": icc_ci_high,
            "BA_LOA_low": loa_low,
            "BA_LOA_high": loa_high,
        })

    df_metrics = pd.DataFrame(per_target_rows)

    yy_true = df_long["y_true"].to_numpy(dtype=float)
    yy_pred = df_long["y_pred_PLS"].to_numpy(dtype=float)

    if (
        len(df_long) >= 3
        and np.std(yy_true, ddof=1) > 0
        and np.std(yy_pred, ddof=1) > 0
    ):
        try:
            g_pr = pearsonr(yy_true, yy_pred)[0]
        except Exception:
            g_pr = np.nan
    else:
        g_pr = np.nan

    try:
        g_sr = spearmanr(yy_true, yy_pred)[0]
    except Exception:
        g_sr = np.nan

    g_loa_low, g_loa_high = bland_altman_loa(yy_true, yy_pred)

    df_global = pd.DataFrame([{
        "n_rows_total": len(df_long),
        "n_targets": df_long["target"].nunique(),
        "n_participants": df_long["participant"].nunique()
        if "participant" in df_long.columns else np.nan,
        "MAE": mae(yy_true, yy_pred),
        "RMSE": rmse(yy_true, yy_pred),
        "Bias_pred_minus_true": bias(yy_true, yy_pred),
        "Pearson_r": g_pr,
        "Spearman_rho": g_sr,
        "R2_obs_pred": r2_obs_pred(yy_true, yy_pred),
        "ICC_A1_absolute_agreement": icc_a1_absolute_agreement(yy_true, yy_pred),
        "BA_LOA_low": g_loa_low,
        "BA_LOA_high": g_loa_high,
    }])

    return df_metrics, df_global


# =========================================================
# LOAD MAIN DATA
# =========================================================

df_mean = pd.read_csv(PATH_MEAN)

required_cols = {"participant", "target", "y_true", "y_pred_PLS"}
missing = required_cols - set(df_mean.columns)

if missing:
    raise ValueError(f"Missing required columns in mean file: {missing}")

print("Main analysis file loaded:")
print(PATH_MEAN)
print(df_mean.head())


# =========================================================
# ASSIGN DOMAIN COLORS
# =========================================================

targets_for_colors = list(pd.unique(df_mean["target"]))

TARGET_DOMAINS = {
    target: get_gait_domain(target)
    for target in targets_for_colors
}

TARGET_COLORS = {
    target: DOMAIN_COLORS[TARGET_DOMAINS[target]]
    for target in targets_for_colors
}

df_color_map = pd.DataFrame({
    "target": list(TARGET_COLORS.keys()),
    "clean_target": [clean_target_name(target) for target in TARGET_COLORS.keys()],
    "domain": [TARGET_DOMAINS[target] for target in TARGET_COLORS.keys()],
    "plot_color": list(TARGET_COLORS.values())
})

#OUT_COLOR_MAP_CSV = os.path.join(OUT_DIR,"target_domain_plot_colors.csv")

#df_color_map.to_csv(OUT_COLOR_MAP_CSV, index=False)

unmatched_targets = df_color_map[df_color_map["domain"] == "other"]

if len(unmatched_targets) > 0:
    print("\nWARNING: Some targets were not matched to a domain and were colored gray.")
    print("These are the unmatched targets:")
    print(unmatched_targets.to_string(index=False))


# =========================================================
# MAIN ANALYSIS
# =========================================================

df_metrics_main, df_global_main = summarize_one_table(df_mean)

#OUT_MAIN_METRICS_CSV = os.path.join(OUT_DIR,"MAIN_per_target_metrics_mean_predictions_CLEAN.csv")

OUT_MAIN_METRICS_XLSX = os.path.join(
    OUT_DIR,
    "MAIN_per_target_metrics_mean_predictions.xlsx"
)

#OUT_MAIN_GLOBAL_CSV = os.path.join(OUT_DIR,"MAIN_global_summary_mean_predictions_CLEAN.csv")

#OUT_MAIN_GLOBAL_XLSX = os.path.join(OUT_DIR,"MAIN_global_summary_mean_predictions_CLEAN.xlsx")

#df_metrics_main.to_csv(OUT_MAIN_METRICS_CSV, index=False)
df_metrics_main.to_excel(OUT_MAIN_METRICS_XLSX, index=False)

#df_global_main.to_csv(OUT_MAIN_GLOBAL_CSV, index=False)
#df_global_main.to_excel(OUT_MAIN_GLOBAL_XLSX, index=False)


# =========================================================
# PLOTS
# =========================================================

if MAKE_PLOTS:

    PLOT_DIR_BA = os.path.join(
        OUT_DIR,
        "plots_bland_altman_mean"
    )

    PLOT_DIR_OP = os.path.join(
        OUT_DIR,
        "plots_observed_vs_predicted_mean"
    )

    os.makedirs(PLOT_DIR_BA, exist_ok=True)
    os.makedirs(PLOT_DIR_OP, exist_ok=True)

    for target in pd.unique(df_mean["target"]):
        d = df_mean[df_mean["target"] == target].copy()

        y_true = d["y_true"].to_numpy(dtype=float)
        y_pred = d["y_pred_PLS"].to_numpy(dtype=float)

        safe_target = (
            str(target)
            .replace("/", "_")
            .replace("\\", "_")
            .replace(":", "_")
        )

        target_color = TARGET_COLORS[target]
        target_domain = TARGET_DOMAINS[target]

        make_bland_altman_plot(
            y_true=y_true,
            y_pred=y_pred,
            title=f"Bland-Altman: {target} [{target_domain}]",
            out_png=os.path.join(PLOT_DIR_BA, f"{safe_target}_BA.png"),
            color=target_color
        )

        make_obs_pred_plot(
            y_true=y_true,
            y_pred=y_pred,
            title=f"Observed vs predicted: {target} [{target_domain}]",
            out_png=os.path.join(PLOT_DIR_OP, f"{safe_target}_ObsVsPred.png"),
            color=target_color
        )


# =========================================================
# CONSOLE SUMMARY
# =========================================================

print("\nDONE\n")

print("Input file used:")
print(" -", PATH_MEAN)

print("\nOutput folder:")
print(" -", OUT_DIR)

print("\nSaved outputs:")
#print(" -", OUT_MAIN_METRICS_CSV)
print(" -", OUT_MAIN_METRICS_XLSX)
#print(" -", OUT_MAIN_GLOBAL_CSV)
#print(" -", OUT_MAIN_GLOBAL_XLSX)
#print(" -", OUT_COLOR_MAP_CSV)

if MAKE_PLOTS:
    print("\nSaved plots:")
    print(" -", PLOT_DIR_BA)
    print(" -", PLOT_DIR_OP)

print("\nGlobal summary:")
print(df_global_main.to_string(index=False))

print("\nTarget domains and plot colors:")
print(df_color_map.to_string(index=False))

print("\nTop 10 targets by lowest MAE:")
print(
    df_metrics_main.sort_values("MAE", ascending=True)[
        [
            "target",
            "n",
            "MAE",
            "RMSE",
            "Bias_pred_minus_true",
            "Pearson_r",
            "Spearman_rho",
            "R2_obs_pred",
            "ICC_A1_absolute_agreement"
        ]
    ].head(10).to_string(index=False)
)

print("\nTop 10 targets by highest Pearson r:")
print(
    df_metrics_main.sort_values("Pearson_r", ascending=False)[
        [
            "target",
            "n",
            "MAE",
            "RMSE",
            "Bias_pred_minus_true",
            "Pearson_r",
            "Spearman_rho",
            "R2_obs_pred",
            "ICC_A1_absolute_agreement"
        ]
    ].head(10).to_string(index=False)
)