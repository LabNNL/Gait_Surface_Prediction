# -*- coding: utf-8 -*-
"""
PLS-ONLY + HYPERPARAMETER TUNING + PROGRESS BARS (tqdm)
- Repeated participant-level splits (GroupShuffleSplit with many seeds)
- For each outer split:
    1) keep test participants untouched
    2) tune PLS n_components on TRAIN only using GroupKFold + GridSearchCV
    3) fit best PLS on full TRAIN
    4) predict untouched TEST

Outputs :
    1) #Commented long table with all splits: participant, split_seed, target, y_true, y_pred_PLS
    2) mean predictions across splits per participant×target
    3) #Commented selected number of PLS components per split
    4) #Commented cumulative explained variance in X and Y by component
    5) #Commented summary tables for selected components and explained variance
    6) figure showing selected components and cumulative explained variance

pip install pandas openpyxl scikit-learn tqdm matplotlib


"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from tqdm import tqdm

import sklearn
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression


# -----------------------
# SETTINGS
# -----------------------
PATH_XLSX = str(Path(__file__).resolve().parent / "Raw_DATA.xlsx")

OUT_DIR = str(Path(__file__).resolve().parent / "PLS_Output")
os.makedirs(OUT_DIR, exist_ok=True)

#OUT_ALL_SPLITS_CSV  = os.path.join(OUT_DIR, "raw_predictions_PLS_tuned_ALL_splits_long.csv")
#OUT_ALL_SPLITS_XLSX = os.path.join(OUT_DIR, "raw_predictions_PLS_tuned_ALL_splits_long.xlsx")

OUT_MEAN_CSV  = os.path.join(OUT_DIR, "mean_predictions_PLS_tuned_across_splits_long.csv")
#OUT_MEAN_XLSX = os.path.join(OUT_DIR, "mean_predictions_PLS_tuned_across_splits_long.xlsx")

#OUT_COMPONENTS_CSV  = os.path.join(OUT_DIR, "pls_selected_components_by_split.csv")
#OUT_COMPONENTS_XLSX = os.path.join(OUT_DIR, "pls_selected_components_by_split.xlsx")

#OUT_COMPONENT_SUMMARY_CSV  = os.path.join(OUT_DIR, "pls_selected_components_summary.csv")
#OUT_COMPONENT_SUMMARY_XLSX = os.path.join(OUT_DIR, "pls_selected_components_summary.xlsx")

#OUT_EV_LONG_CSV  = os.path.join(OUT_DIR, "pls_explained_variance_by_component_long.csv")
#OUT_EV_LONG_XLSX = os.path.join(OUT_DIR, "pls_explained_variance_by_component_long.xlsx")

#OUT_EV_SUMMARY_CSV  = os.path.join(OUT_DIR, "pls_explained_variance_by_component_summary.csv")
#OUT_EV_SUMMARY_XLSX = os.path.join(OUT_DIR, "pls_explained_variance_by_component_summary.xlsx")

OUT_COMPONENT_FIG_PNG = os.path.join(OUT_DIR, "Figure_PLSR_components_and_explained_variance.png")
#OUT_COMPONENT_FIG_PDF = os.path.join(OUT_DIR, "Figure_PLSR_components_and_explained_variance.pdf")

TEST_SIZE = 0.20

# Outer repeated random grouped splits
N_SPLITS = 30
SPLIT_SEEDS = list(range(N_SPLITS))

# Inner tuning
INNER_CV_SPLITS = 5
MAX_N_COMPONENTS = 10
SCORING = "neg_mean_absolute_error"

# Model parameter CSVs live in this subfolder; mean predictions live in OUT_DIR.
SUPP_DIR = Path(OUT_DIR) / "PLSR_Model_Parameters"
SUPP_DIR.mkdir(parents=True, exist_ok=True)
# The numeric model-parameter CSVs contain no participant identifiers.
# The original mean-predictions CSV includes participant labels, so check
# research ethics and consent before sharing the whole output folder.
coefficient_rows = []
intercept_rows = []
predictor_preprocessing_rows = []
outcome_scaling_rows = []
latent_rows = []
model_validation_rows = []
model_index_rows = []


# -----------------------
# HELPER FUNCTIONS FOR COMPONENTS AND EXPLAINED VARIANCE
# -----------------------
def get_pls_internal_mean_std(pls, X_proc, Y_train):
    """
    Retrieve sklearn PLS internal centering/scaling values when available.
    Fallback values are used for compatibility across sklearn versions.
    """
    x_mean = getattr(pls, "_x_mean", np.mean(X_proc, axis=0))
    x_std = getattr(pls, "_x_std", np.std(X_proc, axis=0, ddof=1))

    y_arr = np.asarray(Y_train, dtype=float)
    y_mean = getattr(pls, "_y_mean", np.mean(y_arr, axis=0))
    y_std = getattr(pls, "_y_std", np.std(y_arr, axis=0, ddof=1))

    x_std = np.where(x_std == 0, 1, x_std)
    y_std = np.where(y_std == 0, 1, y_std)

    return x_mean, x_std, y_mean, y_std


def explained_variance_by_component(best_estimator, X_train, Y_train):
    """
    Computes cumulative and incremental explained variance for X and Y
    using PLS scores/loadings from the fitted model.

    Notes:
    - X variance refers to the preprocessed predictor matrix.
    - Y variance refers to the multivariate response matrix.
    - Values are descriptive model-complexity summaries, not test performance.
    """
    prep = best_estimator.named_steps["prep"]
    pls = best_estimator.named_steps["model"]

    X_proc = prep.transform(X_train)
    X_proc = np.asarray(X_proc, dtype=float)
    Y_arr = np.asarray(Y_train, dtype=float)

    x_mean, x_std, y_mean, y_std = get_pls_internal_mean_std(pls, X_proc, Y_arr)

    X_scaled = (X_proc - x_mean) / x_std
    Y_scaled = (Y_arr - y_mean) / y_std

    T = pls.x_scores_
    P = pls.x_loadings_
    Q = pls.y_loadings_

    n_comp = T.shape[1]

    x_total_ss = np.sum((X_scaled - np.mean(X_scaled, axis=0)) ** 2)
    y_total_ss = np.sum((Y_scaled - np.mean(Y_scaled, axis=0)) ** 2)

    rows = []
    prev_x_var = 0.0
    prev_y_var = 0.0

    for k in range(1, n_comp + 1):
        X_hat = T[:, :k] @ P[:, :k].T
        Y_hat = T[:, :k] @ Q[:, :k].T

        x_sse = np.sum((X_scaled - X_hat) ** 2)
        y_sse = np.sum((Y_scaled - Y_hat) ** 2)

        x_cum = 1.0 - (x_sse / x_total_ss) if x_total_ss > 0 else np.nan
        y_cum = 1.0 - (y_sse / y_total_ss) if y_total_ss > 0 else np.nan

        rows.append({
            "component": k,
            "X_cumulative_explained_variance_percent": x_cum * 100,
            "Y_cumulative_explained_variance_percent": y_cum * 100,
            "X_incremental_explained_variance_percent": (x_cum - prev_x_var) * 100,
            "Y_incremental_explained_variance_percent": (y_cum - prev_y_var) * 100,
        })

        prev_x_var = x_cum
        prev_y_var = y_cum

    return pd.DataFrame(rows)


def make_component_variance_figure(df_components, ev_summary, out_png):
    """
    Creates a two-panel figure:
    A) distribution of selected PLSR components across repeated splits
    B) cumulative explained variance in X and Y by component
    """
    comp_values = df_components["best_n_components"].dropna().astype(int)

    median_comp = comp_values.median()
    q1_comp = comp_values.quantile(0.25)
    q3_comp = comp_values.quantile(0.75)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # Panel A: selected number of components
    bins = np.arange(1, MAX_N_COMPONENTS + 2) - 0.5
    axes[0].hist(
        comp_values,
        bins=bins,
        edgecolor="black",
        linewidth=1.0
    )
    axes[0].set_xticks(np.arange(1, MAX_N_COMPONENTS + 1))
    axes[0].set_xlabel("Optimal number of PLSR components")
    axes[0].set_ylabel("Number of splits")
    axes[0].set_title("A. Selected components")
    axes[0].text(
        0.05,
        0.95,
        f"Median = {median_comp:.0f}\nQ1–Q3 = {q1_comp:.0f}–{q3_comp:.0f}",
        transform=axes[0].transAxes,
        va="top",
        ha="left",
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="black", alpha=0.85)
    )

    # Panel B: cumulative explained variance
    axes[1].plot(
        ev_summary["component"],
        ev_summary["X_cumulative_EV_mean"],
        marker="o",
        label="Even-surface predictors"
    )
    axes[1].plot(
        ev_summary["component"],
        ev_summary["Y_cumulative_EV_mean"],
        marker="o",
        label="Irregular-surface outcomes"
    )

    axes[1].fill_between(
        ev_summary["component"],
        ev_summary["X_cumulative_EV_mean"] - ev_summary["X_cumulative_EV_sd"],
        ev_summary["X_cumulative_EV_mean"] + ev_summary["X_cumulative_EV_sd"],
        alpha=0.15
    )
    axes[1].fill_between(
        ev_summary["component"],
        ev_summary["Y_cumulative_EV_mean"] - ev_summary["Y_cumulative_EV_sd"],
        ev_summary["Y_cumulative_EV_mean"] + ev_summary["Y_cumulative_EV_sd"],
        alpha=0.15
    )

    axes[1].set_xlabel("Number of PLSR components")
    axes[1].set_ylabel("Cumulative variance explained (%)")
    axes[1].set_title("B. Explained variance")
    axes[1].set_ylim(0, 100)
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    #plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()


# -----------------------
# EXPORT MODEL PARAMETERS FOR EXTERNAL INSPECTION
# -----------------------
def export_split_model(best_estimator, split_seed, best_n_components,
                       X_train, X_test, train_idx, test_idx,
                       X_cols, y_cols):
    """
    Export the exact model fitted on a given 80%-training split.

    IMPORTANT: Coefficients refer to the 19 ORIGINAL even-surface variables,
    with missing predictor values first replaced by THIS split's training medians.
    They reproduce pipeline.predict, including internal PLS scaling.

    We derive the coefficient matrix from PLS.predict on a zero vector and
    basis vectors in preprocessed predictor space. This is robust to the change
    in scikit-learn's coef_.T convention across releases, especially here where
    both X and Y have 19 columns (so shape checks cannot detect orientation).
    """
    model_name = f"split_{split_seed:02d}"
    prep = best_estimator.named_steps["prep"]
    num_pipe = prep.named_transformers_["num"]
    imputer = num_pipe.named_steps["imputer"]
    scaler = num_pipe.named_steps["scaler"]
    pls = best_estimator.named_steps["model"]

    p = len(X_cols)
    q = len(y_cols)
    medians = np.asarray(imputer.statistics_, dtype=float)
    scaler_mean = np.asarray(scaler.mean_, dtype=float)
    scaler_scale = np.asarray(scaler.scale_, dtype=float)
    if len(medians) != p or len(scaler_mean) != p:
        raise ValueError("Input features were dropped during preprocessing; cannot export labeled coefficients.")
    if np.any(scaler_scale == 0):
        raise ValueError("Unexpected zero scale in StandardScaler.")

    # PLS is a multivariate affine regression in processed X space.
    # Rows of B_processed identify predictors, columns identify outcomes.
    z0 = np.zeros((1, p), dtype=float)
    p0 = np.asarray(pls.predict(z0), dtype=float).reshape(q)
    pbasis = np.asarray(pls.predict(np.eye(p, dtype=float)), dtype=float).reshape(p, q)
    B_processed = pbasis - p0[np.newaxis, :]

    # Original units, after input missing-value replacement by medians.
    # Y = B_processed.T @ ((X_imputed - scaler.mean_) / scaler.scale_) + p0
    B_original = B_processed / scaler_scale[:, np.newaxis]
    intercept_original = p0 - (scaler_mean / scaler_scale) @ B_processed

    # Independently check saved raw-unit equations against the full pipeline.
    X_raw = pd.concat([X_train, X_test], ignore_index=True)
    X_imputed = X_raw.fillna(pd.Series(medians, index=X_cols)).to_numpy(dtype=float)
    y_pipeline = np.asarray(best_estimator.predict(X_raw), dtype=float)
    y_equation = X_imputed @ B_original + intercept_original
    max_abs_equation_error = float(np.max(np.abs(y_pipeline - y_equation)))
    if not np.allclose(y_pipeline, y_equation, rtol=1e-10, atol=1e-8):
        raise AssertionError(f"Exported equations differ from pipeline predictions: {max_abs_equation_error}")

    for j, target in enumerate(y_cols):
        intercept_rows.append(dict(split_seed=int(split_seed),
                                   outcome=target, intercept_original_units=float(intercept_original[j])))
        for i, predictor in enumerate(X_cols):
            coefficient_rows.append(dict(split_seed=int(split_seed),
                                         outcome=target, predictor=predictor,
                                         coefficient_original_units=float(B_original[i, j])))

    pls_x_mean = np.asarray(pls._x_mean, dtype=float)
    pls_x_std = np.asarray(pls._x_std, dtype=float)
    pls_y_mean = np.asarray(pls._y_mean, dtype=float)
    pls_y_std = np.asarray(pls._y_std, dtype=float)
    for i, predictor in enumerate(X_cols):
        predictor_preprocessing_rows.append(dict(
            split_seed=int(split_seed), predictor=predictor,
            imputation_median=float(medians[i]),
            standard_scaler_mean=float(scaler_mean[i]),
            standard_scaler_scale=float(scaler_scale[i]),
            pls_center=float(pls_x_mean[i]),
            pls_scale=float(pls_x_std[i])
        ))
    for j, target in enumerate(y_cols):
        outcome_scaling_rows.append(dict(split_seed=int(split_seed), outcome=target,
                                         pls_y_center=float(pls_y_mean[j]),
                                         pls_y_scale=float(pls_y_std[j])))

    # Latent-component matrices are labeled with feature and component names.
    # Not exporting sample-specific scores, which could expose information about
    # individual training participants and are not required to apply the models.
    matrices = [
        ("x_weights", pls.x_weights_, X_cols),
        ("x_loadings", pls.x_loadings_, X_cols),
        ("x_rotations", pls.x_rotations_, X_cols),
        ("y_weights", pls.y_weights_, y_cols),
        ("y_loadings", pls.y_loadings_, y_cols),
        ("y_rotations", pls.y_rotations_, y_cols),
    ]
    for matrix_name, values, labels in matrices:
        vals = np.asarray(values, dtype=float)
        if vals.shape != (len(labels), best_n_components):
            raise ValueError(f"Unexpected {matrix_name} shape: {vals.shape}")
        for i, variable in enumerate(labels):
            for comp_idx in range(best_n_components):
                latent_rows.append(dict(split_seed=int(split_seed),
                                        matrix=matrix_name, variable=variable,
                                        component=comp_idx + 1, value=float(vals[i, comp_idx])))

    model_index_rows.append(dict(
        split_seed=int(split_seed), n_components=int(best_n_components),
        n_train=int(len(train_idx)), n_test=int(len(test_idx)),
        sklearn_version=sklearn.__version__
    ))
    model_validation_rows.append(dict(
        split_seed=int(split_seed),
        max_abs_equation_error=max_abs_equation_error
    ))


def write_model_csvs():
    """Write model parameters as separate CSVs into one dedicated folder."""
    output_files = {
        "regression_coefficients_original_units.csv": coefficient_rows,
        "regression_intercepts_original_units.csv": intercept_rows,
        "predictor_preprocessing_by_split.csv": predictor_preprocessing_rows,
        "outcome_scaling_by_split.csv": outcome_scaling_rows,
        "latent_component_matrices.csv": latent_rows,
        "model_index.csv": model_index_rows,
        "validation_checks.csv": model_validation_rows,
    }
    for filename, rows in output_files.items():
        file_path = SUPP_DIR / filename
        pd.DataFrame(rows).to_csv(file_path, index=False, float_format="%.16g")
        print("Saved:", file_path)


# -----------------------
# LOAD + CLEAN
# -----------------------
df = pd.read_excel(PATH_XLSX).copy()

participant_col = "Participant"
surface_col = "Surface"

# Only these 19 gait variables enter X and Y. Age metadata are excluded.
feature_cols = [
    "MoS_AP", "MoS_ML", "SPARC", "GVI", "Cadence", "StepWidth",
    "CV_StepWidth", "SI_StepWidth", "GaitSpeed", "CV_GaitSpeed",
    "StrideTime", "StrideLength", "SI_StrideLength", "DoubleSupportTime",
    "SI_DoubleSupportTime", "WalkRatio", "StepTime", "StanceTime", "SwingTime",
]
required_cols = [participant_col, surface_col, "AgeMonths", "AgeGroup"] + feature_cols
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns in the Excel file: {missing_cols}")
print("Gait variables used for PLSR:", feature_cols)
print("Excluded metadata: AgeMonths, AgeGroup")

df[participant_col] = df[participant_col].astype(str).str.strip()
df[surface_col] = df[surface_col].astype(str).str.strip().str.lower()

# Keep only the two English-labeled walking conditions.
valid_surfaces = {"even", "irregular"}
unexpected_surfaces = set(df[surface_col].dropna()) - valid_surfaces
if unexpected_surfaces:
    raise ValueError(f"Unexpected surface labels: {unexpected_surfaces}. Expected Even and Irregular.")
df = df[df[surface_col].isin(valid_surfaces)].reset_index(drop=True)

# Numeric conversion
for c in feature_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Keep only participants having both Even and Irregular observations
counts = df.groupby(participant_col)[surface_col].nunique()
valid_participants = counts[counts == 2].index
if len(valid_participants) != df[participant_col].nunique():
    raise ValueError("Some participants lack an Even or Irregular observation.")
df = df[df[participant_col].isin(valid_participants)].reset_index(drop=True)

# Check data integrity before reshaping: exactly one row per participant/surface.
if df.duplicated(subset=[participant_col, surface_col]).any():
    raise ValueError("Duplicate participant/surface rows found; please resolve before modeling.")

# Wide format: one row per participant
wide = df.pivot_table(
    index=participant_col,
    columns=surface_col,
    values=feature_cols,
    aggfunc="mean"
)

# Flatten multi-index columns
wide.columns = [f"{surf}_{feat}" for feat, surf in wide.columns]
wide = wide.reset_index()

X_cols = [f"even_{f}" for f in feature_cols]
y_cols = [f"irregular_{f}" for f in feature_cols]

X = wide[X_cols].copy()
Y = wide[y_cols].copy()
groups = wide[participant_col].copy()

print(f"Participants total: {len(wide)}")
print(f"Inputs (even_): {len(X_cols)} | Targets (irregular_): {len(y_cols)}")


# -----------------------
# PREPROCESSOR
# -----------------------
preprocess_scaled = ColumnTransformer(
    transformers=[
        ("num", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), X_cols)
    ],
    remainder="drop"
)


# -----------------------
# RUN MANY OUTER SPLITS
# -----------------------
all_rows = []
component_rows = []
explained_variance_rows = []

for split_seed in tqdm(SPLIT_SEEDS, desc="Outer splits", unit="split"):
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=split_seed)
    train_idx, test_idx = next(gss.split(X, Y, groups=groups))

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test  = X.iloc[test_idx].reset_index(drop=True)
    Y_train = Y.iloc[train_idx].reset_index(drop=True)
    Y_test  = Y.iloc[test_idx].reset_index(drop=True)

    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    groups_test  = groups.iloc[test_idx].reset_index(drop=True)

    # Safe upper bound for n_components in THIS split
    safe_max_comp = max(
        1,
        min(
            MAX_N_COMPONENTS,
            X_train.shape[1],
            Y_train.shape[1],
            X_train.shape[0] - 1
        )
    )

    # Safe number of inner folds
    n_train_groups = groups_train.nunique()
    inner_splits = max(2, min(INNER_CV_SPLITS, n_train_groups))

    pipe = Pipeline(steps=[
        ("prep", preprocess_scaled),
        ("model", PLSRegression())
    ])

    param_grid = {
        "model__n_components": list(range(1, safe_max_comp + 1))
    }

    inner_cv = GroupKFold(n_splits=inner_splits)

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring=SCORING,
        cv=inner_cv,
        n_jobs=-1,
        refit=True,
        return_train_score=False
    )

    # Tuning is done ONLY on training participants
    grid.fit(X_train, Y_train, groups=groups_train)

    best_estimator = grid.best_estimator_
    best_n_components = grid.best_params_["model__n_components"]
    best_cv_mae = -grid.best_score_

    # Capture auditable regression coefficients and other model parameters.
    # This does not change fitted coefficients or predictions.
    export_split_model(best_estimator, split_seed, best_n_components,
                       X_train, X_test, train_idx, test_idx,
                       X_cols, y_cols)

    # Predict untouched outer test set
    Y_pred = best_estimator.predict(X_test)

    # Save long predictions
    split_long = pd.DataFrame({
        "split_seed": split_seed,
        "participant": np.repeat(groups_test.to_numpy(), len(y_cols)),
        "target": np.tile(np.array(y_cols), len(groups_test)),
        "y_true": Y_test.to_numpy().reshape(-1),
        "y_pred_PLS": np.asarray(Y_pred).reshape(-1)
    })
    all_rows.append(split_long)

    # Save selected component information
    component_rows.append({
        "split_seed": split_seed,
        "best_n_components": best_n_components,
        "safe_max_components": safe_max_comp,
        "inner_cv_folds": inner_splits,
        "best_inner_cv_MAE": best_cv_mae,
        "n_train_participants": len(X_train),
        "n_test_participants": len(X_test),
        "n_predictors": len(X_cols),
        "n_targets": len(y_cols)
    })

    # Save explained variance by component
    ev = explained_variance_by_component(best_estimator, X_train, Y_train)
    ev.insert(0, "split_seed", split_seed)
    ev.insert(0, "best_n_components", best_n_components)
    explained_variance_rows.append(ev)


# -----------------------
# EXPORT CSV FILES: REGRESSION EQUATIONS AND LATENT PARAMETERS
# -----------------------
write_model_csvs()

# -----------------------
# CONCATENATE RESULTS
# -----------------------
df_all_splits = pd.concat(all_rows, ignore_index=True)
df_components = pd.DataFrame(component_rows)
df_explained = pd.concat(explained_variance_rows, ignore_index=True)


# -----------------------
# SAVE RAW SPLIT PREDICTIONS
# -----------------------
#df_all_splits.to_csv(OUT_ALL_SPLITS_CSV, index=False)
#df_all_splits.to_excel(OUT_ALL_SPLITS_XLSX, index=False)


# -----------------------
# MEAN PREDICTIONS ACROSS SPLITS
# -----------------------
df_mean = (
    df_all_splits
    .groupby(["participant", "target"], as_index=False)
    .agg({
        "y_true": "mean",
        "y_pred_PLS": "mean"
    })
)

df_mean.to_csv(OUT_MEAN_CSV, index=False)
#df_mean.to_excel(OUT_MEAN_XLSX, index=False)


# -----------------------
# COMPONENT AND EXPLAINED VARIANCE SUMMARIES
# -----------------------
component_summary = pd.DataFrame([{
    "median_best_n_components": df_components["best_n_components"].median(),
    "q1_best_n_components": df_components["best_n_components"].quantile(0.25),
    "q3_best_n_components": df_components["best_n_components"].quantile(0.75),
    "min_best_n_components": df_components["best_n_components"].min(),
    "max_best_n_components": df_components["best_n_components"].max(),
    "mean_best_n_components": df_components["best_n_components"].mean(),
    "sd_best_n_components": df_components["best_n_components"].std(),
    "mean_best_inner_cv_MAE": df_components["best_inner_cv_MAE"].mean(),
    "sd_best_inner_cv_MAE": df_components["best_inner_cv_MAE"].std(),
    "n_splits": df_components["split_seed"].nunique()
}])

explained_summary_by_component = (
    df_explained
    .groupby("component", as_index=False)
    .agg(
        X_cumulative_EV_mean=("X_cumulative_explained_variance_percent", "mean"),
        X_cumulative_EV_sd=("X_cumulative_explained_variance_percent", "std"),
        Y_cumulative_EV_mean=("Y_cumulative_explained_variance_percent", "mean"),
        Y_cumulative_EV_sd=("Y_cumulative_explained_variance_percent", "std"),
        X_incremental_EV_mean=("X_incremental_explained_variance_percent", "mean"),
        X_incremental_EV_sd=("X_incremental_explained_variance_percent", "std"),
        Y_incremental_EV_mean=("Y_incremental_explained_variance_percent", "mean"),
        Y_incremental_EV_sd=("Y_incremental_explained_variance_percent", "std"),
        n_splits=("split_seed", "count")
    )
)

#df_components.to_csv(OUT_COMPONENTS_CSV, index=False)
#df_components.to_excel(OUT_COMPONENTS_XLSX, index=False)

#component_summary.to_csv(OUT_COMPONENT_SUMMARY_CSV, index=False)
#component_summary.to_excel(OUT_COMPONENT_SUMMARY_XLSX, index=False)

#df_explained.to_csv(OUT_EV_LONG_CSV, index=False)
#df_explained.to_excel(OUT_EV_LONG_XLSX, index=False)

#explained_summary_by_component.to_csv(OUT_EV_SUMMARY_CSV, index=False)
#explained_summary_by_component.to_excel(OUT_EV_SUMMARY_XLSX, index=False)


# -----------------------
# FIGURE
# -----------------------
make_component_variance_figure(
    df_components=df_components,
    ev_summary=explained_summary_by_component,
    out_png=OUT_COMPONENT_FIG_PNG,
    #out_pdf=OUT_COMPONENT_FIG_PDF
)



# -----------------------
# SUMMARY
# -----------------------
mae_all_splits = np.mean(np.abs(df_all_splits["y_true"] - df_all_splits["y_pred_PLS"]))
mae_mean_preds = np.mean(np.abs(df_mean["y_true"] - df_mean["y_pred_PLS"]))

print("\nDONE")
print("Saved raw predictions:")
#print(" -", OUT_ALL_SPLITS_CSV)
#print(" -", OUT_ALL_SPLITS_XLSX)

print("\nSaved mean predictions across splits:")
#print(" -", OUT_MEAN_CSV)
#print(" -", OUT_MEAN_XLSX)

print("\nSummary:")
print(f"- Total outer splits: {len(SPLIT_SEEDS)}")
print(f"- Overall MAE across all raw split predictions: {mae_all_splits:.6f}")
print(f"- Overall MAE on mean predictions across splits: {mae_mean_preds:.6f}")

print("Selected PLS components summary:")
print(component_summary.to_string(index=False))

print("Explained variance summary by component:")
print(explained_summary_by_component.to_string(index=False))