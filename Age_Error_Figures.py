# -*- coding: utf-8 -*-
"""Plot age versus individual PLSR absolute prediction errors for 19 outcomes.

Run after Age_Group_Prediction_Analysis.py. No PLSR retraining is performed.
Exports two figures: logarithmic regression and arithmetic age-group MAE.
The fitted MAE is a descriptive OLS regression of absolute error on log(age).
Pointwise 95% percentile bands use 2,000 paired participant bootstrap resamples,
conditional on the existing averaged out-of-sample predictions. They do not
account for model-retraining uncertainty or multiplicity across outcomes.
The age-group figure uses the original MAE and 95% CI from
Age_Group_MAE_Detailed.csv (the source of Supplementary Table S3).
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BASE = Path(__file__).resolve().parent
N_BOOT = 2000
SEED = 20261127
DPI = 400
PANELS = [
    ('GaitSpeed', 'Gait speed', 'm/s', 'm/s'),
    ('StrideLength', 'Stride length', 'm', 'm'),
    ('WalkRatio', 'Walk ratio', 'cm min/step', 'cm·min·step⁻¹'),
    ('Cadence', 'Cadence', 'steps/min', 'steps·min⁻¹'),
    ('DoubleSupportTime', 'Double support time', '% gait cycle', '% gait cycle'),
    ('StanceTime', 'Stance time', 's', 's'),
    ('SwingTime', 'Swing time', 's', 's'),
    ('StepTime', 'Step time', 's', 's'),
    ('StrideTime', 'Stride time', 's', 's'),
    ('SPARC', 'SPARC', 'unitless', 'unitless'),
    ('StepWidth', 'Step width', 'cm', 'cm'),
    ('MoS_AP', 'MoS AP', 'mm', 'mm'),
    ('MoS_ML', 'MoS ML', 'mm', 'mm'),
    ('GVI', 'GVI', 'unitless', 'unitless'),
    ('CV_GaitSpeed', 'CV gait speed', '%', '%'),
    ('CV_StepWidth', 'CV step width', '%', '%'),
    ('SI_DoubleSupportTime', 'SI double support time', '%', '%'),
    ('SI_StrideLength', 'SI stride length', '%', '%'),
    ('SI_StepWidth', 'SI step width', '%', '%'),
]
VARIABLES = [p[0] for p in PANELS]
AGE_GROUPS = ['Young children', 'Children', 'Adolescents', 'Adults']

# Exact domain colors and classification from Statistic_from_PLS_Output.py
DOMAIN_COLORS = {'pace': 'red',
 'rhythm': 'orange',
 'dynamic_stability': 'purple',
 'variability': 'blue',
 'asymmetry': 'green',
 'other': 'gray'}
TARGET_TO_DOMAIN = {'GaitSpeed': 'pace',
 'StrideLength': 'pace',
 'StepLength': 'pace',
 'WalkRatio': 'pace',
 'Cadence': 'rhythm',
 'DoubleSupportTime': 'rhythm',
 'SingleSupportTime': 'rhythm',
 'StanceTime': 'rhythm',
 'SwingTime': 'rhythm',
 'StepTime': 'rhythm',
 'StrideTime': 'rhythm',
 'SPARC': 'rhythm',
 'StepWidth': 'dynamic_stability',
 'MoS_AP': 'dynamic_stability',
 'MoS_ML': 'dynamic_stability',
 'GVI': 'variability',
 'CV_GaitSpeed': 'variability',
 'CV_StepWidth': 'variability',
 'SI_DoubleSupportTime': 'asymmetry',
 'SI_StrideLength': 'asymmetry',
 'SI_StepWidth': 'asymmetry'}


def load_data(raw_path, errors_path):
    raw = pd.read_excel(raw_path, sheet_name='Raw_DATA')
    err = pd.read_csv(errors_path)
    for df in (raw, err):
        if df['Participant'].isna().any():
            raise ValueError('Missing participant identifiers.')
        df['Participant'] = df['Participant'].astype(str).str.strip()
    if raw[['Participant', 'AgeMonths']].isna().any().any():
        raise ValueError('Missing age or participant information.')
    ages = raw[['Participant', 'AgeMonths']].drop_duplicates()
    if ages['Participant'].duplicated().any():
        raise ValueError('Inconsistent age between observations of a participant.')
    if len(ages) != 80:
        raise ValueError(f'Expected 80 participants, found {len(ages)}.')
    if err.duplicated(['Participant', 'Variable']).any():
        raise ValueError('Duplicate participant-variable prediction errors.')
    if set(err['Variable']) != set(VARIABLES):
        raise ValueError('Unexpected variable names in the error CSV.')
    if set(err['Participant']) != set(ages['Participant']):
        raise ValueError('Participant IDs differ between raw data and error CSV.')
    for variable, _, expected_unit, _ in PANELS:
        actual = set(err.loc[err.Variable.eq(variable), 'Unit'])
        if actual != {expected_unit}:
            raise ValueError(f'Unexpected unit for {variable}: {actual}')
    observed = err['Observed_Irregular'].to_numpy(float)
    predicted = err['PLSR_OutOfSample_Prediction'].to_numpy(float)
    absolute = err['PLSR_Absolute_Error'].to_numpy(float)
    if not np.allclose(absolute, np.abs(observed - predicted), rtol=1e-9, atol=1e-12):
        raise ValueError('Saved absolute errors do not match observed/predicted values.')
    # One row per participant, one column per variable. The same ordering
    # is used for bootstrap sampling in every panel.
    wide = err.pivot(index='Participant', columns='Variable', values='PLSR_Absolute_Error')
    wide = wide.reindex(columns=VARIABLES).sort_index()
    x = ages.set_index('Participant').loc[wide.index, 'AgeMonths'].to_numpy(float) / 12
    y = wide.to_numpy(float)
    if y.shape != (80, 19) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError('Expected 80 x 19 finite, nonnegative absolute errors.')
    if not np.isfinite(x).all() or (x <= 0).any() or np.unique(x).size < 2:
        raise ValueError('Ages must be finite and positive, with at least two distinct ages.')
    participant_groups = err[['Participant', 'AgeGroup']].drop_duplicates()
    if participant_groups['Participant'].duplicated().any():
        raise ValueError('Inconsistent age-group assignments across errors.')
    groups = participant_groups.set_index('Participant').loc[wide.index, 'AgeGroup'].to_numpy()
    raw_groups = raw[['Participant', 'AgeGroup']].drop_duplicates()
    if raw_groups['Participant'].duplicated().any():
        raise ValueError('Inconsistent age-group assignments in raw data.')
    raw_group_values = raw_groups.set_index('Participant').loc[wide.index, 'AgeGroup']
    if not np.array_equal(raw_group_values.str.strip().str.casefold().to_numpy(),
                          pd.Series(groups).str.strip().str.casefold().to_numpy()):
        raise ValueError('Age groups differ between raw data and errors.')
    if set(groups) != set(AGE_GROUPS):
        raise ValueError('Unexpected age groups in participant error table.')
    return x, y, groups


def load_group_summary(path, x, y, groups):
    """Use the exact saved arithmetic MAEs and bootstrap CIs; validate against errors."""
    table = pd.read_csv(path)
    table = table.loc[table.AgeGroup.isin(AGE_GROUPS)].copy()
    if len(table) != len(AGE_GROUPS) * len(VARIABLES) or table.duplicated(['AgeGroup', 'Variable']).any():
        raise ValueError('Expected exactly one summary row per age group and variable.')
    ordered = pd.MultiIndex.from_product([AGE_GROUPS, VARIABLES], names=['AgeGroup', 'Variable'])
    table = table.set_index(['AgeGroup', 'Variable']).reindex(ordered)
    age_centers = np.array([x[groups == g].mean() for g in AGE_GROUPS])
    actual_counts = np.array([(groups == g).sum() for g in AGE_GROUPS])
    counts = table.N.to_numpy(float).reshape(4, 19)
    if not np.array_equal(counts, np.broadcast_to(actual_counts[:, None], (4, 19))):
        raise ValueError('Age-group sample sizes do not match the saved summary.')
    mean, low, high = [table[c].to_numpy(float).reshape(4, 19) for c in
                       ['PLSR_MAE', 'PLSR_MAE_CI_Low', 'PLSR_MAE_CI_High']]
    computed = np.stack([y[groups == g].mean(axis=0) for g in AGE_GROUPS])
    if not np.allclose(mean, computed, rtol=1e-9, atol=1e-12):
        raise ValueError('Saved MAE does not match arithmetic mean of participant errors.')
    if not (np.isfinite(low).all() and np.isfinite(high).all() and
            (low >= 0).all() and (low <= mean).all() and (high >= mean).all()):
        raise ValueError('Invalid age-group confidence intervals.')
    print('Verified all 76 age-group MAEs against the participant errors.')
    return age_centers, mean, low, high


def fit_mae(x, y, grid):
    """Fit y = intercept + slope * log(age), for all variables."""
    design = np.column_stack((np.ones(len(x)), np.log(x)))
    grid_design = np.column_stack((np.ones(len(grid)), np.log(grid)))
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    return grid_design @ coef


def bootstrap_band(x, y, grid):
    rng = np.random.default_rng(SEED)
    curves = []
    while len(curves) < N_BOOT:
        idx = rng.integers(0, len(x), size=len(x))
        if np.unique(x[idx]).size < 2:
            continue
        curves.append(fit_mae(x[idx], y[idx], grid))
    lower, upper = np.quantile(np.stack(curves), [0.025, 0.975], axis=0)
    return lower, upper


def make_figure(x, y, out, group_summary=None):
    out.mkdir(parents=True, exist_ok=True)
    is_group = group_summary is not None
    if is_group:
        centers, trend, lower, upper = group_summary
    else:
        grid = np.linspace(x.min(), x.max(), 250)
        trend = fit_mae(x, y, grid)
        lower, upper = bootstrap_band(x, y, grid)
    # OLS can produce negative fitted means/bounds even though absolute
    # error is nonnegative. Keep the unmodified estimates for the analysis;
    # clip only the display at zero and explicitly warn if a fit crosses it.
    if (trend < 0).any():
        print('Warning: a fitted mean is negative; consider a positive-link model.')
    fig, axes = plt.subplots(5, 4, figsize=(15, 15), sharex=True)
    axes = axes.ravel()
    for i, (variable, name, _, unit) in enumerate(PANELS):
        ax = axes[i]
        color = DOMAIN_COLORS[TARGET_TO_DOMAIN[variable]]
        if not is_group:
            ax.fill_between(grid, np.maximum(0, lower[:, i]), np.maximum(0, upper[:, i]),
                            color=color, alpha=0.17, linewidth=0, zorder=1)
        ax.scatter(x, y[:, i], s=17, alpha=0.38 if is_group else 0.63, color=color,
                   edgecolors='none', zorder=2)
        if is_group:
            # Group mean age on x; arithmetic MAE and original CI on y.
            ax.errorbar(centers, trend[:, i],
                        yerr=np.vstack((trend[:, i]-lower[:, i], upper[:, i]-trend[:, i])),
                        fmt='o-', color=color, lw=1.9, markersize=5.5,
                        markeredgecolor='white', markeredgewidth=0.65,
                        elinewidth=1.5, capsize=3.5, capthick=1.5, zorder=3)
        else:
            ax.plot(grid, np.maximum(0, trend[:, i]), color=color, lw=1.9, zorder=3)
        ax.set_title(f'{name} ({unit})', fontsize=11, fontweight='bold', pad=8)
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, max(30, np.ceil(x.max()/5)*5))
        ax.set_xticks(np.arange(0, np.ceil(x.max()/5)*5+1, 5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis='both', labelsize=9, labelbottom=True, length=3)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='0.88', lw=0.7)
        ax.set_axisbelow(True)
        if i % 4 == 0:
            ax.set_ylabel('Absolute error', fontsize=10)
        if i >= 15:  # bottom row, plus the panel above the unused last cell
            ax.set_xlabel('Age (years)', fontsize=10)
    # The unused twentieth panel is left blank; explain colors in the caption.
    axes[-1].axis('off')
    fig.suptitle('Age and irregular-surface gait prediction error', fontsize=18,
                 fontweight='bold', y=.985)
    method = 'Age-group MAE' if is_group else 'Logarithmic regression'
    fig.text(.5, .956, f'{method} · N = {len(x)} participants per outcome',
             ha='center', fontsize=11)
    fig.tight_layout(rect=[.015, .015, .99, .94], h_pad=2.0, w_pad=1.7)
    stem = 'Age_vs_MAE_19_Panels' if is_group else 'Age_vs_Absolute_Error_19_Panels'
    png = out / (stem + '.png')
    svg = out / (stem + '.svg')
    fig.savefig(png, dpi=DPI, bbox_inches='tight', facecolor='white')
    fig.savefig(svg, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    for i, (v, _, _, unit) in enumerate(PANELS):
        print(f'{v:24s} N={len(x)}  pooled MAE={y[:, i].mean():.6g} {unit}')
    print(f'\nSaved:\n{png}\n{svg}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=BASE/'Raw_DATA.xlsx')
    parser.add_argument('--errors', type=Path, default=BASE/'Age_Group_Prediction_Output'/'Age_Group_Participant_Errors.csv')
    parser.add_argument('--summary', type=Path, default=BASE/'Age_Group_Prediction_Output'/'Age_Group_MAE_Detailed.csv')
    parser.add_argument('--output', type=Path, default=BASE/'Age_Error_Figures')
    args = parser.parse_args()
    x, y, groups = load_data(args.data, args.errors)
    summary = load_group_summary(args.summary, x, y, groups)
    make_figure(x, y, args.output)
    make_figure(x, y, args.output, group_summary=summary)


if __name__ == '__main__':
    main()
