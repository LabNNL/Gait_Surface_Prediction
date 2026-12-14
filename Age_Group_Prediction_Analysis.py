# -*- coding: utf-8 -*-
"""Exploratory age-specific performance of the existing pooled PLSR model.

Place this file next to PLS.py and Raw_DATA.xlsx, then run it.
Dependencies: numpy, pandas, openpyxl.

Uses the participant-level mean out-of-sample predictions already exported
by PLS.py. No models are fitted or modified. The naive prediction is the
same participant's corresponding even-surface measurement.

95% percentile CIs use 2,000 participant-level paired bootstrap resamples
within each subgroup (fixed seed). They quantify uncertainty conditional on
saved predictions, not uncertainty from retraining the model. The analysis
is descriptive; it does not test differences between age groups.
"""
from pathlib import Path
from html import escape
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / 'Raw_DATA.xlsx'
PRED = BASE / 'PLS_Output' / 'mean_predictions_PLS_tuned_across_splits_long.csv'
OUT = BASE / 'Age_Group_Prediction_Output'
N_BOOT = 2000
SEED = 20261124
GROUPS = ['Young children', 'Children', 'Adolescents', 'Adults']
EXPECTED_N = dict(zip(GROUPS, [16, 24, 16, 24]))
DOMAINS = {
    'Pace': ['GaitSpeed', 'StrideLength', 'WalkRatio'],
    'Rhythm': ['Cadence', 'DoubleSupportTime', 'StanceTime', 'SwingTime', 'StepTime', 'StrideTime', 'SPARC'],
    'Dynamic stability': ['StepWidth', 'MoS_AP', 'MoS_ML'],
    'Variability': ['GVI', 'CV_GaitSpeed', 'CV_StepWidth'],
    'Asymmetry': ['SI_DoubleSupportTime', 'SI_StrideLength', 'SI_StepWidth'],
}
VARIABLES = [v for vs in DOMAINS.values() for v in vs]
DOMAIN = {v: d for d, vs in DOMAINS.items() for v in vs}
UNITS = dict(zip(VARIABLES, ['m/s', 'm', 'cm min/step', 'steps/min', '% gait cycle', 's', 's', 's', 's', 'unitless', 'cm', 'mm', 'mm', 'unitless', '%', '%', '%', '%', '%']))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_predictions():
    raw = pd.read_excel(RAW, sheet_name='Raw_DATA')
    pred = pd.read_csv(PRED)
    required_raw = {'Participant', 'Surface', 'AgeGroup', *VARIABLES}
    required_pred = {'participant', 'target', 'y_true', 'y_pred_PLS'}
    require(required_raw.issubset(raw.columns), f'Missing raw columns: {required_raw - set(raw.columns)}')
    require(required_pred.issubset(pred.columns), f'Missing prediction columns: {required_pred - set(pred.columns)}')
    require(not raw[['Participant', 'Surface', 'AgeGroup']].isna().any().any(), 'Missing raw participant metadata')
    require(not pred[['participant', 'target']].isna().any().any(), 'Missing prediction identifiers')
    raw['Participant'] = raw['Participant'].astype(str).str.strip()
    raw['Surface'] = raw['Surface'].astype(str).str.strip().str.lower()
    # The original workbook uses lowercase "children". Standardize display labels.
    group_map = {g.lower(): g for g in GROUPS}
    raw['AgeGroup'] = raw['AgeGroup'].astype(str).str.strip().str.lower().map(group_map)
    require(raw.AgeGroup.notna().all(), 'Unknown age-group label in raw data')
    require(set(raw.Surface) == {'even', 'irregular'}, 'Expected Even and Irregular surfaces')
    require(not raw.duplicated(['Participant', 'Surface']).any(), 'Duplicate participant/surface rows')
    even = raw.loc[raw.Surface.eq('even')].set_index('Participant').sort_index()
    irregular = raw.loc[raw.Surface.eq('irregular')].set_index('Participant').sort_index()
    require(even.index.equals(irregular.index), 'Participant sets differ between surfaces')
    require(even.AgeGroup.equals(irregular.AgeGroup), 'Age group differs between surfaces')
    require(even.AgeGroup.value_counts().to_dict() == EXPECTED_N, 'Unexpected age-group sample sizes; verify dataset version')
    pred['participant'] = pred['participant'].astype(str).str.strip()
    pred['target'] = pred['target'].astype(str).str.strip()
    require(set(pred.target) == {'irregular_' + v for v in VARIABLES}, 'Unexpected prediction target names')
    require(not pred.duplicated(['participant', 'target']).any(), 'Duplicate saved predictions')
    require(len(pred) == len(even) * len(VARIABLES), 'Incomplete prediction table')
    rows = []
    for v in VARIABLES:
        p = pred.loc[pred.target.eq('irregular_' + v)].set_index('participant').sort_index()
        require(p.index.equals(even.index), f'Participant mismatch for {v}')
        y = irregular[v].to_numpy(float)
        naive = even[v].to_numpy(float)
        pls = p.y_pred_PLS.to_numpy(float)
        truth = p.y_true.to_numpy(float)
        require(np.isfinite(np.column_stack([y, naive, pls, truth])).all(), f'Non-finite values for {v}')
        require(np.allclose(y, truth, rtol=1e-6, atol=1e-6), f'Raw irregular values disagree with prediction truths for {v}')
        rows.append(pd.DataFrame({'Participant': even.index, 'AgeGroup': even.AgeGroup.to_numpy(),
                                  'Domain': DOMAIN[v], 'Variable': v, 'Unit': UNITS[v],
                                  'Observed_Irregular': y, 'Naive_Even_Estimate': naive,
                                  'PLSR_OutOfSample_Prediction': pls,
                                  'Naive_Absolute_Error': np.abs(naive-y),
                                  'PLSR_Absolute_Error': np.abs(pls-y)}))
    return pd.concat(rows, ignore_index=True)


def summarize(data, group, variable, bootstrap_indices):
    d = data.loc[data.Variable.eq(variable)].sort_values('Participant')
    n = len(d)
    e_pls = d.PLSR_Absolute_Error.to_numpy(float)
    e_naive = d.Naive_Absolute_Error.to_numpy(float)
    p, b = e_pls.mean(), e_naive.mean()
    # Resample the same participants for both methods: paired comparison.
    bp = e_pls[bootstrap_indices].mean(axis=1)
    bn = e_naive[bootstrap_indices].mean(axis=1)
    def ci(x):
        return np.quantile(x, [0.025, 0.975])
    p_lo, p_hi = ci(bp)
    b_lo, b_hi = ci(bn)
    delta_lo, delta_hi = ci(bn - bp)
    return {'Domain': DOMAIN[variable], 'Variable': variable, 'Unit': UNITS[variable],
            'AgeGroup': group, 'N': n,
            'PLSR_MAE': p, 'PLSR_MAE_CI_Low': p_lo, 'PLSR_MAE_CI_High': p_hi,
            'Naive_MAE': b, 'Naive_MAE_CI_Low': b_lo, 'Naive_MAE_CI_High': b_hi,
            'MAE_Improvement_Naive_minus_PLSR': b-p,
            'Improvement_CI_Low': delta_lo, 'Improvement_CI_High': delta_hi,
            'Relative_MAE_Reduction_pct': 100*(b-p)/b if b>0 else np.nan,
            'PLSR_Bias_Predicted_minus_Observed': (d.PLSR_OutOfSample_Prediction-d.Observed_Irregular).mean(),
            'Naive_Bias_Predicted_minus_Observed': (d.Naive_Even_Estimate-d.Observed_Irregular).mean()}



# Manuscript-friendly parameter names; values and units are unchanged.
DISPLAY = {
    'GaitSpeed': 'Gait speed', 'StrideLength': 'Stride length',
    'WalkRatio': 'Walk ratio', 'Cadence': 'Cadence',
    'DoubleSupportTime': 'Double support time', 'StanceTime': 'Stance time',
    'SwingTime': 'Swing time', 'StepTime': 'Step time', 'StrideTime': 'Stride time',
    'SPARC': 'SPARC', 'StepWidth': 'Step width', 'MoS_AP': 'MoS AP',
    'MoS_ML': 'MoS ML', 'GVI': 'GVI', 'CV_GaitSpeed': 'CV of gait speed',
    'CV_StepWidth': 'CV of step width', 'SI_DoubleSupportTime': 'SI of double support time',
    'SI_StrideLength': 'SI of stride length', 'SI_StepWidth': 'SI of step width',
}


def export_supplementary_table(results):
    """Export copy-ready HTML and flat CSV, with MAE (95% CI) in each cell."""
    lookup = results.set_index(['Variable', 'AgeGroup'], verify_integrity=True)
    groups = [(g, int(lookup.loc[(VARIABLES[0], g), 'N'])) for g in GROUPS]
    group_headers = [f'{g} (n = {n})' for g, n in groups]
    methods = [('PLSR', 'PLSR'), ('Naïve', 'Naive')]
    columns = ['Domain', 'Parameter (unit)'] + [
        f'{gh} — {label}' for gh in group_headers for label, _ in methods]
    records = []
    for v in VARIABLES:
        # Three decimals for small spatial/temporal values, two elsewhere.
        decimals = 3 if UNITS[v] in {'m/s', 'm', 's', 'cm min/step'} else 2
        unit = UNITS[v].replace('cm min/step', 'cm·min/step')
        name = DISPLAY[v] if unit == 'unitless' else f'{DISPLAY[v]} ({unit})'
        row = [DOMAIN[v], name]
        for g, _ in groups:
            r = lookup.loc[(v, g)]
            for _, key in methods:
                m, lo, hi = (float(r[f'{key}_MAE{suffix}']) for suffix in
                             ('', '_CI_Low', '_CI_High'))
                row.append(f'{m:.{decimals}f} ({lo:.{decimals}f}–{hi:.{decimals}f})')
        records.append(row)
    table = pd.DataFrame(records, columns=columns)
    table.to_csv(OUT / 'Supplementary_Table_S3.csv', index=False, encoding='utf-8-sig')

    # HTML provides true two-level headers and can be copied into Word as a table.
    caption = ('Supplementary Table S3. Age-specific prediction performance of PLSR and '
               'the naïve baseline across 19 gait parameters, expressed as MAE with 95% '
               'bootstrap confidence intervals.')
    note = ('Values are MAE (95% CI), in the original measurement units. '
            'CIs were obtained from 2,000 participant-level paired bootstrap resamples '
            'within each age group. PLSR = partial least squares regression; '
            'MAE = mean absolute error; CI = confidence interval; '
            'SPARC = spectral arc length; MoS = margin of stability; '
            'AP = anteroposterior; ML = mediolateral; GVI = gait variability index; '
            'CV = coefficient of variation; SI = symmetry index. '
            'Naïve predictions use the corresponding even-surface measurements.')
    parts = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">',
             '<title>Supplementary Table S3</title>',
             '<style>body{font-family:Arial,sans-serif;margin:24px;color:#111}'
             'table{border-collapse:collapse;font-size:10pt;width:100%}'
             'th,td{padding:6px 7px;border:1px solid #ccc;vertical-align:middle}'
             'th{background:#eef1f4;font-weight:bold;text-align:center}'
             'td.num{text-align:center;white-space:nowrap}'
             'td.domain{font-weight:bold;background:#f5f6f7}'
             'td.param{min-width:115px}tr.start td{border-top:1.5px solid #777}'
             'caption{text-align:left;font-size:11pt;font-weight:bold;margin-bottom:9px}'
             'p.note{font-size:9pt;line-height:1.4} '
             '@page{size:A4 landscape;margin:10mm}@media print{body{margin:0} '
             'table{font-size:8pt}th,td{padding:3px}thead{display:table-header-group}}'
             '</style></head><body><table>',
             f'<caption>{escape(caption)}</caption><thead><tr>',
             '<th rowspan="2" scope="col">Domain</th><th rowspan="2" scope="col">Parameter (unit)</th>']
    parts.extend(f'<th colspan="2" scope="colgroup">{escape(gh)}</th>' for gh in group_headers)
    parts.append('</tr><tr>')
    parts.extend(f'<th scope="col">{escape(label)}</th>' for _ in groups for label, _ in methods)
    parts.append('</tr></thead><tbody>')
    previous = None
    for row in records:
        domain, name, *vals = row
        start = domain != previous
        parts.append('<tr class="start">' if start else '<tr>')
        if start:
            parts.append(f'<td class="domain" rowspan="{len(DOMAINS[domain])}">{escape(domain)}</td>')
        parts.append(f'<td class="param">{escape(name)}</td>')
        parts.extend(f'<td class="num">{escape(val)}</td>' for val in vals)
        parts.append('</tr>')
        previous = domain
    parts.append(f'</tbody></table><p class="note">{escape(note)}</p></body></html>')
    (OUT / 'Supplementary_Table_S3.html').write_text('\n'.join(parts), encoding='utf-8')
    print('Copy-ready supplementary table: Supplementary_Table_S3.html / .csv')


def main():
    data = load_predictions()
    OUT.mkdir(exist_ok=True)
    rows = []
    for i, group in enumerate(['Pooled', *GROUPS]):
        subset = data if group == 'Pooled' else data.loc[data.AgeGroup.eq(group)]
        n = subset.Participant.nunique()
        # Use the same resampled participant indices across outcomes within a group.
        idx = np.random.default_rng(SEED+i).integers(0, n, size=(N_BOOT, n))
        for v in VARIABLES:
            rows.append(summarize(subset, group, v, idx))
    results = pd.DataFrame(rows)
    sub = results.loc[results.AgeGroup.ne('Pooled')].copy()
    wide = results.pivot(index='Variable', columns='AgeGroup', values='PLSR_MAE').reindex(index=VARIABLES, columns=['Pooled', *GROUPS])
    # Count maxima only among the four subgroups; flag exact/near ties explicitly.
    values = wide[GROUPS].to_numpy()
    maxima = np.isclose(values, values.max(axis=1, keepdims=True), rtol=1e-12, atol=1e-12)
    wide.insert(0, 'Domain', [DOMAIN[v] for v in wide.index])
    wide.insert(1, 'Unit', [UNITS[v] for v in wide.index])
    wide['Highest_MAE_Group'] = ['; '.join(g for g, hit in zip(GROUPS, m) if hit) for m in maxima]
    summary = pd.DataFrame([{'AgeGroup': g, 'N': EXPECTED_N[g], 'Parameters': len(VARIABLES),
                             'Parameters_with_lower_PLSR_MAE': int((sub.loc[sub.AgeGroup.eq(g), 'MAE_Improvement_Naive_minus_PLSR'] > 0).sum()),
                             'Parameters_with_highest_PLSR_MAE_including_ties': int(maxima[:,i].sum())}
                            for i,g in enumerate(GROUPS)])
    results.to_csv(OUT/'Age_Group_MAE_Detailed.csv', index=False)
    wide.to_csv(OUT/'Age_Group_PLSR_MAE_Wide.csv')
    summary.to_csv(OUT/'Age_Group_Summary.csv', index=False)
    data.to_csv(OUT/'Age_Group_Participant_Errors.csv', index=False)
    export_supplementary_table(results)
    print('\nAge-specific MAE (original measurement units):\n')
    print(wide.round(4).to_string())
    print('\nSummary:\n' + summary.to_string(index=False))
    print(f'\nSaved five CSV files and one HTML table in: {OUT}')
    print('95% CIs are conditional on the saved predictions; no models retrained.')


if __name__ == '__main__':
    main()
