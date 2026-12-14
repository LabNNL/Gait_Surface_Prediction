# -*- coding: utf-8 -*-
"""Compare identity/naive even-surface baseline to existing held-out PLSR predictions.

The naive baseline estimates each irregular gait outcome with the same
participant's corresponding even-surface measurement (identity prediction).
It does NOT use any irregular-surface measurement for estimation.

Outputs:
 Naive_Baseline_Output/Naive_vs_PLSR_19_variables.csv
 Naive_Baseline_Output/Naive_Participant_Predictions.csv
 Naive_Baseline_Output/PLSR_vs_Naive_Relative_MAE_Reduction.png
 Naive_Baseline_Output/PLSR_vs_Naive_Relative_MAE_Reduction.svg

ICC(A,1) 95% confidence intervals: 2000 participant-paired percentile
bootstrap replicates with fixed RNG seeds; descriptive uncertainty conditional
on the observed averaged out-of-sample PLSR predictions, not a full nested
retraining bootstrap. Naive and PLSR are evaluated on exactly the same people.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Save figures without requiring a display
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
INPUT = BASE / 'Raw_DATA.xlsx'
PLS_INPUT = BASE / 'PLS_Output' / 'mean_predictions_PLS_tuned_across_splits_long.csv'
OUT = BASE / 'Naive_Baseline_Output'
OUT.mkdir(exist_ok=True)
FEATURES = [
    'MoS_AP','MoS_ML','SPARC','GVI','Cadence','StepWidth','CV_StepWidth',
    'SI_StepWidth','GaitSpeed','CV_GaitSpeed','StrideTime','StrideLength',
    'SI_StrideLength','DoubleSupportTime','SI_DoubleSupportTime','WalkRatio',
    'StepTime','StanceTime','SwingTime'
]
DOMAIN = {
    'pace': ['GaitSpeed','StrideLength','WalkRatio'],
    'rhythm': ['Cadence','DoubleSupportTime','StanceTime','SwingTime','StepTime','StrideTime','SPARC'],
    'dynamic stability': ['MoS_AP','MoS_ML','StepWidth'],
    'variability': ['GVI','CV_GaitSpeed','CV_StepWidth'],
    'asymmetry': ['SI_DoubleSupportTime','SI_StrideLength','SI_StepWidth']
}
DOMAIN_LOOKUP = {key:group for group,names in DOMAIN.items() for key in names}
BOOTSTRAPS = 2000
SEED = 20261022


def icc_a1(obs, pred):
    """ICC(A,1), two-way mixed-effects, absolute agreement, single measure."""
    a = np.column_stack((obs, pred)).astype(float)
    n,k = a.shape
    if n < 3: return float('nan')
    grand = a.mean()
    rm = a.mean(axis=1)
    cm = a.mean(axis=0)
    ss_rows = k * ((rm-grand)**2).sum()
    ss_cols = n * ((cm-grand)**2).sum()
    ss_err = ((a-rm[:,None]-cm[None,:]+grand)**2).sum()
    ms_rows = ss_rows/(n-1)
    ms_cols = ss_cols/(k-1)
    ms_err = ss_err/((n-1)*(k-1))
    denom = ms_rows+(k-1)*ms_err+k*(ms_cols-ms_err)/n
    return float((ms_rows-ms_err)/denom) if denom>0 else float('nan')


def metrics(obs, pred):
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if len(obs)!=len(pred) or len(obs)<3 or not np.isfinite(obs).all() or not np.isfinite(pred).all():
        raise ValueError('Invalid or incomplete observed/predicted pairs')
    sst = np.square(obs-obs.mean()).sum()
    return {'MAE': float(np.abs(obs-pred).mean()),
            'R2': float(1-np.square(obs-pred).sum()/sst) if sst>0 else float('nan'),
            'ICC_A1':icc_a1(obs,pred)}


def ci_95(obs,pred,seed):
    rng = np.random.default_rng(seed)
    n = len(obs)
    values = np.array([icc_a1(obs[idx], pred[idx]) for idx in
                       (rng.integers(0,n,n) for _ in range(BOOTSTRAPS))])
    values = values[np.isfinite(values)]
    if len(values)<BOOTSTRAPS*0.9:raise ValueError('Too many invalid bootstrap ICCs')
    return [float(x) for x in np.quantile(values,[0.025,0.975])]



# Display names used in the figure; input column names remain unchanged.
FIGURE_LABELS = {
    'MoS_AP': 'MoS AP',
    'MoS_ML': 'MoS ML',
    'SPARC': 'SPARC',
    'GVI': 'GVI',
    'Cadence': 'Cadence',
    'StepWidth': 'Step Width',
    'CV_StepWidth': 'CV Step Width',
    'SI_StepWidth': 'SI Step Width',
    'GaitSpeed': 'Gait Speed',
    'CV_GaitSpeed': 'CV Gait Speed',
    'StrideTime': 'Stride Time',
    'StrideLength': 'Stride Length',
    'SI_StrideLength': 'SI Stride Length',
    'DoubleSupportTime': 'Double Support Time',
    'SI_DoubleSupportTime': 'SI Double Support Time',
    'WalkRatio': 'Walk Ratio',
    'StepTime': 'Step Time',
    'StanceTime': 'Stance Time',
    'SwingTime': 'Swing Time',
}

def export_relative_mae_figure(results, output_dir):
    """Export slide-ready bar chart: (naive MAE - PLSR MAE) / naive MAE * 100.

    Positive = lower MAE with PLSR; negative = lower MAE with naive baseline.
    Compute with UNROUNDED values; rounding can hide small improvements.
    """
    required = {'Variable', 'Naive_MAE', 'PLSR_MAE'}
    if not required.issubset(results.columns):
        raise ValueError('Missing columns for figure: ' + str(required - set(results.columns)))

    plot_data = results[['Variable', 'Naive_MAE', 'PLSR_MAE']].copy()
    if (plot_data['Naive_MAE'] <= 0).any():
        raise ValueError('Naive MAE must be strictly positive for relative percentages')
    plot_data['Relative_reduction_pct'] = (
        100.0 * (plot_data['Naive_MAE'] - plot_data['PLSR_MAE']) / plot_data['Naive_MAE']
    )
    plot_data = plot_data.sort_values('Relative_reduction_pct', ascending=False)

    labels = [FIGURE_LABELS.get(v, v) for v in plot_data['Variable']]
    values = plot_data['Relative_reduction_pct'].to_numpy(dtype=float)
    teal, orange = '#118f88', '#df925b'
    colors = [teal if value >= 0 else orange for value in values]
    navy = '#213c54'

    fig, ax = plt.subplots(figsize=(13.0, 7.7), facecolor='white')
    fig.subplots_adjust(left=0.245, right=0.965, top=0.96, bottom=0.105)
    y = np.arange(len(values))
    ax.barh(y, values, height=0.69, color=colors, edgecolor='none', zorder=3)
    ax.set_yticks(y, labels=labels, fontsize=11, color=navy)
    ax.invert_yaxis()  # Best improvement at the top
    ax.set_xlabel('Relative reduction in MAE vs. naive baseline (%)', fontsize=12, color=navy)

    # Thin reference at zero, subtle gridlines, and enough room for labels.
    ax.axvline(0, color=navy, linewidth=1.3, zorder=4)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#e5ebef', linewidth=0.85)
    ax.tick_params(axis='x', colors='#5f7182', labelsize=11)
    ax.tick_params(axis='y', colors='#5f7182', length=0)
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color('#cdd8e1')
    ax.spines['bottom'].set_linewidth(0.8)
    xmin = min(-23.0, np.floor(values.min() / 5) * 5 - 6)
    xmax = max(90.0, np.ceil(values.max() / 5) * 5 + 7)
    ax.set_xlim(xmin, xmax)
    ax.set_xticks(np.arange(-20, int(xmax) + 1, 20))
    for ypos, val in zip(y, values):
        text_x = val + (1.3 if val >= 0 else -1.3)
        ax.text(text_x, ypos, f'{val:+.1f}%', va='center',
                ha='left' if val >= 0 else 'right', color=navy, fontsize=10.5)

    png_path = output_dir / 'PLSR_vs_Naive_Relative_MAE_Reduction.png'
    svg_path = output_dir / 'PLSR_vs_Naive_Relative_MAE_Reduction.svg'
    fig.savefig(png_path, dpi=300, facecolor='white', bbox_inches='tight', pad_inches=0.13)
    # Keep text as editable vector text in SVG rather than converting it to paths.
    with plt.rc_context({'svg.fonttype': 'none'}):
        fig.savefig(svg_path, facecolor='white', bbox_inches='tight', pad_inches=0.13)
    plt.close(fig)
    return png_path, svg_path


def main():
    raw = pd.read_excel(INPUT)
    must = ['Participant','Surface',*FEATURES]
    missing = set(must)-set(raw.columns)
    if missing:raise ValueError('Missing raw workbook columns: '+str(missing))
    raw['Participant']=raw['Participant'].astype(str).str.strip()
    raw['Surface']=raw['Surface'].astype(str).str.strip().str.lower()
    if set(raw.Surface)!={'even','irregular'}:
        raise ValueError('Expected exactly Even/Irregular labels in Surface')
    if raw.duplicated(['Participant','Surface']).any():raise ValueError('Duplicate participant/surface')
    if raw.Participant.nunique()!=80 or len(raw)!=160:raise ValueError('Expected 80 participants x two surfaces')
    even = raw[raw.Surface=='even'].set_index('Participant')
    irregular = raw[raw.Surface=='irregular'].set_index('Participant')
    if set(even.index)!=set(irregular.index):raise ValueError('Unmatched participants')
    pls = pd.read_csv(PLS_INPUT)
    pls['participant'] = pls['participant'].astype(str).str.strip()
    if pls.duplicated(['participant','target']).any():raise ValueError('Duplicate PLS participant-target')
    if len(pls)!=80*19:raise ValueError('Expected 80 x 19 PLSR predictions')
    rows=[]
    participant_rows=[]
    for j,f in enumerate(FEATURES):
        t='irregular_'+f
        p = pls[pls.target==t].set_index('participant')
        if len(p)!=80 or set(p.index)!=set(even.index):raise ValueError('Missing PLSR predictions for '+t)
        ix = sorted(even.index)
        x = even.loc[ix,f].to_numpy(float)
        y = irregular.loc[ix,f].to_numpy(float)
        yp = p.loc[ix,'y_pred_PLS'].to_numpy(float)
        yp_true = p.loc[ix,'y_true'].to_numpy(float)
        if not np.allclose(y,yp_true,rtol=1e-6,atol=1e-6):
            raise ValueError('Raw irregular measurements do not match saved PLSR truths for '+t)
        naive=metrics(y,x)
        pred=metrics(y,yp)
        naive_ci=ci_95(y,x,SEED+2*j)
        pls_ci=ci_95(y,yp,SEED+2*j+1)
        rows.append({'Domain':DOMAIN_LOOKUP[f],'Variable':f,'N':80,
                     'Naive_MAE':naive['MAE'],'PLSR_MAE':pred['MAE'],
                     'MAE_Improvement_Naive_minus_PLSR':naive['MAE']-pred['MAE'],
                     'Naive_R2':naive['R2'],'PLSR_R2':pred['R2'],
                     'Naive_ICC_A1':naive['ICC_A1'],
                     'Naive_ICC_CI_Low':naive_ci[0], 'Naive_ICC_CI_High':naive_ci[1],
                     'PLSR_ICC_A1':pred['ICC_A1'],
                     'PLSR_ICC_CI_Low':pls_ci[0], 'PLSR_ICC_CI_High':pls_ci[1]})
        participant_rows.extend({'Participant':id,'Variable':f,'Observed_Irregular':float(yo),
                                 'Naive_Even_Estimate':float(xo),'PLSR_OutOfSample_Prediction':float(po)}
                                for id,yo,xo,po in zip(ix,y,x,yp))
    results=pd.DataFrame(rows)
    results.to_csv(OUT/'Naive_vs_PLSR_19_variables.csv',index=False)
    pd.DataFrame(participant_rows).to_csv(OUT/'Naive_Participant_Predictions.csv',index=False)
    figure_files = export_relative_mae_figure(results, OUT)
    better=results[results.PLSR_MAE<results.Naive_MAE]
    print('PLSR lower MAE than identity baseline:',len(better),'of',len(results))
    print(results[['Variable','Naive_MAE','PLSR_MAE','Naive_R2','PLSR_R2','Naive_ICC_A1','PLSR_ICC_A1']].to_string(index=False))
    print('Figure saved:', ', '.join(str(p) for p in figure_files))
    print('Saved:',OUT)

if __name__=='__main__':main()
