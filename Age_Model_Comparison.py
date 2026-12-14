# -*- coding: utf-8 -*-
"""Compare original 19-feature pooled PLSR against two age-related alternatives.

Run after PLS.py. Never modifies the original PLSR outputs.
1) Age-only linear regression (AgeMonths as its only predictor).
2) PLSR + Age (19 even-surface gait predictors plus AgeMonths).

All models are assessed using the same 30 participant-level 80/20 splits;
components for PLSR + Age are tuned only on training participants.
No separate age-group analyses or AgeGroup-based models are performed.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score

BASE = Path(__file__).resolve().parent
DATA = BASE / 'Raw_DATA.xlsx'
PLS_PRED = BASE / 'PLS_Output' / 'mean_predictions_PLS_tuned_across_splits_long.csv'
OUT = BASE / 'Age_Model_Comparison_Output'
OUT.mkdir(exist_ok=True)
N_SPLITS = 30
TEST_SIZE = 0.20
FEATURES = [
    'MoS_AP','MoS_ML','SPARC','GVI','Cadence','StepWidth','CV_StepWidth',
    'SI_StepWidth','GaitSpeed','CV_GaitSpeed','StrideTime','StrideLength',
    'SI_StrideLength','DoubleSupportTime','SI_DoubleSupportTime','WalkRatio',
    'StepTime','StanceTime','SwingTime'
]

def icc_a1(obs, pred):
    """Two-way mixed-effects, absolute-agreement, single-measure ICC(A,1).
    Values are descriptive; no confidence intervals are estimated here.
    """
    a = np.column_stack((obs, pred)).astype(float)
    n,k = a.shape
    if n < 3: return np.nan
    mean_all = a.mean(); m_rows = a.mean(1); m_cols = a.mean(0)
    ss_rows = k * np.square(m_rows - mean_all).sum()
    ss_cols = n * np.square(m_cols - mean_all).sum()
    ss_error = np.square(a - m_rows[:,None] - m_cols[None,:] + mean_all).sum()
    ms_rows = ss_rows / (n-1)
    ms_cols = ss_cols / (k-1)
    ms_err = ss_error / ((n-1)*(k-1))
    den = ms_rows + (k-1)*ms_err + k*(ms_cols-ms_err)/n
    return float((ms_rows-ms_err)/den) if den > 0 else np.nan

def metrics(frame):
    y = frame['y_true'].to_numpy(float)
    p = frame['y_pred'].to_numpy(float)
    return {
        'N': len(frame),
        'MAE': mean_absolute_error(y, p),
        'R2': r2_score(y, p) if len(y) > 1 else np.nan,
        'ICC_A1': icc_a1(y, p),
        'Bias_pred_minus_obs': float(np.mean(p - y)),
    }

raw=pd.read_excel(DATA)
required=['Participant','Surface','AgeMonths',*FEATURES]
missing=[c for c in required if c not in raw.columns]
if missing: raise ValueError(f'Missing dataset columns: {missing}')
extra=[c for c in raw.columns if c not in required]
if any(c not in {'AgeGroup'} for c in extra):
    raise ValueError(f'Unexpected columns (check 19-feature dataset): {extra}')
# The optional AgeGroup column is ignored entirely.
raw['Participant']=raw['Participant'].astype(str).str.strip()
raw['Surface']=raw['Surface'].astype(str).str.strip().str.lower()
if raw.duplicated(['Participant','Surface']).any(): raise ValueError('Duplicate participant/surface rows')
if not set(raw.Surface).issubset({'even','irregular'}):
    raise ValueError('Surface values must be Even or Irregular')
raw=raw[raw.Surface.isin(['even','irregular'])].copy()
if len(raw)!=160 or raw.Participant.nunique()!=80: raise ValueError('Expected 80 participants with two surfaces')
for c in FEATURES: raw[c]=pd.to_numeric(raw[c],errors='raise')
if raw[FEATURES].isna().any().any():raise ValueError('Missing gait values')
meta=raw.groupby('Participant').agg(AgeMonths=('AgeMonths','first'))
if (raw.groupby('Participant')['AgeMonths'].nunique()!=1).any():
    raise ValueError('Inconsistent participant age between surfaces')
meta['AgeMonths']=pd.to_numeric(meta['AgeMonths'],errors='raise')
if meta['AgeMonths'].isna().any(): raise ValueError('Missing age')
wide=raw.pivot(index='Participant',columns='Surface',values=FEATURES)
wide.columns=[f'{surf}_{feat}' for feat,surf in wide.columns]
wide=wide.sort_index().join(meta).reset_index()
ids=wide.Participant.to_numpy()
y_cols=[f'irregular_{f}' for f in FEATURES]

# Existing PLS output: participant-level means over held-out outer splits.
pls=pd.read_csv(PLS_PRED)
expected_cols={'participant','target','y_true','y_pred_PLS'}
if not expected_cols.issubset(pls.columns): raise ValueError('Unexpected PLS prediction CSV columns')
pls=pls[['participant','target','y_true','y_pred_PLS']].copy()
pls['participant']=pls['participant'].astype(str).str.strip()
if pls.duplicated(['participant','target']).any(): raise ValueError('Duplicate PLS participant/target means')
if set(pls.participant)!=set(ids) or set(pls.target)!=set(y_cols) or len(pls)!=len(ids)*len(y_cols):
    raise ValueError('PLS predictions do not match exactly the dataset and 19 targets. Rerun PLS.py.')
check=pls.merge(wide[['Participant']+y_cols].melt(id_vars='Participant',var_name='target',value_name='actual'),
                left_on=['participant','target'],right_on=['Participant','target'],validate='one_to_one')
if not np.allclose(check.y_true,check.actual,rtol=1e-7,atol=1e-7):
    raise ValueError('PLS prediction ground truths differ from current Raw_DATA.xlsx. Rerun PLS.py.')

# Age-only comparison: exact same outer split seeds used by PLS.py.
rows=[]
for seed in range(N_SPLITS):
    spl=GroupShuffleSplit(n_splits=1,test_size=TEST_SIZE,random_state=seed)
    tr,te=next(spl.split(wide,groups=wide.Participant))
    lr=LinearRegression().fit(wide.iloc[tr][['AgeMonths']],wide.iloc[tr][y_cols])
    preds=lr.predict(wide.iloc[te][['AgeMonths']])
    for j,target in enumerate(y_cols):
        for i,idx in enumerate(te):
            rows.append((wide.iloc[idx]['Participant'],target,wide.iloc[idx][target],preds[i,j],seed))
age_raw=pd.DataFrame(rows,columns=['participant','target','y_true','y_pred','split_seed'])
age_means=age_raw.groupby(['participant','target'],as_index=False).agg(y_true=('y_true','mean'),y_pred=('y_pred','mean'),n_test_repetitions=('split_seed','nunique'))
if set(zip(age_means.participant,age_means.target))!=set(zip(pls.participant,pls.target)):
    raise ValueError('Mismatch between tested PLS and age-only participants')
pls_long=pls.rename(columns={'y_pred_PLS':'y_pred'})
# Age-group metadata is not used for evaluation
age_long=age_means

# PLSR + Age: reproduce original PLS.py 30 outer seeds and 5-fold inner GroupKFold.
# Scaling and imputation are learned ONLY on the training folds by the pipeline.
# Component tuning uses the mean absolute error across all 19 outcomes.
aug_x_cols=[f'even_{f}' for f in FEATURES]+['AgeMonths']
aug_rows=[]
aug_components=[]
for seed in range(N_SPLITS):
    spl=GroupShuffleSplit(n_splits=1,test_size=TEST_SIZE,random_state=seed)
    tr,te=next(spl.split(wide,groups=wide.Participant))
    xtrain=wide.iloc[tr][aug_x_cols].reset_index(drop=True)
    xtest=wide.iloc[te][aug_x_cols].reset_index(drop=True)
    ytrain=wide.iloc[tr][y_cols].reset_index(drop=True)
    ytest=wide.iloc[te][y_cols].reset_index(drop=True)
    gtrain=wide.iloc[tr]['Participant'].reset_index(drop=True)
    gtest=wide.iloc[te]['Participant'].reset_index(drop=True)
    pipe=Pipeline([('imputer',SimpleImputer(strategy='median')),
                   ('scaler',StandardScaler()),('model',PLSRegression())])
    upper=min(10, xtrain.shape[1],ytrain.shape[1],xtrain.shape[0]-1)
    grid=GridSearchCV(pipe,{'model__n_components':list(range(1,upper+1))},
                      scoring='neg_mean_absolute_error',cv=GroupKFold(n_splits=5),
                      n_jobs=-1,refit=True)
    grid.fit(xtrain,ytrain,groups=gtrain)
    preds=grid.best_estimator_.predict(xtest)
    aug_components.append({'split_seed':seed,'best_n_components':grid.best_params_['model__n_components'],
                           'best_inner_cv_MAE':-grid.best_score_})
    for i,participant in enumerate(gtest):
        for j,target in enumerate(y_cols):
            aug_rows.append((participant,target,float(ytest.iloc[i,j]),float(preds[i,j]),seed))
    print(f'PLSR+Age: finished split {seed+1}/{N_SPLITS}',flush=True)
aug_raw=pd.DataFrame(aug_rows,columns=['participant','target','y_true','y_pred','split_seed'])
aug_means=aug_raw.groupby(['participant','target'],as_index=False).agg(
    y_true=('y_true','mean'),y_pred=('y_pred','mean'),n_test_repetitions=('split_seed','nunique'))
if set(zip(aug_means.participant,aug_means.target))!=set(zip(pls.participant,pls.target)):
    raise ValueError('PLSR+Age did not produce predictions for exactly the same participant-target pairs.')
aug_long=aug_means

# Compare the three models only; do not stratify by AgeGroup.
rows = []
for target in y_cols:
    original = pls_long[pls_long.target == target]
    age_only = age_long[age_long.target == target]
    augmented = aug_long[aug_long.target == target]
    a, b, c = metrics(original), metrics(age_only), metrics(augmented)
    rows.append({
        'Variable': target.removeprefix('irregular_'),
        'N': a['N'],
        'PLSR_MAE': a['MAE'],
        'AgeOnly_MAE': b['MAE'],
        'PLSR_Age_MAE': c['MAE'],
        'MAE_gain_PLSR_vs_AgeOnly': b['MAE'] - a['MAE'],
        'MAE_gain_AddingAge': a['MAE'] - c['MAE'],
        'PLSR_R2': a['R2'],
        'AgeOnly_R2': b['R2'],
        'PLSR_Age_R2': c['R2'],
        'PLSR_ICC_A1': a['ICC_A1'],
        'AgeOnly_ICC_A1': b['ICC_A1'],
        'PLSR_Age_ICC_A1': c['ICC_A1'],
        'PLSR_Bias': a['Bias_pred_minus_obs'],
        'AgeOnly_Bias': b['Bias_pred_minus_obs'],
        'PLSR_Age_Bias': c['Bias_pred_minus_obs'],
    })
comparison = pd.DataFrame(rows)

notes = pd.DataFrame({'Note': [
    'All reported predictions are participant-level means across out-of-sample outer-test repetitions.',
    'Original PLSR: 19 even-surface gait variables, no age predictor; loaded from existing PLS_Output.',
    'Age-only: ordinary least squares using chronological age in months, identical outer splits.',
    'PLSR + Age: 19 even-surface gait variables plus age in months, with components tuned inside training folds.',
    'AgeGroup, if present in the source file, is ignored. No age-stratified evaluation is performed.',
    'Positive MAE_gain_PLSR_vs_AgeOnly indicates original PLSR has lower MAE than age-only.',
    'Positive MAE_gain_AddingAge indicates PLSR + Age has lower MAE than original PLSR.',
    'ICC_A1 is two-way mixed-effects, absolute-agreement, single-measure ICC; confidence intervals not estimated.',
    'These comparisons are exploratory post-hoc sensitivity analyses.',
]})

with pd.ExcelWriter(OUT / 'Age_Model_Comparison_Tables.xlsx', engine='openpyxl') as writer:
    comparison.to_excel(writer, 'Three_Model_Comparison', index=False)
    pd.DataFrame(aug_components).to_excel(writer, 'PLSR_Age_Components', index=False)
    pls_long.to_excel(writer, 'Original_PLSR_Predictions', index=False)
    age_long.to_excel(writer, 'AgeOnly_Predictions', index=False)
    aug_long.to_excel(writer, 'PLSR_Age_Predictions', index=False)
    notes.to_excel(writer, 'Method_Notes', index=False)
comparison.to_csv(OUT / 'Three_Model_Comparison.csv', index=False)

print('\nOriginal PLSR lower MAE than age-only:',
      int((comparison.PLSR_MAE < comparison.AgeOnly_MAE).sum()), 'of', len(comparison))
print('PLSR + Age lower MAE than original PLSR:',
      int((comparison.PLSR_Age_MAE < comparison.PLSR_MAE).sum()), 'of', len(comparison))
print('Outputs written to:', OUT)
