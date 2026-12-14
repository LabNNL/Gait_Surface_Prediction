# Predicting Irregular-Surface Gait Parameters from Even-Surface Walking Using Machine Learning

This repository accompanies the associated manuscript and currently contains the Python analysis scripts and documentation.

## Data and code availability

The anonymized participant-level dataset, fitted PLSR models, regression coefficients, and complete analysis outputs will be made publicly available upon acceptance of the manuscript. The dataset and generated outputs are not included in this release.

## Citation

The analysis scripts were developed for the following study:

Effatparvar, M. R., De Freitas, S., Dal Maso, F. & Cherni, Y. (2026). Predicting Irregular-Surface Gait Parameters from Even-Surface Walking Using Machine Learning. Manuscript under review.

If you use these analysis scripts in your research, please cite the associated publication. The complete citation, including journal details and DOI, will be updated upon publication.

## Dataset structure (not included in this release)

`Raw_DATA.xlsx` (worksheet `Raw_DATA`) contains 160 observations from 80 healthy participants, with one observation per participant per walking condition (`Even` and `Irregular`). Each observation summarizes gait measurements across retained cycles. The metadata columns are `Participant` (pseudonymized study ID, consistent across surfaces), `Surface`, `AgeMonths` and `AgeGroup`. Age groups comprise young children (2–5 years, n = 16), children (6–11 years, n = 24), adolescents (12–17 years, n = 16) and adults (18–35 years, n = 24); these are the study's recruitment age-group categories.

The 19 gait variables are listed below. The primary PLSR uses only the even-surface gait measurements as predictors; age and participant identifiers are not predictors. The identifiers are used for participant-level grouping and alignment across conditions.

| Domain | Dataset column | Unit |
|---|---|---|
| Pace | GaitSpeed | m/s |
| Pace | StrideLength | m |
| Pace | WalkRatio | cm·min/step |
| Rhythm | Cadence | steps/min |
| Rhythm | DoubleSupportTime | % gait cycle |
| Rhythm | StanceTime | s |
| Rhythm | SwingTime | s |
| Rhythm | StepTime | s |
| Rhythm | StrideTime | s |
| Rhythm | SPARC | unitless |
| Dynamic stability | StepWidth | cm |
| Dynamic stability | MoS_AP | mm |
| Dynamic stability | MoS_ML | mm |
| Variability | GVI | unitless |
| Variability | CV_GaitSpeed | % |
| Variability | CV_StepWidth | % |
| Asymmetry | SI_DoubleSupportTime | % |
| Asymmetry | SI_StrideLength | % |
| Asymmetry | SI_StepWidth | % |

MoS: margin of stability; AP: anteroposterior; ML: mediolateral; SPARC: spectral arc length; GVI: gait variability index; CV: coefficient of variation; SI: symmetry index.

## Requirements

Python 3 and the following packages:

```bash
pip install numpy pandas scipy scikit-learn==1.7.1 matplotlib openpyxl tqdm pillow```

Use a consistent Python and package environment when reproducing results; package-version differences may affect numerical calculations. All scripts use paths relative to their own location. Once the dataset is available, keep the workbook and scripts in the same folder, and retain the filenames and the original spelling of `Statisic/`. A dependency list is also provided in `requirements.txt`.

## Reproducing the analyses

Full reproduction of the reported results requires the participant-level dataset (`Raw_DATA.xlsx`), which will be made available upon acceptance of the manuscript. Once it is available, run the scripts in the following order from the project folder:

```bash
python PLS.py
python Statistic_from_PLS_Output.py
python main_figure_with_units.py
python Naive_Baseline_Comparison_with_Figure.py
python Age_Model_Comparison.py
python Age_Group_Prediction_Analysis.py
python Age_Error_Figures.py
```

The naïve baseline, age-model comparison and age-group analysis scripts can also be run after the primary PLSR predictions have been generated and the dataset is available. The age-error figure script requires the age-group analysis outputs as well. If the dataset is changed, regenerate the primary predictions and all downstream outputs. Do not mix outputs from different datasets or analysis versions.

### 1. Primary prediction (`PLS.py`)

The primary PLSR jointly predicts 19 irregular-surface outcomes from the corresponding 19 even-surface measurements. Evaluation uses 30 repeated participant-level 80/20 train/test splits (`GroupShuffleSplit`, seeds 0–29). Within each training set, five-fold grouped cross-validation (`GroupKFold`) selects 1–10 components by minimizing mean absolute error (MAE) across outcomes in their original units. Median imputation and predictor standardization are fitted within training folds. PLSR additionally centers and scales its inputs and outcomes internally. The selected model is refitted on the entire outer training set and evaluated on held-out participants. Out-of-sample predictions are averaged for each participant and outcome across the outer splits in which that participant was held out.

Outputs (`PLS_Output/`):

- `mean_predictions_PLS_tuned_across_splits_long.csv`: observed and averaged out-of-sample predicted values.
- `Figure_PLSR_components_and_explained_variance.png`: component selection and cumulative explained variance (Figure 2).
- `PLSR_Model_Parameters/`: parameters of all 30 fitted models, as described below.

### 2. Primary prediction performance (`Statistic_from_PLS_Output.py`)

Evaluates the averaged out-of-sample predictions using MAE, predictive R², and absolute-agreement single-measure ICC(A,1), with 95% percentile bootstrap confidence intervals for ICC (2,000 paired participant-level resamples). These intervals are conditional on the saved predictions, not on refitting the models.

Outputs (`Statisic/`):

- `MAIN_per_target_metrics_mean_predictions.xlsx`: per-target statistics (main Table 1).
- `plots_observed_vs_predicted_mean/`: individual observed-versus-predicted plots.
- `plots_bland_altman_mean/`: individual Bland–Altman plots.

### 3. Combined prediction figure (`main_figure_with_units.py`)

Combines the 19 observed-versus-predicted plots from step 2, with units, into `Statisic/plots_observed_vs_predicted_mean/MAIN_Figure_Observed_vs_Predicted_19_variables_clean.png` (Figure 3).

### 4. Naïve baseline (`Naive_Baseline_Comparison_with_Figure.py`)

The naïve estimate is the same participant's corresponding even-surface measurement. It is compared with PLSR using the same participants and observed irregular-surface outcomes. The script reports MAE, predictive R² and ICC(A,1), including 95% ICC bootstrap confidence intervals, and visualizes relative MAE reduction: 100 × (MAE_naïve − MAE_PLSR) / MAE_naïve. Positive values indicate lower PLSR MAE.

Outputs (`Naive_Baseline_Output/`):

- `Naive_vs_PLSR_19_variables.csv` (Supplementary Table S1 source).
- `Naive_Participant_Predictions.csv`.
- `PLSR_vs_Naive_Relative_MAE_Reduction.png` and SVG, when exported (Figure 4).

The primary statistics and naïve comparison scripts use their original, independently seeded bootstrap procedures; their ICC point estimates should agree, but PLSR CI endpoints can differ slightly due to Monte Carlo sampling. For consistent reporting in Table 1 and Supplementary Table S1, use the PLSR ICC confidence intervals from the primary statistics output in both tables. Use the naïve confidence intervals from the naïve comparison output. Round displayed values conventionally, rather than truncating them.

### 5. Age sensitivity analysis (`Age_Model_Comparison.py`)

Compares original PLSR, age-only linear regression (`AgeMonths`), and PLSR augmented with chronological age. The additional models use the same outer split seeds; components for age-augmented PLSR are tuned separately. The comparison evaluates whether including chronological age improves prediction in the pooled sample. It does not train models separately by age group.

Outputs (`Age_Model_Comparison_Output/`):

- `Three_Model_Comparison.csv` (Supplementary Table S2 source).
- `Age_Model_Comparison_Tables.xlsx`: comparison, component selections, participant-level predictions and method notes.

### 6. Age-group performance (`Age_Group_Prediction_Analysis.py`)

Evaluates the existing pooled-model out-of-sample predictions separately within each of the four developmental groups; no models are retrained. Reports PLSR and naïve MAE, 95% percentile CIs from 2,000 paired participant-level bootstrap resamples, relative MAE reduction and bias. The analysis is exploratory and descriptive. It does not formally test between-group differences. CIs quantify uncertainty conditional on the existing predictions, not model-retraining uncertainty.

Outputs (`Age_Group_Prediction_Output/`):

- `Age_Group_MAE_Detailed.csv`: full results and bootstrap intervals.
- `Age_Group_PLSR_MAE_Wide.csv`: PLSR MAE by group.
- `Age_Group_Summary.csv`: counts summarizing performance.
- `Age_Group_Participant_Errors.csv`: participant-level errors.
- `Supplementary_Table_S3.csv` and `Supplementary_Table_S3.html`: formatted age-group MAEs and 95% CIs for both methods.

### 7. Age-related prediction errors (`Age_Error_Figures.py`)

Fits descriptive logarithmic regressions of participant-level PLSR absolute errors against age, with pointwise 95% percentile bands from 2,000 participant bootstrap resamples. It also generates a descriptive age-group MAE figure using the saved age-group summaries. No models are retrained.

Outputs (`Age_Error_Figures/`):

- `Age_vs_Absolute_Error_19_Panels.png` and `.svg` (Supplementary Figure 1).
- `Age_vs_MAE_19_Panels.png` and `.svg` (additional descriptive figure).

## Fitted PLSR model parameters

Running `PLS.py` generates the parameters of all 30 fitted models as CSV tables in `PLS_Output/PLSR_Model_Parameters/`:

- `model_index.csv`: split and selected model information.
- `regression_coefficients_original_units.csv` and `regression_intercepts_original_units.csv`: prediction equations in original measurement units.
- `predictor_preprocessing_by_split.csv`: training-set imputation and scaling parameters.
- `outcome_scaling_by_split.csv`: outcome scaling information.
- `latent_component_matrices.csv`: latent component parameters.
- `validation_checks.csv`: numerical checks of the exported prediction equations.

For each split and outcome, use the matching intercept plus the sum of the corresponding original-unit regression coefficients multiplied by the even-surface predictors (impute missing inputs with the matching training-set medians). Do not standardize inputs a second time when applying original-unit coefficients. The 30 models are split-specific, not a single model trained on all participants. External performance requires independent validation.

