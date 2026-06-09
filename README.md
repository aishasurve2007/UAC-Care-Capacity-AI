# UAC Care Capacity — Nowcasting & a Leakage Post-Mortem

A machine-learning project on the HHS Unaccompanied Alien Children (UAC) Program daily operational
data. It started as a "forecasting" project that scored an impressive **R² = 0.996** — and the most
useful thing in this repo is the work that proved that number was an illusion.

> **TL;DR** — The headline R² came from target leakage and a calm test window, not forecasting skill.
> Benchmarking against a persistence baseline and walk-forward testing across regimes showed the model
> has **no genuine multi-step forecasting ability**. It is a competent **nowcaster** (it reconstructs
> the *current* care population from same-day operational flows). The project is scoped and reported
> accordingly. Detecting and killing your own leakage is the actual deliverable.

---

## The problem and the data

UAC care operations swing with arrivals, transfers, and discharges, and population spikes create
staffing and capacity pressure. The goal: estimate the children-in-HHS-care population, identify the
drivers, and flag capacity risk.

- **Source:** HHS UAC Program daily operational records
- **Target:** `Children in HHS Care`
- **Span:** Jan 2023 – Dec 2025, **720** valid daily records (after dropping empty rows); **690** rows
  after lag/rolling features; time-ordered split of **552 train / 138 test**
- **Note:** records are irregularly spaced (weekends/holidays missing), so lags and horizons are
  defined in *records*, not calendar days.

## The trap: a result that looked too good

The first modeling pass reported:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 9.34 | 11.55 | **0.996** |

On a target that ranges from ~7,900 down to ~2,500, an MAE of 9 looks extraordinary. It was — and that
was the warning sign, not the win. Two things were wrong:

1. **Target leakage.** The feature set included `hhs_lag_1`, `rolling_7`, and `rolling_30` — all
   near-copies of the target — plus same-day flow columns (`transferred out of CBP custody`,
   `discharged from HHS Care`). Combined with `hhs_lag_1`, these reconstruct a near-accounting identity:
   `today ≈ yesterday + transfers in − discharges`. A linear model fitting that is not forecasting; it
   is bookkeeping.
2. **A flat test window.** The most recent 20% (May–Dec 2025) sits on a calm plateau (~2,400–2,530),
   where "tomorrow ≈ today" is almost unbeatable, so any metric looks flattering.

## The investigation

### Step 1 — Benchmark against persistence

The right baseline for an autocorrelated series is **persistence**: predict that the next value equals
the most recent one. Evaluated on the same test window:

| Model | MAE | RMSE | R² | MASE | MAE vs persistence |
|---|---:|---:|---:|---:|---:|
| **Persistence (lag_1)** | 10.27 | 14.09 | **0.994** | 0.108 | — |
| Linear Regression | 9.34 | 11.55 | 0.996 | 0.098 | **+9.1%** |
| Random Forest | 61.33 | 86.16 | 0.757 | 0.646 | **−497%** |
| XGBoost | 54.22 | 78.18 | 0.800 | 0.571 | **−428%** |

The do-nothing baseline already scores R² = 0.994. Linear Regression beats it by only ~9% on MAE, and
the tree models are *far worse than doing nothing* — a strong hint that the only signal present is the
trivial near-linear recurrence.

### Step 2 — Test for real forecasting skill (walk-forward, predict-the-change)

To check whether anything survives honest forecasting, the model was rebuilt to **predict the change**
`y(t+h) − y(t)` using **only information available at time t** (no concurrent-day flows), evaluated
with **walk-forward `TimeSeriesSplit`** across multiple regimes including the volatile 2023 surge:

| Horizon | Mean skill vs persistence | Folds the model wins |
|---:|---:|---:|
| h = 1 | −60% | 0 / 5 |
| h = 7 | −89% | 0 / 5 |
| h = 14 | −120% | 1 / 5 |
| h = 30 | −218% | 1 / 5 |

The model loses to persistence at every horizon, with the **largest losses in the high-volatility
folds** — exactly where a capacity planner would need it. The earlier 9% edge does not survive once the
leakage is removed and the test spans real regime change.

## Conclusion: it's a nowcaster, not a forecaster

The system competently **reconstructs the current population** from same-day operational signals and
recent history, beating persistence by a small margin on calm windows. It does **not** forecast future
periods. The repo is scoped and reported on that honest basis:

- Metrics are always reported **relative to persistence** (MAE / MASE), never raw R².
- The recommended deliverable is a **current-state monitoring dashboard** (nowcast + capacity-risk
  levels), not a forecasting product.

## Bugs found and fixed along the way

- **Risk classifier returned a single class.** Thresholds were anchored to the all-history mean
  (~5,000), dragged up by 2023 levels, so all 138 test points fell into "Low Risk." Re-anchoring to the
  **recent regime** (mean ≈ 2,215, std ≈ 159) produces a real split — **High 53 / Moderate 37 / Low 48**.
  (In production this anchor should be the actual licensed bed capacity.)
- **Explainability described the wrong model.** SHAP was computed on a throwaway XGBoost while the
  deployed model was Linear Regression. Fixed to use `shap.LinearExplainer` on the **deployed** model,
  alongside coefficients carrying a multicollinearity caveat.
- **Reproducibility.** An out-of-order execution artifact in the EDA notebook was cleared with a clean
  Restart & Run All.

## Repository structure

```
notebooks/
  01_Business_Understanding.ipynb        # scope, honest framing, success criteria
  02_EDA.ipynb                           # cleaning, target behaviour, autocorrelation
  03_Feature_Engineering.ipynb           # calendar / lag / rolling features
  04_Model_Development.ipynb             # models scored vs persistence baseline (+ MASE)
  05_Model_Evaluation_Explainable_AI.ipynb  # SHAP on deployed model, fixed risk classifier
  06_Forecasting_Skill_Test.ipynb        # walk-forward, predict-the-change skill test
data/
  HHS_Unaccompanied_Alien_Children_Program.csv   # raw
  clean_uac.csv                          # cleaned
  final_uac_features.csv                 # engineered features
models/
  uac_forecasting_model.pkl              # deployed Linear Regression model
```

## How to run

```bash
pip install pandas numpy scikit-learn xgboost shap matplotlib joblib jupyter
# run the notebooks in order 01 → 06
```

## Limitations & honest next steps

- **No genuine forecasting skill** from the current features; this is monitoring/nowcasting.
- Lags/horizons are in *records*, not calendar days, due to irregular spacing. A resampled, regular
  daily grid would sharpen the time semantics.
- To pursue real forecasting, the model needs **exogenous lead indicators** (e.g. upstream border-
  encounter signals) rather than lagged copies of the target, validated with walk-forward CV.
- Risk thresholds should be tied to **actual operational capacity** rather than a statistical anchor.

## What this project demonstrates

Not a perfect score — judgment. The valuable signal here is the ability to distrust a suspiciously good
metric, design the baseline and validation that expose leakage, fix the downstream defects it caused,
and report the result honestly. That is the core skill the modeling is in service of.
