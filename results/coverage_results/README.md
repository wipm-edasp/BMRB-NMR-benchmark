# results/coverage_results

Frozen outputs supporting the coverage-aware CV, Karplus grid search, external baseline and leakage sensitivity.

| Path | Content |
|---|---|
| `j_cv_cov70/`, `j_cv_cov50/` | J five-fold CV summary (`cv_summary.json`) and split audit (`split_audit.json`) |
| `relax_cv_cov70/`, `relax_cv_cov50/` | Relaxation five-fold CV summary (`cv_summary.json`) and split audit (`split_audit.json`) |
| `j_train_only_grid_search/` | Five-set Karplus parameter × Δ grid search (`grid_search.json`, `grid_curves.csv`) |
| `j_recalibrated_baselines_clean/` | Physically constrained Karplus and train-only recalibration metrics |
| `external_baselines/dynamine_s2/` | DynaMine S² evaluation metrics |
| `leakage_sensitivity.json` | Fixed-prediction sensitivity using symmetric coverage-aware identity |

Split definitions are stored under `data/splits/`. Per-sample prediction arrays and per-fold metric files are omitted from the GitHub release to keep the repository small; they are available in the companion archive and can be regenerated from the scripts.