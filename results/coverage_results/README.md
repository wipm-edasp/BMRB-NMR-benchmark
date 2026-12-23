# results/coverage_results

Frozen outputs supporting the coverage-aware CV, Karplus grid search, external baseline and leakage sensitivity.

| Path | Content |
|---|---|
| `j_cv_cov70/`, `j_cv_cov50/` | J five-fold CV (`cv_summary.json`, per-fold `metrics.json`, `split_audit.json`) |
| `relax_cv_cov70*/`, `relax_cv_cov50*/` | Relaxation five-fold CV for seeds 42/43/123 (`cv_summary.json`, per-fold `metrics.json`) |
| `j_train_only_grid_search/` | Five-set Karplus parameter × Δ grid search (`grid_search.json`, `grid_curves.csv`) |
| `j_recalibrated_baselines_clean/` | Physically constrained Karplus and train-only recalibration metrics |
| `external_baselines/dynamine_s2/` | DynaMine S² predictions and metrics |
| `leakage_sensitivity.json` | Fixed-prediction sensitivity using symmetric coverage-aware identity |
| `splits/` | Cluster reports and fold metadata (duplicated under `data/splits/` for convenience) |

Per-sample prediction arrays are omitted from the GitHub release to keep the repository small; they are available in the companion archive and can be regenerated from the scripts.