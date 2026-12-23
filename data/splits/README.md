# data/splits

Small, portable cluster reports and fold metadata for the entry-level coverage-aware splits. They can be inspected without downloading the full sample-level dataset.

| File | Content |
|---|---|
| `model_j_cv_cov70.cluster_report.json` | J ≥70% clusters (189), members and cluster sizes |
| `model_j_cv_cov70.fold_meta.json` | J ≥70% fold summary |
| `model_j_cv_cov50.cluster_report.json` | J ≥50% clusters (177) |
| `model_cv_cov70.cluster_report.json` | Relaxation ≥70% clusters (253) |
| `model_cv_cov50.cluster_report.json` | Relaxation ≥50% clusters (218) |

Full per-fold sample files (`j_samples.jsonl`, `relax_samples.jsonl`, normalization statistics) are in the companion data archive.