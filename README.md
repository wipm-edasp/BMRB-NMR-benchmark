# BMRB NMR observables benchmark — leakage-aware evaluation protocol

Code accompanying the manuscript **“A leakage-aware benchmark and evaluation protocol for sequence-based prediction of protein NMR observables.”**

The repository contains the data-curation, training, baseline, cross-validation, leakage-audit, external-baseline and figure scripts used in the paper, together with the frozen summary metrics for the reported J-coupling and ¹⁵N relaxation analyses. It is intended to make the following protocol directly reusable:

- physically constrained Karplus comparators with a train-only parameter/phase grid search;
- entry-level, symmetric coverage-aware identity clustering at ≥70% and ≥50%;
- pooled vs. per-protein-centered correlations and per-protein offset ceilings;
- fixed-prediction leakage sensitivity;
- reproducible report of external sequence-based S² baselines.

## Repository layout

```text
src/rdc_relax/                 Python analysis, training, audit and figure scripts
src/rdc_relax/legacy/          Pre-AFG figure scripts retained for provenance
results/coverage_results/      Frozen CV summaries, split audits, grid-search output,
                               DynaMine baseline metrics and leakage sensitivity
data/splits/                   Cluster reports and fold metadata for coverage-aware splits
data/pymol/                    PyMOL inputs/crops for the Scheme 1 overview figure
requirements.txt               Pinned Python dependencies
environment.yml                Conda environment specification
CITATION.cff                   Citation metadata
```

Full processed datasets, per-fold samples, feature caches, trained checkpoints and the manuscript are archived in the companion submission/data release (see **Data availability**).

## Installation

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For a GPU environment, install the PyTorch wheel matching your CUDA driver first, then the remaining requirements. ESM2 weights (`facebook/esm2_t36_3B_UR50D`; `facebook/esm2_t30_150M_UR50D`) are downloaded from Hugging Face unless `ESM2_3B_DIR` / `ESM2_150M_DIR` point to a local copy.

Optional external baseline:

```bash
pip install b2bTools==3.0.9
```

## Configuration

All scripts resolve the repository root automatically from their own location. Override defaults with environment variables:

| Variable | Purpose |
|---|---|
| `BMRB_BASE` | Repository/working root (default: three levels above the script) |
| `BMRB_PY` | Python interpreter used by queue runners (default: `sys.executable`) |
| `ESM2_3B_DIR` | Local path or Hugging Face ID for ESM2-3B |
| `ESM2_150M_DIR` | Local path or Hugging Face ID for ESM2-150M |

## Quick start: inspect frozen results

No data download is required to inspect the reported coverage-aware CV numbers:

```bash
python - <<'PY'
import json
for p in [
    "results/coverage_results/j_cv_cov70/cv_summary.json",
    "results/coverage_results/j_cv_cov50/cv_summary.json",
    "results/coverage_results/relax_cv_cov70/cv_summary.json",
    "results/coverage_results/relax_cv_cov50/cv_summary.json",
]:
    d = json.load(open(p))
    print(p, d.get("seedavg"))
PY
```

Split audits (zero shared entries; maximum test-vs-train identity below threshold):

```bash
python - <<'PY'
import json, glob
for p in sorted(glob.glob("results/coverage_results/*/split_audit.json")):
    d = json.load(open(p))
    mx = max(f["max_test_trainval_identity"] for f in d["folds"])
    shared = sum(f["n_test_entries_also_in_ref"] for f in d["folds"])
    print(p, "max_identity=", mx, "shared_entries=", shared)
PY
```

## Reproducing the coverage-aware splits and CV

The split definitions are built from the sample JSONL files in the full data release. A representative J workflow:

```bash
# 1. Build entry-level coverage-aware clusters (example: J at >=70%)
python src/rdc_relax/prepare_cv_coverage.py \
  --task J --thresh 0.70 --out-dir data/model_j_cv_cov70

# 2. Audit the split
python src/rdc_relax/verify_cv_coverage.py \
  --data-dir data/model_j_cv_cov70 \
  --samples-file j_samples.jsonl \
  --out results/j_cv_cov70/split_audit.json

# 3. Train all folds × seeds on available GPUs
python src/rdc_relax/run_cov_queue.py j70 --gpus 0,1,2,3

# 4. Aggregate seeds with cluster bootstrap where applicable
python src/rdc_relax/aggregate_j_cv.py \
  --cv-dir results/j_cv_cov70 --data-dir data/model_j_cv_cov70
```

For relaxation use `prepare_cv_coverage.py --task relax`, `run_cov_queue.py relax70` (or `relax50`), and `aggregate_relax_cv_seedavg.py`:

```bash
python src/rdc_relax/aggregate_relax_cv_seedavg.py \
  --prefix relax_cv_cov70 --data-dir data/model_cv_cov70 \
  --protocol "entry-level coverage-aware >=70% identity, 5-fold CV; 3 seeds"
```

## Regenerating manuscript figures

Final submission figures use the AFG restyling (`openscience_afg.mplstyle`). With the companion data release placed under the repository root:

```bash
python src/rdc_relax/make_fig1_jctc_afg.py --base .
python src/rdc_relax/make_final_figures_afg.py --base .
python src/rdc_relax/make_scheme1_pymol.py
```

Outputs are written to `results/submission_figures_afg/`. `make_scheme1_pymol.py` uses the PyMOL crops under `data/pymol/`; the pre-AFG figure scripts are kept under `src/rdc_relax/legacy/` for provenance.

## Physically constrained Karplus comparator and grid search

```bash
# Train-only parameter-set × Δ grid search (5 published A/B/C sets; Δ 25–90° in 0.5° steps)
python src/rdc_relax/j_train_only_grid_search.py

# Recalibrated Karplus baselines (canonical Δ = 60°, train-only offset / offset+scale)
python src/rdc_relax/j_recalibrated_baselines.py
```

The main comparison uses the Schmidt (1999) coefficients `A = 7.90, B = −1.05, C = 0.65` with the canonical H–N–Cα–H phase `Δ = 60°`; the full `(A, B, C, Δ)` least-squares refit is reported only as an SI diagnostic.

## External S² baseline and leakage sensitivity

```bash
python src/rdc_relax/eval_dynamine_s2.py
python src/rdc_relax/audit_leakage_sensitivity.py --thresh 0.70
```

`eval_dynamine_s2.py` requires `b2bTools==3.0.9` and internet access to the DynaMine service. The frozen outputs are in `results/coverage_results/external_baselines/dynamine_s2/`.

## Reported main results (frozen artifacts)

| Analysis | Result |
|---|---|
| J held-out direct prediction (21 sequences / 1,109 values) | r = 0.688, MAE = 1.261 Hz |
| Karplus + train offset (ESMFold / ExpPDB / AF2) | r = 0.710 / 0.683 / 0.619; MAE = 1.217 / 1.350 / 1.406 Hz |
| J CV per-seed r (≥90% / ≥70% / ≥50%) | 0.618 ± 0.006 / 0.601 ± 0.003 / 0.597 ± 0.009 |
| Relaxation seed-avg r at ≥70% (R1/R2/hetNOE/S²) | 0.626 / 0.486 / 0.716 / 0.533 |
| Relaxation seed-avg r at ≥50% (R1/R2/hetNOE/S²) | 0.613 / 0.473 / 0.728 / 0.536 |
| DynaMine S² baseline (13,847 residues) | r = 0.286, MAE = 0.0993 |
| Compact model S² on same residues | r = 0.514, MAE = 0.0836 |

Exact values and per-fold metrics are under `results/coverage_results/`.

## Data availability

The repository includes split definitions and frozen summary metrics. Full processed datasets (`relaxation_lists.jsonl`, `rdc_lists.jsonl`, per-fold `relax_samples.jsonl`/`j_samples.jsonl`), ESM2 feature caches, trained checkpoints, the manuscript and supplementary information are distributed as the companion archive. Raw NMR data are public at the Biological Magnetic Resonance Data Bank (https://bmrb.io); structures are from RCSB PDB, AlphaFold DB and the ESM Atlas.

> **DOI to insert before release:** the Zenodo/OSF DOI for the companion data/manuscript archive has not yet been minted. Add it here and in `CITATION.cff` once available.

## Computational notes

Coverage-aware CV used five folds × three seeds (42/43/123). Training used one NVIDIA RTX PRO 6000 Blackwell GPU per run; peak CPU contention was mitigated by setting `OMP_NUM_THREADS=8` and `MKL_NUM_THREADS=8` per process. Post-hoc aggregation, split audits and baseline evaluations are CPU-only and take minutes.

## Contact

If you have any questions, comments, or suggestions, please contact us at [xiaoxj007@outlook.com](mailto:xiaoxj007@outlook.com).

## Citation

If you use this code, please cite the manuscript (see `CITATION.cff`). Author emails, ORCID iDs and the final CRediT statement are maintained in the journal submission and will be added to the repository release metadata.

## License

MIT License; see `LICENSE`.