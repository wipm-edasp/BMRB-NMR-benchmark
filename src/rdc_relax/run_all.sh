#!/usr/bin/env bash
# Reproduce post-hoc analyses and figures for the BMRB NMR benchmark.
# Usage (from the repository root): BASE=$PWD PY=python bash src/rdc_relax/run_all.sh
# Optional training: RUN_TRAIN=1 bash src/rdc_relax/run_all.sh
set -euo pipefail
BASE="${BASE:-$(pwd)}"
PY="${PY:-python}"
REL="$BASE"
JROOT="$BASE"
S="$BASE/src/rdc_relax"
if [ ! -d "$S" ]; then
  echo "Run from the repository root (expected src/rdc_relax under BASE=$BASE)" >&2
  exit 1
fi

if [ "${RUN_TRAIN:-0}" = "1" ]; then
  echo "[train] J held-out and clustered CV"
  $PY "$S/prepare_j_blindtest.py" --base "$JROOT"
  $PY "$S/train_relax_head.py" --base "$REL" --data-dir data/model_j_blind --samples-file j_samples.jsonl --norm-file norm_stats.json --cache-file "$REL/data/model_j/features_cache_j.pt" --tasks J --out results/j_blind_noaug --epochs 60 --batch-size 16 --lr 1e-4 --device cuda:0 --patience 15 --proj-dim 512 --no-cond
  $PY "$S/prepare_j_cv_homology.py" --base "$REL"
  for fold in 0 1 2 3 4; do
    for seed in 42 43 123; do
      $PY "$S/train_relax_head.py" --base "$REL" --data-dir "data/model_j_cv/fold${fold}" --samples-file j_samples.jsonl --norm-file norm_stats.json --cache-file "$REL/data/model_j/features_cache_j.pt" --tasks J --out "results/j_cv_homology/fold${fold}_seed${seed}" --epochs 60 --batch-size 16 --lr 1e-4 --device cuda:0 --patience 15 --proj-dim 512 --no-cond --seed "${seed}"
    done
  done
fi

echo "[baseline] matched/recalibrated J baselines and clustered J CV"
$PY "$S/j_matched_baselines.py" --base "$JROOT"
$PY "$S/j_recalibrated_baselines.py" --root "$JROOT"
$PY "$S/aggregate_j_cv.py" --base "$REL"

echo "[baseline] non-PLM Ridge, S2 field and uncertainty"
$PY "$S/simple_sequence_baselines.py" --base "$REL"
$PY "$S/audit_relax_uncertainty.py" --base "$REL"
$PY "$S/audit_relax_seedmean.py" --base "$REL"
$PY "$S/audit_s2_field_baseline.py" --base "$REL"

echo "[figures] rebuilding submission figures"
$PY "$S/make_final_figures.py" --base "$REL"
echo "DONE: figures in $REL/results/submission_figures"