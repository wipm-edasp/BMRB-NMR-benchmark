"""Backfill S2 field from entry metadata and evaluate field-bin baseline under clustered CV."""
import argparse, json, os
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    args = ap.parse_args()
    base = args.base
    lists = [json.loads(l) for l in open(os.path.join(base, "data", "processed", "relaxation_lists.jsonl"), encoding="utf-8")]
    by = defaultdict(list)  # entry -> field from any target
    for r in lists:
        if r.get("field_MHz") is not None:
            by[str(r["entry_id"])].append(float(r["field_MHz"]))
    entry_field = {e: int(round(Counter([round(x) for x in v]).most_common(1)[0][0])) for e, v in by.items()}
    pooled_p, pooled_e, pooled_gp, pooled_ge = [], [], [], []
    fold_rows = []
    n_test_samples = n_with_field = 0
    for k in range(5):
        samples = [json.loads(l) for l in open(os.path.join(base, "data", "model_cv_homology", f"fold{k}", "relax_samples.jsonl"), encoding="utf-8")]
        train_bins = defaultdict(list); train_all = []
        test_rows = []
        for s in samples:
            if "S2" not in s["targets"]:
                continue
            f = s.get("field_MHz")
            if f is None:
                f = entry_field.get(str(s["entry_id"]))
            if f is not None:
                f = round(float(f) / 100.0) * 100
            vals = [float(v) for v in s["targets"]["S2"]["values"]]
            if s["split"] == "train":
                train_all.extend(vals)
                if f is not None:
                    train_bins[f].extend(vals)
            elif s["split"] == "test":
                n_test_samples += 1
                n_with_field += int(f is not None)
                test_rows.append((f, vals))
        gmean = float(np.mean(train_all)) if train_all else 0.0
        bmean = {b: float(np.mean(v)) for b, v in train_bins.items() if v}
        for f, vals in test_rows:
            fb = bmean.get(f, gmean) if f is not None else gmean
            pooled_p.extend([fb] * len(vals)); pooled_e.extend(vals)
            pooled_gp.extend([gmean] * len(vals)); pooled_ge.extend(vals)
        fold_rows.append({"fold": k, "n_train_s2": len(train_all), "n_test_s2_samples": len(test_rows),
                          "n_test_with_field": sum(x[0] is not None for x in test_rows)})
    p = np.array(pooled_p); e = np.array(pooled_e)
    pg = np.array(pooled_gp); eg = np.array(pooled_ge)
    def m(p, e):
        return {"n": int(len(e)), "pearson_r": float(pearsonr(p, e)[0]),
                "MAE": float(mean_absolute_error(e, p)),
                "RMSE": float(np.sqrt(mean_squared_error(e, p))),
                "R2": float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2))}
    out = {
        "n_entries_with_field_recovered": len(entry_field),
        "n_test_s2_samples": n_test_samples,
        "n_test_s2_samples_with_field": n_with_field,
        "field_bin_corrected": m(p, e),
        "global_mean_baseline": m(pg, eg),
        "folds": fold_rows,
    }
    outdir = os.path.join(base, "results", "homology_uncertainty")
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(os.path.join(outdir, "s2_field_baseline.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
