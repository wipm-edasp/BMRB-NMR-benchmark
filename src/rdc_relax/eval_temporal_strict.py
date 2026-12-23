"""Evaluate temporal external test, including strict homology-independent subset + baselines."""
import argparse, json, math, os
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

TASKS = ["R1", "R2", "NOE", "S2"]


def pm(p, e):
    p = np.asarray(p, float); e = np.asarray(e, float)
    if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
        return {"n": int(len(p)), "MAE": float(np.mean(np.abs(p - e))) if len(p) else None,
                "RMSE": float(np.sqrt(np.mean((p - e) ** 2))) if len(p) else None}
    return {"n": int(len(p)), "pearson_r": float(pearsonr(p, e)[0]),
            "MAE": float(mean_absolute_error(e, p)), "RMSE": float(math.sqrt(mean_squared_error(e, p))),
            "R2": float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--results", default="results/relax_temporal")
    ap.add_argument("--data-dir", default="data/model_temporal")
    args = ap.parse_args()
    base = args.base
    rdir = os.path.join(base, args.results)
    ddir = os.path.join(base, args.data_dir)
    meta = json.load(open(os.path.join(ddir, "temporal_meta.json")))
    samples = [json.loads(l) for l in open(os.path.join(ddir, "relax_samples.jsonl"), encoding="utf-8")]
    s_by_id = {s["sample_id"]: s for s in samples}
    ps = json.load(open(os.path.join(rdir, "test_per_sample.json")))
    out = {"strict_definition": "test sample whose >=90%-identity cluster has no sample released before cutoff",
           "tasks": {}}
    for t in TASKS:
        strict_ids = set(meta["strict_sample_ids"][t])
        per = ps.get(t, {})
        # model strict metrics
        pr, ex = [], []
        for sid in strict_ids:
            if sid in per:
                pr.extend(per[sid]["pred"]); ex.extend(per[sid]["exp"])
        # train stats for baselines
        tr_vals = []
        tr_bins = defaultdict(list)
        for s in samples:
            if s["split"] == "train" and t in s["targets"]:
                v = s["targets"][t]["values"]
                tr_vals.extend(v)
                f = s.get("field_MHz"); b = None if f is None else int(round(float(f) / 100.0) * 100)
                tr_bins[b].extend(v)
        gm = float(np.mean(tr_vals)) if tr_vals else 0.0
        bin_means = {b: float(np.mean(v)) for b, v in tr_bins.items()}
        # baselines over strict samples' experimental values
        exp_pool = []; pred_oracle = []
        for sid in strict_ids:
            s = s_by_id.get(sid)
            if s is None or t not in s["targets"]:
                continue
            exp_pool.extend(s["targets"][t]["values"])
            pred_oracle.extend([np.mean(s["targets"][t]["values"])] * len(s["targets"][t]["values"]))
        out["tasks"][t] = {
            "n_strict_samples": len(strict_ids),
            "model_strict": pm(pr, ex),
            "global_mean_mae": float(np.mean(np.abs(np.array(exp_pool) - gm))) if exp_pool else None,
            "global_mean_rmse": float(np.sqrt(np.mean((np.array(exp_pool) - gm) ** 2))) if exp_pool else None,
            "oracle_mean": pm(pred_oracle, exp_pool) if exp_pool else None,
        }
        # all temporal test (from metrics.json)
    out["all_temporal_test"] = json.load(open(os.path.join(rdir, "metrics.json"))).get("test")
    out["baselines_all_temporal"] = json.load(open(os.path.join(rdir, "metrics.json"))).get("baselines_test")
    json.dump(out, open(os.path.join(rdir, "strict_eval.json"), "w"), indent=2)
    for t in TASKS:
        d = out["tasks"][t]
        print(t, "strict n=", d["n_strict_samples"], "model:", d["model_strict"], "oracle:", d["oracle_mean"], "globalMAE:", d["global_mean_mae"])
    print("all test:", json.dumps(out["all_temporal_test"], indent=1))


if __name__ == "__main__":
    main()
