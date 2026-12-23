"""Aggregate J-coupling >=90%-identity-clustered 5-fold CV (3 seeds)."""
import argparse, json, os
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error


def pm(p, e):
    p = np.asarray(p, float); e = np.asarray(e, float)
    pc = p - p.mean(); ec = e - e.mean()
    return {
        "n": int(len(p)), "n_samples": 0,
        "pearson_r": float(pearsonr(p, e)[0]),
        "MAE": float(mean_absolute_error(e, p)),
        "RMSE": float(np.sqrt(mean_squared_error(e, p))),
        "R2": float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2)),
        "r_centered": float(pearsonr(pc, ec)[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--cv-dir", default="results/j_cv_homology")
    ap.add_argument("--data-dir", default="data/model_j_cv")
    ap.add_argument("--protocol", default=">=90%-identity-clustered 5-fold CV; 3 seeds")
    args = ap.parse_args()
    base = args.base
    resdir = os.path.join(base, args.cv_dir)
    seeds = [42, 43, 123]
    per_seed = {sd: {} for sd in seeds}
    for sd in seeds:
        pooled_p, pooled_e, centered_p, centered_e = [], [], [], []
        for k in range(5):
            p = os.path.join(resdir, f"fold{k}_seed{sd}", "test_per_sample.json")
            ps = json.load(open(p)).get("J", {})
            for sid, d in ps.items():
                pv = np.asarray(d["pred"], float); ev = np.asarray(d["exp"], float)
                per_seed[sd][sid] = (pv, ev)
                pooled_p.extend(pv.tolist()); pooled_e.extend(ev.tolist())
                centered_p.extend((pv - pv.mean()).tolist()); centered_e.extend((ev - ev.mean()).tolist())
        m = pm(pooled_p, pooled_e)
        m["n_samples"] = len(per_seed[sd])
        m["r_centered"] = float(pearsonr(centered_p, centered_e)[0])
        per_seed[sd] = {"metrics": m, "samples": per_seed[sd]}
    # seed-averaged predictions
    common = set.intersection(*[set(per_seed[sd]["samples"]) for sd in seeds])
    sp, se, scp, sce = [], [], [], []
    for sid in sorted(common):
        ev = per_seed[seeds[0]]["samples"][sid][1]
        preds = [per_seed[sd]["samples"][sid][0] for sd in seeds]
        if any(len(x) != len(ev) for x in preds):
            continue
        pa = np.mean(np.stack(preds, axis=0), axis=0)
        sp.extend(pa.tolist()); se.extend(ev.tolist())
        scp.extend((pa - pa.mean()).tolist()); sce.extend((ev - ev.mean()).tolist())
    ma = pm(sp, se); ma["n_samples"] = len(common); ma["r_centered"] = float(pearsonr(scp, sce)[0])
    rvals = [per_seed[sd]["metrics"]["pearson_r"] for sd in seeds]
    maevals = [per_seed[sd]["metrics"]["MAE"] for sd in seeds]
    out = {
        "protocol": args.protocol,
        "per_seed": {str(sd): per_seed[sd]["metrics"] for sd in seeds},
        "per_seed_r_mean": float(np.mean(rvals)), "per_seed_r_sd": float(np.std(rvals)),
        "per_seed_MAE_mean": float(np.mean(maevals)), "per_seed_MAE_sd": float(np.std(maevals)),
        "seedavg": ma,
        "fold_counts": json.load(open(os.path.join(base, args.data_dir, "fold_meta.json"))),
    }
    os.makedirs(resdir, exist_ok=True)
    json.dump(out, open(os.path.join(resdir, "cv_summary.json"), "w"), indent=2)
    for sd in seeds:
        m = per_seed[sd]["metrics"]
        print("seed", sd, {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})
    print("mean+/-sd r", round(out["per_seed_r_mean"], 4), round(out["per_seed_r_sd"], 4),
          "MAE", round(out["per_seed_MAE_mean"], 4), round(out["per_seed_MAE_sd"], 4))
    print("seedavg", {k: round(v, 4) if isinstance(v, float) else v for k, v in ma.items()})
    print("saved", os.path.join(resdir, "cv_summary.json"))


if __name__ == "__main__":
    main()
