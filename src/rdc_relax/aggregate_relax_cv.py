"""Aggregate 5-fold grouped CV test predictions into pooled metrics + bootstrap CI."""
import argparse, json, os
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr

TASKS = ["R1", "R2", "NOE", "S2"]


def pooled(preds, exps):
    p = np.asarray(preds, float); e = np.asarray(exps, float)
    if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
        return {"n": int(len(p))}
    return {"n": int(len(p)), "pearson_r": float(pearsonr(p, e)[0]),
            "MAE": float(np.mean(np.abs(p - e))), "RMSE": float(np.sqrt(np.mean((p - e) ** 2))),
            "R2": float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2))}


def boot(per_sample, n_boot=1000):
    rng = np.random.default_rng(0)
    ids = list(per_sample)
    psr_by_id = {}
    arr = {}
    for k, v in per_sample.items():
        pp, ee = np.array(v["pred"], float), np.array(v["exp"], float)
        arr[k] = (pp, ee)
        if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(ee) > 0 and np.std(ee) > 1e-12:
            psr_by_id[k] = float(pearsonr(pp, ee)[0])
    rs, maes, psr = [], [], []
    for _ in range(n_boot):
        sel = rng.choice(ids, size=len(ids), replace=True)
        p = np.concatenate([arr[s][0] for s in sel]); e = np.concatenate([arr[s][1] for s in sel])
        if np.std(p) < 1e-12 or np.std(e) < 1e-12:
            continue
        rs.append(float(np.corrcoef(p, e)[0, 1])); maes.append(float(np.mean(np.abs(p - e))))
        sr = [psr_by_id[s] for s in sel if s in psr_by_id]
        if sr:
            psr.append(float(np.mean(sr)))
    def ci(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else None
    return {"r_CI95": ci(rs), "MAE_CI95": ci(maes), "per_sample_r_mean_CI95": ci(psr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--cvdir", default="results/relax_cv")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    cvdir = os.path.join(args.base, args.cvdir)
    merged = {t: {} for t in TASKS}
    fold_metrics = {}
    for k in range(args.folds):
        d = os.path.join(cvdir, f"fold{k}")
        mpath = os.path.join(d, "metrics.json")
        if not os.path.exists(mpath):
            print(f"[cv-agg] missing fold{k}"); continue
        m = json.load(open(mpath))
        fold_metrics[f"fold{k}"] = {"best_epoch": m["best_epoch"], "best_val_loss": m["best_val_loss"],
                                     "test": m.get("test", {})}
        ps_path = os.path.join(d, "test_per_sample.json")
        if os.path.exists(ps_path):
            ps = json.load(open(ps_path))
            for t in TASKS:
                for sid, v in ps.get(t, {}).items():
                    merged[t][sid] = v
    summary = {"folds": {}}
    for t in TASKS:
        per_sample = merged[t]
        preds = []; exps = []
        for sid, d in per_sample.items():
            preds.extend(d["pred"]); exps.extend(d["exp"])
        mm = pooled(preds, exps)
        mm.update(boot(per_sample, 800))
        psr = []
        cp, ce = [], []
        for sid, d in per_sample.items():
            pp = np.array(d["pred"]); ee = np.array(d["exp"])
            if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(ee) > 1e-12:
                psr.append(pearsonr(pp, ee)[0])
            if len(pp) >= 2:
                cp.extend((pp - pp.mean()).tolist()); ce.extend((ee - ee.mean()).tolist())
        mm["n_samples"] = len(per_sample)
        mm["per_sample_r_mean"] = float(np.mean(psr)) if psr else float("nan")
        mm["per_sample_r_median"] = float(np.median(psr)) if psr else float("nan")
        mm["r_centered"] = float(pearsonr(cp, ce)[0]) if len(cp) > 3 and np.std(cp) > 1e-12 and np.std(ce) > 1e-12 else float("nan")
        summary[t] = mm
    summary["folds"] = fold_metrics
    out = os.path.join(cvdir, "cv_summary.json")
    json.dump(summary, open(out, "w"), indent=2)
    for t in TASKS:
        d = summary[t]
        print(f"{t}: n={d['n']} samples={d.get('n_samples')} r={d['pearson_r']:.4f} CI={[round(x,4) for x in d['r_CI95']]} "
              f"MAE={d['MAE']:.4f} RMSE={d['RMSE']:.4f} R2={d['R2']:.4f} psr={d['per_sample_r_mean']:.3f} rc={d['r_centered']:.3f}")
    print("saved", out)


if __name__ == "__main__":
    main()
