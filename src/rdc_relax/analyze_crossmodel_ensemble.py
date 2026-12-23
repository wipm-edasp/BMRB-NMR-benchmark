"""Cross-model ensemble (ESM2-3B + 650M + 150M) on homology CV and temporal external test."""
import argparse, json, os, math
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

TASKS = ["R1", "R2", "NOE", "S2"]


def pm(per):
    pr, ex, psr, cp, ce = [], [], [], [], []
    for d in per.values():
        p = np.array(d["pred"], float); e = np.array(d["exp"], float)
        pr.extend(p.tolist()); ex.extend(e.tolist())
        if len(p) >= 3 and np.std(p) > 1e-12 and np.std(e) > 1e-12:
            psr.append(float(pearsonr(p, e)[0]))
        if len(p) >= 2:
            cp.extend((p - p.mean()).tolist()); ce.extend((e - e.mean()).tolist())
    pr = np.array(pr); ex = np.array(ex)
    if len(pr) < 3 or np.std(pr) < 1e-12 or np.std(ex) < 1e-12:
        return {"n": int(len(pr))}
    return {"n": int(len(pr)), "n_samples": len(per), "pearson_r": float(pearsonr(pr, ex)[0]),
            "MAE": float(mean_absolute_error(ex, pr)), "RMSE": float(math.sqrt(mean_squared_error(ex, pr))),
            "R2": float(1 - np.sum((pr - ex) ** 2) / np.sum((ex - ex.mean()) ** 2)),
            "per_sample_r_mean": float(np.mean(psr)) if psr else float("nan"),
            "r_centered": float(pearsonr(cp, ce)[0]) if len(cp) > 3 and np.std(cp) > 1e-12 and np.std(ce) > 1e-12 else float("nan")}


def ens(dicts):
    ids = set()
    for d in dicts:
        ids |= set(d.keys())
    out = {}
    for sid in ids:
        preds = [np.array(d[sid]["pred"], float) for d in dicts if sid in d]
        exps = [np.array(d[sid]["exp"], float) for d in dicts if sid in d]
        if preds:
            out[sid] = {"pred": np.mean(preds, axis=0).tolist(), "exp": exps[0].tolist()}
    return out


def load_folds(base, subdir):
    out = {t: {} for t in TASKS}
    for k in range(5):
        p = os.path.join(base, subdir, f"fold{k}", "test_per_sample.json")
        if not os.path.exists(p):
            continue
        ps = json.load(open(p))
        for t in TASKS:
            out[t].update(ps.get(t, {}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    args = ap.parse_args()
    base = args.base
    summary = {"homology_cv": {}, "temporal_all": {}, "temporal_strict": {}}
    # homology CV
    hom = {"3B": load_folds(base, "results/relax_cv_homology"),
           "650M": load_folds(base, "results/relax_cv_homology_esm650M"),
           "150M": load_folds(base, "results/relax_cv_homology_esm150M")}
    for t in TASKS:
        ids = set.intersection(*[set(hom[m][t]) for m in hom])
        em = {sid: {"pred": np.mean([hom[m][t][sid]["pred"] for m in hom], axis=0).tolist(),
                    "exp": hom["3B"][t][sid]["exp"]} for sid in ids}
        summary["homology_cv"][t] = {
            "3B": pm(hom["3B"][t]), "650M": pm(hom["650M"][t]), "150M": pm(hom["150M"][t]),
            "crossmodel_ensemble": pm(em),
        }
    # temporal 2022
    meta = json.load(open(os.path.join(base, "data", "model_temporal", "temporal_meta.json")))
    tmp = {}
    for name, sub in [("3B_base", "results/relax_temporal"), ("650M", "results/relax_temporal_esm650M"), ("150M", "results/relax_temporal_esm150M")]:
        p = os.path.join(base, sub, "test_per_sample.json")
        tmp[name] = json.load(open(p)) if os.path.exists(p) else {}
    for t in TASKS:
        variants = {"3B_base": tmp["3B_base"].get(t, {}), "650M": tmp["650M"].get(t, {}), "150M": tmp["150M"].get(t, {})}
        variants["crossmodel_ensemble"] = ens([variants["3B_base"], variants["650M"], variants["150M"]])
        summary["temporal_all"][t] = {k: pm(v) for k, v in variants.items() if v}
        ids = set(meta["strict_sample_ids"][t])
        summary["temporal_strict"][t] = {k: pm({i: v for i, v in vv.items() if i in ids}) for k, vv in variants.items() if vv}
    out = os.path.join(base, "results", "relax_crossmodel_ensemble_summary.json")
    json.dump(summary, open(out, "w"), indent=2)
    for sec in summary:
        print("===", sec)
        for t in TASKS:
            print(" ", t, {k: (round(v["pearson_r"], 4), round(v["MAE"], 4)) for k, v in summary[sec][t].items()})
    print("saved", out)


if __name__ == "__main__":
    main()
