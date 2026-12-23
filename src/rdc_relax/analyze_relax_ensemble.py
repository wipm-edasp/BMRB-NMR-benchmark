"""Compute ensemble predictions (base multi-task + global-branch + single-task) for R1/NOE."""
import argparse, json, os, math
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

TASKS = ["R1", "R2", "NOE", "S2"]


def pool_metrics(per):
    pr, ex, psr, cp, ce = [], [], [], [], []
    for sid, d in per.items():
        p = np.array(d["pred"], float); e = np.array(d["exp"], float)
        pr.extend(p.tolist()); ex.extend(e.tolist())
        if len(p) >= 3 and np.std(p) > 1e-12 and np.std(e) > 1e-12:
            psr.append(float(pearsonr(p, e)[0]))
        if len(p) >= 2:
            cp.extend((p - p.mean()).tolist()); ce.extend((e - e.mean()).tolist())
    pr = np.array(pr); ex = np.array(ex)
    if len(pr) < 3 or np.std(pr) < 1e-12 or np.std(ex) < 1e-12:
        return {"n": len(pr)}
    return {"n": int(len(pr)), "n_samples": len(per), "pearson_r": float(pearsonr(pr, ex)[0]),
            "MAE": float(mean_absolute_error(ex, pr)), "RMSE": float(math.sqrt(mean_squared_error(ex, pr))),
            "R2": float(1 - np.sum((pr - ex) ** 2) / np.sum((ex - ex.mean()) ** 2)),
            "per_sample_r_mean": float(np.mean(psr)) if psr else float("nan"),
            "per_sample_r_median": float(np.median(psr)) if psr else float("nan"),
            "r_centered": float(pearsonr(cp, ce)[0]) if len(cp) > 3 and np.std(cp) > 1e-12 and np.std(ce) > 1e-12 else float("nan")}


def load_ps(paths, task):
    out = []
    for p in paths:
        if not os.path.exists(p):
            continue
        ps = json.load(open(p))
        if task in ps:
            out.append(ps[task])
    return out


def ensemble_ps(ps_list):
    ids = set()
    for ps in ps_list:
        ids |= set(ps.keys())
    out = {}
    for sid in ids:
        preds = []
        for ps in ps_list:
            if sid in ps:
                preds.append(np.array(ps[sid]["pred"], float))
        exps = []
        for ps in ps_list:
            if sid in ps:
                exps.append(np.array(ps[sid]["exp"], float))
                break
        if preds and exps:
            out[sid] = {"pred": np.mean(preds, axis=0).tolist(), "exp": exps[0].tolist()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    args = ap.parse_args()
    base = args.base
    summary = {"homology_cv": {}, "temporal_all": {}, "temporal_strict": {}}
    # ---- homology CV ensemble for R1, NOE (and base+global for R2/S2) ----
    for t in TASKS:
        base_ps = []
        for k in range(5):
            base_ps += load_ps([os.path.join(base, "results", "relax_cv_homology", f"fold{k}", "test_per_sample.json")], t)
        gl_ps = []
        for k in range(5):
            gl_ps += load_ps([os.path.join(base, "results", "relax_cv_homology_global", f"fold{k}", "test_per_sample.json")], t)
        # merge per-fold dicts into one
        def merge(ds):
            m = {}
            for d in ds:
                m.update(d)
            return m
        ps_base = merge(base_ps); ps_gl = merge(gl_ps)
        variants = {"base": ps_base, "global": ps_gl}
        if t in ("R1", "NOE"):
            sg = merge([load_ps([os.path.join(base, "results", "relax_cv_homology_single", f"{t}_fold{k}", "test_per_sample.json")], t)[0] for k in range(5)])
            variants["single"] = sg
            variants["ensemble_all3"] = ensemble_ps([ps_base, ps_gl, sg])
        else:
            variants["base+global"] = ensemble_ps([ps_base, ps_gl])
        summary["homology_cv"][t] = {name: pool_metrics(ps) for name, ps in variants.items() if ps}
    # ---- temporal external test ----
    meta = json.load(open(os.path.join(base, "data", "model_temporal", "temporal_meta.json")))
    base_ps_all = json.load(open(os.path.join(base, "results", "relax_temporal", "test_per_sample.json")))
    gl_ps_all = json.load(open(os.path.join(base, "results", "relax_temporal_global", "test_per_sample.json")))
    for t in TASKS:
        variants = {"base": base_ps_all.get(t, {}), "global": gl_ps_all.get(t, {})}
        if t in ("R1", "NOE"):
            sgp = os.path.join(base, "results", "relax_temporal_single", t, "test_per_sample.json")
            if os.path.exists(sgp):
                sg = json.load(open(sgp)).get(t, {})
                variants["single"] = sg
                variants["ensemble_all3"] = ensemble_ps([variants["base"], variants["global"], sg])
        variants["base+global"] = ensemble_ps([variants["base"], variants["global"]])
        summary["temporal_all"][t] = {name: pool_metrics(ps) for name, ps in variants.items() if ps}
        strict_ids = set(meta["strict_sample_ids"][t])
        summary["temporal_strict"][t] = {}
        for name, ps in variants.items():
            sub = {sid: v for sid, v in ps.items() if sid in strict_ids}
            if sub:
                summary["temporal_strict"][t][name] = pool_metrics(sub)
    out = os.path.join(base, "results", "relax_ensemble_summary.json")
    json.dump(summary, open(out, "w"), indent=2)
    for sec in summary:
        print("===", sec)
        for t in TASKS:
            if t not in summary[sec]:
                continue
            print(" ", t)
            for name, m in summary[sec][t].items():
                print(f"    {name}: r={m.get('pearson_r',float('nan')):.4f} MAE={m.get('MAE',0):.4g} RMSE={m.get('RMSE',0):.4g} R2={m.get('R2',0):.3f} psr={m.get('per_sample_r_mean',0):.3f} rc={m.get('r_centered',0):.3f}")
    print("saved", out)


if __name__ == "__main__":
    main()
