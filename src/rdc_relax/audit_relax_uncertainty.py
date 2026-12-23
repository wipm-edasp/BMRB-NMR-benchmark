"""Cluster-bootstrap uncertainty and matched per-fold baselines for homology CV."""
import argparse, json, math, os, sys
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))
from prepare_relax_cv_homology import cluster_sequences

TASKS = ["R1", "R2", "NOE", "S2"]


def pm(preds, exps):
    p = np.asarray(preds, float); e = np.asarray(exps, float)
    if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
        return {"n": int(len(p))}
    return {"n": int(len(p)), "pearson_r": float(pearsonr(p, e)[0]),
            "MAE": float(mean_absolute_error(e, p)), "RMSE": float(math.sqrt(mean_squared_error(e, p))),
            "R2": float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    args = ap.parse_args()
    base = args.base
    mdir = os.path.join(base, "data", "model")
    samples = {s["sample_id"]: s for s in (json.loads(l) for l in open(os.path.join(mdir, "relax_samples.jsonl"), encoding="utf-8"))}
    cvdir = os.path.join(base, "data", "model_cv_homology")
    folds = {}
    for k in range(5):
        folds[k] = [json.loads(l) for l in open(os.path.join(cvdir, f"fold{k}", "relax_samples.jsonl"), encoding="utf-8")]
    # per-fold model per-sample predictions (base 3B, 650M, 150M)
    def load_model_ps(subdir):
        out = {t: {} for t in TASKS}
        for k in range(5):
            p = os.path.join(base, subdir, f"fold{k}", "test_per_sample.json")
            if not os.path.exists(p):
                continue
            ps = json.load(open(p))
            for t in TASKS:
                out[t].update(ps.get(t, {}))
        return out
    base_ps = load_model_ps("results/relax_cv_homology")
    p650 = load_model_ps("results/relax_cv_homology_esm650M")
    p150 = load_model_ps("results/relax_cv_homology_esm150M")
    # baselines per fold
    oracle_ps = {t: {} for t in TASKS}
    global_ps = {t: {} for t in TASKS}
    fieldbin_ps = {t: {} for t in TASKS}
    per_fold = {t: [] for t in TASKS}
    for k in range(5):
        # train stats for global/field-bin
        tr_vals = {t: [] for t in TASKS}
        tr_bins = {t: defaultdict(list) for t in TASKS}
        test_samples = []
        for s in folds[k]:
            if t_check := None:
                pass
            if s["split"] == "train":
                for t in TASKS:
                    if t in s["targets"]:
                        v = s["targets"][t]["values"]
                        tr_vals[t].extend(v)
                        f = s.get("field_MHz"); b = None if f is None else int(round(float(f) / 100.0) * 100)
                        tr_bins[t][b].extend(v)
            elif s["split"] == "test":
                test_samples.append(s)
        mean_by_t = {t: float(np.mean(tr_vals[t])) if tr_vals[t] else 0.0 for t in TASKS}
        binmean_by_t = {t: {b: float(np.mean(v)) for b, v in tr_bins[t].items()} for t in TASKS}
        # model per-fold metrics from base_ps
        for t in TASKS:
            # collect test sample ids for this fold from test_per_sample of fold file
            per_path = os.path.join(base, "results", "relax_cv_homology", f"fold{k}", "test_per_sample.json")
            if not os.path.exists(per_path):
                continue
            pfold = json.load(open(per_path)).get(t, {})
            mp, me = [], []
            op, oe = [], []
            gp, ge = [], []
            fp, fe = [], []
            for sid, d in pfold.items():
                mp.extend(d["pred"]); me.extend(d["exp"])
                s = samples[sid]
                pos = s["targets"][t]["positions"]; vals = s["targets"][t]["values"]
                if len(pos) == len(d["pred"]) and len(vals) == len(d["pred"]):
                    om = float(np.mean(vals))
                    oracle_ps[t][sid] = {"pred": [om] * len(vals), "exp": list(vals)}
                    gval = mean_by_t[t]
                    f = s.get("field_MHz"); b = None if f is None else int(round(float(f) / 100.0) * 100)
                    fb = binmean_by_t[t].get(b, gval)
                    global_ps[t][sid] = {"pred": [gval] * len(vals), "exp": list(vals)}
                    fieldbin_ps[t][sid] = {"pred": [fb] * len(vals), "exp": list(vals)}
                    op.extend([om] * len(vals)); oe.extend(vals)
                    gp.extend([gval] * len(vals)); ge.extend(vals)
                    fp.extend([fb] * len(vals)); fe.extend(vals)
            if op:
                per_fold[t].append({"fold": k, "model": pm(mp, me), "oracle": pm(op, oe),
                                    "global": pm(gp, ge), "fieldbin": pm(fp, fe)})
    # cluster bootstrap
    all_seqs = sorted({s["seq"] for s in samples.values()})
    clusters = cluster_sequences(all_seqs, thresh=0.9)
    seq2cl = {s: i for i, c in enumerate(clusters) for s in c}
    out = {"tasks": {}}
    rng = np.random.default_rng(42)
    for t in TASKS:
        # pooled metrics
        def pool(ps):
            p = []; e = []
            for d in ps.values():
                p.extend(d["pred"]); e.extend(d["exp"])
            return pm(p, e)
        # ensemble ps
        ens = {}
        ids = set(base_ps[t]) & set(p650[t]) & set(p150[t])
        for sid in ids:
            ens[sid] = {"pred": np.mean([base_ps[t][sid]["pred"], p650[t][sid]["pred"], p150[t][sid]["pred"]], axis=0).tolist(),
                        "exp": base_ps[t][sid]["exp"]}
        # clusters present in per_task test sample ids
        sid_to_cl = {sid: seq2cl[samples[sid]["seq"]] for sid in base_ps[t] if sid in samples}
        cl_to_sids = defaultdict(list)
        for sid, ci in sid_to_cl.items():
            cl_to_sids[ci].append(sid)
        cl_ids = sorted(cl_to_sids)
        def metric_from_ps(ps, sids):
            pv = []; ev = []
            for sid in sids:
                pv.extend(ps[sid]["pred"]); ev.extend(ps[sid]["exp"])
            if len(pv) < 3:
                return None
            pp = np.array(pv); ee = np.array(ev)
            if np.std(pp) < 1e-12 or np.std(ee) < 1e-12:
                return None
            return float(pearsonr(pp, ee)[0]), float(np.mean(np.abs(pp - ee)))
        base_rs = []; ens_rs = []; d_rs = []; base_maes = []; ens_maes = []; d_maes = []
        for _ in range(400):
            sel = rng.choice(cl_ids, size=len(cl_ids), replace=True)
            sids = []
            for ci in sel:
                sids.extend(cl_to_sids[ci])
            mb = metric_from_ps(base_ps[t], sids); me = metric_from_ps(ens, sids)
            if mb and me:
                base_rs.append(mb[0]); ens_rs.append(me[0]); d_rs.append(me[0] - mb[0])
                base_maes.append(mb[1]); ens_maes.append(me[1]); d_maes.append(mb[1] - me[1])
        def ci(a):
            return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else None
        out["tasks"][t] = {
            "model": pool(base_ps[t]), "ensemble": pool(ens),
            "oracle": pool(oracle_ps[t]), "global_mean": pool(global_ps[t]), "field_bin_mean": pool(fieldbin_ps[t]),
            "per_fold": per_fold[t],
            "cluster_bootstrap": {
                "n_clusters": len(cl_ids), "n_boot": len(base_rs),
                "base_r_CI95": ci(base_rs), "ensemble_r_CI95": ci(ens_rs),
                "delta_r_ensemble_minus_base_CI95": ci(d_rs),
                "base_MAE_CI95": ci(base_maes), "ensemble_MAE_CI95": ci(ens_maes),
                "delta_MAE_CI95": ci(d_maes),
            },
        }
    outdir = os.path.join(base, "results", "homology_uncertainty")
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    for t in TASKS:
        d = out["tasks"][t]
        print(t, "model", round(d["model"]["pearson_r"], 4), "ens", round(d["ensemble"]["pearson_r"], 4),
              "oracle", round(d["oracle"]["pearson_r"], 4), "global", round(d["global_mean"]["pearson_r"], 4) if "pearson_r" in d["global_mean"] else None,
              "fieldbin", round(d["field_bin_mean"]["pearson_r"], 4) if "pearson_r" in d["field_bin_mean"] else None,
              "deltaCI", d["cluster_bootstrap"]["delta_r_ensemble_minus_base_CI95"])
        print("  per-fold oracle vs model r:", [(x["fold"], round(x["model"]["pearson_r"], 3), round(x["oracle"]["pearson_r"], 3)) for x in d["per_fold"]])
    print("saved")


if __name__ == "__main__":
    main()
