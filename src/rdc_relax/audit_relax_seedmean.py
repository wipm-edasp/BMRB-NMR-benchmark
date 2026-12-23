"""Seed-averaged >=90%-identity-clustered CV metrics with cluster-bootstrap CIs."""
import argparse, json, os, sys
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))
from prepare_relax_cv_homology import cluster_sequences

TASKS = ["R1", "R2", "NOE", "S2"]
SEED_DIRS = [("seed42", "results/relax_cv_homology"),
             ("seed43", "results/relax_cv_homology_seed43"),
             ("seed123", "results/relax_cv_homology_seed123")]


def pm(p, e):
    p = np.asarray(p, float); e = np.asarray(e, float)
    if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
        return None
    return {
        "n": int(len(p)), "pearson_r": float(pearsonr(p, e)[0]),
        "MAE": float(mean_absolute_error(e, p)),
        "RMSE": float(np.sqrt(mean_squared_error(e, p))),
        "R2": float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2)),
    }


def load_seed(base, subdir, task):
    out = {}
    for k in range(5):
        p = os.path.join(base, subdir, f"fold{k}", "test_per_sample.json")
        if not os.path.exists(p):
            continue
        ps = json.load(open(p)).get(task, {})
        out.update(ps)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--n-boot", type=int, default=400)
    args = ap.parse_args()
    base = args.base
    mdir = os.path.join(base, "data", "model")
    samples = {s["sample_id"]: s for s in (json.loads(l) for l in open(os.path.join(mdir, "relax_samples.jsonl"), encoding="utf-8"))}
    all_seqs = sorted({s["seq"] for s in samples.values()})
    clusters = cluster_sequences(all_seqs, thresh=0.9)
    seq2cl = {s: i for i, c in enumerate(clusters) for s in c}
    rng = np.random.default_rng(42)
    out = {"n_clusters_all_sequences": len(clusters), "n_boot": args.n_boot,
           "seeds": [x[0] for x in SEED_DIRS], "tasks": {}}
    for t in TASKS:
        seed_ps = []
        for name, sub in SEED_DIRS:
            ps = load_seed(base, sub, t)
            if ps:
                seed_ps.append((name, ps))
        if not seed_ps:
            continue
        common = set.intersection(*[set(ps) for _, ps in seed_ps])
        # Pooled metrics for each seed and seed-averaged predictions
        per_seed = {}
        for name, ps in seed_ps:
            pv, ev, cp, ce = [], [], [], []
            for sid in sorted(common):
                d = ps[sid]
                pp = np.asarray(d["pred"], float); ee = np.asarray(d["exp"], float)
                pv.extend(pp.tolist()); ev.extend(ee.tolist())
                cp.extend((pp - pp.mean()).tolist()); ce.extend((ee - ee.mean()).tolist())
            m = pm(pv, ev)
            m["r_centered"] = float(pearsonr(cp, ce)[0])
            per_seed[name] = m
        avg_ps = {}
        pv, ev, cp, ce = [], [], [], []
        for sid in sorted(common):
            ref = seed_ps[0][1][sid]
            exp = np.asarray(ref["exp"], float)
            preds = []
            for name, ps in seed_ps:
                pred = np.asarray(ps[sid]["pred"], float)
                if len(pred) == len(exp):
                    preds.append(pred)
            if not preds:
                continue
            pred_avg = np.mean(np.stack(preds, axis=0), axis=0)
            avg_ps[sid] = {"pred": pred_avg.tolist(), "exp": exp.tolist()}
            pv.extend(pred_avg.tolist()); ev.extend(exp.tolist())
            cp.extend((pred_avg - pred_avg.mean()).tolist()); ce.extend((exp - exp.mean()).tolist())
        seedavg = pm(pv, ev)
        seedavg["r_centered"] = float(pearsonr(cp, ce)[0])
        # cluster membership over test samples for this task
        sid_to_cl = {sid: seq2cl[samples[sid]["seq"]] for sid in avg_ps if sid in samples}
        cl_to_sids = defaultdict(list)
        for sid, ci in sid_to_cl.items():
            cl_to_sids[ci].append(sid)
        cl_ids = sorted(cl_to_sids)
        rs, maes = [], []
        for _ in range(args.n_boot):
            sel = rng.choice(cl_ids, size=len(cl_ids), replace=True)
            bp, be = [], []
            for ci in sel:
                for sid in cl_to_sids[ci]:
                    bp.extend(avg_ps[sid]["pred"]); be.extend(avg_ps[sid]["exp"])
            m = pm(bp, be)
            if m:
                rs.append(m["pearson_r"]); maes.append(m["MAE"])
        def ci(a):
            return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else None
        r_vals = [per_seed[n]["pearson_r"] for n, _ in seed_ps if per_seed.get(n)]
        mae_vals = [per_seed[n]["MAE"] for n, _ in seed_ps if per_seed.get(n)]
        out["tasks"][t] = {
            "n_samples": len(avg_ps), "n_values": seedavg["n"] if seedavg else 0,
            "n_clusters_task": len(cl_ids),
            "seedavg": seedavg,
            "seedavg_r_CI95": ci(rs), "seedavg_MAE_CI95": ci(maes),
            "per_seed": per_seed,
            "per_seed_r_mean": float(np.mean(r_vals)), "per_seed_r_sd": float(np.std(r_vals)),
            "per_seed_MAE_mean": float(np.mean(mae_vals)), "per_seed_MAE_sd": float(np.std(mae_vals)),
        }
    outdir = os.path.join(base, "results", "homology_uncertainty")
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(os.path.join(outdir, "seedmean_metrics.json"), "w"), indent=2)
    for t in TASKS:
        d = out["tasks"][t]
        print(t, "seedavg r", round(d["seedavg"]["pearson_r"], 4),
              "CI", [round(x, 3) for x in d["seedavg_r_CI95"]],
              "MAE", round(d["seedavg"]["MAE"], 4),
              "MAE CI", [round(x, 4) for x in d["seedavg_MAE_CI95"]],
              "per-seed", round(d["per_seed_r_mean"], 4), "+/-", round(d["per_seed_r_sd"], 4),
              "clusters", d["n_clusters_task"])
    print("saved", os.path.join(outdir, "seedmean_metrics.json"))


if __name__ == "__main__":
    main()
