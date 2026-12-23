"""Aggregate 5-fold coverage-aware CV for relaxation across 3 seeds.

Reports per-seed pooled metrics, per-seed mean +/- s.d., seed-averaged
predictions, and cluster-bootstrap 95% CIs (resampling identity clusters,
conditional on fixed trained predictions).
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr

TASKS = ["R1", "R2", "NOE", "S2"]


def pooled(p, e):
    p = np.asarray(p, float); e = np.asarray(e, float)
    if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
        return {"n": int(len(p))}
    return {"n": int(len(p)), "pearson_r": float(pearsonr(p, e)[0]),
            "MAE": float(np.mean(np.abs(p - e))),
            "RMSE": float(np.sqrt(np.mean((p - e) ** 2))),
            "R2": float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2))}


def summarize(per_sample):
    preds, exps, cp, ce, psr = [], [], [], [], []
    for sid, d in per_sample.items():
        pp = np.asarray(d["pred"], float); ee = np.asarray(d["exp"], float)
        preds.extend(pp.tolist()); exps.extend(ee.tolist())
        if len(pp) >= 2:
            cp.extend((pp - pp.mean()).tolist()); ce.extend((ee - ee.mean()).tolist())
        if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(ee) > 1e-12:
            psr.append(float(pearsonr(pp, ee)[0]))
    m = pooled(preds, exps)
    m["n_samples"] = len(per_sample)
    m["per_sample_r_mean"] = float(np.mean(psr)) if psr else None
    m["per_sample_r_median"] = float(np.median(psr)) if psr else None
    m["r_centered"] = float(pearsonr(cp, ce)[0]) if len(cp) > 3 and np.std(cp) > 1e-12 and np.std(ce) > 1e-12 else None
    return m


def boot_clusters(per_sample, sid2cluster, n_boot=400, seed=0):
    rng = np.random.default_rng(seed)
    by_cl = defaultdict(list)
    for sid in per_sample:
        by_cl[sid2cluster.get(sid, sid)].append(sid)
    keys = sorted(by_cl)
    arr = {sid: (np.asarray(d["pred"], float), np.asarray(d["exp"], float)) for sid, d in per_sample.items()}
    rs, maes, rcs = [], [], []
    for _ in range(n_boot):
        sel = rng.choice(keys, size=len(keys), replace=True)
        p, e = [], []
        for k in sel:
            for sid in by_cl[k]:
                p.extend(arr[sid][0].tolist()); e.extend(arr[sid][1].tolist())
        p = np.asarray(p); e = np.asarray(e)
        if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
            continue
        rs.append(float(pearsonr(p, e)[0])); maes.append(float(np.mean(np.abs(p - e))))
        # centered
        cp, ce = [], []
        for k in sel:
            for sid in by_cl[k]:
                pp, ee = arr[sid]
                if len(pp) >= 2:
                    cp.extend((pp - pp.mean()).tolist()); ce.extend((ee - ee.mean()).tolist())
        cp = np.asarray(cp); ce = np.asarray(ce)
        if len(cp) > 3 and np.std(cp) > 1e-12 and np.std(ce) > 1e-12:
            rcs.append(float(pearsonr(cp, ce)[0]))
    def ci(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a else None
    return {"r_CI95": ci(rs), "MAE_CI95": ci(maes), "r_centered_CI95": ci(rcs),
            "n_boot_requested": n_boot, "n_clusters": len(keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--prefix", required=True, help="e.g. relax_cv_cov70")
    ap.add_argument("--data-dir", required=True, help="e.g. data/model_cv_cov70")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=400)
    args = ap.parse_args()
    base = args.base
    seeds = [42, 43, 123]
    per_seed = {sd: {t: {} for t in TASKS} for sd in seeds}
    for sd in seeds:
        sub = args.prefix if sd == 42 else f"{args.prefix}_seed{sd}"
        for k in range(args.folds):
            ps = json.load(open(os.path.join(base, "results", sub, f"fold{k}", "test_per_sample.json")))
            for t in TASKS:
                for sid, v in ps.get(t, {}).items():
                    per_seed[sd][t][sid] = v

    # sample_id -> seq mapping for cluster bootstrap
    sid2seq = {}
    for k in range(args.folds):
        ss = [json.loads(l) for l in open(os.path.join(base, args.data_dir, f"fold{k}", "relax_samples.jsonl"), encoding="utf-8")]
        for s in ss:
            sid2seq[s["sample_id"]] = s["seq"]
    clusters = json.load(open(os.path.join(base, args.data_dir, "cluster_report.json")))["clusters"]
    seq2cl = {s: i for i, c in enumerate(clusters) for s in c}
    sid2cluster = {sid: seq2cl.get(seq, -1) for sid, seq in sid2seq.items()}

    out = {"protocol": args.protocol, "per_seed": {}, "seedavg": {}, "bootstrap": {},
           "per_seed_r_mean_sd": {}, "per_seed_MAE_mean_sd": {}}
    for t in TASKS:
        seed_metrics = {}
        for sd in seeds:
            seed_metrics[str(sd)] = summarize(per_seed[sd][t])
        out["per_seed"][t] = seed_metrics
        rv = [seed_metrics[str(sd)]["pearson_r"] for sd in seeds]
        mv = [seed_metrics[str(sd)]["MAE"] for sd in seeds]
        out["per_seed_r_mean_sd"][t] = [float(np.mean(rv)), float(np.std(rv))]
        out["per_seed_MAE_mean_sd"][t] = [float(np.mean(mv)), float(np.std(mv))]
        # seed-averaged predictions
        common = set.intersection(*[set(per_seed[sd][t]) for sd in seeds])
        avg = {}
        for sid in sorted(common):
            ev = np.asarray(per_seed[seeds[0]][t][sid]["exp"], float)
            preds = [np.asarray(per_seed[sd][t][sid]["pred"], float) for sd in seeds]
            if any(len(x) != len(ev) for x in preds):
                continue
            avg[sid] = {"pred": np.mean(np.stack(preds, 0), 0).tolist(), "exp": ev.tolist()}
        m = summarize(avg)
        b = boot_clusters(avg, sid2cluster, n_boot=args.n_boot)
        m.update(b)
        out["seedavg"][t] = m
        out["bootstrap"][t] = b
        print(f"{t}: per-seed r={out['per_seed_r_mean_sd'][t][0]:.4f}+/-{out['per_seed_r_mean_sd'][t][1]:.4f} "
              f"MAE={out['per_seed_MAE_mean_sd'][t][0]:.4f}+/-{out['per_seed_MAE_mean_sd'][t][1]:.4f} | "
              f"seedavg r={m.get('pearson_r', float('nan')):.4f} {b['r_CI95']} MAE={m.get('MAE', float('nan')):.4f} "
              f"centered={m.get('r_centered')} {b['r_centered_CI95']} n={m.get('n')} samples={m.get('n_samples')}")
    outdir = os.path.join(base, "results", args.prefix)
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(os.path.join(outdir, "cv_summary.json"), "w"), indent=2)
    print("saved", os.path.join(outdir, "cv_summary.json"))


if __name__ == "__main__":
    main()