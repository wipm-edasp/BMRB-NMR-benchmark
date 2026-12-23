"""Analyze relaxation model test results: metrics with bootstrap CI, error breakdowns, figures."""
import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

TASKS = ["R1", "R2", "NOE", "S2"]
UNITS = {"R1": "s$^{-1}$", "R2": "s$^{-1}$", "NOE": "", "S2": ""}
LABELS = {"R1": "R$_1$", "R2": "R$_2$", "NOE": "$^{15}$N hetNOE", "S2": "S$^2$"}


def pooled_metrics(preds, exps):
    p = np.asarray(preds, dtype=float)
    e = np.asarray(exps, dtype=float)
    if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
        return {"n": int(len(p))}
    r = float(pearsonr(p, e)[0])
    mae = float(np.mean(np.abs(p - e)))
    rmse = float(np.sqrt(np.mean((p - e) ** 2)))
    r2 = float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2))
    return {"n": int(len(p)), "pearson_r": r, "MAE": mae, "RMSE": rmse, "R2": r2}


def bootstrap_metrics(per_sample, rng, n_boot=2000):
    """Resample samples with replacement; return percentile 95% CIs for pooled r/MAE/RMSE and per-sample r mean."""
    ids = list(per_sample.keys())
    if not ids:
        return {}
    # precompute arrays
    arr = {sid: (np.array(d["pred"], dtype=float), np.array(d["exp"], dtype=float)) for sid, d in per_sample.items()}
    rs, maes, rmses, psr = [], [], [], []
    for _ in range(n_boot):
        sel = rng.choice(ids, size=len(ids), replace=True)
        p = np.concatenate([arr[s][0] for s in sel])
        e = np.concatenate([arr[s][1] for s in sel])
        if np.std(p) < 1e-12 or np.std(e) < 1e-12:
            continue
        rs.append(pearsonr(p, e)[0])
        maes.append(np.mean(np.abs(p - e)))
        rmses.append(np.sqrt(np.mean((p - e) ** 2)))
        # per sample r
        sr = []
        for s in sel:
            pp, ee = arr[s]
            if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(ee) > 1e-12:
                sr.append(pearsonr(pp, ee)[0])
        if sr:
            psr.append(np.mean(sr))
    def ci(a):
        if not a:
            return None
        a = np.array(a)
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"r_CI95": ci(rs), "MAE_CI95": ci(maes), "RMSE_CI95": ci(rmses), "per_sample_r_mean_CI95": ci(psr)}


def bin_stats(x, p, e, edges):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() == 0:
            continue
        out.append({
            "bin": f"{lo:g}-{hi:g}",
            "n": int(m.sum()),
            "MAE": float(np.mean(np.abs(p[m] - e[m]))),
            "bias": float(np.mean(p[m] - e[m])),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--results", default="results/relax_multitask")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    base = args.base
    rdir = os.path.join(base, args.results)
    outdir = args.outdir or os.path.join(rdir, "analysis")
    os.makedirs(outdir, exist_ok=True)

    samples = {}
    for line in open(os.path.join(base, "data", "model", "relax_samples.jsonl"), encoding="utf-8"):
        s = json.loads(line)
        samples[s["sample_id"]] = s
    ps = json.load(open(os.path.join(rdir, "test_per_sample.json")))
    metrics = json.load(open(os.path.join(rdir, "metrics.json")))

    rng = np.random.default_rng(0)
    summary = {"results_dir": args.results, "split": args.split, "tasks": {}}

    for t in TASKS:
        if t not in ps or not ps[t]:
            continue
        per_sample = ps[t]
        preds, exps = [], []
        for sid, d in per_sample.items():
            preds.extend(d["pred"])
            exps.extend(d["exp"])
        preds = np.array(preds); exps = np.array(exps)
        m = pooled_metrics(preds, exps)
        m.update(bootstrap_metrics(per_sample, rng))
        # per-sample r stats
        psr = []
        for sid, d in per_sample.items():
            pp = np.array(d["pred"]); ee = np.array(d["exp"])
            if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(ee) > 1e-12:
                psr.append(pearsonr(pp, ee)[0])
        m["per_sample_r_mean"] = float(np.mean(psr)) if psr else float("nan")
        m["per_sample_r_median"] = float(np.median(psr)) if psr else float("nan")
        m["n_samples"] = len(per_sample)
        # centered
        cp, ce = [], []
        for sid, d in per_sample.items():
            pp = np.array(d["pred"]); ee = np.array(d["exp"])
            if len(pp) >= 2:
                cp.extend((pp - pp.mean()).tolist()); ce.extend((ee - ee.mean()).tolist())
        m["r_centered"] = float(pearsonr(cp, ce)[0]) if len(cp) > 3 and np.std(cp) > 1e-12 and np.std(ce) > 1e-12 else float("nan")
        # breakdowns
        if t == "R1":
            edges = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 20]
        elif t == "R2":
            edges = [0, 5, 10, 15, 20, 30, 50, 200]
        elif t == "NOE":
            edges = [-1.5, -0.5, 0.0, 0.4, 0.6, 0.75, 0.85, 0.95, 2.0]
        else:
            edges = [0, 0.4, 0.6, 0.75, 0.85, 0.9, 0.95, 1.2]
        m["value_bins"] = bin_stats(exps, preds, exps, edges)
        # aa breakdown
        aa_pred = defaultdict(list); aa_exp = defaultdict(list)
        for sid, d in per_sample.items():
            s = samples.get(sid)
            if s is None or t not in s["targets"]:
                continue
            seq = s["seq"]; positions = s["targets"][t]["positions"]
            if len(positions) != len(d["pred"]):
                continue
            for pos, pv, ev in zip(positions, d["pred"], d["exp"]):
                if 0 <= pos < len(seq):
                    aa_pred[seq[pos]].append(pv); aa_exp[seq[pos]].append(ev)
        aa_stats = []
        for aa in sorted(aa_pred):
            if len(aa_pred[aa]) >= 20:
                p = np.array(aa_pred[aa]); e = np.array(aa_exp[aa])
                r = pearsonr(p, e)[0] if np.std(p) > 1e-12 and np.std(e) > 1e-12 else float("nan")
                aa_stats.append({"aa": aa, "n": int(len(p)), "MAE": float(np.mean(np.abs(p - e))), "bias": float(np.mean(p - e)), "r": float(r)})
        m["by_aa"] = aa_stats
        # length breakdown
        bins = [(0, 30), (30, 60), (60, 100), (100, 150), (150, 10000)]
        len_stats = []
        for lo, hi in bins:
            p_l, e_l = [], []
            for sid, d in per_sample.items():
                s = samples.get(sid)
                if s is None:
                    continue
                L = s["length"]
                if lo <= L < hi:
                    p_l.extend(d["pred"]); e_l.extend(d["exp"])
            if p_l:
                mm = pooled_metrics(p_l, e_l)
                len_stats.append({"bin": f"{lo}-{hi if hi < 10000 else '+'}", **mm})
        m["by_length"] = len_stats
        # field breakdown
        fstats = defaultdict(lambda: {"p": [], "e": []})
        for sid, d in per_sample.items():
            s = samples.get(sid)
            if s is None:
                continue
            f = s.get("field_MHz")
            key = "NA" if f is None else str(int(round(float(f) / 50.0) * 50))
            fstats[key]["p"].extend(d["pred"]); fstats[key]["e"].extend(d["exp"])
        m["by_field"] = [{"field": k, **pooled_metrics(v["p"], v["e"])} for k, v in sorted(fstats.items())]
        summary["tasks"][t] = m

    summary["baselines_test"] = metrics.get("baselines_test")
    summary["layer_weights"] = metrics.get("layer_weights")
    summary["best_epoch"] = metrics.get("best_epoch")
    summary["n_params"] = metrics.get("n_params")
    json.dump(summary, open(os.path.join(outdir, "analysis_summary.json"), "w"), indent=2)

    # ---------------- figure 1: scatter ----------------
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    for ax, t in zip(axes.ravel(), TASKS):
        d = ps[t]
        p = np.concatenate([np.array(v["pred"]) for v in d.values()])
        e = np.concatenate([np.array(v["exp"]) for v in d.values()])
        tt = summary["tasks"][t]
        ax.scatter(e, p, s=6, alpha=0.25, c="#2b6cb0", edgecolors="none", rasterized=True)
        lo = min(np.percentile(e, 0.5), np.percentile(p, 0.5))
        hi = max(np.percentile(e, 99.5), np.percentile(p, 99.5))
        ax.plot([lo, hi], [lo, hi], "r--", lw=1.2)
        ax.set_xlabel(f"Experimental {LABELS[t]}" + (f" [{UNITS[t]}]" if UNITS[t] else ""))
        ax.set_ylabel(f"Predicted {LABELS[t]}" + (f" [{UNITS[t]}]" if UNITS[t] else ""))
        ax.set_title(f"{LABELS[t]}: r = {tt['pearson_r']:.3f}, MAE = {tt['MAE']:.3g}, N = {tt['n']}")
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig_relax_scatter.png"), dpi=220, bbox_inches="tight")
    plt.close()

    # ---------------- figure 2: bias by value + MAE by aa ----------------
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, t in zip(axes.ravel(), TASKS):
        vb = summary["tasks"][t]["value_bins"]
        xs = np.arange(len(vb))
        ax.bar(xs, [b["bias"] for b in vb], color=["#c53030" if b["bias"] > 0 else "#2f855a" for b in vb], alpha=0.8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels([b["bin"] for b in vb], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Mean bias (Pred - Exp)")
        ax.set_title(f"{LABELS[t]} bias by experimental value")
        ax.grid(alpha=0.25, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig_relax_bias.png"), dpi=220, bbox_inches="tight")
    plt.close()

    # ---------------- figure 3: per-sample r + aa MAE + length + field ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes[0, 0]
    for t in TASKS:
        d = ps[t]
        vals = []
        for sid, dd in d.items():
            pp = np.array(dd["pred"]); ee = np.array(dd["exp"])
            if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(ee) > 1e-12:
                vals.append(pearsonr(pp, ee)[0])
        ax.hist(vals, bins=20, alpha=0.45, label=LABELS[t], density=False)
    ax.set_xlabel("Per-protein Pearson r")
    ax.set_ylabel("Count")
    ax.set_title("Per-protein correlation distribution (test)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    # MAE by AA (all tasks lines)
    ax = axes[0, 1]
    for t in TASKS:
        aa = summary["tasks"][t]["by_aa"]
        if aa:
            ax.plot([x["aa"] for x in aa], [x["MAE"] for x in aa], "o-", ms=3, lw=1, label=LABELS[t])
    ax.set_xlabel("Amino acid")
    ax.set_ylabel("MAE")
    ax.set_title("MAE by amino acid (test)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    # length
    ax = axes[1, 0]
    for i, t in enumerate(["R1", "R2", "NOE", "S2"]):
        ls = summary["tasks"][t]["by_length"]
        ax.plot([x["bin"] for x in ls], [x["MAE"] for x in ls], "o-", label=LABELS[t])
    ax.set_xlabel("Sequence length bin (aa)")
    ax.set_ylabel("MAE")
    ax.set_title("MAE by sequence length (test)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    # field
    ax = axes[1, 1]
    for i, t in enumerate(["R1", "R2", "NOE"]):
        fs = summary["tasks"][t]["by_field"]
        xs = [x["field"] for x in fs if x["field"] != "NA"]
        ys = [x["MAE"] for x in fs if x["field"] != "NA"]
        ax.plot(xs, ys, "o-", label=LABELS[t])
    ax.set_xlabel("1H field (MHz)")
    ax.set_ylabel("MAE")
    ax.set_title("MAE by magnetic field (test)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "fig_relax_breakdown.png"), dpi=220, bbox_inches="tight")
    plt.close()
    print(json.dumps({t: {k: v for k, v in summary["tasks"][t].items() if k in
                          ["pearson_r", "MAE", "RMSE", "R2", "r_CI95", "MAE_CI95", "per_sample_r_mean", "r_centered", "n"]}
                      for t in summary["tasks"]}, indent=2))
    print("saved to", outdir)


if __name__ == "__main__":
    main()
