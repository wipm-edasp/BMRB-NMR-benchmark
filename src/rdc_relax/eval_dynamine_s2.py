"""Generate DynaMine (b2bTools 3.0.9) S2 predictions and evaluate on the 126 S2 samples.

DynaMine is unsupervised; no training split is used. Evaluated on all curated S2
samples and on the grouped held-out 26-sample subset, alongside the seed-averaged
90%-identity-clustered CV predictions of the compact model.
"""
import argparse
import sys
import json
import os
import subprocess
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

TASKS = ["S2"]


def metrics(pred, exp, sids=None):
    p = np.asarray(pred, float); e = np.asarray(exp, float)
    out = {"n": int(len(p)), "pearson_r": float(pearsonr(p, e)[0]),
           "MAE": float(np.mean(np.abs(p - e))), "RMSE": float(np.sqrt(np.mean((p - e) ** 2)))}
    cp, ce, psr = [], [], []
    if sids is not None:
        by = defaultdict(list)
        for sid, pv, ev in zip(sids, p, e):
            by[sid].append((pv, ev))
        for sid, rows in by.items():
            pp = np.array([r[0] for r in rows]); ee = np.array([r[1] for r in rows])
            if len(pp) >= 2:
                cp.extend((pp - pp.mean()).tolist()); ce.extend((ee - ee.mean()).tolist())
            if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(ee) > 1e-12:
                psr.append(float(pearsonr(pp, ee)[0]))
        out["r_centered"] = float(pearsonr(cp, ce)[0]) if len(cp) > 3 else None
        out["per_sample_r_mean"] = float(np.mean(psr)) if psr else None
        out["per_sample_r_median"] = float(np.median(psr)) if psr else None
    return out


def add_offset_ceiling(pred, exp, sids):
    by = defaultdict(list)
    for sid, pv, ev in zip(sids, pred, exp):
        by[sid].append((pv, ev))
    p2, e2 = [], []
    for sid, rows in by.items():
        pp = np.array([r[0] for r in rows]); ee = np.array([r[1] for r in rows])
        # per-protein additive offset: align means; also per-protein linear would be affine ceiling
        p2.extend((pp + (ee.mean() - pp.mean())).tolist()); e2.extend(ee.tolist())
    p2 = np.array(p2); e2 = np.array(e2)
    return metrics(p2, e2, sids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--out", default="results/external_baselines/dynamine_s2")
    args = ap.parse_args()
    base = args.base
    outdir = os.path.join(base, args.out)
    os.makedirs(outdir, exist_ok=True)
    ss = [json.loads(l) for l in open(os.path.join(base, "data/model/relax_samples.jsonl"), encoding="utf-8")]
    s2 = [s for s in ss if "S2" in s["targets"]]
    seqs = sorted({s["seq"] for s in s2})
    seq2id = {q: f"q{i}" for i, q in enumerate(seqs)}
    fasta = os.path.join(outdir, "s2_sequences.fasta")
    with open(fasta, "w") as f:
        for q in seqs:
            f.write(f">{seq2id[q]}\n{q}\n")
    tsv = os.path.join(outdir, "dynamine_s2.tsv")
    js = os.path.join(outdir, "dynamine_s2.json")
    env = dict(os.environ); env["PYTHONPATH"] = "/tmp/b2btools"
    cmd = [os.environ.get("BMRB_PY", sys.executable), "-m", "b2bTools",
           "-i", fasta, "-o", js, "-t", tsv, "--mode", "single_seq", "--dynamine", "--short_ids"]
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    df = pd.read_csv(tsv)
    col = "backbone"
    dyn = defaultdict(dict)
    for _, r in df.iterrows():
        dyn[str(r["sequence_id"])][int(r["residue_index"])] = float(r[col])

    preds, exps, sids, groups = [], [], [], []
    by_sample = {}
    for s in s2:
        q = s["seq"]; sid = s["sample_id"]
        d = dyn[seq2id[q]]
        positions = s["targets"]["S2"]["positions"]
        vals = s["targets"]["S2"]["values"]
        ok = [(i, v) for i, v in zip(positions, vals) if int(i) in d]
        if not ok:
            continue
        pv = [d[int(i)] for i, v in ok]; ev = [float(v) for i, v in ok]
        preds.extend(pv); exps.extend(ev); sids.extend([sid] * len(pv))
        by_sample[sid] = {"pred": pv, "exp": ev, "seq": q, "entry_id": str(s["entry_id"])}
        groups.append(s.get("split", "?"))
    res = {"tool": "DynaMine via b2bTools 3.0.9", "n_sequences": len(seqs),
           "n_samples": len(by_sample), "n_residues": len(preds),
           "all": metrics(preds, exps, sids),
           "offset_ceiling": add_offset_ceiling(preds, exps, sids)}
    # grouped held-out subset (26 samples)
    test_sids = {s["sample_id"] for s in s2 if s.get("split") == "test"}
    tp, te, ts = [], [], []
    for sid in test_sids:
        if sid in by_sample:
            tp.extend(by_sample[sid]["pred"]); te.extend(by_sample[sid]["exp"]); ts.extend([sid] * len(by_sample[sid]["pred"]))
    if tp:
        res["grouped_test26"] = metrics(tp, te, ts)
    # compact model seed-averaged 90%-CV predictions on the same samples
    seeds = [42, 43, 123]; model_ps = defaultdict(dict)
    for sd in seeds:
        sub = "relax_cv_homology" if sd == 42 else f"relax_cv_homology_seed{sd}"
        for k in range(5):
            ps = json.load(open(os.path.join(base, "results", sub, f"fold{k}", "test_per_sample.json")))
            for sid, v in ps.get("S2", {}).items():
                model_ps[sd][sid] = v
    common = set.intersection(*[set(model_ps[sd]) for sd in seeds]) & set(by_sample)
    mp, me, ms = [], [], []
    for sid in sorted(common):
        ev = np.asarray(model_ps[42][sid]["exp"], float)
        pv = np.mean([np.asarray(model_ps[sd][sid]["pred"], float) for sd in seeds], 0)
        mp.extend(pv.tolist()); me.extend(ev.tolist()); ms.extend([sid] * len(pv))
    res["compact_model_90cv_seedavg"] = metrics(mp, me, ms)
    # compact model on the grouped-test-26 subset, if present
    mtp, mte, mts = [], [], []
    for sid in test_sids:
        if sid in common:
            ev = np.asarray(model_ps[42][sid]["exp"], float)
            pv = np.mean([np.asarray(model_ps[sd][sid]["pred"], float) for sd in seeds], 0)
            mtp.extend(pv.tolist()); mte.extend(ev.tolist()); mts.extend([sid] * len(pv))
    if mtp:
        res["compact_model_grouped_test26"] = metrics(mtp, mte, mts)
    res["paired_note"] = "DynaMine and compact model evaluated on the same residue positions."
    # add model predictions to per-sample output for pairing
    for sid in common:
        by_sample[sid]["compact_pred"] = np.mean([np.asarray(model_ps[sd][sid]["pred"], float) for sd in seeds], 0).tolist()
    json.dump(res, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    json.dump(by_sample, open(os.path.join(outdir, "per_sample.json"), "w"), indent=1)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()