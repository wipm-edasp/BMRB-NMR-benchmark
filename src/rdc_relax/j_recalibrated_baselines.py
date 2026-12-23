"""Train-only recalibrated Karplus baselines on the grouped J held-out test.

Fits offset-only, linear-recalibrated, and full-Karplus (A,B,C,offset)
variants on TRAIN entries only for each structure source, then evaluates on
the matched held-out test entries. Also reports direct-model calibration slope
and the per-protein offset ceiling on the 21-sequence held-out test.
"""
import argparse, json, math, os, sys
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))
from rdc_tensor_pipeline import parse_pdb_chains, match_chain
from af2_karplus_baseline import phi_from_residues, karplus

A0, B0, C0, D0 = 7.90, -1.05, 0.65, 55.0


def raw_k(phi):
    t = np.radians(phi - D0)
    return A0 * np.cos(t) ** 2 + B0 * np.cos(t) + C0


def offset_k(phi, d):
    t = np.radians(phi - d)
    return A0 * np.cos(t) ** 2 + B0 * np.cos(t) + C0


def full_k(phi, d, coef):
    t = np.radians(phi - d)
    c = np.cos(t)
    return coef[0] * c ** 2 + coef[1] * c + coef[2]


def fit_offset(phi, y):
    best = (1e9, D0)
    for d in np.arange(25.0, 90.01, 0.5):
        mse = float(np.mean((offset_k(phi, d) - y) ** 2))
        if mse < best[0]:
            best = (mse, float(d))
    return best[1]


def fit_linear(phi, y):
    p = raw_k(phi)
    X = np.column_stack([p, np.ones_like(p)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[0]), float(coef[1])


def fit_full(phi, y):
    best = (1e9, D0, None)
    for d in np.arange(25.0, 90.01, 0.5):
        t = np.radians(phi - d)
        c = np.cos(t)
        X = np.column_stack([c ** 2, c, np.ones_like(c)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        mse = float(np.mean((X @ coef - y) ** 2))
        if mse < best[0]:
            best = (mse, float(d), coef)
    return best[1], best[2]


def eval_metrics(y, p, eids, centered=False):
    y = np.asarray(y, float); p = np.asarray(p, float)
    out = {
        "n": int(len(y)),
        "r": float(pearsonr(p, y)[0]),
        "MAE": float(mean_absolute_error(y, p)),
        "RMSE": float(math.sqrt(mean_squared_error(y, p))),
        "R2": float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)),
    }
    if centered:
        pp, yy = [], []
        by = defaultdict(lambda: [[], []])
        for eid, pv, yv in zip(eids, p, y):
            by[eid][0].append(pv); by[eid][1].append(yv)
        for eid in sorted(by):
            pv = np.array(by[eid][0], float); yv = np.array(by[eid][1], float)
            if len(pv) >= 2:
                pp.extend((pv - pv.mean()).tolist()); yy.extend((yv - yv.mean()).tolist())
        pp = np.array(pp); yy = np.array(yy)
        if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(yy) > 1e-12:
            out["centered_r"] = float(pearsonr(pp, yy)[0])
            out["centered_MAE"] = float(mean_absolute_error(yy, pp))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--j-dir", default="data/model_j_blind")
    ap.add_argument("--pred-dir", default="results/j_blind_noaug")
    ap.add_argument("--out-name", default="j_recalibrated_baselines")
    args = ap.parse_args()
    root = args.root
    proj = root
    jblind = os.path.join(proj, args.j_dir)
    samples = [json.loads(l) for l in open(os.path.join(jblind, "j_samples.jsonl"), encoding="utf-8")]
    per = json.load(open(os.path.join(proj, args.pred_dir, "test_per_sample.json")))["J"]
    # map test entries -> direct predictions, exp values, positions
    direct = defaultdict(dict)
    exp_map = defaultdict(dict)
    seq_by_eid = {}
    for s in samples:
        eid = str(s["entry_id"]); seq_by_eid[eid] = s["seq"]
        if s["split"] != "test":
            continue
        d = per.get(s["sample_id"])
        if not d:
            continue
        positions = s["targets"]["J"]["positions"]
        if len(positions) != len(d["pred"]):
            continue
        for pos, pv, ev in zip(positions, d["pred"], d["exp"]):
            direct[eid][int(pos)] = float(pv)
            exp_map[eid][int(pos)] = float(ev)

    # structure maps
    pdb_esm = os.path.join(root, "pdb_esm")
    pdb_exp = os.path.join(root, "pdb_experimental")
    pdbmap = json.load(open(os.path.join(root, "bmrb_to_pdb.json")))
    af2m = json.load(open(os.path.join(proj, "results", "af2_baseline", "metrics.json")))
    af2_map = {}
    for row in af2m.get("af2", {}).get("matched", []):
        eid, acc, ch, off, n = row
        af2_map[str(eid)] = (acc, os.path.join(proj, "data", "af2_pdb", f"{acc}.pdb"))
    methods = {
        "ESMFold": {eid: (eid, os.path.join(pdb_esm, f"{eid}.pdb")) for eid in seq_by_eid},
        "ExpPDB": {eid: (str(pdbmap[eid]).upper(), os.path.join(pdb_exp, f"{pdbmap[eid]}.pdb"))
                   for eid in seq_by_eid if str(eid) in pdbmap and os.path.exists(os.path.join(pdb_exp, f"{pdbmap[eid]}.pdb"))},
        "AF2": {eid: af2_map[eid] for eid in seq_by_eid if eid in af2_map},
    }
    cache = {}
    out = {"train_only_calibration": True, "sources": {}}
    for source, mp in methods.items():
        recs = []  # (eid, split, exp, phi)
        for eid, (tag, pp) in mp.items():
            if not os.path.exists(pp):
                continue
            if pp not in cache:
                try:
                    cache[pp] = parse_pdb_chains(pp)
                except Exception:
                    cache[pp] = {}
            mt = match_chain(cache[pp], seq_by_eid[eid])
            if mt is None:
                continue
            ch, off, residues = mt
            s = next(x for x in samples if str(x["entry_id"]) == eid)
            for pos, val in zip(s["targets"]["J"]["positions"], s["targets"]["J"]["values"]):
                phi = phi_from_residues(residues, pos)
                if phi is None:
                    continue
                recs.append((eid, s["split"], float(val), float(phi), int(pos)))
        train = [r for r in recs if r[1] == "train"]
        test = [r for r in recs if r[1] == "test"]
        if not train or not test:
            out["sources"][source] = {"n_train": len(train), "n_test": len(test), "error": "insufficient matched records"}
            continue
        phi_tr = np.array([r[3] for r in train], float)
        y_tr = np.array([r[2] for r in train], float)
        d_off = fit_offset(phi_tr, y_tr)
        a_lin, b_lin = fit_linear(phi_tr, y_tr)
        d_full, coef_full = fit_full(phi_tr, y_tr)

        # evaluate on test entries; require structure match
        eids = [r[0] for r in test]
        y = np.array([r[2] for r in test], float)
        phi = np.array([r[3] for r in test], float)
        pos = [r[4] for r in test]
        p_raw = raw_k(phi)
        p_off = offset_k(phi, d_off)
        p_lin = a_lin * p_raw + b_lin
        p_full = full_k(phi, d_full, coef_full)
        # direct predictions for same residues, if available
        idx = [i for i, r in enumerate(test) if r[4] in direct[r[0]]]
        if len(idx) >= 3:
            y_d = np.array([test[i][2] for i in idx], float)
            eid_d = [test[i][0] for i in idx]
            p_d = np.array([direct[test[i][0]][test[i][4]] for i in idx], float)
            direct_metrics = eval_metrics(y_d, p_d, eid_d, centered=True)
        else:
            direct_metrics = None
        out["sources"][source] = {
            "train": {"n_entries": len({r[0] for r in train}), "n_values": len(train)},
            "test": {"n_entries": len({r[0] for r in test}), "n_values": len(test)},
            "fit": {"offset_deg": d_off, "linear_a": a_lin, "linear_b": b_lin,
                    "full_offset_deg": d_full, "full_A": float(coef_full[0]),
                    "full_B": float(coef_full[1]), "full_C": float(coef_full[2])},
            "test_metrics": {
                "direct": direct_metrics,
                "karplus_raw_55": eval_metrics(y, p_raw, eids, centered=True),
                "karplus_offset": eval_metrics(y, p_off, eids, centered=True),
                "karplus_linear": eval_metrics(y, p_lin, eids, centered=True),
                "karplus_full": eval_metrics(y, p_full, eids, centered=True),
            },
        }
        print(source, "train", out["sources"][source]["train"], "test", out["sources"][source]["test"])
        print("  fit", out["sources"][source]["fit"])
        for k, v in out["sources"][source]["test_metrics"].items():
            if v:
                print(" ", k, "r", round(v["r"], 4), "MAE", round(v["MAE"], 3),
                      "centered r", round(v.get("centered_r", float("nan")), 3))

    # Direct calibration on all 21 test sequences (diagnostic)
    all_p, all_e, ids = [], [], []
    for s in samples:
        if s["split"] != "test" or s["sample_id"] not in per:
            continue
        all_p.extend(per[s["sample_id"]]["pred"]); all_e.extend(per[s["sample_id"]]["exp"])
        ids.extend([str(s["entry_id"])] * len(per[s["sample_id"]]["pred"]))
    all_p = np.array(all_p, float); all_e = np.array(all_e, float)
    slope, intercept = np.polyfit(all_e, all_p, 1)
    out["direct_test_diagnostics"] = {
        "n": int(len(all_e)),
        "slope_pred_on_exp": float(slope), "intercept": float(intercept),
        "mean_bias_pred_minus_exp": float(np.mean(all_p - all_e)),
        "calibration_MAE_after_ols": float(mean_absolute_error(all_e, slope * all_e + intercept)),
        "raw_MAE": float(mean_absolute_error(all_e, all_p)),
        "per_protein_mean_baseline": eval_metrics(all_e, np.array([np.mean([v for i2, v in zip(ids, all_e) if i2 == eid]) for eid in ids]), ids, centered=True),
    }
    outdir = os.path.join(proj, "results", args.out_name)
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    print("saved", os.path.join(outdir, "metrics.json"))


if __name__ == "__main__":
    main()
