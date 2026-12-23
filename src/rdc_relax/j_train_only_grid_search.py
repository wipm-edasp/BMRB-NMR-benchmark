"""Train-only grid search for Karplus phase offset Δ on the curated J dataset.

Convention: J = A cos^2(phi - Delta) + B cos(phi - Delta) + C, where phi is the
backbone dihedral C_{i-1}-N_i-CA_i-C_i in degrees. The canonical H-N-CA-H
dihedral is theta = phi - 60, so Delta = 60 deg is the literature phase; the
script scans Delta in [25, 90] deg at 0.5 deg on training entries only, keeping
each published (A, B, C) fixed, and evaluates the selected Delta on held-out
test entries. It also fits offset-only, linear, and full Karplus variants.
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))
from rdc_tensor_pipeline import parse_pdb_chains, match_chain
from af2_karplus_baseline import phi_from_residues

# Five published 3J(HN,Halpha) parameterizations. All use theta = phi - 60.
PARAMS = [
    {"name": "Pardi_1984", "A": 6.40, "B": -1.40, "C": 1.90, "delta0": 60.0,
     "ref": "Pardi, Billeter & Wuthrich, J. Mol. Biol. 180, 741-751 (1984)"},
    {"name": "Ludvigsen_1991", "A": 6.70, "B": -1.30, "C": 1.50, "delta0": 60.0,
     "ref": "Ludvigsen, Andersen & Poulsen, J. Mol. Biol. 217, 731-736 (1991)"},
    {"name": "Vuister_Bax_1993", "A": 6.51, "B": -1.76, "C": 1.60, "delta0": 60.0,
     "ref": "Vuister & Bax, J. Am. Chem. Soc. 115, 7772-7777 (1993)"},
    {"name": "Schmidt_1999", "A": 7.90, "B": -1.05, "C": 0.65, "delta0": 60.0,
     "ref": "Schmidt, Blumel, Lohr & Ruterjans, J. Biomol. NMR 14, 1-12 (1999)"},
    {"name": "Vogeli_2007", "A": 8.40, "B": -1.36, "C": 0.33, "delta0": 60.0,
     "ref": "Vogeli, Ying, Grishaev & Bax, J. Am. Chem. Soc. 129, 9377-9385 (2007)"},
]
DEFAULT = next(p for p in PARAMS if p["name"] == "Schmidt_1999")
RAW_DELTA = 55.0  # historical fixed offset used in earlier manuscript versions


def karplus(phi, A, B, C, delta):
    t = np.radians(np.asarray(phi, float) - delta)
    return A * np.cos(t) ** 2 + B * np.cos(t) + C


def metrics(y, p, eids):
    y = np.asarray(y, float); p = np.asarray(p, float)
    out = {"n": int(len(y)), "r": float(pearsonr(p, y)[0]),
           "MAE": float(mean_absolute_error(y, p)),
           "RMSE": float(math.sqrt(mean_squared_error(y, p)))}
    # per-entry centered
    by = defaultdict(lambda: [[], []])
    for eid, pv, yv in zip(eids, p, y):
        by[eid][0].append(pv); by[eid][1].append(yv)
    cp, ce = [], []
    for eid in sorted(by):
        pv = np.array(by[eid][0], float); yv = np.array(by[eid][1], float)
        if len(pv) >= 2:
            cp.extend((pv - pv.mean()).tolist()); ce.extend((yv - yv.mean()).tolist())
    out["centered_r"] = float(pearsonr(cp, ce)[0]) if len(cp) > 3 and np.std(cp) > 1e-12 and np.std(ce) > 1e-12 else None
    return out


def fit_full(phi, y):
    best = (1e9, 60.0, None)
    for d in np.arange(25.0, 90.01, 0.5):
        t = np.radians(phi - d); c = np.cos(t)
        X = np.column_stack([c ** 2, c, np.ones_like(c)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        mse = float(np.mean((X @ coef - y) ** 2))
        if mse < best[0]:
            best = (mse, float(d), coef)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--j-dir", default="data/model_j_clean")
    ap.add_argument("--pred-dir", default="results/j_clean_noaug_seedavg")
    ap.add_argument("--out", default="results/j_train_only_grid_search")
    args = ap.parse_args()
    root = args.root
    proj = root
    jdir = os.path.join(proj, args.j_dir)
    samples = [json.loads(l) for l in open(os.path.join(jdir, "j_samples.jsonl"), encoding="utf-8")]
    per = json.load(open(os.path.join(proj, args.pred_dir, "test_per_sample.json")))["J"]

    direct = defaultdict(dict); exp_map = defaultdict(dict); seq_by_eid = {}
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
            direct[eid][int(pos)] = float(pv); exp_map[eid][int(pos)] = float(ev)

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
    out = {"convention": "J = A cos^2(phi - Delta) + B cos(phi - Delta) + C; phi = dihedral(C_{i-1},N_i,CA_i,C_i); "
                         "H-N-CA-H theta = phi - 60 deg; Delta grid 25-90 deg step 0.5 deg, selected on training entries only",
           "raw_delta_historical": RAW_DELTA, "sources": {}, "parameter_sets": PARAMS}
    for source, mp in methods.items():
        recs = []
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
            out["sources"][source] = {"n_train": len(train), "n_test": len(test), "error": "insufficient"}
            continue
        phi_tr = np.array([r[3] for r in train], float); y_tr = np.array([r[2] for r in train], float)
        phi_te = np.array([r[3] for r in test], float); y_te = np.array([r[2] for r in test], float)
        eid_te = [r[0] for r in test]
        src_out = {"train": {"n_entries": len({r[0] for r in train}), "n_values": len(train)},
                   "test": {"n_entries": len({r[0] for r in test}), "n_values": len(test)},
                   "parameter_grid": {}}
        # Literature sets: fixed (A,B,C), scan Delta on train
        for p in PARAMS:
            curve = []
            best = (1e9, p["delta0"])
            for d in np.arange(25.0, 90.01, 0.5):
                mse = float(np.mean((karplus(phi_tr, p["A"], p["B"], p["C"], d) - y_tr) ** 2))
                curve.append([round(float(d), 1), round(mse, 6)])
                if mse < best[0]:
                    best = (mse, float(d))
            d_best = best[1]
            pred_te = karplus(phi_te, p["A"], p["B"], p["C"], d_best)
            raw0_te = karplus(phi_te, p["A"], p["B"], p["C"], p["delta0"])
            src_out["parameter_grid"][p["name"]] = {
                "A": p["A"], "B": p["B"], "C": p["C"], "delta0_deg": p["delta0"],
                "train_best_delta_deg": d_best, "train_mse_best": best[0],
                "train_mse_at_delta0": float(np.mean((karplus(phi_tr, p["A"], p["B"], p["C"], p["delta0"]) - y_tr) ** 2)),
                "test_at_delta0": metrics(y_te, raw0_te, eid_te),
                "test_at_train_best_delta": metrics(y_te, pred_te, eid_te),
                "grid_curve": curve,
            }
        # Default literature parameterization (Schmidt 1999), canonical Delta=60
        k60_tr = karplus(phi_tr, DEFAULT["A"], DEFAULT["B"], DEFAULT["C"], 60.0)
        k60_te = karplus(phi_te, DEFAULT["A"], DEFAULT["B"], DEFAULT["C"], 60.0)
        # train-only additive offset (Hz), A/B/C/Delta fixed
        b_off = float(np.mean(y_tr - k60_tr))
        off_te = k60_te + b_off
        # train-only affine (offset + scale), A/B/C/Delta fixed
        X60 = np.column_stack([k60_tr, np.ones_like(k60_tr)])
        coef60, *_ = np.linalg.lstsq(X60, y_tr, rcond=None)
        aff_te = coef60[0] * k60_te + coef60[1]
        # Default parameters, historical fixed Delta=55 vs train-selected Delta
        raw55_te = karplus(phi_te, DEFAULT["A"], DEFAULT["B"], DEFAULT["C"], RAW_DELTA)
        raw60_te = k60_te
        best_d = src_out["parameter_grid"]["Schmidt_1999"]["train_best_delta_deg"]
        best_te = karplus(phi_te, DEFAULT["A"], DEFAULT["B"], DEFAULT["C"], best_d)
        # linear rescale of raw Delta=55
        p_raw_tr = karplus(phi_tr, DEFAULT["A"], DEFAULT["B"], DEFAULT["C"], RAW_DELTA)
        X = np.column_stack([p_raw_tr, np.ones_like(p_raw_tr)])
        coef, *_ = np.linalg.lstsq(X, y_tr, rcond=None)
        lin_te = coef[0] * raw55_te + coef[1]
        # full refit
        d_full, coef_full = fit_full(phi_tr, y_tr)
        full_te = karplus(phi_te, coef_full[0], coef_full[1], coef_full[2], d_full)
        src_out["test_metrics"] = {
            "karplus_raw_delta55": metrics(y_te, raw55_te, eid_te),
            "karplus_raw_delta60": metrics(y_te, raw60_te, eid_te),
            "karplus_lit_delta60_plus_train_offset": metrics(y_te, off_te, eid_te),
            "karplus_lit_delta60_train_affine": metrics(y_te, aff_te, eid_te),
            "karplus_train_selected_delta": metrics(y_te, best_te, eid_te),
            "karplus_linear_rescale_of_delta55": metrics(y_te, lin_te, eid_te),
            "karplus_full_refit": metrics(y_te, full_te, eid_te),
        }
        src_out["fits"] = {
            "lit_delta60_additive_offset": b_off,
            "lit_delta60_affine_a": float(coef60[0]), "lit_delta60_affine_b": float(coef60[1]),
            "delta55_linear_a": float(coef[0]), "delta55_linear_b": float(coef[1]),
            "full_delta_deg": d_full, "full_A": float(coef_full[0]),
            "full_B": float(coef_full[1]), "full_C": float(coef_full[2]),
        }
        out["sources"][source] = src_out
        print(f"[{source}] train={src_out['train']} test={src_out['test']}")
        for p in PARAMS:
            g = src_out["parameter_grid"][p["name"]]
            print(f"  {p['name']:20s} Delta*={g['train_best_delta_deg']:.1f} "
                  f"trainMSE={g['train_mse_best']:.4f} test r={g['test_at_train_best_delta']['r']:.3f} "
                  f"MAE={g['test_at_train_best_delta']['MAE']:.3f}")
        print("  raw55", {k: round(v, 3) if isinstance(v, float) else v for k, v in src_out["test_metrics"]["karplus_raw_delta55"].items()})

    outdir = os.path.join(proj, args.out)
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(os.path.join(outdir, "grid_search.json"), "w"), indent=1)
    # compact csv of grid curves for SI/plotting
    with open(os.path.join(outdir, "grid_curves.csv"), "w") as f:
        f.write("source,parameter_set,A,B,C,delta_deg,train_mse\n")
        for src, sd in out["sources"].items():
            for p in PARAMS:
                g = sd["parameter_grid"][p["name"]]
                for d, mse in g["grid_curve"]:
                    f.write(f"{src},{p['name']},{p['A']},{p['B']},{p['C']},{d},{mse}\n")
    print("saved", os.path.join(outdir, "grid_search.json"))


if __name__ == "__main__":
    main()