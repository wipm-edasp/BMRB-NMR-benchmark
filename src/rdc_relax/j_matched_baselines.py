"""Matched evaluation of J-coupling direct model vs Karplus baselines on the 21 blind-test sequences."""
import argparse, json, math, os, sys
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))
from rdc_tensor_pipeline import parse_pdb_chains, match_chain
from af2_karplus_baseline import phi_from_residues, karplus
from prepare_relax_cv_homology import cluster_sequences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    args = ap.parse_args()
    base = args.base
    proj = base
    jblind = os.path.join(proj, "data", "model_j_blind")
    samples = [json.loads(l) for l in open(os.path.join(jblind, "j_samples.jsonl"), encoding="utf-8")]
    test_samples = [s for s in samples if s["split"] == "test"]
    per = json.load(open(os.path.join(proj, "results", "j_blind_noaug", "test_per_sample.json")))["J"]
    # entry -> {pos: direct_pred} and exp map
    direct = defaultdict(dict)
    exp_map = defaultdict(dict)
    seq_by_eid = {}
    for s in test_samples:
        sid = s["sample_id"]; eid = str(s["entry_id"]); seq_by_eid[eid] = s["seq"]
        if sid not in per:
            continue
        positions = s["targets"]["J"]["positions"]
        preds = per[sid]["pred"]; exps = per[sid]["exp"]
        if len(positions) != len(preds):
            print("length mismatch", sid, len(positions), len(preds))
            continue
        for pos, p, e in zip(positions, preds, exps):
            direct[eid][int(pos)] = float(p)
            exp_map[eid][int(pos)] = float(e)
    # structure maps
    pdb_esm_dir = os.path.join(base, "pdb_esm")
    pdb_exp_dir = os.path.join(base, "pdb_experimental")
    pdbmap = json.load(open(os.path.join(base, "bmrb_to_pdb.json")))
    af2m = json.load(open(os.path.join(proj, "results", "af2_baseline", "metrics.json")))
    af2_map = {}
    for row in af2m.get("af2", {}).get("matched", []):
        eid, acc, ch, off, n = row
        af2_map[str(eid)] = (acc, os.path.join(proj, "data", "af2_pdb", f"{acc}.pdb"))
    methods = {
        "ESMFold": {eid: (eid, os.path.join(pdb_esm_dir, f"{eid}.pdb")) for eid in seq_by_eid},
        "AF2": {eid: af2_map[eid] for eid in seq_by_eid if eid in af2_map},
        "ExpPDB": {eid: (str(pdbmap[eid]).upper(), os.path.join(pdb_exp_dir, f"{pdbmap[eid]}.pdb")) for eid in seq_by_eid if str(eid) in pdbmap and os.path.exists(os.path.join(pdb_exp_dir, f"{pdbmap[eid]}.pdb"))},
    }
    cache = {}
    out = {"n_test_sequences": len(test_samples), "methods": {}}
    paired = {}
    for name, mp in methods.items():
        pvals, evals, svals = [], [], []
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
            for pos, expv in exp_map[eid].items():
                if pos not in direct[eid]:
                    continue
                phi = phi_from_residues(residues, pos)
                if phi is None:
                    continue
                jk = karplus(phi)
                pvals.append(direct[eid][pos]); evals.append(expv); svals.append(jk)
                paired.setdefault("entries", []).append((eid, direct[eid][pos], jk, expv))
        if not pvals:
            out["methods"][name] = {"n_entries": 0}
            continue
        p = np.array(pvals); e = np.array(evals); k = np.array(svals)
        r_d = float(pearsonr(p, e)[0]); r_k = float(pearsonr(k, e)[0])
        mae_d = float(mean_absolute_error(e, p)); mae_k = float(mean_absolute_error(e, k))
        # sequence-cluster bootstrap on paired entries
        by_eid = defaultdict(list)
        for eid, pv, kv, ev in paired["entries"]:
            by_eid[eid].append((pv, kv, ev))
        # note paired accumulates across methods; rebuild per method below instead
        out["methods"][name] = {
            "n_entries": len({row[0] for row in [r for r in []]}) if False else None,
        }
        out["methods"][name] = None
    # redo cleanly per method with per-entry records and paired bootstrap
    out = {"n_test_sequences": len(test_samples), "methods": {}}
    entries_by_method = {}
    for name, mp in methods.items():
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
            for pos, expv in exp_map[eid].items():
                if pos not in direct[eid]:
                    continue
                phi = phi_from_residues(residues, pos)
                if phi is None:
                    continue
                recs.append((eid, direct[eid][pos], karplus(phi), expv))
        if not recs:
            out["methods"][name] = {"n_entries": 0}
            continue
        entries_by_method[name] = recs
        eids = sorted({r[0] for r in recs})
        p = np.array([r[1] for r in recs]); k = np.array([r[2] for r in recs]); e = np.array([r[3] for r in recs])
        rng = np.random.default_rng(42)
        dr, dm = [], []
        for _ in range(1000):
            sel = rng.choice(eids, size=len(eids), replace=True)
            pp, kk, ee = [], [], []
            for eid in sel:
                rows = [r for r in recs if r[0] == eid]
                pp.extend([r[1] for r in rows]); kk.extend([r[2] for r in rows]); ee.extend([r[3] for r in rows])
            pp = np.array(pp); kk = np.array(kk); ee = np.array(ee)
            if np.std(pp) < 1e-12 or np.std(kk) < 1e-12 or np.std(ee) < 1e-12:
                continue
            dr.append(pearsonr(pp, ee)[0] - pearsonr(kk, ee)[0])
            dm.append(mean_absolute_error(ee, kk) - mean_absolute_error(ee, pp))
        out["methods"][name] = {
            "n_entries": len(eids), "n_points": len(recs),
            "direct": {"r": float(pearsonr(p, e)[0]), "MAE": float(mean_absolute_error(e, p)), "RMSE": float(math.sqrt(mean_squared_error(e, p)))},
            "karplus": {"r": float(pearsonr(k, e)[0]), "MAE": float(mean_absolute_error(e, k)), "RMSE": float(math.sqrt(mean_squared_error(e, k)))},
            "delta_direct_minus_karplus": {"r": float(pearsonr(p, e)[0] - pearsonr(k, e)[0]),
                                            "MAE": float(mean_absolute_error(e, k) - mean_absolute_error(e, p)),
                                            "r_CI95": [float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))] if dr else None,
                                            "MAE_CI95": [float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))] if dm else None},
        }
    # max identity / cluster overlap check on J blind split
    all_seqs = sorted({s["seq"] for s in samples})
    clusters = cluster_sequences(all_seqs, thresh=0.9)
    seq2cl = {s: i for i, c in enumerate(clusters) for s in c}
    train_seqs = {s["seq"] for s in samples if s["split"] in ("train", "val")}
    test_seqs = {s["seq"] for s in test_samples}
    train_cl = {seq2cl[s] for s in train_seqs}
    shared_cl = sorted({seq2cl[s] for s in test_seqs} & train_cl)
    shared_eids = sorted({str(s["entry_id"]) for s in test_samples if seq2cl[s["seq"]] in train_cl})
    out["identity_audit"] = {
        "n_clusters_90": len(clusters),
        "n_test_sequences": len(test_seqs),
        "test_sequences_sharing_90pct_cluster_with_trainval": sum(1 for s in test_seqs if seq2cl[s] in train_cl),
        "shared_cluster_ids": shared_cl,
        "shared_test_entries": shared_eids,
    }
    # sensitivity excluding the shared-cluster test entries
    out["sensitivity_excluding_shared_cluster"] = {}
    for name, recs in entries_by_method.items():
        sub = [r for r in recs if r[0] not in shared_eids]
        if len(sub) < 3:
            continue
        p = np.array([r[1] for r in sub]); k = np.array([r[2] for r in sub]); e = np.array([r[3] for r in sub])
        out["sensitivity_excluding_shared_cluster"][name] = {
            "n_points": len(sub),
            "direct": {"r": float(pearsonr(p, e)[0]), "MAE": float(mean_absolute_error(e, p))},
            "karplus": {"r": float(pearsonr(k, e)[0]), "MAE": float(mean_absolute_error(e, k))},
            "delta_r": float(pearsonr(p, e)[0] - pearsonr(k, e)[0]),
            "delta_MAE_karplus_minus_direct": float(mean_absolute_error(e, k) - mean_absolute_error(e, p)),
        }
    outdir = os.path.join(proj, "results", "j_matched_baselines")
    os.makedirs(outdir, exist_ok=True)
    json.dump(out, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
