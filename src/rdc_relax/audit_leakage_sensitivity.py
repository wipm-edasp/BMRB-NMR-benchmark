"""Leakage sensitivity: exclude test samples sharing entry or high coverage-aware identity with train/val."""
import argparse, json, os, sys, difflib
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

TASKS = ["R1", "R2", "NOE", "S2"]


def kmers(seq, k=5):
    return {seq[i:i+k] for i in range(max(0, len(seq) - k + 1))}


def _identity_one(seq, s):
    """Order-dependent SequenceMatcher identity (matches / shorter length)."""
    L = len(seq)
    ks = kmers(seq); kr = kmers(s)
    shared = len(ks & kr)
    min_k = min(len(ks), len(kr), 1)
    if shared < max(1, int(0.08 * min_k)):
        return 0.0
    sm = difflib.SequenceMatcher(None, seq, s, autojunk=False)
    matches = sum(b.size for b in sm.get_matching_blocks())
    denom = min(L, len(s))
    return float(matches / denom) if denom > 0 else 0.0


def best_identity(seq, refs):
    """Symmetric coverage-aware identity: max over both sequence orders."""
    best = 0.0
    for s in refs:
        if not s:
            continue
        val = max(_identity_one(seq, s), _identity_one(s, seq))
        if val > best:
            best = val
    return float(best)


def pm(p, e):
    p = np.asarray(p, float); e = np.asarray(e, float)
    if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
        return None
    return {"n": int(len(p)), "r": float(pearsonr(p, e)[0]),
            "MAE": float(mean_absolute_error(e, p)),
            "RMSE": float(np.sqrt(mean_squared_error(e, p)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--thresh", type=float, default=0.70)
    args = ap.parse_args()
    base = args.base
    out = {"threshold": args.thresh, "relaxation": {}, "j": {}}
    # ---- relaxation all tasks, seed-averaged predictions ----
    mdir = os.path.join(base, "data", "model")
    seed_dirs = ["results/relax_cv_homology", "results/relax_cv_homology_seed43", "results/relax_cv_homology_seed123"]
    for t in TASKS:
        full = {"p": [], "e": []}; strict = {"p": [], "e": []}
        removed = 0; total = 0; entries_test = set(); entries_cross = set(); ids = []
        for k in range(5):
            ss = [json.loads(l) for l in open(os.path.join(base, "data", "model_cv_homology", f"fold{k}", "relax_samples.jsonl"), encoding="utf-8")]
            tr = [s for s in ss if s["split"] in ("train", "val")]
            ref_seqs = [s["seq"] for s in tr]
            ref_entries = {str(s["entry_id"]) for s in tr}
            test = [s for s in ss if s["split"] == "test" and t in s["targets"]]
            # load seed predictions per fold
            preds = []
            for sd in seed_dirs:
                ps = json.load(open(os.path.join(base, sd, f"fold{k}", "test_per_sample.json"))).get(t, {})
                preds.append(ps)
            for s in test:
                sid = s["sample_id"]
                if any(sid not in p for p in preds):
                    continue
                total += 1
                entries_test.add(str(s["entry_id"]))
                maxid = best_identity(s["seq"], ref_seqs)
                same_entry = str(s["entry_id"]) in ref_entries
                if same_entry:
                    entries_cross.add(str(s["entry_id"]))
                keep = (not same_entry) and (maxid < args.thresh)
                exp = np.asarray(s["targets"][t]["values"], float)
                pr = []
                for ps in preds:
                    pp = np.asarray(ps[sid]["pred"], float)
                    if len(pp) == len(exp):
                        pr.append(pp)
                if not pr:
                    continue
                pavg = np.mean(np.stack(pr, 0), 0)
                full["p"].extend(pavg.tolist()); full["e"].extend(exp.tolist())
                if keep:
                    strict["p"].extend(pavg.tolist()); strict["e"].extend(exp.tolist())
                else:
                    removed += 1
                    ids.append((str(s["entry_id"]), round(maxid, 3), same_entry))
        out["relaxation"][t] = {"n_test_samples": total, "n_removed_samples": removed,
                                "n_best_identity_removed": sum(1 for _, x, se in ids if not se and x >= args.thresh),
                                "n_same_entry_removed": sum(1 for _, x, se in ids if se),
                                "full": pm(full["p"], full["e"]), "strict": pm(strict["p"], strict["e"]),
                                "removed_examples": ids[:15]}
    # ---- J cleaned dataset, seed-averaged ----
    jdir = os.path.join(base, "data", "model_j_clean")
    js = [json.loads(l) for l in open(os.path.join(jdir, "j_samples.jsonl"), encoding="utf-8")]
    tr = [s for s in js if s["split"] in ("train", "val")]
    ref_seqs = [s["seq"] for s in tr]; ref_entries = {str(s["entry_id"]) for s in tr}
    per = json.load(open(os.path.join(base, "results", "j_clean_noaug_seedavg", "test_per_sample.json")))["J"]
    fullj = {"p": [], "e": []}; strictj = {"p": [], "e": []}; removed = 0; ids = []
    for s in js:
        if s["split"] != "test" or s["sample_id"] not in per:
            continue
        maxid = best_identity(s["seq"], ref_seqs)
        same_entry = str(s["entry_id"]) in ref_entries
        keep = (not same_entry) and (maxid < args.thresh)
        d = per[s["sample_id"]]
        fullj["p"].extend(d["pred"]); fullj["e"].extend(d["exp"])
        if keep:
            strictj["p"].extend(d["pred"]); strictj["e"].extend(d["exp"])
        else:
            removed += 1; ids.append((str(s["entry_id"]), round(maxid, 3), same_entry))
    out["j"] = {"n_removed_samples": removed, "full": pm(fullj["p"], fullj["e"]),
                "strict": pm(strictj["p"], strictj["e"]), "removed_examples": ids}
    json.dump(out, open(os.path.join(base, "results", "leakage_sensitivity.json"), "w"), indent=2)
    print(json.dumps(out, indent=2)[:4000])


if __name__ == "__main__":
    main()
