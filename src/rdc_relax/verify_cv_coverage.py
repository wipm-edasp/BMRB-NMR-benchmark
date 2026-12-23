"""Audit coverage-aware CV splits: max test-vs-train/val identity and entry overlap."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from audit_leakage_sensitivity import best_identity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--samples-file", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = args.base
    out = {"data_dir": args.data_dir, "folds": []}
    for k in range(5):
        ss = [json.loads(l) for l in open(os.path.join(base, args.data_dir, f"fold{k}", args.samples_file), encoding="utf-8")]
        ref = [s for s in ss if s["split"] in ("train", "val")]
        test = [s for s in ss if s["split"] == "test"]
        ref_seqs = sorted({s["seq"] for s in ref})
        ref_entries = {str(s["entry_id"]) for s in ref}
        maxid = 0.0; worst = None
        for s in test:
            ident = best_identity(s["seq"], ref_seqs)
            if ident > maxid:
                maxid = ident; worst = str(s["entry_id"])
        out["folds"].append({
            "fold": k, "n_test_samples": len(test), "n_ref_sequences": len(ref_seqs),
            "max_test_trainval_identity": round(float(maxid), 4),
            "worst_test_entry": worst,
            "n_test_entries_also_in_ref": sum(1 for s in test if str(s["entry_id"]) in ref_entries),
        })
        print(out["folds"][-1], flush=True)
    json.dump(out, open(os.path.join(base, args.out), "w"), indent=2)


if __name__ == "__main__":
    main()