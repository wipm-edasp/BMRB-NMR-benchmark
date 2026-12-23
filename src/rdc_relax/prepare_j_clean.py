"""Filter J-coupling data to a physical window [0.5, 12.0] Hz and write clean split."""
import argparse, json, os
import numpy as np

LO, HI = 0.5, 12.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--src-dir", default="data/model_j_blind")
    ap.add_argument("--out-dir", default="data/model_j_clean")
    args = ap.parse_args()
    base = args.base
    src = os.path.join(base, args.src_dir, "j_samples.jsonl")
    samples = [json.loads(l) for l in open(src, encoding="utf-8")]
    out = []
    report = {"window_Hz": [LO, HI], "n_entries_before": len(samples), "n_values_before": 0,
              "n_values_after": 0, "n_values_excluded": 0, "excluded_examples": []}
    for s in samples:
        t = s["targets"]["J"]
        vals = np.asarray(t["values"], float)
        pos = np.asarray(t["positions"], int)
        keep = (vals >= LO) & (vals <= HI)
        report["n_values_before"] += int(len(vals))
        report["n_values_after"] += int(keep.sum())
        report["n_values_excluded"] += int((~keep).sum())
        if (~keep).any() and len(report["excluded_examples"]) < 20:
            for p, v in zip(pos[~keep][:3], vals[~keep][:3]):
                report["excluded_examples"].append({"entry_id": str(s["entry_id"]), "pos": int(p), "value": float(v)})
        if not keep.any():
            continue
        ns = dict(s)
        ns["targets"] = {"J": {"positions": pos[keep].tolist(), "values": vals[keep].tolist(),
                               "errors": [t["errors"][i] for i in np.where(keep)[0]]}}
        out.append(ns)
    report["n_entries_after"] = len(out)
    report["n_sequences_after"] = len({s["seq"] for s in out})
    report["n_test_after"] = sum(1 for s in out if s["split"] == "test")
    report["n_test_values_after"] = sum(len(s["targets"]["J"]["values"]) for s in out if s["split"] == "test")
    # coverage over full sequences
    report["coverage_after"] = float(report["n_values_after"] / sum(len(s["seq"]) for s in out))
    tr_vals = np.array([v for s in out if s["split"] == "train" for v in s["targets"]["J"]["values"]], float)
    outdir = os.path.join(base, args.out_dir)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "j_samples.jsonl"), "w", encoding="utf-8") as f:
        for s in out:
            f.write(json.dumps(s) + "\n")
    norm = {"J": {"transform": "linear", "mean": float(tr_vals.mean()), "std": float(tr_vals.std()),
                  "n_values": int(len(tr_vals)), "min": float(tr_vals.min()), "max": float(tr_vals.max())}}
    json.dump(norm, open(os.path.join(outdir, "norm_stats.json"), "w"), indent=2)
    json.dump(report, open(os.path.join(outdir, "filter_report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
