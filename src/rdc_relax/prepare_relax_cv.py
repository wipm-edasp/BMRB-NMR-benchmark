"""Create 5-fold sequence-grouped CV splits and per-fold train-only normalization stats."""
import argparse, json, os, random, hashlib
from collections import defaultdict
import numpy as np
from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    base = args.base
    mdir = os.path.join(base, "data", "model")
    samples = [json.loads(l) for l in open(os.path.join(mdir, "relax_samples.jsonl"), encoding="utf-8")]
    norm0 = json.load(open(os.path.join(mdir, "norm_stats.json")))
    TASKS = ["R1", "R2", "NOE", "S2"]
    seqs = sorted({s["seq"] for s in samples})
    rng = random.Random(args.seed)
    # stratify folds by length bins with greedy balancing
    bins = [0, 50, 90, 130, 180, 10000]
    groups = defaultdict(list)
    for s in seqs:
        b = np.digitize(len(s), bins[1:-1])
        groups[int(b)].append(s)
    fold_of = {}
    for b in sorted(groups):
        arr = groups[b]
        rng.shuffle(arr)
        for i, s in enumerate(arr):
            fold_of[s] = i % args.folds
    for k in range(args.folds):
        test_seqs = [s for s in seqs if fold_of[s] == k]
        rest_seqs = [s for s in seqs if fold_of[s] != k]
        lens = np.array([len(s) for s in rest_seqs])
        lb = np.digitize(lens, [40, 80, 120, 180])
        try:
            tr_seqs, va_seqs = train_test_split(rest_seqs, test_size=0.10, random_state=args.seed, stratify=lb)
        except Exception:
            tr_seqs, va_seqs = train_test_split(rest_seqs, test_size=0.10, random_state=args.seed)
        sp = {s: "train" for s in tr_seqs}
        sp.update({s: "val" for s in va_seqs})
        sp.update({s: "test" for s in test_seqs})
        fdir = os.path.join(base, "data", "model_cv", f"fold{k}")
        os.makedirs(fdir, exist_ok=True)
        fsamples = []
        for s in samples:
            t = dict(s)
            t["split"] = sp[s["seq"]]
            fsamples.append(t)
        with open(os.path.join(fdir, "relax_samples.jsonl"), "w", encoding="utf-8") as f:
            for s in fsamples:
                f.write(json.dumps(s) + "\n")
        # per-fold norm stats from fold-train only
        norm = {}
        for tname in TASKS:
            vals = []
            for s in fsamples:
                if s["split"] == "train" and tname in s["targets"]:
                    v = np.array(s["targets"][tname]["values"], dtype=float)
                    if norm0[tname]["transform"] == "log":
                        v = np.log(np.clip(v, 1e-3, None))
                    vals.append(v)
            a = np.concatenate(vals) if vals else np.array([0.0])
            norm[tname] = {"transform": norm0[tname]["transform"], "mean": float(a.mean()), "std": float(a.std()),
                           "n_values": int(len(a)), "min": float(a.min()), "max": float(a.max())}
        json.dump(norm, open(os.path.join(fdir, "norm_stats.json"), "w"), indent=2)
        c = {x: sum(1 for s in fsamples if s["split"] == x) for x in ["train", "val", "test"]}
        print(f"[cv-prep] fold{k}: seq train/val/test={len(tr_seqs)}/{len(va_seqs)}/{len(test_seqs)} "
              f"samples={c['train']}/{c['val']}/{c['test']}")


if __name__ == "__main__":
    main()
