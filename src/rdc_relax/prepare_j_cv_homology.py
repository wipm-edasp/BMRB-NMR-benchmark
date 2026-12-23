"""Prepare >=90%-identity-clustered 5-fold CV splits for J-coupling."""
import argparse, json, os, random, sys
import sys
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from prepare_relax_cv_homology import cluster_sequences


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--thresh", type=float, default=0.9)
    ap.add_argument("--val-frac", type=float, default=0.12)
    ap.add_argument("--src-dir", default="data/model_j_blind")
    ap.add_argument("--out-dir", default="data/model_j_cv")
    args = ap.parse_args()
    base = args.base
    indir = os.path.join(base, args.src_dir)
    outdir = os.path.join(base, args.out_dir)
    os.makedirs(outdir, exist_ok=True)
    samples = [json.loads(l) for l in open(os.path.join(indir, "j_samples.jsonl"), encoding="utf-8")]
    seqs = sorted({s["seq"] for s in samples})
    clusters = cluster_sequences(seqs, thresh=args.thresh)
    print(f"[j-cv] seqs={len(seqs)} clusters={len(clusters)} sizes={sorted([len(c) for c in clusters], reverse=True)[:10]}", flush=True)
    # greedy balance sequence count then total residues
    order = sorted(range(len(clusters)), key=lambda i: (-len(clusters[i]), -sum(len(s) for s in clusters[i])))
    fold_clusters = [[] for _ in range(args.folds)]
    nseq = [0] * args.folds
    nres = [0] * args.folds
    for ci in order:
        c = clusters[ci]
        k = min(range(args.folds), key=lambda f: (nseq[f], nres[f]))
        fold_clusters[k].append(ci)
        nseq[k] += len(c)
        nres[k] += sum(len(s) for s in c)
    seq2cl = {s: i for i, c in enumerate(clusters) for s in c}
    meta = {"threshold": args.thresh, "n_sequences": len(seqs), "n_clusters": len(clusters), "folds": []}
    for k in range(args.folds):
        test_cl = set(fold_clusters[k])
        rest = [ci for ci in range(len(clusters)) if ci not in test_cl]
        rng = random.Random(42 + k)
        rest_shuffled = rest[:]
        rng.shuffle(rest_shuffled)
        n_val = max(1, int(round(args.val_frac * len(rest_shuffled))))
        val_cl = set(rest_shuffled[:n_val])
        sp = {}
        for s in seqs:
            ci = seq2cl[s]
            sp[s] = "test" if ci in test_cl else ("val" if ci in val_cl else "train")
        fdir = os.path.join(outdir, f"fold{k}")
        os.makedirs(fdir, exist_ok=True)
        fs = []
        for s in samples:
            t = dict(s)
            t["split"] = sp[s["seq"]]
            fs.append(t)
        with open(os.path.join(fdir, "j_samples.jsonl"), "w", encoding="utf-8") as f:
            for s in fs:
                f.write(json.dumps(s) + "\n")
        vals = []
        for s in fs:
            if s["split"] == "train":
                vals.extend([float(v) for v in s["targets"]["J"]["values"]])
        vals = np.array(vals, float)
        norm = {"J": {"transform": "linear", "mean": float(vals.mean()), "std": float(vals.std()),
                      "n_values": int(len(vals)), "min": float(vals.min()), "max": float(vals.max())}}
        json.dump(norm, open(os.path.join(fdir, "norm_stats.json"), "w"), indent=2)
        c = Counter(s["split"] for s in fs)
        cs = {sp_: len({s["seq"] for s in fs if s["split"] == sp_}) for sp_ in ["train", "val", "test"]}
        ntest_values = sum(len(s["targets"]["J"]["values"]) for s in fs if s["split"] == "test")
        meta["folds"].append({"fold": k, "seqs": cs, "entries": dict(c), "test_values": ntest_values,
                              "n_test_clusters": len(test_cl), "n_val_clusters": len(val_cl)})
        print(f"[j-cv] fold{k} seqs={cs} entries={dict(c)} test_values={ntest_values}", flush=True)
    json.dump(meta, open(os.path.join(outdir, "fold_meta.json"), "w"), indent=2)
    print("saved", outdir)


if __name__ == "__main__":
    main()
