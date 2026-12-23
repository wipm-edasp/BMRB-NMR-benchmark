"""Build entry-level, coverage-aware-identity clustered 5-fold CV splits.

Clusters sequences by the same coverage-aware identity used in
audit_leakage_sensitivity.py (matched residues / length of shorter sequence),
first merging sequences that belong to the same BMRB entry. Clusters are then
assigned greedily to 5 folds so that no entry or >=threshold-identical sequence
crosses train/val/test.
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from audit_leakage_sensitivity import best_identity

TASKS = ["R1", "R2", "NOE", "S2"]


def cluster_sequences(seqs, seq_entries, thresh):
    n = len(seqs)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # entry-level grouping first: sequences from the same entry never split
    entry_first = {}
    for i, eids in enumerate(seq_entries):
        for e in eids:
            if e in entry_first:
                union(i, entry_first[e])
            else:
                entry_first[e] = i

    # coverage-aware identity clustering
    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            if best_identity(seqs[i], [seqs[j]]) >= thresh:
                union(i, j)

    groups = defaultdict(list)
    for i, s in enumerate(seqs):
        groups[find(i)].append(s)
    clusters = sorted(groups.values(), key=lambda c: (-len(c), -sum(len(x) for x in c), c[0]))
    print(f"[cov-cluster] seqs={n} threshold={thresh} clusters={len(clusters)} "
          f"largest={[len(c) for c in clusters[:8]]} "
          f"singletons={sum(1 for c in clusters if len(c) == 1)}", flush=True)
    return clusters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--task", required=True, choices=["J", "relax"])
    ap.add_argument("--thresh", type=float, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    base = args.base
    if args.task == "J":
        src_dir = os.path.join(base, "data", "model_j_clean")
        samples_file = "j_samples.jsonl"
        val_frac = 0.12 if args.val_frac is None else args.val_frac
    else:
        src_dir = os.path.join(base, "data", "model")
        samples_file = "relax_samples.jsonl"
        val_frac = 0.10 if args.val_frac is None else args.val_frac

    samples = [json.loads(l) for l in open(os.path.join(src_dir, samples_file), encoding="utf-8")]
    norm0 = json.load(open(os.path.join(src_dir, "norm_stats.json")))
    seq_entries = defaultdict(set)
    for s in samples:
        seq_entries[s["seq"]].add(str(s["entry_id"]))
    seqs = sorted(seq_entries)
    clusters = cluster_sequences(seqs, [seq_entries[s] for s in seqs], args.thresh)

    rng = random.Random(args.seed)
    order = list(range(len(clusters)))
    rng.shuffle(order)
    order.sort(key=lambda i: -sum(len(s) for s in clusters[i]))
    fold_clusters = [[] for _ in range(args.folds)]
    fold_nseq = [0] * args.folds
    fold_res = [0] * args.folds
    for ci in order:
        c = clusters[ci]
        k = min(range(args.folds), key=lambda f: (fold_nseq[f] + len(c), fold_res[f]))
        fold_clusters[k].append(ci)
        fold_nseq[k] += len(c)
        fold_res[k] += sum(len(s) for s in c)

    seq2cl = {s: i for i, c in enumerate(clusters) for s in c}
    report = {"task": args.task, "threshold": args.thresh, "n_sequences": len(seqs),
              "n_entries": len({str(s["entry_id"]) for s in samples}),
              "n_clusters": len(clusters), "cluster_sizes": [len(c) for c in clusters],
              "clusters": clusters,
              "fold_cluster_counts": [len(fc) for fc in fold_clusters], "folds": []}

    for k in range(args.folds):
        test_cl = set(fold_clusters[k])
        rest = [ci for ci in range(len(clusters)) if ci not in test_cl]
        rng2 = random.Random(args.seed + 100 + k)
        rest_shuffled = rest[:]
        rng2.shuffle(rest_shuffled)
        n_val = max(1, int(round(val_frac * len(rest_shuffled))))
        val_cl = set(rest_shuffled[:n_val])
        sp = {}
        for s in seqs:
            ci = seq2cl[s]
            sp[s] = "test" if ci in test_cl else ("val" if ci in val_cl else "train")
        fdir = os.path.join(base, args.out_dir, f"fold{k}")
        os.makedirs(fdir, exist_ok=True)
        fsamples = []
        for s in samples:
            t = dict(s)
            t["split"] = sp[s["seq"]]
            fsamples.append(t)
        with open(os.path.join(fdir, samples_file), "w", encoding="utf-8") as f:
            for s in fsamples:
                f.write(json.dumps(s) + "\n")

        # train-only normalization
        if args.task == "J":
            vals = np.array([float(v) for s in fsamples if s["split"] == "train"
                             for v in s["targets"]["J"]["values"]], float)
            norm = {"J": {"transform": "linear", "mean": float(vals.mean()), "std": float(vals.std()),
                          "n_values": int(len(vals)), "min": float(vals.min()), "max": float(vals.max())}}
        else:
            norm = {}
            for tname in TASKS:
                vals = []
                for s in fsamples:
                    if s["split"] == "train" and tname in s["targets"]:
                        v = np.array(s["targets"][tname]["values"], float)
                        if norm0[tname]["transform"] == "log":
                            v = np.log(np.clip(v, 1e-3, None))
                        vals.append(v)
                a = np.concatenate(vals) if vals else np.array([0.0])
                norm[tname] = {"transform": norm0[tname]["transform"], "mean": float(a.mean()),
                               "std": float(a.std()), "n_values": int(len(a)),
                               "min": float(a.min()), "max": float(a.max())}
        json.dump(norm, open(os.path.join(fdir, "norm_stats.json"), "w"), indent=2)

        c = Counter(s["split"] for s in fsamples)
        cs = {sp_: len({s["seq"] for s in fsamples if s["split"] == sp_}) for sp_ in ["train", "val", "test"]}
        ce = {sp_: len({str(s["entry_id"]) for s in fsamples if s["split"] == sp_}) for sp_ in ["train", "val", "test"]}
        test_values = sum(len(s["targets"]["J"]["values"]) if args.task == "J" else
                          sum(len(s["targets"][t]["values"]) for t in s["targets"])
                          for s in fsamples if s["split"] == "test")
        rec = {"fold": k, "seqs": cs, "entries": ce, "samples": dict(c),
               "test_values": int(test_values), "n_test_clusters": len(test_cl),
               "n_val_clusters": len(val_cl)}
        report["folds"].append(rec)
        print(f"[cov-cv] fold{k} seqs={cs} entries={ce} samples={dict(c)} test_values={test_values}", flush=True)

    outdir = os.path.join(base, args.out_dir)
    os.makedirs(outdir, exist_ok=True)
    json.dump(report, open(os.path.join(outdir, "cluster_report.json"), "w"), indent=1)
    json.dump(report, open(os.path.join(outdir, "fold_meta.json"), "w"), indent=1)
    print("saved", outdir)


if __name__ == "__main__":
    main()