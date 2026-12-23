"""Build sequence-clustered (>=90% identity) 5-fold CV splits for relaxation data."""
import argparse, json, os, random
from collections import defaultdict
import numpy as np
from Bio.Align import PairwiseAligner

TASKS = ["R1", "R2", "NOE", "S2"]


def kmer_set(seq, k=4):
    return set(seq[i:i + k] for i in range(max(0, len(seq) - k + 1)))


def identity(a, b, aligner):
    aln = aligner.align(a, b)[0]
    # aligned columns: count matches / alignment length
    astr, bstr = aln[0], aln[1]
    matches = sum(1 for x, y in zip(astr, bstr) if x == y and x != "-")
    alen = len(astr)
    return matches / max(alen, 1)


def cluster_sequences(seqs, thresh=0.9):
    seqs = sorted(seqs, key=lambda s: (-len(s), s))
    km = {s: kmer_set(s) for s in seqs}
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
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

    n_pairs = 0; n_cand = 0; n_edges = 0
    for i in range(n):
        si = seqs[i]; ki = km[si]
        for j in range(i + 1, n):
            sj = seqs[j]
            if min(len(si), len(sj)) / max(len(si), len(sj)) < 0.7:
                continue
            n_pairs += 1
            kj = km[sj]
            inter = len(ki & kj)
            if inter / max(1, min(len(ki), len(kj))) < 0.12:
                continue
            n_cand += 1
            if find(i) == find(j):
                continue
            idt = identity(si, sj, aligner)
            n_edges += 1
            if idt >= thresh:
                union(i, j)
    clusters = defaultdict(list)
    for i, s in enumerate(seqs):
        clusters[find(i)].append(s)
    cl = sorted(clusters.values(), key=lambda c: -len(c))
    print(f"[cluster] seqs={n} pairs_checked={n_pairs} aligned={n_edges} clusters={len(cl)} "
          f"largest={[len(c) for c in cl[:8]]} singletons={sum(1 for c in cl if len(c)==1)}", flush=True)
    return cl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thresh", type=float, default=0.9)
    args = ap.parse_args()
    base = args.base
    mdir = os.path.join(base, "data", "model")
    samples = [json.loads(l) for l in open(os.path.join(mdir, "relax_samples.jsonl"), encoding="utf-8")]
    norm0 = json.load(open(os.path.join(mdir, "norm_stats.json")))
    seqs = sorted({s["seq"] for s in samples})
    clusters = cluster_sequences(seqs, thresh=args.thresh)
    rng = random.Random(args.seed)
    # greedily assign clusters to folds balancing sequence count and residues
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
    for k in range(args.folds):
        print(f"[cluster-cv] fold{k}: clusters={len(fold_clusters[k])} seqs={sum(len(clusters[i]) for i in fold_clusters[k])} residues={sum(sum(len(s) for s in clusters[i]) for i in fold_clusters[k])}")
    for k in range(args.folds):
        test_clusters = set(fold_clusters[k])
        test_seqs = set(s for ci in test_clusters for s in clusters[ci])
        rest_ci = [ci for ci in range(len(clusters)) if ci not in test_clusters]
        # validation: ~10% of remaining clusters (by count), random
        rng2 = random.Random(args.seed + 100 + k)
        rest_shuffled = rest_ci[:]
        rng2.shuffle(rest_shuffled)
        n_val = max(1, int(round(0.10 * len(rest_shuffled))))
        val_ci = set(rest_shuffled[:n_val])
        val_seqs = set(s for ci in val_ci for s in clusters[ci])
        tr_seqs = set(s for ci in rest_ci if ci not in val_ci for s in clusters[ci])
        assert not (tr_seqs & val_seqs) and not (tr_seqs & test_seqs) and not (val_seqs & test_seqs)
        sp = {s: "train" for s in tr_seqs}
        sp.update({s: "val" for s in val_seqs})
        sp.update({s: "test" for s in test_seqs})
        fdir = os.path.join(base, "data", "model_cv_homology", f"fold{k}")
        os.makedirs(fdir, exist_ok=True)
        fsamples = []
        for s in samples:
            t = dict(s); t["split"] = sp[s["seq"]]; fsamples.append(t)
        with open(os.path.join(fdir, "relax_samples.jsonl"), "w", encoding="utf-8") as f:
            for s in fsamples:
                f.write(json.dumps(s) + "\n")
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
            norm[tname] = {"transform": norm0[tname]["transform"], "mean": float(a.mean()), "std": float(a.std()),
                           "n_values": int(len(a)), "min": float(a.min()), "max": float(a.max())}
        json.dump(norm, open(os.path.join(fdir, "norm_stats.json"), "w"), indent=2)
        c = {x: sum(1 for s in fsamples if s["split"] == x) for x in ["train", "val", "test"]}
        print(f"[cluster-cv] fold{k}: seqs train/val/test={len(tr_seqs)}/{len(val_seqs)}/{len(test_seqs)} samples={c['train']}/{c['val']}/{c['test']}")
    json.dump({"threshold": args.thresh, "n_clusters": len(clusters),
               "cluster_sizes": [len(c) for c in clusters],
               "fold_cluster_sizes": [[len(clusters[i]) for i in fold_clusters[k]] for k in range(args.folds)]},
              open(os.path.join(base, "data", "model_cv_homology", "cluster_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
