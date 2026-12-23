"""Prepare sequence-grouped blind-test split for J couplings using train_relax_head format."""
import argparse, json, os, hashlib
import numpy as np
from sklearn.model_selection import train_test_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    args = ap.parse_args()
    base = args.base
    datas = [json.loads(l) for l in open(os.path.join(base, "bmrb_J3_datas.jsonl"), encoding="utf-8")]
    more25 = [d for d in datas if len(d["seq"]) >= 25]
    seqs = sorted({d["seq"] for d in more25})
    lens = np.array([len(s) for s in seqs])
    lb = np.digitize(lens, [40, 60, 90, 120, 160])
    trainval, test = train_test_split(seqs, test_size=0.10, random_state=42, stratify=lb)
    lb2 = np.digitize(np.array([len(s) for s in trainval]), [40, 60, 90, 120, 160])
    train, val = train_test_split(trainval, test_size=0.11, random_state=42, stratify=lb2)
    split = {s: "train" for s in train}
    split.update({s: "val" for s in val})
    split.update({s: "test" for s in test})
    outdir = os.path.join(base, "data", "model_j_blind")
    os.makedirs(outdir, exist_ok=True)
    samples = []
    for i, d in enumerate(more25):
        seq = d["seq"]
        positions = [p for p, v in enumerate(d["j"]) if v > 0]
        values = [float(d["j"][p]) for p in positions]
        if len(positions) < 1:
            continue
        samples.append({
            "sample_id": f"J_{d['entry_id']}_{i}",
            "entry_id": str(d["entry_id"]),
            "entity_id": None,
            "seq": seq,
            "length": len(seq),
            "field_MHz": None,
            "temperature_K": None,
            "split": split[seq],
            "seq_id": hashlib.md5(seq.encode()).hexdigest()[:12],
            "targets": {"J": {"positions": positions, "values": values, "errors": [None] * len(values)}},
        })
    with open(os.path.join(outdir, "j_samples.jsonl"), "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    norm = {"J": {"transform": "linear", "mean": 6.53, "std": 2.19,
                  "n_values": int(sum(len(s["targets"]["J"]["values"]) for s in samples if s["split"] == "train")),
                  "min": 3.3, "max": 9.9}}
    json.dump(norm, open(os.path.join(outdir, "norm_stats.json"), "w"), indent=2)
    c = {sp: [s for s in samples if s["split"] == sp] for sp in ["train", "val", "test"]}
    print(f"[j-prep] entries={len(samples)} unique_seq={len(seqs)} split seqs={len(train)}/{len(val)}/{len(test)} "
          f"entries={len(c['train'])}/{len(c['val'])}/{len(c['test'])}")
    # leakage check
    tr = {s["seq"] for s in c["train"]}; va = {s["seq"] for s in c["val"]}; te = {s["seq"] for s in c["test"]}
    print(f"[j-prep] shared seq train-val={len(tr & va)} train-test={len(tr & te)} val-test={len(va & te)}")


if __name__ == "__main__":
    main()
