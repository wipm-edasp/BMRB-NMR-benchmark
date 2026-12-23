"""Prepare merged relaxation/RDC modeling samples, group splits, and ESM2 feature cache.

Inputs (under base):
  data/processed/relaxation_lists.jsonl
Outputs:
  data/model/relax_samples.jsonl
  data/model/splits.json
  data/model/norm_stats.json
  data/model/features_cache.pt
"""
import argparse
import hashlib
import json
import os
import time
from collections import defaultdict

import numpy as np

TASKS = ["R1", "R2", "NOE", "S2"]
TRANSFORM_LOG = {"R1", "R2"}


def field_key(f):
    if f is None:
        return None
    return int(round(float(f) / 10.0) * 10)


def temp_key(t):
    if t is None:
        return None
    return int(round(float(t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--model-dir", default=os.environ.get("ESM2_3B_DIR", "facebook/esm2_t36_3B_UR50D"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--skip-features", action="store_true")
    ap.add_argument("--force-features", action="store_true")
    args = ap.parse_args()
    base = args.base
    outdir = os.path.join(base, "data", "model")
    os.makedirs(outdir, exist_ok=True)

    lists = []
    for line in open(os.path.join(base, "data", "processed", "relaxation_lists.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["target"] in TASKS:
            lists.append(r)

    # merge lists sharing (entry, entity, field, temp) for joint multi-task samples
    groups = {}
    for r in lists:
        key = (str(r["entry_id"]), str(r.get("entity_id")), field_key(r.get("field_MHz")), temp_key(r.get("temperature_K")))
        g = groups.get(key)
        if g is None:
            g = {
                "sample_id": f"{r['entry_id']}_{r.get('entity_id')}_f{field_key(r.get('field_MHz')) or 'NA'}_t{temp_key(r.get('temperature_K')) or 'NA'}",
                "entry_id": str(r["entry_id"]),
                "entity_id": r.get("entity_id"),
                "seq": r["seq"],
                "length": r["length"],
                "field_MHz": r.get("field_MHz"),
                "temperature_K": r.get("temperature_K"),
                "targets": {},
            }
            groups[key] = g
        tgt = r["target"]
        pos_map = g["targets"].setdefault(tgt, {})
        for pos, val, err in zip(r["positions"], r["values"], r["errors"]):
            d = pos_map.setdefault(int(pos), {"vals": [], "errs": []})
            d["vals"].append(float(val))
            if err is not None:
                d["errs"].append(float(err))
    # finalize target lists
    samples = []
    for g in groups.values():
        targets = {}
        for t, pos_map in g["targets"].items():
            positions = sorted(pos_map)
            vals = [float(np.mean(pos_map[p]["vals"])) for p in positions]
            errs = [float(np.sqrt(np.mean(np.square(pos_map[p]["errs"])))) if pos_map[p]["errs"] else None for p in positions]
            targets[t] = {"positions": positions, "values": vals, "errors": errs}
        g["targets"] = targets
        samples.append(g)
    print(f"[prep] lists={len(lists)} merged_samples={len(samples)}")

    # splits by unique sequence
    seqs = sorted({s["seq"] for s in samples})
    bins = [0, 40, 80, 120, 180, 10000]
    seq_len = np.array([len(s) for s in seqs])
    len_bin = np.digitize(seq_len, bins[1:-1])
    # stratify by combined length bin (if rare bin, fallback)
    from sklearn.model_selection import train_test_split
    try:
        trainval, test = train_test_split(seqs, test_size=0.15, random_state=42, stratify=len_bin)
    except Exception:
        trainval, test = train_test_split(seqs, test_size=0.15, random_state=42)
    len_bin2 = np.digitize(np.array([len(s) for s in trainval]), bins[1:-1])
    try:
        train, val = train_test_split(trainval, test_size=0.12, random_state=42, stratify=len_bin2)
    except Exception:
        train, val = train_test_split(trainval, test_size=0.12, random_state=42)
    split = {s: "train" for s in train}
    split.update({s: "val" for s in val})
    split.update({s: "test" for s in test})
    for s in samples:
        s["split"] = split[s["seq"]]
        s["seq_id"] = hashlib.md5(s["seq"].encode()).hexdigest()[:12]
    json.dump(split, open(os.path.join(outdir, "splits.json"), "w"), indent=1)
    with open(os.path.join(outdir, "relax_samples.jsonl"), "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    n_train = sum(1 for s in samples if s["split"] == "train")
    print(f"[prep] unique_seq={len(seqs)} train/val/test seq={len(train)}/{len(val)}/{len(test)} ; samples={n_train}/"
          f"{sum(1 for s in samples if s['split']=='val')}/{sum(1 for s in samples if s['split']=='test')}")
    # target availability by split
    for sp in ["train", "val", "test"]:
        c = defaultdict(int)
        for s in samples:
            if s["split"] == sp:
                for t in s["targets"]:
                    c[t] += 1
        print(f"[prep] {sp} samples per target: {dict(c)}")

    # normalization statistics (train only)
    norm_stats = {}
    for t in TASKS:
        vals = []
        for s in samples:
            if s["split"] == "train" and t in s["targets"]:
                v = np.array(s["targets"][t]["values"], dtype=float)
                if t in TRANSFORM_LOG:
                    v = np.log(np.clip(v, 1e-3, None))
                vals.append(v)
        a = np.concatenate(vals) if vals else np.array([0.0])
        norm_stats[t] = {
            "transform": "log" if t in TRANSFORM_LOG else "linear",
            "mean": float(a.mean()) if len(vals) else 0.0,
            "std": float(a.std()) if len(vals) else 1.0,
            "n_values": int(len(a)),
            "min": float(a.min()),
            "max": float(a.max()),
        }
    json.dump(norm_stats, open(os.path.join(outdir, "norm_stats.json"), "w"), indent=2)
    print("[prep] norm_stats:", json.dumps(norm_stats))

    if args.skip_features:
        return
    cache_path = os.path.join(outdir, "features_cache.pt")
    if os.path.exists(cache_path) and not args.force_features:
        print(f"[prep] features cache exists: {cache_path}")
        return
    import torch
    from transformers import EsmTokenizer, EsmModel
    t0 = time.time()
    device = torch.device(args.device)
    tokenizer = EsmTokenizer.from_pretrained(args.model_dir)
    model = EsmModel.from_pretrained(args.model_dir, output_hidden_states=True)
    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    print(f"[prep] ESM2 loaded on {device} in {time.time()-t0:.1f}s", flush=True)
    cache = {}
    token_lengths = {}
    # sort by length for efficient batching
    seqs_sorted = sorted(seqs, key=len)
    batch = []
    t0 = time.time()
    n_done = 0

    def run_batch(seq_batch):
        nonlocal n_done
        enc = tokenizer([s.replace("X", "Q") for s in seq_batch], return_tensors="pt",
                        padding=True, truncation=True, max_length=512)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attn)
            hs = out.hidden_states
            stacked = torch.stack([hs[-1], hs[-2], hs[-3]], dim=1)  # [B,3,T,D]
        for i, s in enumerate(seq_batch):
            L = int(attn[i].sum().item())
            cache[s] = stacked[i, :, :L, :].to(torch.float16).cpu()
            token_lengths[s] = L
        n_done += len(seq_batch)
        if n_done % 50 < len(seq_batch):
            dt = time.time() - t0
            print(f"[prep] features {n_done}/{len(seqs)} elapsed={dt:.1f}s ({n_done/max(dt,1e-3):.1f}/s)", flush=True)

    for s in seqs_sorted:
        batch.append(s)
        if len(batch) >= args.batch_size:
            run_batch(batch)
            batch = []
    if batch:
        run_batch(batch)
    torch.save({"features": cache, "token_lengths": token_lengths}, cache_path)
    print(f"[prep] features cached {len(cache)} seqs -> {cache_path} ({os.path.getsize(cache_path)/1e6:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
