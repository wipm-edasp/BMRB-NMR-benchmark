"""Prepare 1DNH RDC samples + grouped splits + ESM2 feature cache."""
import argparse
import hashlib
import json
import os
import time
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--model-dir", default=os.environ.get("ESM2_3B_DIR", "facebook/esm2_t36_3B_UR50D"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--pair", default="H-N")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    base = args.base
    outdir = os.path.join(base, "data", "model_rdc")
    os.makedirs(outdir, exist_ok=True)
    lists = [json.loads(l) for l in open(os.path.join(base, "data", "processed", "rdc_lists.jsonl"), encoding="utf-8")]
    lists = [r for r in lists if r.get("rdc_pair") == args.pair and r["n_values"] >= 3]
    samples = []
    for i, r in enumerate(lists):
        sid = f"{r['entry_id']}_{r.get('list_id')}_{r.get('rdc_code') or 'NA'}_{i}"
        samples.append({
            "sample_id": sid,
            "entry_id": str(r["entry_id"]),
            "entity_id": r.get("entity_id"),
            "list_id": r.get("list_id"),
            "rdc_code": r.get("rdc_code"),
            "seq": r["seq"],
            "length": r["length"],
            "field_MHz": r.get("field_MHz"),
            "temperature_K": r.get("temperature_K"),
            "targets": {"RDC": {"positions": r["positions"], "values": r["values"], "errors": r["errors"]}},
        })
    seqs = sorted({s["seq"] for s in samples})
    from sklearn.model_selection import train_test_split
    lens = np.array([len(s) for s in seqs])
    lb = np.digitize(lens, [40, 80, 120, 180])
    try:
        trainval, test = train_test_split(seqs, test_size=0.15, random_state=42, stratify=lb)
    except Exception:
        trainval, test = train_test_split(seqs, test_size=0.15, random_state=42)
    lb2 = np.digitize(np.array([len(s) for s in trainval]), [40, 80, 120, 180])
    try:
        train, val = train_test_split(trainval, test_size=0.12, random_state=42, stratify=lb2)
    except Exception:
        train, val = train_test_split(trainval, test_size=0.12, random_state=42)
    split = {s: "train" for s in train}; split.update({s: "val" for s in val}); split.update({s: "test" for s in test})
    for s in samples:
        s["split"] = split[s["seq"]]
        s["seq_id"] = hashlib.md5(s["seq"].encode()).hexdigest()[:12]
    with open(os.path.join(outdir, "rdc_samples.jsonl"), "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    vals = []
    for s in samples:
        if s["split"] == "train":
            vals.extend(s["targets"]["RDC"]["values"])
    a = np.array(vals)
    norm = {"RDC": {"transform": "linear", "mean": float(a.mean()), "std": float(a.std()),
                    "n_values": int(len(a)), "min": float(a.min()), "max": float(a.max())}}
    json.dump(norm, open(os.path.join(outdir, "norm_stats_rdc.json"), "w"), indent=2)
    print(f"[rdc-prep] lists={len(lists)} entries={len({s['entry_id'] for s in samples})} unique_seq={len(seqs)} "
          f"split seq={len(train)}/{len(val)}/{len(test)} samples={sum(1 for s in samples if s['split']=='train')}/"
          f"{sum(1 for s in samples if s['split']=='val')}/{sum(1 for s in samples if s['split']=='test')}")
    print("[rdc-prep] norm", norm)

    # feature cache: reuse main cache if available
    main_cache_path = os.path.join(base, "data", "model", "features_cache.pt")
    cache = {"features": {}, "token_lengths": {}}
    if os.path.exists(main_cache_path):
        main_cache = __import__("torch").load(main_cache_path, map_location="cpu", weights_only=False)
        cache["features"].update(main_cache["features"])
        cache["token_lengths"].update(main_cache.get("token_lengths", {}))
    missing = [s for s in seqs if s not in cache["features"]]
    print(f"[rdc-prep] cache hit={len(seqs)-len(missing)} missing={len(missing)}")
    if missing:
        import torch
        from transformers import EsmTokenizer, EsmModel
        device = torch.device(args.device)
        tokenizer = EsmTokenizer.from_pretrained(args.model_dir)
        model = EsmModel.from_pretrained(args.model_dir, output_hidden_states=True).eval().to(device)
        for p in model.parameters():
            p.requires_grad = False
        missing_sorted = sorted(missing, key=len)
        for i in range(0, len(missing_sorted), args.batch_size):
            sb = missing_sorted[i:i + args.batch_size]
            enc = tokenizer([s.replace("X", "Q") for s in sb], return_tensors="pt", padding=True,
                            truncation=True, max_length=512)
            input_ids = enc["input_ids"].to(device); attn = enc["attention_mask"].to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn)
                hs = out.hidden_states
                stacked = torch.stack([hs[-1], hs[-2], hs[-3]], dim=1)
            for j, s in enumerate(sb):
                L = int(attn[j].sum().item())
                cache["features"][s] = stacked[j, :, :L, :].to(torch.float16).cpu()
                cache["token_lengths"][s] = L
            print(f"[rdc-prep] cached {min(i+args.batch_size, len(missing_sorted))}/{len(missing_sorted)}", flush=True)
    import torch
    torch.save(cache, os.path.join(outdir, "features_cache_rdc.pt"))
    print("[rdc-prep] saved cache:", os.path.join(outdir, "features_cache_rdc.pt"))


if __name__ == "__main__":
    main()
