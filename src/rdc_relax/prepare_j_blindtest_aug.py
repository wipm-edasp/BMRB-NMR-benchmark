"""Build augmented J-coupling grouped-blind training set + ESM2 feature cache."""
import argparse, json, os, random, time
from collections import defaultdict
import numpy as np
import torch

CHEM_GROUPS = {
    'A': ['V', 'L', 'I'], 'V': ['A', 'L', 'I'], 'L': ['A', 'V', 'I'], 'I': ['A', 'V', 'L'],
    'S': ['T', 'A'], 'T': ['S', 'A'], 'F': ['Y', 'W'], 'Y': ['F', 'W'], 'W': ['F', 'Y'],
    'K': ['R', 'H'], 'R': ['K', 'H'], 'D': ['E'], 'E': ['D'], 'C': ['M', 'L'], 'M': ['C', 'L'],
    'N': ['Q', 'D'], 'Q': ['N', 'E'], 'H': ['K', 'R'],
}
AMINO = list("ACDEFGHIKLMNPQRSTVWY")
MODEL_DIR = os.environ.get("ESM2_3B_DIR", "facebook/esm2_t36_3B_UR50D")


def mutate(seq, j, rate, rng, preserve_labels=True, extreme_only=False, rate_extreme=0.3):
    s = list(seq)
    for i, aa in enumerate(s):
        jv = j[i]
        if aa in 'PG':
            continue
        if extreme_only:
            if not (jv != 0 and (jv < 4 or jv > 8)):
                continue
            if rng.random() > rate_extreme:
                continue
            if preserve_labels and jv != 0 and rng.random() > rate_extreme * 0.3:
                continue
        else:
            if rng.random() > rate:
                continue
            if preserve_labels and jv != 0 and rng.random() > rate * 0.1:
                continue
        cands = CHEM_GROUPS.get(aa, AMINO)
        cands = [c for c in cands if c != aa]
        if cands:
            s[i] = rng.choice(cands)
    return ''.join(s)


def mask_nonlabeled(seq, j, rate, rng):
    s = list(seq)
    for i in range(len(s)):
        if j[i] == 0.0 and rng.random() < rate:
            s[i] = 'X'
    return ''.join(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    base = args.base
    jdir = os.path.join(base, "data", "model_j_blind")
    samples = [json.loads(l) for l in open(os.path.join(jdir, "j_samples.jsonl"), encoding="utf-8")]
    # need original j lists; reconstruct from bmrb_J3_datas for train entries
    raw = {str(d["entry_id"]): d for d in [json.loads(l) for l in open(os.path.join(base, "bmrb_J3_datas.jsonl"), encoding="utf-8")]}
    rng = random.Random(args.seed)
    aug = []
    for s in samples:
        if s["split"] != "train":
            aug.append(s)
            continue
        eid = s["entry_id"]
        d = raw.get(str(eid))
        if d is None:
            aug.append(s); continue
        seq = d["seq"]; j = d["j"]
        base_rec = {"sample_id": s["sample_id"], "entry_id": str(eid), "entity_id": None, "seq": seq,
                    "length": len(seq), "field_MHz": None, "temperature_K": None, "split": "train",
                    "seq_id": s["seq_id"], "targets": s["targets"]}
        aug.append(base_rec)
        # 2 substitution copies
        muts = []
        for r in range(2):
            rate = rng.uniform(0.08, 0.15)
            ms = mutate(seq, j, rate, rng)
            rec = {"sample_id": f"{s['sample_id']}_sub{r}", "entry_id": str(eid), "entity_id": None,
                   "seq": ms, "length": len(ms), "field_MHz": None, "temperature_K": None,
                   "split": "train", "seq_id": s["seq_id"], "targets": s["targets"]}
            aug.append(rec); muts.append((rec, ms))
        # mask copies for base + mutants
        for tag, ss in [("base", seq)] + [(f"m{i}", m[1]) for i, m in enumerate(muts)]:
            ms = mask_nonlabeled(ss, j, 0.10, rng)
            aug.append({"sample_id": f"{s['sample_id']}_mask_{tag}", "entry_id": str(eid), "entity_id": None,
                        "seq": ms, "length": len(ms), "field_MHz": None, "temperature_K": None,
                        "split": "train", "seq_id": s["seq_id"], "targets": s["targets"]})
        # extreme oversampling: 2 copies if sample has extreme values
        if any((v != 0 and (v < 4 or v > 8)) for v in j):
            for r in range(2):
                ms = mutate(seq, j, 0.3, rng, extreme_only=True, rate_extreme=0.3)
                aug.append({"sample_id": f"{s['sample_id']}_ext{r}", "entry_id": str(eid), "entity_id": None,
                            "seq": ms, "length": len(ms), "field_MHz": None, "temperature_K": None,
                            "split": "train", "seq_id": s["seq_id"], "targets": s["targets"]})
    # dedupe by (entry_id, seq)
    dedup = {}
    for x in aug:
        dedup[(x["sample_id"], x["seq"])] = x
    aug = list(dedup.values())
    # also keep val/test original
    with open(os.path.join(jdir, "j_samples_aug.jsonl"), "w", encoding="utf-8") as f:
        for x in aug:
            f.write(json.dumps(x) + "\n")
    json.dump({"J": {"transform": "linear", "mean": 6.53, "std": 2.19}}, open(os.path.join(jdir, "norm_stats_aug.json"), "w"), indent=2)
    c = defaultdict(int)
    for x in aug:
        c[x["split"]] += 1
    print(f"[aug] total={len(aug)} split={dict(c)} unique_seqs={len({x['seq'] for x in aug})}")
    # feature cache: load original, add missing augmented sequences
    src_cache = os.path.join(base, "data", "model_j", "features_cache_j.pt")
    cache_path = os.path.join(jdir, "features_cache_j_aug.pt")
    if os.path.exists(cache_path):
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        cache = torch.load(src_cache, map_location="cpu", weights_only=False)
    need = sorted({x["seq"] for x in aug} - set(cache["features"].keys()), key=len)
    print(f"[aug] cache_hit={len({x['seq'] for x in aug}) - len(need)} missing={len(need)}")
    if need:
        from transformers import EsmTokenizer, EsmModel
        dev = torch.device(args.device)
        tok = EsmTokenizer.from_pretrained(MODEL_DIR)
        model = EsmModel.from_pretrained(MODEL_DIR, output_hidden_states=True).eval().to(dev)
        for p in model.parameters():
            p.requires_grad = False
        t0 = time.time()
        for i in range(0, len(need), 4):
            sb = need[i:i + 4]
            enc = tok([s.replace("X", "Q") for s in sb], return_tensors="pt", padding=True, truncation=True, max_length=512)
            ids = enc["input_ids"].to(dev); attn = enc["attention_mask"].to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=attn)
                hs = out.hidden_states
                stacked = torch.stack([hs[-1], hs[-2], hs[-3]], dim=1)
            for j, s in enumerate(sb):
                L = int(attn[j].sum().item())
                cache["features"][s] = stacked[j, :, :L, :].to(torch.float16).cpu()
                cache["token_lengths"][s] = L
            if i == 0 or (i + 4) % 100 < 4:
                print(f"[aug] feat {min(i+4,len(need))}/{len(need)} t={time.time()-t0:.1f}s", flush=True)
        torch.save(cache, cache_path)
    print("[aug] cache saved", cache_path, os.path.getsize(cache_path) / 1e6, "MB")


if __name__ == "__main__":
    main()
