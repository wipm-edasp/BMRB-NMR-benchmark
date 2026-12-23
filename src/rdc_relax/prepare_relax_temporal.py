"""Temporal external blind test: train on BMRB entries released before cutoff, test on recent entries.

Adds homology-cluster-aware train/validation split for old entries and marks recent test
samples whose >=90%-identity cluster is absent from training/validation (strict external subset).
"""
import argparse, json, os, random, sys, time
import sys
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from prepare_relax_cv_homology import cluster_sequences

TASKS = ["R1", "R2", "NOE", "S2"]
MODEL_DIR = os.environ.get("ESM2_3B_DIR", "facebook/esm2_t36_3B_UR50D")


def get_release_years(base):
    year = {}
    d = os.path.join(base, "data", "raw", "entry_json")
    for fn in os.listdir(d):
        if not fn.endswith(".json"):
            continue
        raw = json.load(open(os.path.join(d, fn), encoding="utf-8"))
        eid, e = next(iter(raw.items()))
        got = None
        for sf in e.get("saveframes", []):
            if sf.get("category") == "entry_information":
                tags = dict((a, b) for a, b in (sf.get("tags") or []) if isinstance(a, str))
                dt = tags.get("Original_release_date") or tags.get("Last_release_date") or tags.get("Submission_date")
                if isinstance(dt, str) and len(dt) >= 4 and dt[:4].isdigit():
                    got = int(dt[:4])
                if got is None:
                    for lp in sf.get("loops", []):
                        if lp.get("category") == "_Release":
                            cols = lp.get("tags", [])
                            if "Date" in cols:
                                i = cols.index("Date")
                                for row in lp.get("data", []):
                                    v = row[i] if i < len(row) else None
                                    if isinstance(v, str) and len(v) >= 4 and v[:4].isdigit():
                                        got = int(v[:4]); break
                            if got:
                                break
                break
        year[str(eid)] = got
    return year


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--cutoff", type=int, default=2022)
    ap.add_argument("--val-cluster-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    base = args.base
    mdir = os.path.join(base, "data", "model")
    outdir = os.path.join(base, "data", "model_temporal")
    os.makedirs(outdir, exist_ok=True)
    samples = [json.loads(l) for l in open(os.path.join(mdir, "relax_samples.jsonl"), encoding="utf-8")]
    norm0 = json.load(open(os.path.join(mdir, "norm_stats.json")))
    year = get_release_years(base)
    json.dump(year, open(os.path.join(outdir, "release_years.json"), "w"))
    # map any sample without entry year -> older? report
    missing_year = [s["entry_id"] for s in samples if year.get(str(s["entry_id"])) is None]
    print(f"[temporal] entries missing year in samples: {len(set(missing_year))}")
    # cluster all unique sequences at >=90% identity
    all_seqs = sorted({s["seq"] for s in samples})
    clusters = cluster_sequences(all_seqs, thresh=0.9)
    seq2cl = {}
    for ci, c in enumerate(clusters):
        for s in c:
            seq2cl[s] = ci
    old = [s for s in samples if (year.get(str(s["entry_id"])) or 0) < args.cutoff]
    recent = [s for s in samples if (year.get(str(s["entry_id"])) or 0) >= args.cutoff]
    # old clusters
    old_cl = sorted({seq2cl[s["seq"]] for s in old})
    old_cl_set = set(old_cl)
    recent_cl = sorted({seq2cl[s["seq"]] for s in recent})
    # pick validation clusters (~fraction of old samples), deterministic
    rng = random.Random(args.seed)
    cl_size = {ci: sum(1 for s in old if seq2cl[s["seq"]] == ci) for ci in old_cl}
    order = old_cl[:]
    rng.shuffle(order)
    val_cl = set()
    n_val_clusters = max(1, int(round(args.val_cluster_frac * len(old_cl))))
    # try to balance by picking clusters greedily to reach target sample fraction
    val_seqs_samples = 0
    for ci in order:
        if len(val_cl) >= n_val_clusters:
            break
        val_cl.add(ci)
    # assign splits
    sp = {}
    for s in old:
        ci = seq2cl[s["seq"]]
        sp[id(s)] = "val" if ci in val_cl else "train"
    for s in recent:
        sp[id(s)] = "test"
    fs = []
    for s in samples:
        t = dict(s)
        t["split"] = sp.get(id(s), "train")
        t["release_year"] = year.get(str(s["entry_id"]))
        t["homology_cluster"] = seq2cl[s["seq"]]
        # strict external = test whose cluster has no old sample
        t["strict_external"] = bool(t["split"] == "test" and t["homology_cluster"] not in old_cl_set)
        fs.append(t)
    with open(os.path.join(outdir, "relax_samples.jsonl"), "w", encoding="utf-8") as f:
        for s in fs:
            f.write(json.dumps(s) + "\n")
    # strict sample ids per task
    strict_ids = {t: sorted({s["sample_id"] for s in fs if s["strict_external"] and t in s["targets"]}) for t in TASKS}
    test_ids = {t: sorted({s["sample_id"] for s in fs if s["split"] == "test" and t in s["targets"]}) for t in TASKS}
    meta = {"cutoff": args.cutoff, "n_samples": len(fs),
            "counts": {sp_: sum(1 for s in fs if s["split"] == sp_) for sp_ in ["train", "val", "test"]},
            "test_entries": len({s["entry_id"] for s in fs if s["split"] == "test"}),
            "strict_test_entries": len({s["entry_id"] for s in fs if s["strict_external"]}),
            "strict_sample_ids": strict_ids, "test_sample_ids": test_ids}
    json.dump(meta, open(os.path.join(outdir, "temporal_meta.json"), "w"), indent=1)
    # per-task sample counts
    for sp_ in ["train", "val", "test"]:
        c = {t: sum(1 for s in fs if s["split"] == sp_ and t in s["targets"]) for t in TASKS}
        print(f"[temporal] {sp_}: {c} (samples total {sum(1 for s in fs if s['split']==sp_)})")
    print(f"[temporal] test entries={meta['test_entries']} strict_external entries={meta['strict_test_entries']} strict samples per task={ {t: len(v) for t, v in strict_ids.items()} }")
    # norm stats on train
    norm = {}
    for tname in TASKS:
        vals = []
        for s in fs:
            if s["split"] == "train" and tname in s["targets"]:
                v = np.array(s["targets"][tname]["values"], float)
                if norm0[tname]["transform"] == "log":
                    v = np.log(np.clip(v, 1e-3, None))
                vals.append(v)
        a = np.concatenate(vals) if vals else np.array([0.0])
        norm[tname] = {"transform": norm0[tname]["transform"], "mean": float(a.mean()), "std": float(a.std()),
                       "n_values": int(len(a)), "min": float(a.min()), "max": float(a.max())}
    json.dump(norm, open(os.path.join(outdir, "norm_stats.json"), "w"), indent=2)
    # feature cache: combine existing main cache with missing sequences
    cache_src = os.path.join(mdir, "features_cache.pt")
    cache = torch.load(cache_src, map_location="cpu", weights_only=False)
    need = sorted({s["seq"] for s in fs} - set(cache["features"].keys()), key=len)
    print(f"[temporal] feature cache hit={len({s['seq'] for s in fs})-len(need)} missing={len(need)}")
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
            if i == 0 or (i + 4) % 50 < 4:
                print(f"[temporal] feat {min(i+4,len(need))}/{len(need)} t={time.time()-t0:.1f}s", flush=True)
    torch.save(cache, os.path.join(outdir, "features_cache.pt"))
    print("[temporal] saved", outdir)


if __name__ == "__main__":
    main()
