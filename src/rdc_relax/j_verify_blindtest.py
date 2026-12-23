"""Verify J-coupling validation metrics, audit split leakage, and run grouped blind test.

Phases:
  audit   - reproduce original 22-seq val split, leakage audit, evaluate existing best_regression_model.pt
  blind   - train compact head on sequence-grouped split (no augmentation) and evaluate held-out test sequences
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

LABEL_MEAN = 6.53
LABEL_STD = 2.19
IGNORE_INDEX = -100.0
MODEL_DIR = os.environ.get("ESM2_3B_DIR", "facebook/esm2_t36_3B_UR50D")


class TransformerRegressionHead(nn.Module):
    def __init__(self, hidden_size=2560, num_layers=3, num_heads=8, dropout=0.1, max_len=1024):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, hidden_size)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=num_heads, dim_feedforward=hidden_size * 2,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.regression_head = nn.Linear(hidden_size, 1)

    def forward(self, sequence_output):
        B, L, D = sequence_output.shape
        pos = torch.arange(L, device=sequence_output.device).unsqueeze(0).repeat(B, 1)
        x = sequence_output + self.pos_embedding(pos)
        x = self.proj(x)
        x = self.transformer(x)
        return self.regression_head(x).squeeze(-1)


def load_datas(base):
    datas = [json.loads(l) for l in open(os.path.join(base, "bmrb_J3_datas.jsonl"), encoding="utf-8")]
    return datas


def original_split(datas):
    more25 = [d for d in datas if len(d["seq"]) >= 25]
    lens = np.array([len(d["seq"]) for d in more25])
    bins = [20, 60, 90, 120, 160, int(lens.max()) + 1]
    labels = ["20-60", "61-90", "91-120", "121-160", "161+"]
    import pandas as pd
    length_bins = pd.cut(lens, bins=bins, labels=labels)
    train_data, val_data = train_test_split(more25, test_size=0.1, random_state=42, stratify=length_bins)
    return more25, train_data, val_data


def get_features(seqs, cache_path, device="cuda:0", batch_size=4):
    import torch
    from transformers import EsmTokenizer, EsmModel
    if os.path.exists(cache_path):
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        cache = {"features": {}, "token_lengths": {}}
    missing = [s for s in seqs if s not in cache["features"]]
    print(f"[feat] cache={len(cache['features'])} requested={len(seqs)} missing={len(missing)}", flush=True)
    if missing:
        dev = torch.device(device)
        tokenizer = EsmTokenizer.from_pretrained(MODEL_DIR)
        model = EsmModel.from_pretrained(MODEL_DIR, output_hidden_states=True).eval().to(dev)
        for p in model.parameters():
            p.requires_grad = False
        missing_sorted = sorted(missing, key=len)
        for i in range(0, len(missing_sorted), batch_size):
            sb = missing_sorted[i:i + batch_size]
            enc = tokenizer([s.replace("X", "Q") for s in sb], return_tensors="pt", padding=True,
                            truncation=True, max_length=512)
            ids = enc["input_ids"].to(dev); attn = enc["attention_mask"].to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=attn)
                hs = out.hidden_states
                stacked = torch.stack([hs[-1], hs[-2], hs[-3]], dim=1)
            for j, s in enumerate(sb):
                L = int(attn[j].sum().item())
                cache["features"][s] = stacked[j, :, :L, :].to(torch.float16).cpu()
                cache["token_lengths"][s] = L
            if i == 0 or (i + batch_size) % 50 < batch_size:
                print(f"[feat] {min(i+batch_size,len(missing_sorted))}/{len(missing_sorted)}", flush=True)
        torch.save(cache, cache_path)
    return cache


def predict_j_with_head(samples, cache, head, device="cuda:0", batch_size=8):
    dev = torch.device(device)
    head = head.to(dev).eval()
    preds, exps, ids = [], [], []
    with torch.no_grad():
        for b in range(0, len(samples), batch_size):
            sb = samples[b:b + batch_size]
            feats = [cache["features"][s["seq"]].float() for s in sb]
            Lmax = max(f.shape[1] for f in feats)
            x = torch.zeros(len(sb), Lmax, 2560)
            for i, f in enumerate(feats):
                x[i, :f.shape[1]] = f.mean(dim=0)  # uniform average of last 3 layers (equal weights 1/3)
            out = head(x.to(dev)).cpu().numpy()
            for i, s in enumerate(sb):
                seq = s["seq"]
                p = out[i, 1:len(seq) + 1] * LABEL_STD + LABEL_MEAN
                for pos, j in enumerate(s["j"]):
                    if j > 0 and pos < len(p):
                        preds.append(float(p[pos])); exps.append(float(j)); ids.append(s["entry_id"])
    return np.array(preds), np.array(exps), ids


def phase_audit(base, dev):
    datas = load_datas(base)
    more25, train_data, val_data = original_split(datas)
    print(f"[audit] total={len(datas)} len>=25={len(more25)} train={len(train_data)} val={len(val_data)}")
    # leakage audit
    tr_seqs = set(d["seq"] for d in train_data)
    va_seqs = set(d["seq"] for d in val_data)
    shared = tr_seqs & va_seqs
    print(f"[audit] unique train seq={len(tr_seqs)} val seq={len(va_seqs)} shared exact seq={len(shared)}")
    tr_entries_dup = Counter(d["seq"] for d in train_data)
    va_entries_dup = Counter(d["seq"] for d in val_data)
    print(f"[audit] train duplicated seq groups={sum(1 for v in tr_entries_dup.values() if v>1)}; val duplicated={sum(1 for v in va_entries_dup.values() if v>1)}; max entries/seq train={max(tr_entries_dup.values())}")
    shared_entry_ids = sorted(set(d["entry_id"] for d in val_data if d["seq"] in shared))
    print(f"[audit] val entries whose sequence is in train: {len(shared_entry_ids)}: {shared_entry_ids[:30]}")
    # eval checkpoint
    cache_path = os.path.join(base, "data", "model_j", "features_cache_j.pt")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    seqs = list(set([d["seq"] for d in datas]))
    cache = get_features(seqs, cache_path, device=dev)
    head = TransformerRegressionHead(hidden_size=2560, num_layers=3)
    sd = torch.load(os.path.join(base, "best_regression_model.pt"), map_location="cpu", weights_only=False)
    missing_keys, unexpected = head.load_state_dict(sd, strict=False)
    print(f"[audit] head load missing={missing_keys} unexpected={unexpected}")
    for bs in [1, 4, 8]:
        preds, exps, ids = predict_j_with_head(val_data, cache, head, device=dev, batch_size=bs)
        r = pearsonr(preds, exps)[0]; mae = mean_absolute_error(exps, preds); rmse = math.sqrt(mean_squared_error(exps, preds))
        r2 = 1 - np.sum((preds - exps) ** 2) / np.sum((exps - exps.mean()) ** 2)
        print(f"[audit] val22 batch_size={bs}: n={len(preds)} r={r:.4f} MAE={mae:.4f} RMSE={rmse:.4f} R2={r2:.4f}")
    for name, subset in [("val22", val_data), ("train193", train_data), ("all215", more25), ("all287", datas)]:
        preds, exps, ids = predict_j_with_head(subset, cache, head, device=dev, batch_size=1)
        r = pearsonr(preds, exps)[0]
        mae = mean_absolute_error(exps, preds)
        rmse = math.sqrt(mean_squared_error(exps, preds))
        # per sample
        ps = defaultdict(lambda: ([], []))
        for p, e, eid in zip(preds, exps, ids):
            ps[eid][0].append(p); ps[eid][1].append(e)
        rs = []
        for eid, (pp, ee) in ps.items():
            if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(ee) > 1e-12:
                rs.append(pearsonr(pp, ee)[0])
        print(f"[audit] {name}: n={len(preds)} entries={len(ps)} r={r:.4f} MAE={mae:.4f} RMSE={rmse:.4f} "
              f"per_sample_r_mean={np.mean(rs) if rs else float('nan'):.4f} median={np.median(rs) if rs else float('nan'):.4f}")
        if name == "val22":
            # breakdown by leaked vs non-leaked
            for tag, cond in [("val_leaked_seq", lambda eid: any(d['entry_id']==eid and d['seq'] in shared for d in val_data)),
                              ("val_clean_seq", lambda eid: not any(d['entry_id']==eid and d['seq'] in shared for d in val_data))]:
                pp = np.array([p for p, eid in zip(preds, ids) if cond(eid)])
                ee = np.array([e for e, eid in zip(exps, ids) if cond(eid)])
                if len(pp) >= 3:
                    print(f"[audit]   {tag}: n={len(pp)} r={pearsonr(pp, ee)[0]:.4f} MAE={mean_absolute_error(ee, pp):.4f}")
            json.dump({"n": int(len(preds)), "r": float(r), "MAE": float(mae), "RMSE": float(rmse),
                       "per_sample_r_mean": float(np.mean(rs)), "shared_seqs": len(shared),
                       "shared_val_entries": shared_entry_ids}, open(os.path.join(os.path.dirname(cache_path), "j_audit.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--phase", default="audit", choices=["audit"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    if args.phase == "audit":
        phase_audit(args.base, args.device)


if __name__ == "__main__":
    main()
