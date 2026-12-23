"""Mechanistic interpretability for the relaxation model:
1) attention statistics of the 3-layer Transformer head on test samples
2) sequence-perturbation sensitivity vs distance (single-residue masking through ESM2+head)
3) residue-level error/values vs local disorder-promoting composition
"""
import argparse, json, math, os, sys
import sys
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(__file__))
from train_relax_head import MultiTaskHead, make_cond, denorm

TASKS = ["R1", "R2", "NOE", "S2"]
LABELS = {"R1": "R$_1$", "R2": "R$_2$", "NOE": "hetNOE", "S2": "S$^2$"}
COLORS = ["#2b6cb0", "#c53030", "#2f855a", "#805ad5"]
DISORDER_PROMOTING = set("ARGQSPEK")
ORDER_PROMOTING = set("WFYILVC")


def forward_with_attn(model, feats, mask, cond):
    """Replicates MultiTaskHead forward and returns per-layer attention weights."""
    w = torch.softmax(model.layer_weights, dim=0)
    if model.layer_mode == "last1":
        x = feats[:, 0]
    elif model.layer_mode == "last2":
        x = 0.5 * (feats[:, 0] + feats[:, 1])
    elif model.layer_mode == "last3":
        x = (feats[:, 0] + feats[:, 1] + feats[:, 2]) / 3.0
    else:
        x = w[0] * feats[:, 0] + w[1] * feats[:, 1] + w[2] * feats[:, 2]
    x = model.proj(x)
    x = x + model.cond_mlp(cond).unsqueeze(1)
    B, L, _ = x.shape
    pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)
    x = x + model.pos_embedding(pos)
    pad = ~mask
    attns = []
    for layer in model.transformer.layers:
        xn = layer.norm1(x)
        attn_out, aw = layer.self_attn(xn, xn, xn, key_padding_mask=pad, need_weights=True, average_attn_weights=True)
        x = x + layer.dropout1(attn_out)
        x2 = layer.norm2(x)
        x = x + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(x2)))))
        attns.append(aw)
    logits = {t: model.heads[t](x).squeeze(-1) for t in model.tasks}
    if model.global_branch:
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        pool = (x * mask.unsqueeze(-1).float()).sum(dim=1) / denom
        g = model.global_head(pool)
        for i, t in enumerate(model.tasks):
            logits[t] = logits[t] + g[:, i].unsqueeze(1)
    return logits, attns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--results", default="results/ablation_d512")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-pert", type=int, default=5)
    ap.add_argument("--esm-dir", default=os.environ.get("ESM2_3B_DIR", "facebook/esm2_t36_3B_UR50D"))
    args = ap.parse_args()
    base = args.base
    outdir = os.path.join(base, "results", "relax_interpretability")
    os.makedirs(outdir, exist_ok=True)
    dev = torch.device(args.device)
    samples = [json.loads(l) for l in open(os.path.join(base, "data", "model", "relax_samples.jsonl"), encoding="utf-8")]
    cache = torch.load(os.path.join(base, "data", "model", "features_cache.pt"), map_location="cpu", weights_only=False)["features"]
    ck = torch.load(os.path.join(base, args.results, "model.pt"), map_location="cpu", weights_only=False)
    norm = ck["norm"]; tasks = ck["tasks"]
    model = MultiTaskHead(input_dim=2560, d_model=512, num_layers=3, num_heads=8, dropout=0.1,
                          tasks=tasks, global_branch=False, layer_mode="learnable").to(dev)
    model.load_state_dict(ck["state_dict"]); model.eval()
    test = [s for s in samples if s["split"] == "test"]

    # ---------- 1. attention stats on test samples ----------
    decay = {t: [] for t in range(3)}
    ent_stats = {t: [] for t in range(3)}
    ratios = {t: [] for t in range(3)}
    for s in test[:60]:
        f = cache[s["seq"]].float().unsqueeze(0).to(dev)  # [1,3,T,D]
        mask = torch.ones(1, f.shape[2], dtype=torch.bool, device=dev)
        cond = torch.tensor(make_cond(s, "basic"), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            logits, attns = forward_with_attn(model, f, mask, cond)
        L = len(s["seq"])
        for li, aw in enumerate(attns):
            a = aw[0, 1:L + 1, 1:L + 1].cpu().numpy()
            # decay
            ds = []
            for d in range(0, min(11, L)):
                ds.append(float(np.mean(np.diag(a, k=d))))
            if len(ds) < 11:
                ds += [np.nan] * (11 - len(ds))
            decay[li].append(ds)
            # entropy per row
            eps = 1e-12
            ent = -np.sum(a * np.log(a + eps), axis=1)
            ent_stats[li].append(float(np.mean(ent)))
            if L > 1:
                ratios[li].append(float(np.mean(np.diag(a, k=1)) / max(np.mean(np.diag(a, k=0)), eps)))
    attn_summary = {}
    for li in range(3):
        darr = np.array(decay[li], float)
        attn_summary[f"layer{li+1}"] = {
            "decay_mean_by_distance": [float(x) if not np.isnan(x) else None for x in np.nanmean(darr, axis=0)],
            "decay_std_by_distance": [float(x) if not np.isnan(x) else None for x in np.nanstd(darr, axis=0)],
            "mean_entropy": float(np.mean(ent_stats[li])),
            "std_entropy": float(np.std(ent_stats[li])),
            "neighbor_self_ratio_mean": float(np.mean(ratios[li])) if ratios[li] else None,
        }
    json.dump(attn_summary, open(os.path.join(outdir, "attention_stats.json"), "w"), indent=2)
    print("[attn]", {k: round(v["neighbor_self_ratio_mean"], 3) if v["neighbor_self_ratio_mean"] else None for k, v in attn_summary.items()})

    # ---------- 2. perturbation sensitivity ----------
    from transformers import EsmTokenizer, EsmModel
    tok = EsmTokenizer.from_pretrained(args.esm_dir)
    esm = EsmModel.from_pretrained(args.esm_dir, output_hidden_states=True).eval().to(dev)
    for p in esm.parameters():
        p.requires_grad = False
    # choose n_pert sequences of moderate length from test samples
    cand = [s for s in test if 50 <= len(s["seq"]) <= 120]
    cand = sorted(cand, key=lambda s: abs(len(s["seq"]) - 80))[:args.n_pert]
    pert = {}
    dist_bins = [(0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 1000)]
    bin_names = ["0", "1", "2", "3", "4-5", "6-10", ">10"]
    acc = {t: {bn: [] for bn in bin_names} for t in tasks}
    for s in cand:
        seq = s["seq"]
        enc = tok(seq.replace("X", "Q"), return_tensors="pt")
        ids = enc["input_ids"][0]  # [L+2]
        L = len(seq)
        mask_tok = tok.mask_token_id
        # baseline features/logits
        f0 = cache[seq].float().unsqueeze(0).to(dev)
        m0 = torch.ones(1, f0.shape[2], dtype=torch.bool, device=dev)
        c0 = torch.tensor(make_cond(s, "basic"), dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            base_logits, _ = forward_with_attn(model, f0, m0, c0)
            base_val = {t: denorm(base_logits[t][0].cpu().numpy()[1:L + 1], t, norm) for t in tasks}
        # build perturbed batch: one masked variant per residue position
        variants = ids.unsqueeze(0).repeat(L, 1)
        for j in range(L):
            variants[j, j + 1] = mask_tok
        attn_mask = torch.ones_like(variants)
        # run ESM2 in chunks
        delta_acc = {t: np.zeros((L, L), dtype=float) for t in tasks}
        chunk = 16
        for b in range(0, L, chunk):
            v_ids = variants[b:b + chunk].to(dev)
            v_mask = attn_mask[b:b + chunk].to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = esm(input_ids=v_ids, attention_mask=v_mask)
                hs = out.hidden_states
                feats = torch.stack([hs[-1], hs[-2], hs[-3]], dim=1).float()  # [b,3,T,D]
            B = feats.shape[0]
            cond = c0.repeat(B, 1)
            with torch.no_grad():
                logits, _ = forward_with_attn(model, feats, torch.ones(B, feats.shape[2], dtype=torch.bool, device=dev), cond)
            for ti, t in enumerate(tasks):
                lp = logits[t].cpu().numpy()[:, 1:L + 1]  # [b,L]
                vals = np.array([denorm(lp[k], t, norm) for k in range(lp.shape[0])])
                delta_acc[t][b:b + B, :] = np.abs(vals - base_val[t][None, :])
        for t in tasks:
            D = delta_acc[t]  # perturb row j, residue col i
            for (lo, hi), bn in zip(dist_bins, bin_names):
                vals = []
                for j in range(L):
                    i_idx = np.arange(L)
                    sel = (np.abs(i_idx - j) >= lo) & (np.abs(i_idx - j) <= hi)
                    if sel.any():
                        vals.append(np.mean(D[j, sel]))
                if vals:
                    acc[t][bn].extend(vals)
        print(f"[pert] done seq len={L}")
    pert_summary = {t: {bn: float(np.mean(v)) for bn, v in acc[t].items() if v} for t in tasks}
    # normalize by distance-0 value
    pert_norm = {t: {bn: (v / pert_summary[t]["0"] if pert_summary[t].get("0") else None) for bn, v in pert_summary[t].items()} for t in tasks}
    json.dump({"absolute_mean_abs_delta": pert_summary, "normalized_by_d0": pert_norm, "bin_names": bin_names,
               "n_sequences": len(cand), "seqs": [s["sample_id"] for s in cand]},
              open(os.path.join(outdir, "perturbation.json"), "w"), indent=2)
    print("[pert] normalized d0:", {t: round(pert_norm[t]["0"], 3) for t in tasks})

    # ---------- 3. disorder-composition analysis ----------
    ps = json.load(open(os.path.join(base, args.results, "test_per_sample.json")))
    dis = {}
    for t in tasks:
        recs = []
        for sid, d in ps.get(t, {}).items():
            s = next((x for x in samples if x["sample_id"] == sid), None)
            if s is None or t not in s["targets"]:
                continue
            seq = s["seq"]; positions = s["targets"][t]["positions"]
            if len(positions) != len(d["pred"]):
                continue
            for pos, pv, ev in zip(positions, d["pred"], d["exp"]):
                if pos < 0 or pos >= len(seq):
                    continue
                lo = max(0, pos - 5); hi = min(len(seq), pos + 6)
                win = seq[lo:hi]
                sc = (sum(1 for a in win if a in DISORDER_PROMOTING) - sum(1 for a in win if a in ORDER_PROMOTING)) / max(len(win), 1)
                recs.append((sc, float(ev), float(pv)))
        arr = np.array(recs)
        if len(arr) < 20:
            continue
        qs = np.quantile(arr[:, 0], [0, 0.25, 0.5, 0.75, 1.0])
        qstat = []
        for i in range(4):
            m = (arr[:, 0] >= qs[i]) & (arr[:, 0] <= qs[i + 1] if i == 3 else arr[:, 0] < qs[i + 1])
            if m.sum() == 0:
                continue
            qstat.append({"bin": f"Q{i+1}", "score_range": [float(qs[i]), float(qs[i+1])], "n": int(m.sum()),
                          "mean_score": float(arr[m, 0].mean()), "mean_exp": float(arr[m, 1].mean()),
                          "mean_pred": float(arr[m, 2].mean()), "MAE": float(np.mean(np.abs(arr[m, 1] - arr[m, 2])))})
        r_score_exp = float(pearsonr(arr[:, 0], arr[:, 1])[0]) if np.std(arr[:, 0]) > 1e-12 and np.std(arr[:, 1]) > 1e-12 else None
        dis[t] = {"n": int(len(arr)), "corr_score_exp": r_score_exp, "quartiles": qstat}
    json.dump(dis, open(os.path.join(outdir, "disorder.json"), "w"), indent=2)
    print("[disorder] corr score-exp:", {t: (round(v["corr_score_exp"], 3) if v["corr_score_exp"] else None) for t, v in dis.items()})

    # ---------- plot figure ----------
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.6))
    ax = axes[0, 0]
    for li in range(3):
        y = attn_summary[f"layer{li+1}"]["decay_mean_by_distance"]
        ax.plot(range(len(y)), y, "-o", ms=3, label=f"Layer {li+1}")
    ax.set_xlabel("Residue distance |i-j|"); ax.set_ylabel("Mean attention weight")
    ax.set_title("A  Attention decay with sequence distance"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    ax = axes[0, 1]
    for li in range(3):
        vals = ent_stats[li]
        ax.hist(vals, bins=15, alpha=0.5, label=f"Layer {li+1}")
    ax.set_xlabel("Mean row attention entropy (nats)"); ax.set_ylabel("Count")
    ax.set_title("B  Attention entropy distribution"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    ax = axes[1, 0]
    for t in ["R1", "NOE", "S2"]:
        if t in pert_norm:
            ys = [pert_norm[t][bn] for bn in bin_names]
            ax.plot(bin_names, ys, "-o", ms=4, label=LABELS[t])
    ax.set_yscale("log")
    ax.set_xlabel("Distance |i-j| of masked residue"); ax.set_ylabel("Relative |Δ prediction| (normalized to d=0)")
    ax.set_title("C  Perturbation sensitivity vs distance"); ax.legend(fontsize=8); ax.grid(alpha=0.25)
    ax = axes[1, 1]
    for t in ["NOE", "S2"]:
        if t in dis:
            qs = dis[t]["quartiles"]
            ax.plot([q["mean_score"] for q in qs], [q["mean_exp"] for q in qs], "-o", ms=4, label=f"{LABELS[t]} exp")
            ax.plot([q["mean_score"] for q in qs], [q["mean_pred"] for q in qs], "--s", ms=4, alpha=0.7, label=f"{LABELS[t]} pred")
    ax.set_xlabel("Windowed disorder-promoting composition score")
    ax.set_ylabel("Mean hetNOE / S$^2$")
    ax.set_title("D  Predicted vs experimental dynamics by disorder score")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.25)
    plt.tight_layout()
    for outdir2 in [outdir, os.path.join(base, "results", "submission_figures")]:
        os.makedirs(outdir2, exist_ok=True)
        plt.savefig(os.path.join(outdir2, "fig6_interpretability.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("saved", outdir)


if __name__ == "__main__":
    main()
