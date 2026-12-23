"""Exploratory physical-consistency analysis: relation between relaxation (R1/R2/NOE) and S2.

Uses trained multi-task model predictions (results/ablation_d512/model.pt) to:
  - align S2 samples with co-measured R1/R2/NOE samples for the same entry and temperature
  - compare experimental vs predicted correlation structure among R1, R2, NOE, S2
  - fit a Ridge mapping (R1,R2,NOE,field,temp) -> S2 on train rows, using either
    experimental R1/R2/NOE or model-predicted R1/R2/NOE as inputs, and evaluate on test rows
"""
import argparse, json, math, os, sys
import sys
from collections import defaultdict
import numpy as np
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))
from train_relax_head import MultiTaskHead, make_cond, denorm
from torch.utils.data import DataLoader

TASKS = ["R1", "R2", "NOE", "S2"]


def predict_all(model, samples, cache, norm, tasks, device, batch_size=8):
    outs = {}
    model.eval()
    with torch.no_grad():
        for b in range(0, len(samples), batch_size):
            sb = samples[b:b + batch_size]
            feats = [cache[s["seq"]].float() for s in sb]
            Lmax = max(f.shape[1] for f in feats)
            B = len(sb)
            x = torch.zeros(B, 3, Lmax, 2560)
            mask = torch.zeros(B, Lmax, dtype=torch.bool)
            for i, f in enumerate(feats):
                T = f.shape[1]
                x[i, :, :T, :] = f; mask[i, :T] = True
            cond = torch.tensor(np.stack([make_cond(s) for s in sb]), dtype=torch.float32).to(device)
            out = model(x.to(device), mask.to(device), cond)
            for i, s in enumerate(sb):
                sid = s["sample_id"]
                outs[sid] = {}
                for t in tasks:
                    if t not in s["targets"]:
                        continue
                    positions = s["targets"][t]["positions"]
                    valid = []
                    # logits at pos+1
                    logits = out["logits"][t][i].cpu().numpy()
                    for pos in positions:
                        if pos + 1 < len(logits):
                            valid.append((pos, float(logits[pos + 1])))
                    if valid:
                        ps = np.array([v for _, v in valid])
                        orig = denorm(ps, t, norm)
                        outs[sid][t] = {p: float(o) for (p, _), o in zip(valid, orig)}
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--results", default="results/ablation_d512")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    base = args.base
    rdir = os.path.join(base, args.results)
    mdir = os.path.join(base, "data", "model")
    samples = [json.loads(l) for l in open(os.path.join(mdir, "relax_samples.jsonl"), encoding="utf-8")]
    cache = torch.load(os.path.join(mdir, "features_cache.pt"), map_location="cpu", weights_only=False)["features"]
    ck = torch.load(os.path.join(rdir, "model.pt"), map_location="cpu", weights_only=False)
    norm = ck["norm"]; tasks = ck["tasks"]
    model = MultiTaskHead(input_dim=2560, d_model=512, num_layers=3, num_heads=8, dropout=0.1,
                          tasks=tasks, global_branch=False, layer_mode="learnable")
    model.load_state_dict(ck["state_dict"])
    dev = torch.device(args.device)
    model.to(dev)
    preds = predict_all(model, samples, cache, norm, tasks, dev)
    by_entry = defaultdict(list)
    for s in samples:
        if "S2" in s["targets"]:
            by_entry[(str(s["entry_id"]))].append(s)
    # Align rows: for each S2 sample find R1/R2/NOE sample same entry & temp (<=2.5K)
    rows = []
    for s2 in samples:
        if "S2" not in s2["targets"]:
            continue
        eid = str(s2["entry_id"]); t2 = s2.get("temperature_K")
        cands = [s for s in samples if str(s["entry_id"]) == eid and s is not s2 and
                 all(t in s["targets"] for t in ["R1", "R2", "NOE"])]
        if not cands:
            continue
        # prefer temp match, then 600 MHz field
        def score(s):
            dt = abs((s.get("temperature_K") or 298.0) - (t2 or 298.0))
            f = s.get("field_MHz") or 600.0
            return (dt > 2.5, round(abs(f - 600.0)), dt)
        c = sorted(cands, key=score)[0]
        if abs((c.get("temperature_K") or 298.0) - (t2 or 298.0)) > 2.5:
            continue
        p2 = preds.get(s2["sample_id"], {})
        if "S2" not in p2:
            continue
        pc = preds.get(c["sample_id"], {})
        s2pos = set(s2["targets"]["S2"]["positions"])
        for t in ["R1", "R2", "NOE"]:
            s2pos &= set(c["targets"][t]["positions"])
        s2pos &= set(p2["S2"].keys())
        for t in ["R1", "R2", "NOE"]:
            s2pos &= set(pc.get(t, {}).keys())
        s2exp_map = dict(zip(s2["targets"]["S2"]["positions"], s2["targets"]["S2"]["values"]))
        exp_maps = {t: dict(zip(c["targets"][t]["positions"], c["targets"][t]["values"])) for t in ["R1", "R2", "NOE"]}
        for pos in sorted(s2pos):
            rows.append({
                "split": s2["split"], "entry_id": eid, "pos": pos,
                "field_MHz": c.get("field_MHz") or 600.0, "temperature_K": c.get("temperature_K") or 298.0,
                "exp_R1": exp_maps["R1"][pos], "exp_R2": exp_maps["R2"][pos], "exp_NOE": exp_maps["NOE"][pos],
                "exp_S2": float(s2exp_map[pos]),
                "pred_R1": pc["R1"][pos], "pred_R2": pc["R2"][pos], "pred_NOE": pc["NOE"][pos],
                "pred_S2": p2["S2"][pos],
            })
    print(f"[consistency] aligned S2 rows={len(rows)} entries={len({r['entry_id'] for r in rows})}")
    if len(rows) < 20:
        json.dump({"n_rows": len(rows), "note": "too few aligned rows"}, open(os.path.join(base, "results", "relax_consistency", "summary.json"), "w"), indent=2)
        return
    outdir = os.path.join(base, "results", "relax_consistency")
    os.makedirs(outdir, exist_ok=True)
    # correlations among experimental and predicted values on all aligned rows
    def corr(a, b):
        a = np.array(a); b = np.array(b)
        if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return None
        return float(pearsonr(a, b)[0])
    names = ["R1", "R2", "NOE", "S2"]
    exp_corr = {}; pred_corr = {}
    for i in range(4):
        for j in range(i + 1, 4):
            exp_corr[f"{names[i]}-{names[j]}"] = corr([r[f"exp_{names[i]}"] for r in rows], [r[f"exp_{names[j]}"] for r in rows])
            pred_corr[f"{names[i]}-{names[j]}"] = corr([r[f"pred_{names[i]}"] for r in rows], [r[f"pred_{names[j]}"] for r in rows])
    tr = [r for r in rows if r["split"] == "train"]
    te = [r for r in rows if r["split"] == "test"]
    def feat(r, prefix):
        return [r[f"{prefix}_R1"], r[f"{prefix}_R2"], r[f"{prefix}_NOE"], r["field_MHz"] / 100.0, (r["temperature_K"] - 298.15) / 10.0]
    def fit_eval(prefix, tr_rows, te_rows):
        if len(tr_rows) < 10 or len(te_rows) < 3:
            return None
        model_r = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model_r.fit([feat(r, prefix) for r in tr_rows], [r["exp_S2"] for r in tr_rows])
        p = model_r.predict([feat(r, prefix) for r in te_rows]); e = np.array([r["exp_S2"] for r in te_rows])
        r = float(pearsonr(p, e)[0]) if len(p) > 2 and np.std(p) > 1e-12 else None
        return {"n_train": len(tr_rows), "n_test": len(te_rows), "pearson_r": r,
                "MAE": float(mean_absolute_error(e, p)), "RMSE": float(math.sqrt(mean_squared_error(e, p)))}
    summary = {
        "n_rows": len(rows), "n_entries": len({r["entry_id"] for r in rows}),
        "n_train_rows": len(tr), "n_test_rows": len(te),
        "exp_corr": exp_corr, "pred_corr": pred_corr,
        "ridge_exp_relax_to_S2": fit_eval("exp", tr, te),
        "ridge_pred_relax_to_S2": fit_eval("pred", tr, te),
    }
    # direct S2 model on test rows
    if len(te) >= 3:
        p = np.array([r["pred_S2"] for r in te]); e = np.array([r["exp_S2"] for r in te])
        summary["direct_pred_S2_on_aligned_test"] = {
            "n": len(te), "pearson_r": float(pearsonr(p, e)[0]) if np.std(p) > 1e-12 and np.std(e) > 1e-12 else None,
            "MAE": float(mean_absolute_error(e, p)), "RMSE": float(math.sqrt(mean_squared_error(e, p)))}
    # also fit on train+val rows for mapping
    trv = [r for r in rows if r["split"] in ("train", "val")]
    summary["ridge_exp_relax_to_S2_trainval"] = fit_eval("exp", trv, te)
    summary["ridge_pred_relax_to_S2_trainval"] = fit_eval("pred", trv, te)
    json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
