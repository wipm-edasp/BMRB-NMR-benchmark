"""Simple non-PLM sequence-feature Ridge baselines on homology-clustered 5-fold CV."""
import argparse, json, os, math
from collections import defaultdict
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

TASKS = ["R1", "R2", "NOE", "S2"]
AA = "ACDEFGHIKLMNPQRSTVWY"
AA2I = {a: i for i, a in enumerate(AA)}


def sample_features(s, half=5):
    seq = s["seq"]; L = len(seq)
    onehot = np.zeros((L, 20), dtype=np.float32)
    for i, a in enumerate(seq):
        if a in AA2I:
            onehot[i, AA2I[a]] = 1.0
    # local window composition via cumulative sum
    cs = np.vstack([np.zeros((1, 20), np.float32), np.cumsum(onehot, axis=0)])
    idx = np.arange(L)
    lo = np.maximum(0, idx - half); hi = np.minimum(L, idx + half + 1)
    local = (cs[hi] - cs[lo]) / np.maximum((hi - lo)[:, None], 1)
    glob = onehot.mean(axis=0, keepdims=True).repeat(L, axis=0)
    field = s.get("field_MHz")
    temp = s.get("temperature_K")
    cond = np.zeros((L, 2), dtype=np.float32)
    cond[:, 0] = (math.log(max(field, 1.0) / 600.0) if field else 0.0)
    cond[:, 1] = ((temp - 298.15) / 10.0 if temp else 0.0)
    logL = np.full((L, 1), math.log(max(L, 1) / 100.0), dtype=np.float32)
    return np.concatenate([onehot, local, glob, cond, logL], axis=1)  # 63 dims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    args = ap.parse_args()
    base = args.base
    mdir = os.path.join(base, "data", "model")
    base_samples = {s["sample_id"]: s for s in (json.loads(l) for l in open(os.path.join(mdir, "relax_samples.jsonl"), encoding="utf-8"))}
    feature_cache = {}
    for sid, s in base_samples.items():
        feature_cache[sid] = sample_features(s)
    results = {}
    cvdir = os.path.join(base, "data", "model_cv_homology")
    folds = []
    for k in range(5):
        folds.append([json.loads(l) for l in open(os.path.join(cvdir, f"fold{k}", "relax_samples.jsonl"), encoding="utf-8")])
    for t in TASKS:
        # collect per-fold test predictions
        pooled_p = []; pooled_e = []; sample_psr = []; cp = []; ce = []
        fold_metrics = []
        for k in range(5):
            fnorm = json.load(open(os.path.join(cvdir, f"fold{k}", "norm_stats.json")))[t]
            Xtr, ytr, Xte = [], [], []
            te_records = []
            for s in folds[k]:
                if t not in s["targets"] or s["split"] not in ("train", "test"):
                    continue
                sid = s["sample_id"]
                feats = feature_cache[sid]
                positions = s["targets"][t]["positions"]
                vals = np.array(s["targets"][t]["values"], dtype=float)
                X = feats[positions]
                y = vals
                if fnorm["transform"] == "log":
                    y = np.log(np.clip(y, 1e-3, None))
                y = (y - fnorm["mean"]) / fnorm["std"]
                if s["split"] == "train":
                    Xtr.append(X); ytr.append(y)
                else:
                    Xte.append(X); te_records.append((sid, positions, vals, feats))
            if not Xte:
                continue
            Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr)
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(Xtr, ytr)
            for sid, positions, vals, feats in te_records:
                pred_z = model.predict(feats[positions])
                pred = pred_z * fnorm["std"] + fnorm["mean"]
                if fnorm["transform"] == "log":
                    pred = np.exp(pred)
                pooled_p.extend(pred.tolist()); pooled_e.extend(vals.tolist())
                if len(pred) >= 3 and np.std(pred) > 1e-12 and np.std(vals) > 1e-12:
                    sample_psr.append(float(pearsonr(pred, vals)[0]))
                cp.extend((pred - pred.mean()).tolist()); ce.extend((vals - vals.mean()).tolist())
        p = np.array(pooled_p); e = np.array(pooled_e)
        results[t] = {
            "n": int(len(p)), "n_samples": len(sample_psr),
            "pearson_r": float(pearsonr(p, e)[0]), "MAE": float(np.mean(np.abs(p - e))),
            "RMSE": float(math.sqrt(np.mean((p - e) ** 2))),
            "R2": float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2)),
            "per_sample_r_mean": float(np.mean(sample_psr)) if sample_psr else None,
            "r_centered": float(pearsonr(cp, ce)[0]) if len(cp) > 3 else None,
            "features": "one-hot + ±5 window AA composition + global AA composition + field/temp + log length (63 dims), Ridge alpha=1",
        }
    outdir = os.path.join(base, "results", "simple_sequence_baselines")
    os.makedirs(outdir, exist_ok=True)
    json.dump(results, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
