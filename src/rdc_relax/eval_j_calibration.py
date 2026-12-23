"""Evaluate train-fit affine calibration of the direct J-coupling model on cleaned data."""
import argparse, json, os, sys, math
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error

sys.path.insert(0, os.path.dirname(__file__))
from train_relax_head import RelaxDataset, collate, predict_epoch

SEEDS = [42, 43, 123]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--data-dir", default="data/model_j_clean")
    ap.add_argument("--result-prefix", default="j_clean_noaug_seed")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    base = args.base
    mdir = os.path.join(base, args.data_dir)
    samples = [json.loads(l) for l in open(os.path.join(mdir, "j_samples.jsonl"), encoding="utf-8")]
    norm = json.load(open(os.path.join(mdir, "norm_stats.json")))
    cache = torch.load(os.path.join(base, "data/model_j/features_cache_j.pt"), map_location="cpu", weights_only=False)
    feats = cache["features"]
    split = {sp: [s for s in samples if s["split"] == sp] for sp in ["train", "val", "test"]}
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dsets = {sp: RelaxDataset(split[sp], feats, norm, ["J"], cond_mode="basic") for sp in split}
    loaders = {sp: DataLoader(dsets[sp], batch_size=8, shuffle=False, collate_fn=collate) for sp in split}
    out = {"seeds": {}, "data": args.data_dir}
    per_seed_test = {}
    per_seed_train = {}
    for sd in SEEDS:
        ck = torch.load(os.path.join(base, "results", f"{args.result_prefix}{sd}", "model.pt"),
                        map_location="cpu", weights_only=False)
        ma = ck["args"]
        from train_relax_head import MultiTaskHead
        model = MultiTaskHead(input_dim=2560, d_model=512, num_layers=3, num_heads=8, dropout=0.1,
                              tasks=["J"], global_branch=False, layer_mode="learnable", cond_dim=4).to(device)
        model.load_state_dict(ck["state_dict"])
        res = {}
        preds = {}
        for sp in ["train", "val", "test"]:
            m, pv, ev, ps = predict_epoch(model, loaders[sp], device, norm, ["J"], no_cond=bool(ma.get("no_cond")))
            res[sp] = {"raw": m["J"], "per_sample": ps["J"]}
            preds[sp] = (ps["J"], pv["J"], ev["J"])
        # pooled train/val/test arrays aligned
        def arrays(sp):
            ps = preds[sp][0]
            ps = {k: v for k, v in ps.items()}
            p, e = [], []
            for sid in sorted(ps):
                p.extend(ps[sid]["pred"]); e.extend(ps[sid]["exp"])
            return np.array(p, float), np.array(e, float)
        ptr, ytr = arrays("train")
        pva, yva = arrays("val")
        pte, yte = arrays("test")
        a_tr, b_tr = np.polyfit(ptr, ytr, 1)
        a_va, b_va = np.polyfit(pva, yva, 1)
        def em(y, p):
            return {"n": int(len(y)), "pearson_r": float(pearsonr(p, y)[0]),
                    "MAE": float(mean_absolute_error(y, p)),
                    "RMSE": float(math.sqrt(mean_squared_error(y, p))),
                    "R2": float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))}
        res["test"]["train_fit_calibrated"] = em(yte, a_tr * pte + b_tr)
        res["test"]["val_fit_calibrated"] = em(yte, a_va * pte + b_va)
        res["calibration"] = {"train_a": float(a_tr), "train_b": float(b_tr),
                              "val_a": float(a_va), "val_b": float(b_va)}
        out["seeds"][str(sd)] = {k: v for k, v in res.items() if k not in ["train", "val", "test"]}
        out["seeds"][str(sd)].update({
            "train_raw": res["train"]["raw"], "val_raw": res["val"]["raw"], "test_raw": res["test"]["raw"],
            "test_train_fit_calibrated": res["test"]["train_fit_calibrated"],
            "test_val_fit_calibrated": res["test"]["val_fit_calibrated"]})
        per_seed_test[str(sd)] = res["test"]["per_sample"]
        per_seed_train[str(sd)] = res["train"]["per_sample"]
        print("seed", sd, "train raw", res["train"]["raw"]["pearson_r"], res["train"]["raw"]["MAE"],
              "test raw", res["test"]["raw"]["pearson_r"], res["test"]["raw"]["MAE"],
              "cal", res["calibration"],
              "test calibrated", res["test"]["train_fit_calibrated"]["pearson_r"], res["test"]["train_fit_calibrated"]["MAE"])
    # seed-averaged predictions
    def avg_samples(d):
        ids = set.intersection(*[set(d[str(s)]) for s in SEEDS])
        outd = {}
        for sid in sorted(ids):
            exp = np.asarray(d[str(SEEDS[0])][sid]["exp"], float)
            pr = [np.asarray(d[str(s)][sid]["pred"], float) for s in SEEDS]
            if any(len(x) != len(exp) for x in pr):
                continue
            outd[sid] = {"pred": np.mean(np.stack(pr, 0), 0).tolist(), "exp": exp.tolist()}
        return outd
    tr_avg = avg_samples(per_seed_train)
    te_avg = avg_samples(per_seed_test)
    def concat(d):
        p, e = [], []
        for sid in sorted(d):
            p.extend(d[sid]["pred"]); e.extend(d[sid]["exp"])
        return np.array(p), np.array(e)
    ptr, ytr = concat(tr_avg); pte, yte = concat(te_avg)
    a, b = np.polyfit(ptr, ytr, 1)
    out["seedavg"] = {"train_raw": em(ytr, ptr), "test_raw": em(yte, pte),
                      "train_a": float(a), "train_b": float(b),
                      "test_train_fit_calibrated": em(yte, a * pte + b)}
    json.dump(out, open(os.path.join(base, "results", "j_recalibrated_baselines", "direct_calibration.json"), "w"), indent=2)
    # save seedaveraged test per-sample
    sd_out = os.path.join(base, "results", "j_clean_noaug_seedavg")
    os.makedirs(sd_out, exist_ok=True)
    json.dump({"J": te_avg}, open(os.path.join(sd_out, "test_per_sample.json"), "w"))
    print("seedavg", out["seedavg"])
    print("saved direct_calibration.json")


if __name__ == "__main__":
    main()
