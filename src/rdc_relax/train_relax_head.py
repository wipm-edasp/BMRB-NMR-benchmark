"""Train multi-task ESM2-Transformer head for 15N relaxation / order parameters.

Uses cached ESM2 features from prepare_relax_model_data.py.
Targets: R1 (log), R2 (log), HetNOE (linear), S2 (linear); conditioned on 1H field & temperature.
"""
import argparse
import json
import math
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, Dataset

TASKS_DEFAULT = ["R1", "R2", "NOE", "S2"]
COND_DIM = 4


AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def make_cond(sample, mode="basic"):
    f = sample.get("field_MHz")
    t = sample.get("temperature_K")
    if f is not None:
        lf = math.log(max(float(f), 1.0) / 600.0)
        fk = 1.0
    else:
        lf = 0.0
        fk = 0.0
    if t is not None:
        dt = (float(t) - 298.15) / 10.0
        tk = 1.0
    else:
        dt = 0.0
        tk = 0.0
    base = [lf, fk, dt, tk]
    if mode in ("full", "size"):
        seq = sample.get("seq", "")
        L = max(len(seq), 1)
        if mode == "full":
            comp = [seq.count(a) / L for a in AA_ALPHABET]
            base = base + [math.log(L / 100.0)] + comp
        else:
            base = base + [math.log(L / 100.0)]
    return np.array(base, dtype=np.float32)


class MultiTaskHead(nn.Module):
    def __init__(self, input_dim=2560, d_model=2560, num_layers=3, num_heads=8, dropout=0.1,
                 max_len=1024, tasks=("R1", "R2", "NOE", "S2"), cond_dim=COND_DIM,
                 global_branch=False, layer_mode="learnable"):
        super().__init__()
        self.tasks = list(tasks)
        self.input_dim = input_dim
        self.d_model = d_model
        self.global_branch = global_branch
        self.layer_mode = layer_mode
        if global_branch:
            self.global_head = nn.Sequential(
                nn.Linear(d_model, 256), nn.GELU(), nn.Linear(256, len(self.tasks))
            )
        self.layer_weights = nn.Parameter(torch.ones(3) / 3.0)
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 128), nn.GELU(), nn.Linear(128, d_model)
        )
        self.pos_embedding = nn.Embedding(max_len, d_model)
        self.proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.heads = nn.ModuleDict({t: nn.Linear(d_model, 1) for t in self.tasks})

    def forward(self, feats, attn_mask, cond, labels=None):
        # feats: [B,3,L,D]; attn_mask: [B,L] bool (True=valid)
        if self.layer_mode == "last1":
            x = feats[:, 0]
        elif self.layer_mode == "last2":
            x = 0.5 * (feats[:, 0] + feats[:, 1])
        elif self.layer_mode == "last3":
            x = (feats[:, 0] + feats[:, 1] + feats[:, 2]) / 3.0
        else:
            w = torch.softmax(self.layer_weights, dim=0)
            x = w[0] * feats[:, 0] + w[1] * feats[:, 1] + w[2] * feats[:, 2]
        x = self.proj(x)
        x = x + self.cond_mlp(cond).unsqueeze(1)
        B, L, _ = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_embedding(pos)
        pad_mask = ~attn_mask
        x = self.transformer(x, src_key_padding_mask=pad_mask)
        logits = {t: self.heads[t](x).squeeze(-1) for t in self.tasks}
        if self.global_branch:
            denom = attn_mask.sum(dim=1, keepdim=True).clamp(min=1).float()
            pool = (x * attn_mask.unsqueeze(-1).float()).sum(dim=1) / denom
            g = self.global_head(pool)  # [B, n_tasks]
            for i, t in enumerate(self.tasks):
                logits[t] = logits[t] + g[:, i].unsqueeze(1)
        out = {"logits": logits}
        if labels is not None:
            loss = 0.0
            n_tasks = 0
            task_losses = {}
            for t in self.tasks:
                lab = labels.get(t)
                if lab is None:
                    continue
                valid = lab != -100.0
                if valid.sum() == 0:
                    continue
                per = nn.functional.huber_loss(logits[t], lab, reduction="none", delta=1.0)
                tl = per[valid].mean()
                loss = loss + tl
                n_tasks += 1
                task_losses[t] = tl.detach()
            if n_tasks == 0:
                loss = logits[self.tasks[0]].sum() * 0.0
            else:
                loss = loss / n_tasks
            out["loss"] = loss
            out["task_losses"] = task_losses
        return out


class RelaxDataset(Dataset):
    def __init__(self, samples, features_cache, norm_stats, tasks, cond_mode="basic"):
        self.samples = samples
        self.cache = features_cache
        self.norm = norm_stats
        self.tasks = tasks
        self.cond_mode = cond_mode

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        feat = self.cache[s["seq"]].float()  # [3,T,D]
        T = feat.shape[1]
        labels = {}
        for t in self.tasks:
            lab = np.full(T, -100.0, dtype=np.float32)
            if t in s["targets"]:
                tr = s["targets"][t]
                st = self.norm[t]
                for pos, val in zip(tr["positions"], tr["values"]):
                    v = float(val)
                    if st["transform"] == "log":
                        v = float(np.log(max(v, 1e-3)))
                    z = (v - st["mean"]) / st["std"]
                    if pos + 1 < T:
                        lab[pos + 1] = z
            labels[t] = torch.from_numpy(lab)
        return {
            "features": feat,
            "labels": labels,
            "cond": torch.from_numpy(make_cond(s, self.cond_mode)),
            "sample_id": s["sample_id"],
            "seq": s["seq"],
        }


def collate(batch):
    Lmax = max(b["features"].shape[1] for b in batch)
    D = batch[0]["features"].shape[2]
    B = len(batch)
    feats = torch.zeros(B, 3, Lmax, D, dtype=torch.float32)
    mask = torch.zeros(B, Lmax, dtype=torch.bool)
    labels = {t: torch.full((B, Lmax), -100.0, dtype=torch.float32) for t in batch[0]["labels"]}
    for i, b in enumerate(batch):
        L = b["features"].shape[1]
        feats[i, :, :L, :] = b["features"]
        mask[i, :L] = True
        for t in labels:
            labels[t][i, :L] = b["labels"][t]
    return {
        "features": feats,
        "mask": mask,
        "labels": labels,
        "cond": torch.stack([b["cond"] for b in batch]),
        "sample_ids": [b["sample_id"] for b in batch],
        "seqs": [b["seq"] for b in batch],
    }


def denorm(vals, t, norm):
    st = norm[t]
    v = vals * st["std"] + st["mean"]
    if st["transform"] == "log":
        v = np.exp(v)
    return v


def predict_epoch(model, loader, device, norm, tasks, no_cond=False):
    model.eval()
    preds = {t: [] for t in tasks}
    exps = {t: [] for t in tasks}
    per_sample = {t: {} for t in tasks}
    with torch.no_grad():
        for batch in loader:
            feats = batch["features"].to(device)
            mask = batch["mask"].to(device)
            cond = batch["cond"].to(device)
            if no_cond:
                cond = cond * 0.0
            out = model(feats, mask, cond)
            for t in tasks:
                logits = out["logits"][t].cpu().numpy()
                lab = batch["labels"][t].numpy()
                for i in range(logits.shape[0]):
                    valid = lab[i] != -100.0
                    if valid.any():
                        p = denorm(logits[i][valid], t, norm)
                        e = denorm(lab[i][valid], t, norm)
                        preds[t].extend(p.tolist())
                        exps[t].extend(e.tolist())
                        per_sample[t][batch["sample_ids"][i]] = {"pred": p.tolist(), "exp": e.tolist()}
    metrics = {}
    for t in tasks:
        p = np.array(preds[t]); e = np.array(exps[t])
        if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
            metrics[t] = {"n": int(len(p))}
            continue
        r = float(pearsonr(p, e)[0])
        mae = float(mean_absolute_error(e, p))
        rmse = float(math.sqrt(mean_squared_error(e, p)))
        r2 = float(r2_score(e, p))
        # per-sample r
        ps_r = []
        # centered pooled
        cp, ce = [], []
        for sid, d in per_sample[t].items():
            pp = np.array(d["pred"]); ee = np.array(d["exp"])
            if len(pp) >= 3 and np.std(pp) > 1e-12 and np.std(ee) > 1e-12:
                ps_r.append(float(pearsonr(pp, ee)[0]))
            if len(pp) >= 2:
                cp.extend((pp - pp.mean()).tolist()); ce.extend((ee - ee.mean()).tolist())
        r_centered = float(pearsonr(cp, ce)[0]) if len(cp) > 3 and np.std(cp) > 1e-12 and np.std(ce) > 1e-12 else float("nan")
        metrics[t] = {
            "n": int(len(p)), "n_samples": len(per_sample[t]),
            "pearson_r": r, "MAE": mae, "RMSE": rmse, "R2": r2,
            "per_sample_r_mean": float(np.mean(ps_r)) if ps_r else float("nan"),
            "per_sample_r_median": float(np.median(ps_r)) if ps_r else float("nan"),
            "r_centered": r_centered,
        }
    return metrics, preds, exps, per_sample


def baseline_metrics(samples, norm, tasks):
    """Global mean and field-bin mean baselines in original units on given samples."""
    out = {}
    # compute train stats from all samples passed? assume samples are train for stats then eval on given? caller handles separately
    return out


def compute_baselines(train_samples, eval_samples, norm, tasks):
    """Global-mean and field-bin-mean baselines fitted on train_samples, evaluated on eval_samples."""
    res = {}
    for t in tasks:
        tr_by_bin = defaultdict(list)
        tr_all = []
        for s in train_samples:
            if t not in s["targets"]:
                continue
            vals = s["targets"][t]["values"]
            tr_all.extend(vals)
            f = s.get("field_MHz")
            b = None if f is None else int(round(float(f) / 100.0) * 100)
            tr_by_bin[b].extend(vals)
        if not tr_all:
            continue
        global_mean = float(np.mean(tr_all))
        bin_means = {b: float(np.mean(v)) for b, v in tr_by_bin.items()}
        # evaluate
        for name in ["global_mean", "field_bin_mean", "per_sample_oracle_mean"]:
            preds = []
            exps = []
            per_sample = {}
            for s in eval_samples:
                if t not in s["targets"]:
                    continue
                e = np.array(s["targets"][t]["values"], dtype=float)
                if name == "global_mean":
                    p = np.full_like(e, global_mean)
                elif name == "field_bin_mean":
                    f = s.get("field_MHz")
                    b = None if f is None else int(round(float(f) / 100.0) * 100)
                    p = np.full_like(e, bin_means.get(b, global_mean))
                else:
                    p = np.full_like(e, e.mean())
                preds.extend(p.tolist()); exps.extend(e.tolist())
                per_sample[s["sample_id"]] = {"pred": p.tolist(), "exp": e.tolist()}
            p = np.array(preds); e = np.array(exps)
            if len(p) < 3 or np.std(p) < 1e-12 or np.std(e) < 1e-12:
                continue
            r = float(pearsonr(p, e)[0])
            mae = float(mean_absolute_error(e, p))
            rmse = float(math.sqrt(mean_squared_error(e, p)))
            r2 = float(r2_score(e, p))
            # centered
            cp, ce = [], []
            for d in per_sample.values():
                pp = np.array(d["pred"]); ee = np.array(d["exp"])
                if len(pp) >= 2:
                    cp.extend((pp - pp.mean()).tolist()); ce.extend((ee - ee.mean()).tolist())
            r_centered = float(pearsonr(cp, ce)[0]) if len(cp) > 3 and np.std(cp) > 1e-12 and np.std(ce) > 1e-12 else float("nan")
            res[(t, name)] = {"n": int(len(p)), "pearson_r": r, "MAE": mae, "RMSE": rmse, "R2": r2, "r_centered": r_centered}
    return {f"{t}|{n}": v for (t, n), v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--data-dir", default=None, help="default: base/data/model")
    ap.add_argument("--samples-file", default="relax_samples.jsonl")
    ap.add_argument("--norm-file", default="norm_stats.json")
    ap.add_argument("--cache-file", default="features_cache.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tasks", default=",".join(TASKS_DEFAULT))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--hidden-size", type=int, default=2560)
    ap.add_argument("--proj-dim", type=int, default=0, help="internal d_model; 0 uses hidden-size")
    ap.add_argument("--no-cond", action="store_true", help="ablation: zero out field/temp conditioning")
    ap.add_argument("--global-branch", action="store_true", help="add protein-level pooled branch to logits")
    ap.add_argument("--layer-mode", default="learnable", choices=["learnable", "last3", "last2", "last1"])
    ap.add_argument("--cond-mode", default="basic", choices=["basic", "full", "size"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    base = args.base
    mdir = args.data_dir or os.path.join(base, "data", "model")
    outdir = args.out or os.path.join(base, "results", "relax_multitask")
    os.makedirs(outdir, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    samples = [json.loads(l) for l in open(os.path.join(mdir, args.samples_file), encoding="utf-8")]
    norm = json.load(open(os.path.join(mdir, args.norm_file)))
    cache = torch.load(os.path.join(mdir, args.cache_file), map_location="cpu", weights_only=False)
    feats = cache["features"]
    print(f"[train] samples={len(samples)} tasks={tasks} cache_seq={len(feats)}")
    split = {sp: [s for s in samples if s["split"] == sp] for sp in ["train", "val", "test"]}
    for sp in split:
        print(f"[train] {sp}: {len(split[sp])} samples")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ds = {sp: RelaxDataset(split[sp], feats, norm, tasks, cond_mode=args.cond_mode) for sp in split}
    bs = args.batch_size
    loaders = {
        "train": DataLoader(ds["train"], batch_size=bs, shuffle=True, collate_fn=collate, num_workers=0),
        "val": DataLoader(ds["val"], batch_size=8, shuffle=False, collate_fn=collate, num_workers=0),
        "test": DataLoader(ds["test"], batch_size=8, shuffle=False, collate_fn=collate, num_workers=0),
    }
    d_model = args.proj_dim if args.proj_dim else args.hidden_size
    cond_dim = 25 if args.cond_mode == "full" else (5 if args.cond_mode == "size" else 4)
    model = MultiTaskHead(input_dim=args.hidden_size, d_model=d_model, num_layers=args.num_layers,
                          num_heads=args.num_heads, dropout=args.dropout, tasks=tasks,
                          global_branch=args.global_branch, layer_mode=args.layer_mode,
                          cond_dim=cond_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] model params={n_params:,} device={device}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    best_val = float("inf")
    best_state = None
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = 0.0; nb = 0
        t_ep = time.time()
        for batch in loaders["train"]:
            feats_b = batch["features"].to(device)
            mask_b = batch["mask"].to(device)
            cond_b = batch["cond"].to(device)
            if args.no_cond:
                cond_b = cond_b * 0.0
            labels_b = {t: batch["labels"][t].to(device) for t in tasks}
            opt.zero_grad()
            out = model(feats_b, mask_b, cond_b, labels_b)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()); nb += 1
        train_loss = tot / max(nb, 1)
        # validation loss
        model.eval()
        vtot = 0.0; vnb = 0
        with torch.no_grad():
            for batch in loaders["val"]:
                feats_b = batch["features"].to(device)
                mask_b = batch["mask"].to(device)
                cond_b = batch["cond"].to(device)
                if args.no_cond:
                    cond_b = cond_b * 0.0
                labels_b = {t: batch["labels"][t].to(device) for t in tasks}
                out = model(feats_b, mask_b, cond_b, labels_b)
                vtot += float(out["loss"].detach()); vnb += 1
        val_loss = vtot / max(vnb, 1)
        scheduler.step(val_loss)
        lr_now = opt.param_groups[0]["lr"]
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        rec = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr_now,
               "elapsed_s": round(time.time() - t0, 1)}
        history.append(rec)
        if epoch == 1 or epoch % 5 == 0:
            print(f"[train] epoch {epoch}/{args.epochs} train={train_loss:.4f} val={val_loss:.4f} lr={lr_now:.2e} t={rec['elapsed_s']}s", flush=True)
        if args.patience and epoch - best_epoch >= args.patience:
            print(f"[train] early stop at epoch {epoch}, best_epoch={best_epoch} best_val={best_val:.4f}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"[train] loaded best state (epoch {best_epoch}, val_loss {best_val:.4f})")
    # evaluate
    with torch.no_grad():
        layer_w = torch.softmax(model.layer_weights, dim=0).cpu().tolist()
    results = {"args": vars(args), "n_params": n_params, "history": history, "best_epoch": best_epoch,
               "best_val_loss": best_val, "layer_weights": layer_w}
    for sp in ["val", "test"]:
        metrics, preds, exps, per_sample = predict_epoch(model, loaders[sp], device, norm, tasks, no_cond=args.no_cond)
        results[sp] = metrics
        print(f"[eval] {sp}: " + json.dumps(metrics))
        if sp == "test":
            np.savez(os.path.join(outdir, "test_predictions.npz"),
                     **{f"pred_{t}": np.array(preds[t]) for t in tasks},
                     **{f"exp_{t}": np.array(exps[t]) for t in tasks})
            with open(os.path.join(outdir, "test_per_sample.json"), "w") as f:
                json.dump(per_sample, f)
    # baselines
    results["baselines_test"] = compute_baselines(split["train"], split["test"], norm, tasks)
    results["baselines_val"] = compute_baselines(split["train"], split["val"], norm, tasks)
    json.dump(results, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    torch.save({"state_dict": best_state, "args": vars(args), "norm": norm, "tasks": tasks},
               os.path.join(outdir, "model.pt"))
    print("[train] saved to", outdir)
    print("[eval] baselines test:", json.dumps(results["baselines_test"], indent=1))


if __name__ == "__main__":
    main()
