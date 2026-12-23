"""End-to-end LoRA fine-tuning of ESM2 + compact Transformer multi-task head."""
import argparse, json, math, os, random, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import Dataset, DataLoader
from transformers import EsmTokenizer, EsmModel
from peft import LoraConfig, TaskType, get_peft_model

import sys
sys.path.insert(0, os.path.dirname(__file__))
from train_relax_head import make_cond, denorm, TASKS_DEFAULT

TASKS_DEFAULT = ["R1", "R2", "NOE", "S2"]
COND_DIM = 4


class TokenDataset(Dataset):
    def __init__(self, samples, tokenizer, norm, tasks):
        self.samples = samples; self.tok = tokenizer; self.norm = norm; self.tasks = tasks

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        seq = s["seq"].replace("X", "Q")
        enc = self.tok(seq, truncation=True, max_length=512, padding=False, return_tensors=None)
        ids = enc["input_ids"]
        mask = enc["attention_mask"]
        labels = {}
        for t in self.tasks:
            lab = np.full(len(ids), -100.0, dtype=np.float32)
            if t in s["targets"]:
                st = self.norm[t]
                for pos, val in zip(s["targets"][t]["positions"], s["targets"][t]["values"]):
                    v = float(val)
                    if st["transform"] == "log":
                        v = float(np.log(max(v, 1e-3)))
                    z = (v - st["mean"]) / st["std"]
                    if pos + 1 < len(ids):
                        lab[pos + 1] = z
            labels[t] = torch.from_numpy(lab)
        return {"input_ids": ids, "attention_mask": mask, "labels": labels,
                "cond": torch.from_numpy(make_cond(s, "basic")), "sample_id": s["sample_id"],
                "seq": s["seq"]}


def collate(batch, pad_id):
    B = len(batch); Lmax = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((B, Lmax), pad_id, dtype=torch.long)
    mask = torch.zeros(B, Lmax, dtype=torch.long)
    labels = {t: torch.full((B, Lmax), -100.0, dtype=torch.float32) for t in batch[0]["labels"]}
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"]); mask[i, :L] = torch.tensor(b["attention_mask"])
        for t in labels:
            labels[t][i, :L] = b["labels"][t]
    return {"input_ids": ids, "attention_mask": mask, "labels": labels,
            "cond": torch.stack([b["cond"] for b in batch]),
            "sample_ids": [b["sample_id"] for b in batch], "seqs": [b["seq"] for b in batch]}


class LoRARelaxModel(nn.Module):
    def __init__(self, model_dir, tasks, d_model=512, num_layers=3, num_heads=8, dropout=0.1,
                 lora_r=8, lora_alpha=16, lora_dropout=0.1, lora_targets=("query", "value")):
        super().__init__()
        base = EsmModel.from_pretrained(model_dir, output_hidden_states=True)
        base.config.output_hidden_states = True
        self.esm_hidden = base.config.hidden_size
        lcfg = LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, r=lora_r, lora_alpha=lora_alpha,
                          lora_dropout=lora_dropout, target_modules=list(lora_targets))
        self.esm = get_peft_model(base, lcfg)
        self.tasks = list(tasks)
        self.layer_weights = nn.Parameter(torch.ones(3) / 3.0)
        self.cond_mlp = nn.Sequential(nn.Linear(COND_DIM, 128), nn.GELU(), nn.Linear(128, d_model))
        self.pos_embedding = nn.Embedding(1024, d_model)
        self.proj = nn.Sequential(nn.Linear(self.esm_hidden, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 2,
                                            dropout=dropout, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.heads = nn.ModuleDict({t: nn.Linear(d_model, 1) for t in self.tasks})

    def forward(self, input_ids, attention_mask, cond, labels=None):
        out = self.esm(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hs = out.hidden_states
        feats = torch.stack([hs[-1], hs[-2], hs[-3]], dim=1)  # [B,3,L,D]
        w = torch.softmax(self.layer_weights, dim=0)
        x = w[0] * feats[:, 0] + w[1] * feats[:, 1] + w[2] * feats[:, 2]
        x = self.proj(x)
        x = x + self.cond_mlp(cond).unsqueeze(1)
        B, L, _ = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_embedding(pos)
        x = self.transformer(x, src_key_padding_mask=(attention_mask == 0))
        logits = {t: self.heads[t](x).squeeze(-1) for t in self.tasks}
        res = {"logits": logits}
        if labels is not None:
            loss = 0.0; n = 0
            for t in self.tasks:
                lab = labels.get(t)
                if lab is None:
                    continue
                valid = lab != -100.0
                if valid.sum() == 0:
                    continue
                per = nn.functional.huber_loss(logits[t], lab, reduction="none", delta=1.0)
                loss = loss + per[valid].mean(); n += 1
            loss = loss / n if n else logits[self.tasks[0]].sum() * 0.0
            res["loss"] = loss
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--data-dir", default="data/model")
    ap.add_argument("--model-dir", default=os.environ.get("ESM2_150M_DIR", "facebook/esm2_t30_150M_UR50D"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default=",".join(TASKS_DEFAULT))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.1)
    ap.add_argument("--lora-targets", default="query,value")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--patience", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    base = args.base
    ddir = os.path.join(base, args.data_dir) if not os.path.isabs(args.data_dir) else args.data_dir
    outdir = os.path.join(base, args.out) if not os.path.isabs(args.out) else args.out
    os.makedirs(outdir, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    samples = [json.loads(l) for l in open(os.path.join(ddir, "relax_samples.jsonl"), encoding="utf-8")]
    norm = json.load(open(os.path.join(ddir, "norm_stats.json")))
    tok = EsmTokenizer.from_pretrained(args.model_dir)
    ds = {sp: TokenDataset([s for s in samples if s["split"] == sp], tok, norm, tasks) for sp in ["train", "val", "test"]}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    loaders = {sp: DataLoader(ds[sp], batch_size=args.batch_size if sp == "train" else 8,
                              shuffle=(sp == "train"), collate_fn=lambda b: collate(b, pad_id), num_workers=0) for sp in ds}
    dev = torch.device(args.device)
    model = LoRARelaxModel(args.model_dir, tasks=tasks, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                           lora_dropout=args.lora_dropout, lora_targets=[x.strip() for x in args.lora_targets.split(",")]).to(dev)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[lora] trainable={n_train:,} total={n_total:,} ({100*n_train/n_total:.2f}%) tasks={tasks} samples={len(ds['train'])}/{len(ds['val'])}/{len(ds['test'])}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    best_val = float("inf"); best_state = None; best_epoch = 0; history = []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0; nb = 0; tep = time.time()
        for batch in loaders["train"]:
            ids = batch["input_ids"].to(dev); am = batch["attention_mask"].to(dev); cond = batch["cond"].to(dev)
            labels = {t: batch["labels"][t].to(dev) for t in tasks}
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, am, cond, labels)
                loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += float(loss.detach()); nb += 1
        train_loss = tot / max(nb, 1)
        model.eval(); vtot = 0.0; vnb = 0
        with torch.no_grad():
            for batch in loaders["val"]:
                ids = batch["input_ids"].to(dev); am = batch["attention_mask"].to(dev); cond = batch["cond"].to(dev)
                labels = {t: batch["labels"][t].to(dev) for t in tasks}
                out = model(ids, am, cond, labels)
                vtot += float(out["loss"].detach()); vnb += 1
        val_loss = vtot / max(vnb, 1)
        sched.step(val_loss)
        history.append({"epoch": ep, "train_loss": train_loss, "val_loss": val_loss, "elapsed_s": round(time.time() - t0, 1)})
        if val_loss < best_val:
            best_val = val_loss; best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if v.requires_grad or "lora" in k or "heads" in k or "proj" in k or "transformer" in k or "cond_mlp" in k or "pos_embedding" in k or "layer_weights" in k}
        print(f"[lora] epoch {ep}/{args.epochs} train={train_loss:.4f} val={val_loss:.4f} t={history[-1]['elapsed_s']}s", flush=True)
        if ep - best_epoch >= args.patience:
            print(f"[lora] early stop at {ep}, best_epoch={best_epoch} val={best_val:.4f}", flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    # test evaluation
    model.eval()
    per_sample = {t: {} for t in tasks}
    with torch.no_grad():
        for batch in loaders["test"]:
            ids = batch["input_ids"].to(dev); am = batch["attention_mask"].to(dev); cond = batch["cond"].to(dev)
            out = model(ids, am, cond)
            for ti, t in enumerate(tasks):
                logits = out["logits"][t].cpu().numpy()
                lab = batch["labels"][t].numpy()
                for i in range(logits.shape[0]):
                    valid = lab[i] != -100.0
                    if valid.any():
                        p = denorm(logits[i][valid], t, norm)
                        e = denorm(lab[i][valid], t, norm)
                        per_sample[t][batch["sample_ids"][i]] = {"pred": p.tolist(), "exp": e.tolist()}
    metrics = {}
    for t in tasks:
        pr, ex, psr, cp, ce = [], [], [], [], []
        for sid, d in per_sample[t].items():
            p = np.array(d["pred"]); e = np.array(d["exp"])
            pr.extend(p.tolist()); ex.extend(e.tolist())
            if len(p) >= 3 and np.std(p) > 1e-12 and np.std(e) > 1e-12:
                psr.append(float(pearsonr(p, e)[0]))
            if len(p) >= 2:
                cp.extend((p - p.mean()).tolist()); ce.extend((e - e.mean()).tolist())
        pr = np.array(pr); ex = np.array(ex)
        metrics[t] = {"n": int(len(pr)), "n_samples": len(per_sample[t]),
                      "pearson_r": float(pearsonr(pr, ex)[0]), "MAE": float(mean_absolute_error(ex, pr)),
                      "RMSE": float(math.sqrt(mean_squared_error(ex, pr))),
                      "R2": float(1 - np.sum((pr - ex) ** 2) / np.sum((ex - ex.mean()) ** 2)),
                      "per_sample_r_mean": float(np.mean(psr)) if psr else float("nan"),
                      "r_centered": float(pearsonr(cp, ce)[0]) if len(cp) > 3 else float("nan")}
    res = {"args": vars(args), "n_trainable": n_train, "n_total": n_total, "history": history,
           "best_epoch": best_epoch, "best_val_loss": best_val, "test": metrics}
    json.dump(res, open(os.path.join(outdir, "metrics.json"), "w"), indent=2)
    json.dump(per_sample, open(os.path.join(outdir, "test_per_sample.json"), "w"))
    torch.save({"trainable_state": best_state, "args": vars(args), "norm": norm, "tasks": tasks}, os.path.join(outdir, "lora_adapters.pt"))
    print("[lora] test:", json.dumps(metrics, indent=1))
    print("saved", outdir)


if __name__ == "__main__":
    main()
