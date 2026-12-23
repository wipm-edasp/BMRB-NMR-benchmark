"""Extract last-3-layer ESM2 features for an alternative ESM2 model size."""
import argparse, json, os, time
import torch
from transformers import EsmTokenizer, EsmModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    samples = [json.loads(l) for l in open(os.path.join(args.base, "data", "model", "relax_samples.jsonl"), encoding="utf-8")]
    seqs = sorted({s["seq"] for s in samples}, key=len)
    tok = EsmTokenizer.from_pretrained(args.model_dir)
    dev = torch.device(args.device)
    model = EsmModel.from_pretrained(args.model_dir, output_hidden_states=True).eval().to(dev)
    for p in model.parameters():
        p.requires_grad = False
    D = model.config.hidden_size
    print(f"[alt] model={args.model_dir} hidden={D} seqs={len(seqs)}", flush=True)
    cache = {"features": {}, "token_lengths": {}, "hidden_size": D, "model_dir": args.model_dir}
    t0 = time.time()
    for i in range(0, len(seqs), args.batch_size):
        sb = seqs[i:i + args.batch_size]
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
        if i == 0 or (i + args.batch_size) % 80 < args.batch_size:
            print(f"[alt] {min(i+args.batch_size,len(seqs))}/{len(seqs)} t={time.time()-t0:.1f}s", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(cache, args.out)
    print(f"[alt] saved {args.out} ({os.path.getsize(args.out)/1e6:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
