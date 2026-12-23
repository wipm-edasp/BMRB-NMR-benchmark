"""Run coverage-aware CV training jobs across available GPUs (resume-safe)."""
import argparse
import os
import subprocess
import sys
import time

BASE = os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PY = os.environ.get("BMRB_PY", sys.executable)
TRAIN = os.path.join(BASE, "src", "rdc_relax", "train_relax_head.py")


def build_jobs(mode):
    jobs = []
    if mode.startswith("j"):
        tag = mode[1:]
        seeds = [42, 43, 123]
        for sd in seeds:
            for k in range(5):
                data_dir = f"data/model_j_cv_cov{tag}/fold{k}"
                out = f"results/j_cv_cov{tag}/fold{k}_seed{sd}"
                cmd = [PY, TRAIN, "--base", BASE, "--data-dir", data_dir,
                       "--samples-file", "j_samples.jsonl", "--norm-file", "norm_stats.json",
                       "--cache-file", os.path.join(BASE, "data/model_j/features_cache_j.pt"),
                       "--out", os.path.join(BASE, out), "--tasks", "J",
                       "--epochs", "60", "--batch-size", "16", "--lr", "1e-4",
                       "--weight-decay", "0.01", "--num-layers", "3", "--num-heads", "8",
                       "--dropout", "0.1", "--hidden-size", "2560", "--proj-dim", "512",
                       "--no-cond", "--layer-mode", "learnable", "--cond-mode", "basic",
                       "--seed", str(sd), "--patience", "15"]
                jobs.append((cmd, os.path.join(BASE, out, "metrics.json"), f"j_cv_cov{tag}_f{k}_s{sd}"))
    else:
        tag = mode[len("relax"):]
        for sd in [42, 43, 123]:
            for k in range(5):
                data_dir = f"data/model_cv_cov{tag}/fold{k}"
                sub = f"relax_cv_cov{tag}" if sd == 42 else f"relax_cv_cov{tag}_seed{sd}"
                out = f"results/{sub}/fold{k}"
                cmd = [PY, TRAIN, "--base", BASE, "--data-dir", data_dir,
                       "--samples-file", "relax_samples.jsonl", "--norm-file", "norm_stats.json",
                       "--cache-file", os.path.join(BASE, "data/model/features_cache.pt"),
                       "--out", os.path.join(BASE, out), "--tasks", "R1,R2,NOE,S2",
                       "--epochs", "60", "--batch-size", "16", "--lr", "1e-4",
                       "--weight-decay", "0.01", "--num-layers", "3", "--num-heads", "8",
                       "--dropout", "0.1", "--hidden-size", "2560", "--proj-dim", "512",
                       "--layer-mode", "learnable", "--cond-mode", "basic",
                       "--seed", str(sd), "--patience", "15"]
                jobs.append((cmd, os.path.join(BASE, out, "metrics.json"), f"relax_cv_cov{tag}_f{k}_s{sd}"))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["j70", "j50", "relax70", "relax50"])
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--shard", default="0/1", help="i/n: run only jobs with index %% n == i")
    args = ap.parse_args()
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    si, sn = [int(x) for x in args.shard.split("/")]
    jobs = [j for idx, j in enumerate(build_jobs(args.mode))
            if idx % sn == si and not os.path.exists(j[1])]
    print(f"[queue] mode={args.mode} pending={len(jobs)} gpus={gpus}", flush=True)
    running = {}
    logs = {}
    logdir = os.path.join(BASE, "logs", f"cov_{args.mode}")
    os.makedirs(logdir, exist_ok=True)
    while jobs or running:
        for g in gpus:
            if g in running or not jobs:
                continue
            cmd, target, name = jobs.pop(0)
            cmd = cmd + ["--device", f"cuda:{g}"]
            log = open(os.path.join(logdir, f"{name}.log"), "w")
            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "8")
            env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "8")
            p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            running[g] = (p, name, target, log)
            print(f"[queue] start gpu{g} {name} (pending={len(jobs)})", flush=True)
        time.sleep(3)
        for g in list(running):
            p, name, target, log = running[g]
            if p.poll() is not None:
                log.close()
                ok = os.path.exists(target)
                print(f"[queue] done gpu{g} {name} rc={p.returncode} target={ok}", flush=True)
                del running[g]
    print("[queue] all done", flush=True)


if __name__ == "__main__":
    main()
