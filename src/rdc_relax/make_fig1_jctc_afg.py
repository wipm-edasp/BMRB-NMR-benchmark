"""Regenerate Figure 1 with physically constrained Karplus comparators."""
import argparse, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

BLUE, AQUA, YELLOW, GREEN = "#0072b2", "#1b9e77", "#e69f00", "#117733"
VIOLET, RED, MAGENTA, ORANGE = "#6a51a3", "#d55e00", "#cc79a7", "#d55e00"
INK, GREY, LGREY = "#1a1a1a", "#7f7f7f", "#c7c7c7"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 9.8, "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.labelsize": 8.6, "legend.fontsize": 7.0, "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.alpha": 0.35,
    "grid.linewidth": 0.5, "legend.frameon": False,
})


def save_fig(fig, outdir, stem):
    os.makedirs(os.path.join(outdir, "vector"), exist_ok=True)
    fig.savefig(os.path.join(outdir, f"{stem}.png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(outdir, "vector", f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, "vector", f"{stem}.svg"), bbox_inches="tight")
    plt.close(fig)


def label_bars(ax, bars, fmt="{:.2f}", dy=0.012, fs=5.8):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom",
                fontsize=fs, color=INK, zorder=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    ap.add_argument("--outdir", default="results/submission_figures_afg")
    args = ap.parse_args()
    base = args.base
    per = json.load(open(os.path.join(base, "results/j_clean_noaug_seedavg/test_per_sample.json")))["J"]
    p, e = [], []
    for sid in sorted(per):
        p.extend(per[sid]["pred"]); e.extend(per[sid]["exp"])
    p = np.asarray(p, float); e = np.asarray(e, float)
    r = float(pearsonr(p, e)[0]); mae = float(np.mean(np.abs(p - e)))
    rmse = float(np.sqrt(np.mean((p - e) ** 2))); r2 = float(1 - np.sum((p - e) ** 2) / np.sum((e - e.mean()) ** 2))

    clean = json.load(open(os.path.join(base, "results/j_recalibrated_baselines_clean/metrics.json")))
    grid = json.load(open(os.path.join(base, "results/j_train_only_grid_search/grid_search.json")))
    keys = ["ESMFold", "AF2", "ExpPDB"]
    labels = ["ESMFold\n(19 seq)", "AF2\n(8 seq)", "Exp PDB\n(11 seq)"]
    rd = [clean["sources"][k]["test_metrics"]["direct"]["r"] for k in keys]
    md = [clean["sources"][k]["test_metrics"]["direct"]["MAE"] for k in keys]
    rr = [grid["sources"][k]["test_metrics"]["karplus_raw_delta60"]["r"] for k in keys]
    mr = [grid["sources"][k]["test_metrics"]["karplus_raw_delta60"]["MAE"] for k in keys]
    ro = [grid["sources"][k]["test_metrics"]["karplus_lit_delta60_plus_train_offset"]["r"] for k in keys]
    mo = [grid["sources"][k]["test_metrics"]["karplus_lit_delta60_plus_train_offset"]["MAE"] for k in keys]
    ra = [grid["sources"][k]["test_metrics"]["karplus_lit_delta60_train_affine"]["r"] for k in keys]
    ma = [grid["sources"][k]["test_metrics"]["karplus_lit_delta60_train_affine"]["MAE"] for k in keys]

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.8), constrained_layout=True)
    ax = axes[0, 0]
    ax.scatter(e, p, s=6, alpha=0.30, c=BLUE, edgecolors="none", rasterized=True, zorder=2)
    lo, hi = 2.5, 10.5
    ax.fill_between([lo, hi], [lo - 1.0, hi - 1.0], [lo + 1.0, hi + 1.0], color=BLUE, alpha=0.07, lw=0, zorder=1)
    ax.plot([lo, hi], [lo, hi], "--", color=INK, lw=1.2, alpha=0.85)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Experimental $^3J$(HN,H$\\alpha$) [Hz]")
    ax.set_ylabel("Predicted $^3J$(HN,H$\\alpha$) [Hz]")
    ax.set_title("A  Held-out prediction (21 sequences)")
    ax.text(0.035, 0.965, f"r = {r:.3f}\nMAE = {mae:.2f} Hz\nRMSE = {rmse:.2f} Hz\nR$^2$ = {r2:.3f}\nN = {len(p):,}; shaded: ±1 Hz",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.8, color=INK, linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="none", alpha=0.86), zorder=20)

    xx = np.arange(3); w = 0.20
    ax = axes[0, 1]
    b1 = ax.bar(xx - 1.5 * w, rd, w, label="ESM2 direct", color=BLUE, edgecolor=INK, lw=0.6)
    b2 = ax.bar(xx - 0.5 * w, rr, w, label="Karplus raw (Δ=60°)", color=GREY, edgecolor=INK, lw=0.6)
    b3 = ax.bar(xx + 0.5 * w, ro, w, label="+ train offset", color=ORANGE, edgecolor=INK, lw=0.6)
    b4 = ax.bar(xx + 1.5 * w, ra, w, label="+ offset + scale", color=AQUA, edgecolor=INK, lw=0.6)
    ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 0.92); ax.set_ylabel("Pearson r")
    ax.set_title("B  Matched correlation")
    ax.legend(fontsize=5.8, loc="upper right", ncol=1, handletextpad=0.35, borderpad=0.3)
    label_bars(ax, list(b1) + list(b2) + list(b3) + list(b4), dy=0.012, fs=5.4)

    ax = axes[1, 0]
    b1 = ax.bar(xx - 1.5 * w, md, w, label="ESM2 direct", color=BLUE, edgecolor=INK, lw=0.6)
    b2 = ax.bar(xx - 0.5 * w, mr, w, label="Karplus raw (Δ=60°)", color=GREY, edgecolor=INK, lw=0.6)
    b3 = ax.bar(xx + 0.5 * w, mo, w, label="+ train offset", color=ORANGE, edgecolor=INK, lw=0.6)
    b4 = ax.bar(xx + 1.5 * w, ma, w, label="+ offset + scale", color=AQUA, edgecolor=INK, lw=0.6)
    ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 3.55); ax.set_ylabel("MAE (Hz)")
    ax.set_title("C  Matched error")
    label_bars(ax, list(b1) + list(b2) + list(b3) + list(b4), fmt="{:.2f}", dy=0.06, fs=5.4)

    ax = axes[1, 1]
    jsp = os.path.join(base, "data/model_j_clean/j_samples.jsonl")
    rows = []
    for s in (json.loads(l) for l in open(jsp, encoding="utf-8")):
        if s["split"] != "test" or s["sample_id"] not in per:
            continue
        dd = per[s["sample_id"]]
        err = np.abs(np.asarray(dd["pred"], float) - np.asarray(dd["exp"], float))
        rows.append((str(s["entry_id"]), float(err.mean()), len(err)))
    rows.sort(key=lambda r: r[1])
    yy = np.arange(len(rows)); maes = [r[1] for r in rows]
    ax.hlines(yy, 0, maes, color=LGREY, lw=1.2, zorder=1)
    ax.scatter(maes, yy, s=22, color=BLUE, edgecolors="white", linewidths=0.4, zorder=3)
    med = float(np.median(maes)); ax.axvline(med, color=GREY, ls="--", lw=0.9, zorder=0)
    ax.set_yticks([]); ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xlim(0, max(maes) * 1.32 + 0.1)
    ax.set_xlabel("Per-sequence MAE (Hz)"); ax.set_ylabel("21 held-out sequences (sorted)")
    ax.set_title("D  Sequence-level error heterogeneity")
    for idx, (eid, val, nv) in enumerate(rows):
        if eid == "25389":
            ax.scatter([val], [idx], s=40, color=ORANGE, edgecolors="white", linewidths=0.5, zorder=5)
            ax.annotate("25389*", (val, idx), xytext=(6, 0), textcoords="offset points", va="center", fontsize=6.4, color=INK)
        if idx == len(rows) - 1:
            ax.annotate(f"{eid} ({val:.2f} Hz)", (val, idx), xytext=(-7, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=6.2, color=INK)
    ax.text(0.97, 0.04, f"median = {med:.2f} Hz\n*shared ≥90% cluster", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=6.5, color=INK,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="none", alpha=0.86))
    save_fig(fig, os.path.join(base, args.outdir), "fig1_j_coupling")
    print("saved", os.path.join(base, args.outdir, "fig1_j_coupling.png"))


if __name__ == "__main__":
    main()