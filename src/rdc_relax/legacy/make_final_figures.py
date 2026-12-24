"""Submission figures built with the Open Science publication style.

Uses openscience.mplstyle (falls back to equivalent rcParams) and the fixed
categorical slot palette:
  slot1 blue #2a78d6 | slot2 aqua #1baf7a | slot3 yellow #eda100 | slot4 green #008300
  slot5 violet #4a3aa7 | slot6 red #e34948 | slot7 magenta #e87ba4 | slot8 orange #eb6834
Neutrals: ink #2a2723, grey #8c877d, light grey #cbc6bb.
"""
import argparse, json, os
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Arc, Polygon, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from scipy.stats import pearsonr

STYLE = Path(__file__).resolve().parent / "openscience.mplstyle"
if STYLE.exists():
    plt.style.use(str(STYLE))
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 9,
    "axes.titlesize": 9.8,
    "axes.titleweight": "semibold",
    "axes.labelsize": 8.6,
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.alpha": 0.55,
})
BLUE, AQUA, YELLOW, GREEN = "#2a78d6", "#1baf7a", "#eda100", "#008300"
VIOLET, RED, MAGENTA, ORANGE = "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"
INK, GREY, LGREY = "#2a2723", "#8c877d", "#cbc6bb"
TASKS = ["R1", "R2", "NOE", "S2"]
TASK_COLOR = {"R1": BLUE, "R2": AQUA, "NOE": YELLOW, "S2": GREEN}
LABELS = {"R1": "R$_1$", "R2": "R$_2$", "NOE": "hetNOE", "S2": "S$^2$"}
UNITS = {"R1": "s$^{-1}$", "R2": "s$^{-1}$", "NOE": "", "S2": ""}
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "osblue", ["#eef5fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#104281"])
DIVERGING = LinearSegmentedColormap.from_list(
    "osdiv", ["#184f95", "#6da7ec", "#d9e7f8", "#f7f7f5", "#f5c6c5", "#e34948", "#a62b2a"])


def resolve(base, *rels):
    for rel in rels:
        p = os.path.join(base, rel)
        if os.path.exists(p):
            return p
    return None


def load_json(base, *rels):
    p = resolve(base, *rels)
    if p is None:
        raise FileNotFoundError(rels)
    return json.load(open(p))


def save_fig(fig, outdir, stem, dpi=300):
    for sub in [outdir, os.path.join(outdir, "vector")]:
        os.makedirs(sub, exist_ok=True)
    fig.savefig(os.path.join(outdir, f"{stem}.png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(os.path.join(outdir, "vector", f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(outdir, "vector", f"{stem}.svg"), bbox_inches="tight")
    plt.close(fig)


def stats_box(ax, lines, loc="upper left", fs=6.8):
    pos = {
        "upper left": (0.035, 0.965, "left", "top"),
        "upper right": (0.965, 0.965, "right", "top"),
        "lower left": (0.035, 0.035, "left", "bottom"),
        "lower right": (0.965, 0.035, "right", "bottom"),
    }
    x, y, ha, va = pos[loc]
    ax.text(x, y, "\n".join(lines), transform=ax.transAxes, ha=ha, va=va, fontsize=fs,
            color=INK, linespacing=1.18, zorder=20,
            bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="none", alpha=0.86))


def label_bars(ax, bars, fmt="{:.2f}", dy=0.012, fs=6.7):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h),
                ha="center", va="bottom", fontsize=fs, color=INK, zorder=10)


def load_fold_per_sample(base, subdir, folds=5):
    merged = {t: {} for t in TASKS}
    for k in range(folds):
        p = os.path.join(base, subdir, f"fold{k}", "test_per_sample.json")
        if not os.path.exists(p):
            continue
        ps = json.load(open(p))
        for t in TASKS:
            for sid, v in ps.get(t, {}).items():
                merged[t][sid] = v
    return merged


def concat_task(merged, t):
    ps = []; es = []
    for d in merged[t].values():
        ps.extend(d["pred"]); es.extend(d["exp"])
    return np.array(ps, float), np.array(es, float)


def metrics(p, e):
    return {"r": float(pearsonr(p, e)[0]) if len(p) > 2 and np.std(p) > 1e-12 and np.std(e) > 1e-12 else float("nan"),
            "MAE": float(np.mean(np.abs(p - e))), "N": int(len(p))}


def fig1_j(base, outdir):
    per_path = resolve(base, "results/j_clean_noaug_seedavg/test_per_sample.json",
                       "results/j_blind_noaug/test_per_sample.json")
    per = json.load(open(per_path))["J"]
    p, e = [], []
    for sid in sorted(per):
        p.extend(per[sid]["pred"]); e.extend(per[sid]["exp"])
    p = np.array(p, float); e = np.array(e, float)
    m = metrics(p, e)
    jr = load_json(base, "results/j_recalibrated_baselines_clean/metrics.json",
                   "results/j_recalibrated_baselines/metrics.json",
                   "results/metrics/j_recalibrated_baselines_clean_metrics.json",
                   "results/metrics/j_recalibrated_baselines_metrics.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.7), constrained_layout=True)
    ax = axes[0, 0]
    ax.scatter(e, p, s=6, alpha=0.30, c=BLUE, edgecolors="none", rasterized=True, zorder=2)
    lo, hi = 2.5, 10.5
    ax.fill_between([lo, hi], [lo - 1.0, hi - 1.0], [lo + 1.0, hi + 1.0], color=BLUE, alpha=0.07, lw=0, zorder=1)
    ax.plot([lo, hi], [lo, hi], "--", color=INK, lw=1.2, alpha=0.85)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Experimental $^3J$(HN,H$\\alpha$) [Hz]")
    ax.set_ylabel("Predicted $^3J$(HN,H$\\alpha$) [Hz]")
    ax.set_title("A  Held-out prediction (21 sequences)")
    stats_box(ax, [f"r = {m['r']:.3f}", f"MAE = {m['MAE']:.2f} Hz",
                   f"RMSE = {float(np.sqrt(np.mean((p-e)**2))):.2f} Hz",
                   f"R$^2$ = {1-np.sum((p-e)**2)/np.sum((e-e.mean())**2):.3f}",
                   f"N = {m['N']:,}; shaded: ±1 Hz"])
    keys = ["ESMFold", "AF2", "ExpPDB"]
    labels = ["ESMFold\n(19 seq)", "AF2\n(8 seq)", "Exp PDB\n(11 seq)"]
    rd = [jr["sources"][k]["test_metrics"]["direct"]["r"] for k in keys]
    rk = [jr["sources"][k]["test_metrics"]["karplus_raw_55"]["r"] for k in keys]
    rc = [jr["sources"][k]["test_metrics"]["karplus_full"]["r"] for k in keys]
    md = [jr["sources"][k]["test_metrics"]["direct"]["MAE"] for k in keys]
    mk = [jr["sources"][k]["test_metrics"]["karplus_raw_55"]["MAE"] for k in keys]
    mc = [jr["sources"][k]["test_metrics"]["karplus_full"]["MAE"] for k in keys]
    xx = np.arange(3); w = 0.25
    ax = axes[0, 1]
    b1 = ax.bar(xx - w, rd, w, label="ESM2 direct", color=BLUE, edgecolor="white", lw=0.5)
    b2 = ax.bar(xx, rk, w, label="Karplus raw (Δ=55°)", color=GREY, edgecolor="white", lw=0.5)
    b3 = ax.bar(xx + w, rc, w, label="Karplus recalibrated", color=ORANGE, edgecolor="white", lw=0.5)
    ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 0.90); ax.set_ylabel("Pearson r")
    ax.set_title("B  Matched correlation")
    ax.legend(fontsize=6.0, loc="upper right", ncol=1, handletextpad=0.4)
    label_bars(ax, list(b1) + list(b2) + list(b3), fmt="{:.2f}", dy=0.012, fs=5.8)
    ax = axes[1, 0]
    b1 = ax.bar(xx - w, md, w, label="ESM2 direct", color=BLUE, edgecolor="white", lw=0.5)
    b2 = ax.bar(xx, mk, w, label="Karplus raw (Δ=55°)", color=GREY, edgecolor="white", lw=0.5)
    b3 = ax.bar(xx + w, mc, w, label="Karplus recalibrated", color=ORANGE, edgecolor="white", lw=0.5)
    ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylim(0, 3.70); ax.set_ylabel("MAE (Hz)")
    ax.set_title("C  Matched error")
    label_bars(ax, list(b1) + list(b2) + list(b3), fmt="{:.2f}", dy=0.06, fs=5.8)
    # D: per-sequence error heterogeneity
    ax = axes[1, 1]
    jsp = resolve(base, "data/model_j_clean/j_samples.jsonl", "data/model_j_blind/j_samples.jsonl")
    per = json.load(open(per_path))["J"]
    rows = []
    if jsp:
        for s in (json.loads(l) for l in open(jsp, encoding="utf-8")):
            if s["split"] != "test" or s["sample_id"] not in per:
                continue
            dd = per[s["sample_id"]]
            err = np.abs(np.asarray(dd["pred"], float) - np.asarray(dd["exp"], float))
            rows.append((str(s["entry_id"]), float(err.mean()), len(err)))
    rows.sort(key=lambda r: r[1])
    yy = np.arange(len(rows))
    maes = [r[1] for r in rows]
    ax.hlines(yy, 0, maes, color=LGREY, lw=1.2, zorder=1)
    ax.scatter(maes, yy, s=22, color=BLUE, edgecolors="white", linewidths=0.4, zorder=3)
    med = float(np.median(maes))
    ax.axvline(med, color=GREY, ls="--", lw=0.9, zorder=0)
    ax.set_yticks([]); ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_xlim(0, max(maes) * 1.32 + 0.1)
    ax.set_xlabel("Per-sequence MAE (Hz)")
    ax.set_ylabel("21 held-out sequences (sorted)")
    ax.set_title("D  Sequence-level error heterogeneity")
    # highlight shared-cluster BMRB 25389 and extremes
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
    save_fig(fig, outdir, "fig1_j_coupling")


def fig2_relax_homology_cv(base, outdir):
    merged = load_fold_per_sample(base, os.path.join("results", "relax_cv_homology"))
    hom = load_json(base, "results/relax_cv_homology/cv_summary.json", "results/metrics/relax_cv_homology_summary.json")
    hu = load_json(base, "results/homology_uncertainty/metrics.json", "results/metrics/homology_uncertainty_metrics.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.9), constrained_layout=True)
    letters = {"R1": "A", "R2": "B", "NOE": "C", "S2": "D"}
    for ax, t in zip(axes.ravel(), TASKS):
        p, e = concat_task(merged, t)
        m = metrics(p, e)
        ax.scatter(e, p, s=4, alpha=0.18, c=TASK_COLOR[t], edgecolors="none", rasterized=True, zorder=2)
        lo = min(np.percentile(e, 0.5), np.percentile(p, 0.5))
        hi = max(np.percentile(e, 99.5), np.percentile(p, 99.5))
        ax.plot([lo, hi], [lo, hi], "--", color=INK, lw=1.0, alpha=0.8, zorder=3)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Experimental {LABELS[t]}" + (f" [{UNITS[t]}]" if UNITS[t] else ""))
        ax.set_ylabel(f"Predicted {LABELS[t]}" + (f" [{UNITS[t]}]" if UNITS[t] else ""))
        ax.set_title(f"{letters[t]}  {LABELS[t]} (N = {m['N']:,})")
        stats_box(ax, [f"r = {m['r']:.3f}",
                       f"MAE = {m['MAE']:.3g}" + (f" {UNITS[t]}" if UNITS[t] else ""),
                       f"centered r = {hom[t].get('r_centered', float('nan')):.3f}",
                       f"offset ceiling r = {hu['tasks'][t]['oracle']['pearson_r']:.3f}"])
        # residual inset
        res = p - e
        qlo, qhi = np.percentile(res, [1, 99])
        axin = ax.inset_axes([0.63, 0.09, 0.34, 0.22])
        axin.hist(np.clip(res, qlo, qhi), bins=24, color=TASK_COLOR[t], alpha=0.78, edgecolor="white", lw=0.3)
        axin.axvline(0, color=INK, ls="--", lw=0.7)
        axin.set_title("residual", fontsize=6.0, pad=1)
        axin.set_xticks([]); axin.set_yticks([])
        axin.patch.set_alpha(0.93)
        for sp in axin.spines.values():
            sp.set_linewidth(0.5); sp.set_color(LGREY)
    fig.suptitle("≥90%-identity-clustered 5-fold CV (per-residue predictions)", fontsize=9.8, color=INK)
    save_fig(fig, outdir, "fig2_relax_cv_scatter")


def fig3_relax_comparisons(base, outdir):
    exact = load_json(base, "results/relax_cv/cv_summary.json", "results/metrics/relax_cv_summary.json")
    hom = load_json(base, "results/relax_cv_homology/cv_summary.json", "results/metrics/relax_cv_homology_summary.json")
    hu = load_json(base, "results/homology_uncertainty/metrics.json", "results/metrics/homology_uncertainty_metrics.json")
    multi = ["ablation_d512", "relax_d512_seed43", "relax_d512_seed123"]
    single_stats = {}; multi_stats = {}
    for t in TASKS:
        rs = []
        for seed in [42, 43, 123]:
            p = os.path.join(base, "results", "singletask", f"{t}_seed{seed}", "metrics.json")
            if os.path.exists(p):
                rs.append(json.load(open(p))["test"][t]["pearson_r"])
        single_stats[t] = (float(np.mean(rs)), float(np.std(rs)))
        rs = []
        for dn in multi:
            p = os.path.join(base, "results", dn, "metrics.json")
            if os.path.exists(p):
                rs.append(json.load(open(p))["test"][t]["pearson_r"])
        multi_stats[t] = (float(np.mean(rs)), float(np.std(rs)))
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 9.0), constrained_layout=True)
    xx = np.arange(4); w = 0.36
    ax = axes[0, 0]
    b1 = ax.bar(xx - w / 2, [exact[t]["pearson_r"] for t in TASKS], w, label="Exact-sequence CV", color=LGREY, edgecolor="white", lw=0.5)
    b2 = ax.bar(xx + w / 2, [hom[t]["pearson_r"] for t in TASKS], w, label="≥90%-identity-clustered CV", color=BLUE, edgecolor="white", lw=0.5)
    ax.set_xticks(xx); ax.set_xticklabels([LABELS[t] for t in TASKS])
    ax.set_ylabel("Pearson r"); ax.set_ylim(0, 1.0); ax.legend(fontsize=6.4, loc="upper center")
    ax.set_title("A  Sequence-grouped 5-fold CV")
    label_bars(ax, list(b1) + list(b2), fs=6.3, dy=0.012)
    ax = axes[0, 1]
    b1 = ax.bar(xx - w / 2, [exact[t]["r_centered"] for t in TASKS], w, label="Exact-sequence CV", color=LGREY, edgecolor="white", lw=0.5)
    b2 = ax.bar(xx + w / 2, [hom[t]["r_centered"] for t in TASKS], w, label="≥90%-identity-clustered CV", color=BLUE, edgecolor="white", lw=0.5)
    ax.set_xticks(xx); ax.set_xticklabels([LABELS[t] for t in TASKS])
    ax.set_ylabel("Centered Pearson r"); ax.set_ylim(0, 0.88)
    ax.set_title("B  Residue-level (centered) correlation")
    label_bars(ax, list(b1) + list(b2), fs=6.3, dy=0.012)
    ax = axes[1, 0]
    mae_ratio = [hom[t]["MAE"] / exact[t]["MAE"] for t in TASKS]
    bars = ax.bar(xx, mae_ratio, 0.56, color=BLUE, edgecolor="white", lw=0.5)
    ax.axhline(1.0, color=GREY, lw=0.8, ls="--")
    ax.set_xticks(xx); ax.set_xticklabels([LABELS[t] for t in TASKS])
    ax.set_ylim(0.9, max(1.25, max(mae_ratio) + 0.06))
    ax.set_ylabel("MAE ratio (clustered / exact)")
    ax.set_title("C  Error inflation under clustering")
    label_bars(ax, bars, fmt="{:.2f}", fs=6.6, dy=0.008)
    ax = axes[1, 1]
    b1 = ax.bar(xx - w / 2, [single_stats[t][0] for t in TASKS], w, yerr=[single_stats[t][1] for t in TASKS],
                label="Single-task", color=YELLOW, edgecolor="white", lw=0.5, capsize=2)
    b2 = ax.bar(xx + w / 2, [multi_stats[t][0] for t in TASKS], w, yerr=[multi_stats[t][1] for t in TASKS],
                label="Multi-task", color=BLUE, edgecolor="white", lw=0.5, capsize=2)
    ax.set_xticks(xx); ax.set_xticklabels([LABELS[t] for t in TASKS])
    ax.set_ylabel("Pearson r"); ax.set_ylim(0, 1.02); ax.legend(fontsize=6.4, loc="upper right")
    ax.set_title("D  Single-task vs multi-task (3 seeds)")
    label_bars(ax, list(b1) + list(b2), fs=6.0, dy=0.018)
    # E: baselines and ceilings
    ax = axes[2, 0]
    base_r = [hu["tasks"][t]["model"]["pearson_r"] for t in TASKS]
    ens_r = [hu["tasks"][t]["ensemble"]["pearson_r"] for t in TASKS]
    field_r = [hu["tasks"][t]["field_bin_mean"].get("pearson_r", float("nan")) for t in TASKS]
    s2f = load_json(base, "results/homology_uncertainty/s2_field_baseline.json", "results/metrics/s2_field_baseline.json")
    field_r[3] = s2f["field_bin_corrected"]["pearson_r"]
    off_r = [hu["tasks"][t]["oracle"]["pearson_r"] for t in TASKS]
    for i, t in enumerate(TASKS):
        ax.plot([field_r[i], off_r[i]], [i, i], color=LGREY, lw=1.2, zorder=1)
    ax.scatter(field_r, np.arange(4) - 0.12, marker="v", s=26, color=YELLOW, edgecolors="white", lw=0.4, label="Field-bin mean", zorder=4)
    ax.scatter(base_r, np.arange(4) - 0.04, marker="o", s=28, color=BLUE, edgecolors="white", lw=0.4, label="Base model", zorder=5)
    ax.scatter(ens_r, np.arange(4) + 0.04, marker="D", s=24, color=GREEN, edgecolors="white", lw=0.4, label="Cross-model ensemble", zorder=5)
    ax.scatter(off_r, np.arange(4) + 0.12, marker="s", s=24, facecolors="white", edgecolors=GREY, lw=1.0, label="Offset ceiling (oracle)", zorder=5)
    for i in range(4):
        ax.text(off_r[i] + 0.02, i + 0.12, f"{off_r[i]:.2f}", va="center", fontsize=6.3, color=INK)
        ax.text(base_r[i] - 0.02, i - 0.04, f"{base_r[i]:.2f}", va="center", ha="right", fontsize=6.3, color=INK)
    ax.set_yticks(np.arange(4)); ax.set_yticklabels([LABELS[t] for t in TASKS])
    ax.invert_yaxis(); ax.set_xlim(-0.25, 1.05); ax.set_xlabel("Pearson r")
    ax.set_title("E  Matched baselines and offset ceilings")
    ax.grid(axis="x", alpha=0.45); ax.grid(axis="y", visible=False)
    ax.legend(fontsize=5.8, loc="lower right", ncol=1, handletextpad=0.4)
    # F: ensemble gain with cluster bootstrap CI
    ax = axes[2, 1]
    for i, t in enumerate(TASKS):
        cb = hu["tasks"][t]["cluster_bootstrap"]
        d = hu["tasks"][t]["ensemble"]["pearson_r"] - hu["tasks"][t]["model"]["pearson_r"]
        lo, hi = cb["delta_r_ensemble_minus_base_CI95"]
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", ms=5, color=TASK_COLOR[t],
                    ecolor=TASK_COLOR[t], elinewidth=1.4, capsize=2.5, zorder=4)
        ax.text(hi + 0.006, i, f"{d:+.3f} [{lo:.3f}, {hi:.3f}]", va="center", fontsize=6.4, color=INK)
    ax.axvline(0, color=GREY, ls="--", lw=0.9)
    ax.set_yticks(np.arange(4)); ax.set_yticklabels([LABELS[t] for t in TASKS])
    ax.invert_yaxis(); ax.set_xlim(0, 0.205)
    ax.set_xlabel("Δr (ensemble − base)")
    ax.set_title("F  Ensemble gain (cluster bootstrap 95% CI)")
    ax.grid(axis="x", alpha=0.45); ax.grid(axis="y", visible=False)
    save_fig(fig, outdir, "fig3_relax_comparisons")


def fig4_rdc(base, outdir):
    pred = np.load(os.path.join(base, "results", "rdc_tensor", "predictions.npz"))
    p, e = pred["pred_cv"], pred["exp_cv"]
    m = metrics(p, e)
    direct_r, direct_mae = [], []
    for sd in [42, 43, 123]:
        pm_path = os.path.join(base, "results", f"rdc_direct_compact_seed{sd}", "metrics.json")
        if os.path.exists(pm_path):
            mt = json.load(open(pm_path))["test"]["RDC"]
            direct_r.append(mt["pearson_r"]); direct_mae.append(mt["MAE"])
    per_list = load_json(base, "results/rdc_tensor/per_list.json", "results/data_summary/rdc_tensor_per_list.json")
    r_list = np.array([x["cv5"]["r"] for x in per_list if x.get("cv5") and "r" in x["cv5"]], float)
    mae_list = np.array([x["cv5"]["MAE"] for x in per_list if x.get("cv5") and "MAE" in x["cv5"]], float)
    rdcm = load_json(base, "results/rdc_tensor/metrics.json", "results/metrics/rdc_tensor_metrics.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.6), constrained_layout=True)
    ax = axes[0, 0]
    hb = ax.hexbin(e, p, gridsize=46, bins="log", cmap=SEQ_BLUE, mincnt=1, linewidths=0, rasterized=True)
    ax.plot([-45, 45], [-45, 45], "--", color=INK, lw=1.0, alpha=0.85)
    ax.set_xlim(-45, 45); ax.set_ylim(-45, 45)
    ax.set_xlabel("Experimental 1DNH RDC [Hz]")
    ax.set_ylabel("Predicted 1DNH RDC [Hz]")
    ax.set_title("A  Oracle alignment tensor (within-list 5-fold CV)")
    stats_box(ax, [f"r = {m['r']:.3f}", f"MAE = {m['MAE']:.2f} Hz", f"N = {m['N']:,}", "oracle: same-list fit"])
    cb = fig.colorbar(hb, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("count (log)", fontsize=6.8); cb.ax.tick_params(labelsize=6.0)
    ax = axes[0, 1]
    bins = np.linspace(-0.5, 1.0, 31)
    ax.axvspan(-0.5, 0, color=RED, alpha=0.06, lw=0)
    ax.hist(r_list, bins=bins, color=BLUE, edgecolor="white", lw=0.4, alpha=0.86)
    ax.axvline(0, color=RED, lw=0.9, ls="-", alpha=0.9)
    med = float(np.median(r_list))
    ax.axvline(med, color=INK, lw=1.0, ls="--")
    ax.set_xlim(-0.5, 1.0); ax.set_xlabel("Per-list CV Pearson r"); ax.set_ylabel("RDC lists")
    ax.set_title("B  Reconstruction heterogeneity across 103 lists")
    ax.text(0.03, 0.96, f"median = {med:.3f}\nIQR = {np.percentile(r_list,25):.3f}–{np.percentile(r_list,75):.3f}\n"
            f"r < 0: {int((r_list < 0).sum())}/103\nr < 0.5: {int((r_list < 0.5).sum())}/103",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color=INK, linespacing=1.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.86))
    ax = axes[1, 0]
    names = ["Sequence\nonly (3 seeds)", "Field-bin\nmean", "Per-list\noffset ceiling", "Oracle tensor\n(fit)", "Oracle tensor\n(5-fold CV)"]
    rvals = [float(np.mean(direct_r)), -0.088, 0.367, rdcm["in_sample"]["r"], rdcm["cv5"]["r"]]
    rerr = [float(np.std(direct_r, ddof=1)), 0, 0, 0, 0]
    colors = [RED, YELLOW, GREY, AQUA, BLUE]
    yy = np.arange(len(names))
    bars = ax.barh(yy, rvals, height=0.58, color=colors, edgecolor="white", lw=0.5, xerr=rerr,
                   error_kw=dict(ecolor=INK, elinewidth=0.8, capsize=2))
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=6.8)
    ax.invert_yaxis(); ax.set_xlim(-0.18, 1.08); ax.set_xlabel("Pearson r")
    ax.set_title("C  Sequence-only fails; oracle tensor reconstructs")
    for i, v in enumerate(rvals):
        txt = f"{v:.3f}" + (" ± " + f"{rerr[0]:.3f}" if i == 0 else "")
        if v < 0:
            ax.text(0.025, i, txt, va="center", ha="left", fontsize=6.5, color=INK)
        else:
            ax.text(v + 0.03, i, txt, va="center", ha="left", fontsize=6.5, color=INK)
    ax.scatter(direct_r, np.zeros(3), s=14, color=INK, zorder=8, edgecolors="white", linewidths=0.4)
    ax.grid(axis="x", alpha=0.45); ax.grid(axis="y", visible=False)
    ax = axes[1, 1]
    ax.hist(mae_list, bins=np.linspace(0, 10.5, 27), color=AQUA, edgecolor="white", lw=0.4, alpha=0.88)
    mmed = float(np.median(mae_list)); mp90 = float(np.percentile(mae_list, 90))
    ax.axvline(mmed, color=INK, lw=1.0, ls="--")
    ax.axvline(mp90, color=GREY, lw=0.9, ls=":")
    ax.set_xlim(0, 10.5); ax.set_xlabel("Per-list CV MAE (Hz)"); ax.set_ylabel("RDC lists")
    ax.set_title("D  Per-list reconstruction error")
    ax.text(0.97, 0.96, f"median = {mmed:.2f} Hz\n90th pct = {mp90:.2f} Hz\nmax = {mae_list.max():.2f} Hz",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.6, color=INK, linespacing=1.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.86))
    save_fig(fig, outdir, "fig4_rdc_summary")


def fig5_improvements_temporal(base, outdir):
    xm = load_json(base, "results/relax_crossmodel_ensemble_summary.json", "results/metrics/relax_crossmodel_ensemble_summary.json")
    cm = load_json(base, "results/relax_temporal/crossmodel_ensemble_eval.json", "results/metrics/relax_temporal_crossmodel_ensemble_eval.json")
    se = load_json(base, "results/relax_temporal/strict_eval.json", "results/metrics/relax_temporal_strict_eval.json")
    t24 = load_json(base, "results/relax_temporal2024/metrics.json", "results/metrics/relax_temporal2024_metrics.json")
    s24 = load_json(base, "results/relax_temporal2024/strict_eval.json", "results/metrics/relax_temporal2024_strict_eval.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.6), constrained_layout=True)
    # A: all models dot plot
    ax = axes[0, 0]
    models = [("3B", "3B", BLUE, "o"), ("650M", "650M", AQUA, "s"), ("150M", "150M", YELLOW, "^"), ("Ensemble", "crossmodel_ensemble", GREEN, "D")]
    xx = np.arange(4)
    offs = [-0.24, -0.08, 0.08, 0.24]
    for (lab, key, col, mk), off in zip(models, offs):
        vals = [xm["homology_cv"][t][key]["pearson_r"] for t in TASKS]
        ax.scatter(xx + off, vals, s=30 if lab == "Ensemble" else 22, marker=mk, color=col,
                   edgecolors="white", linewidths=0.4, zorder=4, label=lab)
        if lab == "Ensemble":
            for x, y in zip(xx + off, vals):
                ax.text(x, y + 0.025, f"{y:.3f}", ha="center", fontsize=6.2, color=INK)
    ax.set_xticks(xx); ax.set_xticklabels([LABELS[t] for t in TASKS])
    ax.set_ylim(0.35, 0.85); ax.set_ylabel("Pearson r")
    ax.set_title("A  Model comparison (≥90%-identity CV)")
    ax.legend(fontsize=6.4, ncol=2, loc="upper left", handletextpad=0.3, columnspacing=0.8)
    # B: 2022 temporal holdout
    ax = axes[0, 1]
    va = [cm["all"][t]["xmodel_ensemble"]["pearson_r"] for t in TASKS]
    vs = [cm["strict"][t]["xmodel_ensemble"]["pearson_r"] for t in TASKS]
    ca = [cm["all"][t]["xmodel_ensemble"]["r_centered"] for t in TASKS]
    cs = [cm["strict"][t]["xmodel_ensemble"]["r_centered"] for t in TASKS]
    w = 0.36
    b1 = ax.bar(xx - w / 2, va, w, label="All recent entries", color=BLUE, edgecolor="white", lw=0.5)
    b2 = ax.bar(xx + w / 2, vs, w, label="Cluster-disjoint subset", color=AQUA, edgecolor="white", lw=0.5)
    ax.scatter(xx - w / 2, ca, marker="D", s=20, facecolors="white", edgecolors=INK, linewidths=0.7, zorder=7, label="Centered r")
    ax.scatter(xx + w / 2, cs, marker="D", s=20, facecolors="white", edgecolors=INK, linewidths=0.7, zorder=7)
    xt = []
    for t in TASKS:
        na = cm["all"][t]["xmodel_ensemble"].get("n_samples", 0)
        ns = cm["strict"][t]["xmodel_ensemble"].get("n_samples", 0)
        xt.append(f"{LABELS[t]}\n{na}/{ns}")
    ax.set_xticks(xx); ax.set_xticklabels(xt, fontsize=7.0)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Pearson r")
    ax.set_title("B  Temporal external holdout (released ≥2022)")
    ax.legend(fontsize=6.0, loc="upper left")
    label_bars(ax, list(b1) + list(b2), fmt="{:.3f}", fs=5.9, dy=0.045)
    # C: 2024 sensitivity
    ax = axes[1, 0]
    va24 = [t24["test"][t]["pearson_r"] for t in TASKS]
    vs24 = [s24["tasks"][t]["model_strict"]["pearson_r"] for t in TASKS]
    b1 = ax.bar(xx - w / 2, va24, w, label="All recent entries", color=BLUE, edgecolor="white", lw=0.5)
    b2 = ax.bar(xx + w / 2, vs24, w, label="Cluster-disjoint subset", color=AQUA, edgecolor="white", lw=0.5)
    xt24 = []
    for t in TASKS:
        na = t24["test"][t].get("n_samples", 0)
        ns = s24["tasks"][t].get("n_strict_samples", 0)
        xt24.append(f"{LABELS[t]}\n{na}/{ns}")
    ax.set_xticks(xx); ax.set_xticklabels(xt24, fontsize=7.0)
    ax.set_ylim(0, 1.0); ax.set_ylabel("Pearson r")
    ax.set_title("C  Stricter 2024 holdout (base ESM2-3B)")
    ax.legend(fontsize=6.0, loc="upper left")
    label_bars(ax, list(b1) + list(b2), fmt="{:.3f}", fs=5.9, dy=0.015)
    # D: MAE ratio vs global mean, 2022 cluster-disjoint
    ax = axes[1, 1]
    ratios = []
    for t in TASKS:
        mae_model = cm["strict"][t]["xmodel_ensemble"]["MAE"]
        mae_base = se["tasks"][t]["global_mean_mae"]
        ratios.append(mae_model / mae_base)
    yy = np.arange(4)
    bars = ax.barh(yy, ratios, height=0.58, color=[TASK_COLOR[t] for t in TASKS], edgecolor="white", lw=0.5)
    ax.axvline(1.0, color=GREY, ls="--", lw=0.9)
    ax.set_yticks(yy); ax.set_yticklabels([LABELS[t] for t in TASKS])
    ax.invert_yaxis(); ax.set_xlim(0, 1.12)
    ax.set_xlabel("MAE / global-mean MAE (lower is better)")
    ax.set_title("D  Error relative to global mean (2022 holdout)")
    for i, r in enumerate(ratios):
        ax.text(r + 0.012, i, f"{r:.2f}", va="center", fontsize=6.6, color=INK)
    ax.grid(axis="x", alpha=0.45); ax.grid(axis="y", visible=False)
    ax.text(0.98, 0.04, "cross-model ensemble", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=6.4, color=INK, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85))
    save_fig(fig, outdir, "fig5_improvements_temporal")


def fig6_interpretability(base, outdir):
    att = load_json(base, "results/relax_interpretability/attention_stats.json", "results/metrics/relax_interpret_interp_attention_stats.json")
    pert = load_json(base, "results/relax_interpretability/perturbation.json", "results/metrics/relax_interp_perturbation.json")
    dis = load_json(base, "results/relax_interpretability/disorder.json", "results/metrics/relax_interp_disorder.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.4), constrained_layout=True)
    layer_colors = [LGREY, GREY, BLUE]
    ax = axes[0, 0]
    for li in range(3):
        y = att[f"layer{li+1}"]["decay_mean_by_distance"]
        ratio = att[f"layer{li+1}"]["neighbor_self_ratio_mean"]
        ax.plot(range(len(y)), y, "-o", ms=3.2, color=layer_colors[li],
                label=f"Layer {li+1} (N/S {ratio:.3f})")
    ax.set_xlabel("Residue distance $|i-j|$"); ax.set_ylabel("Mean attention weight")
    ax.set_title("A  Attention vs. distance")
    ax.legend(fontsize=6.2, loc="upper left", ncol=1, handletextpad=0.35)
    ax = axes[0, 1]
    ent_means = [att[f"layer{li+1}"]["mean_entropy"] for li in range(3)]
    ent_std = [att[f"layer{li+1}"]["std_entropy"] for li in range(3)]
    ratios = [att[f"layer{li+1}"]["neighbor_self_ratio_mean"] for li in range(3)]
    bars = ax.bar(np.arange(3), ent_means, yerr=ent_std, color=layer_colors, width=0.55, capsize=3, edgecolor="white", lw=0.5)
    ax.set_xticks(np.arange(3)); ax.set_xticklabels([f"Layer {i+1}\nN/S {ratios[i]:.3f}" for i in range(3)], fontsize=7.0)
    ax.set_ylabel("Mean attention entropy (nats)"); ax.set_ylim(0, 6.1)
    ax.set_title("B  Attention entropy and neighbor/self ratio")
    for b, mean_v, sd_v in zip(bars, ent_means, ent_std):
        ax.text(b.get_x() + b.get_width() / 2, mean_v + sd_v + 0.13, f"{mean_v:.2f}",
                ha="center", va="bottom", fontsize=6.6, color=INK)
    ax = axes[1, 0]
    bins = pert["bin_names"]
    for t in TASKS:
        ys = [pert["normalized_by_d0"][t][bn] for bn in bins]
        ax.plot(bins, ys, "-o", ms=3.8, color=TASK_COLOR[t], label=LABELS[t])
    ax.set_yscale("log"); ax.set_xlim(-0.2, len(bins) - 0.8)
    ax.set_xlabel("Distance $|i-j|$ of masked residue")
    ax.set_ylabel("Relative $|\\Delta$ prediction$|$ (norm. to $d$=0)")
    ax.set_title("C  Perturbation sensitivity vs distance")
    ax.legend(fontsize=6.4, loc="lower left", ncol=2)
    ax.text(0.99, 0.96, ">10 residues: R1/R2 0.34, hetNOE 0.28, S² 0.20", transform=ax.transAxes,
            ha="right", va="top", fontsize=6.1, color=INK)
    ax = axes[1, 1]
    for t in TASKS:
        qs = dis[t]["quartiles"]
        exp = np.array([q["mean_exp"] for q in qs], float)
        pred = np.array([q["mean_pred"] for q in qs], float)
        exp = exp / exp[0]; pred = pred / pred[0]
        ax.plot(range(4), exp, "-o", ms=3.6, color=TASK_COLOR[t], label=LABELS[t])
        ax.plot(range(4), pred, "--s", ms=3.4, color=TASK_COLOR[t], alpha=0.72)
    ax.axhline(1.0, color=GREY, ls=":", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
    ax.set_xlabel("Windowed disorder-promoting composition quartile")
    ax.set_ylabel("Mean value relative to Q1"); ax.set_ylim(0.60, 1.17)
    ax.set_title("D  Dynamics across disorder quartiles (all tasks)")
    ax.legend(fontsize=6.0, loc="upper right", ncol=2, handletextpad=0.3, columnspacing=0.7)
    ax.text(0.02, 0.04, "solid = exp.; dashed = pred.\nscore–exp. r: R1 +0.09, R2 −0.20,\nhetNOE −0.35, S² −0.21",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.0, color=INK, linespacing=1.2,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.85))
    save_fig(fig, outdir, "fig6_interpretability")


def figS1_consistency(base, outdir):
    s = load_json(base, "results/relax_consistency/summary.json", "results/metrics/relax_consistency_summary.json")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 6.3), constrained_layout=True)
    idx = {t: i for i, t in enumerate(TASKS)}
    mats = []
    for key in ["exp_corr", "pred_corr"]:
        M = np.eye(4)
        for a in range(4):
            for b in range(a + 1, 4):
                va = s[key].get(f"{TASKS[a]}-{TASKS[b]}")
                if va is not None:
                    M[a, b] = M[b, a] = va
        mats.append(M)
    titles = ["A  Experimental correlation structure", "B  Model-predicted correlation structure"]
    for ax, M, title in zip(axes[0, :], mats, titles):
        im = ax.imshow(M, cmap=DIVERGING, vmin=-1, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7.0,
                        color="white" if abs(M[i, j]) > 0.72 else INK)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels([LABELS[t] for t in TASKS]); ax.set_yticklabels([LABELS[t] for t in TASKS])
        ax.set_title(title, fontsize=8.8)
        ax.tick_params(length=0)
        ax.grid(False)
    cbar = fig.colorbar(im, ax=axes[0, :], orientation="horizontal", fraction=0.045, pad=0.03, aspect=40)
    cbar.set_label("Pearson r", fontsize=7.0); cbar.ax.tick_params(labelsize=6.4)
    # C/D: S2 prediction from exp/pred relaxation vs direct
    names = ["Relax→S²\n(exp.)", "Relax→S²\n(pred.)", "Direct S²"]
    rvals = [s["ridge_exp_relax_to_S2"]["pearson_r"], s["ridge_pred_relax_to_S2"]["pearson_r"],
             s["direct_pred_S2_on_aligned_test"]["pearson_r"]]
    mvals = [s["ridge_exp_relax_to_S2"]["MAE"], s["ridge_pred_relax_to_S2"]["MAE"],
             s["direct_pred_S2_on_aligned_test"]["MAE"]]
    cols = [GREY, BLUE, GREEN]
    xx = np.arange(3)
    ax = axes[1, 0]
    b = ax.bar(xx, rvals, 0.56, color=cols, edgecolor="white", lw=0.5)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=7.0)
    ax.set_ylim(0, 0.85); ax.set_ylabel("Pearson r")
    ax.set_title("C  Predicting S² from relaxation inputs")
    label_bars(ax, b, fmt="{:.3f}", fs=6.8, dy=0.015)
    ax = axes[1, 1]
    b = ax.bar(xx, mvals, 0.56, color=cols, edgecolor="white", lw=0.5)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=7.0)
    ax.set_ylim(0, 0.10); ax.set_ylabel("MAE (S²)")
    ax.set_title("D  S² prediction error")
    label_bars(ax, b, fmt="{:.3f}", fs=6.8, dy=0.002)
    fig.suptitle(f"Physical consistency on aligned residues (N = {s['n_rows']:,}; {s['n_entries']} entries; test N = {s['n_test_rows']:,})",
                 fontsize=9.5, color=INK)
    save_fig(fig, outdir, "figS1_consistency_corr")


def _rbox(ax, x, y, w, h, fc, ec=LGREY, lw=0.8, rad=0.16, z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.01,rounding_size={rad}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def _protein_icon(ax, cx=5.0, cy=5.0, s=1.0, z=2, alpha=1.0):
    t = np.linspace(0, 1, 120)
    # helix 1
    x = cx + s * (-2.25 + 1.90 * t)
    y = cy + s * (1.55 + 0.30 * np.sin(2 * np.pi * 3.2 * t))
    ax.plot(x, y, color=BLUE, lw=max(2.0, 4.8 * s), solid_capstyle="round", alpha=0.62 * alpha, zorder=z)
    # helix 2
    x = cx + s * (-2.10 + 1.85 * t)
    y = cy + s * (-1.15 + 0.30 * np.sin(2 * np.pi * 3.2 * t + 0.5))
    ax.plot(x, y, color=BLUE, lw=max(2.0, 4.8 * s), solid_capstyle="round", alpha=0.62 * alpha, zorder=z)
    # beta strands
    strands = [(0.35, 1.92, 2.35, 1.52), (0.35, 0.82, 2.45, 0.42), (0.35, -0.28, 2.15, -0.68)]
    for x0, y0, x1, y1 in strands:
        arr = FancyArrowPatch((cx + s * x0, cy + s * y0), (cx + s * x1, cy + s * y1),
                              arrowstyle="-|>", mutation_scale=8 + 8 * s, lw=max(1.6, 3.0 * s),
                              color=AQUA, alpha=0.66 * alpha, zorder=z)
        ax.add_patch(arr)
    # loops connecting elements
    loops = [
        ([(-2.25, 1.55), (-1.6, 2.25), (-0.6, 2.15), (0.35, 1.92)],),
        ([(2.35, 1.52), (3.10, 1.25), (3.10, 0.55), (0.35, 0.82)],),
        ([(2.45, 0.42), (3.25, 0.10), (3.20, -0.65), (0.35, -0.28)],),
        ([(2.15, -0.68), (1.30, -1.15), (0.15, -1.05), (-0.25, -1.15)],),
    ]
    for (verts,) in loops:
        v = [(cx + s * a, cy + s * b) for a, b in verts]
        path = MplPath(v, [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
        ax.add_patch(PathPatch(path, facecolor="none", edgecolor=GREY, lw=max(1.0, 1.55 * s),
                               alpha=0.9 * alpha, zorder=z - 1, capstyle="round"))


def _atom(ax, xy, label, fc, tc="white", r=0.27, fs=6.5, z=5, ec=None):
    ax.add_patch(Circle(xy, r, facecolor=fc, edgecolor=ec or fc, lw=0.7, zorder=z))
    ax.text(xy[0], xy[1], label, ha="center", va="center", color=tc, fontsize=fs, fontweight="bold", zorder=z + 1)


def _bond(ax, p, q, color=GREY, lw=1.8, z=2):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, solid_capstyle="round", zorder=z)


def scheme1_overview(base, outdir):
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 5.6), constrained_layout=True)
    for ax in axes.ravel():
        ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 10)

    # ---------------- A: protein structure ----------------
    ax = axes[0, 0]
    ax.set_title("A  Protein fold and NMR readouts", loc="left", fontsize=9.8, pad=3)
    _protein_icon(ax, 5.0, 5.55, s=1.12)
    ax.text(2.7, 8.2, "α-helix", fontsize=6.7, color=GREY, ha="center")
    ax.text(7.55, 7.75, "β-sheet", fontsize=6.7, color=GREY, ha="center")
    hx, hy = 5.0 + 1.12 * 2.72, 5.55 + 1.12 * 1.00
    ax.add_patch(Circle((hx, hy), 0.22, facecolor=ORANGE, edgecolor="white", lw=0.9, zorder=8))
    ax.annotate("backbone amide\n¹⁵N–H site", xy=(hx, hy), xytext=(7.65, 4.15),
                fontsize=6.6, color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8, shrinkA=1, shrinkB=3))
    ax.text(0.35, 2.15, "NMR readouts reported in this work:", fontsize=6.7, color=INK, fontweight="bold")
    obs = [("³J", VIOLET, 0.42), ("R1", BLUE, 1.28), ("R2", AQUA, 2.02),
           ("hetNOE", YELLOW, 3.12), ("S²", GREEN, 4.95), ("RDC", ORANGE, 5.92)]
    for name, col, x0 in obs:
        ax.add_patch(Circle((x0, 1.35), 0.10, facecolor=col, edgecolor="none", zorder=5))
        ax.text(x0 + 0.18, 1.35, name, fontsize=6.6, color=INK, va="center")

    # ---------------- B: amide site and parameters ----------------
    ax = axes[0, 1]
    ax.set_title("B  Amide site: ³J and ¹⁵N relaxation", loc="left", fontsize=9.8, pad=3)
    Cprev = (0.85, 5.05); N = (2.25, 5.85); H = (2.58, 7.45); CA = (3.72, 5.05)
    C = (4.92, 5.95); O = (5.78, 7.05); HA = (4.18, 3.50); R = (2.95, 2.72)
    _bond(ax, Cprev, N); _bond(ax, N, CA); _bond(ax, CA, C); _bond(ax, C, O)
    _bond(ax, N, H); _bond(ax, CA, HA); _bond(ax, CA, R)
    # carbonyl double bond hint
    ax.plot([C[0] + 0.02, O[0] + 0.02], [C[1] + 0.17, O[1] + 0.17], color=GREY, lw=1.1, zorder=2)
    _atom(ax, Cprev, "C′", GREY, r=0.25, fs=6.0)
    _atom(ax, N, "¹⁵N", BLUE, r=0.34, fs=6.7)
    _atom(ax, H, "H", "white", tc=INK, r=0.24, fs=6.5, ec=INK)
    _atom(ax, CA, "Cα", INK, r=0.27, fs=6.1)
    _atom(ax, C, "C′", GREY, r=0.25, fs=6.0)
    _atom(ax, O, "O", RED, r=0.24, fs=6.2)
    _atom(ax, HA, "Hα", YELLOW, tc=INK, r=0.26, fs=6.2)
    _atom(ax, R, "R", LGREY, tc=INK, r=0.26, fs=6.6)
    ax.text(3.12, 5.33, "φ", fontsize=8.2, color=INK, fontweight="bold")
    # J coupling arc between H and H-alpha
    jarc = FancyArrowPatch(H, HA, connectionstyle="arc3,rad=-0.34", arrowstyle="<->",
                           mutation_scale=7, lw=1.25, color=VIOLET, zorder=7)
    ax.add_patch(jarc)
    ax.text(0.30, 8.85, "³J(HN,Hα)", fontsize=7.2, color=VIOLET, fontweight="bold")
    ax.plot([0.30, 1.72], [8.66, 8.66], color=VIOLET, lw=1.5)
    # S2 cone around N-H
    v = np.array(H) - np.array(N); un = v / np.linalg.norm(v)
    th = np.arctan2(un[1], un[0]); half = np.radians(22); L = 2.15
    p1 = np.array(N) + L * np.array([np.cos(th - half), np.sin(th - half)])
    p2 = np.array(N) + L * np.array([np.cos(th + half), np.sin(th + half)])
    ax.add_patch(Polygon([N, p1, p2], closed=True, facecolor=GREEN, alpha=0.13, edgecolor="none", zorder=1))
    ax.plot([N[0], p1[0]], [N[1], p1[1]], color=GREEN, lw=0.8, ls="--", zorder=3)
    ax.plot([N[0], p2[0]], [N[1], p2[1]], color=GREEN, lw=0.8, ls="--", zorder=3)
    # right-hand readout pills
    ax.text(6.55, 9.15, "NMR parameters", fontsize=6.8, color=INK, fontweight="bold")
    pills = [
        ("R1  ¹⁵N longitudinal", BLUE, "#E8F1FC"),
        ("R2  transverse", AQUA, "#E6F7F1"),
        ("hetNOE  ¹H↔¹⁵N", YELLOW, "#FFF6DD"),
        ("S²  ps–ns N–H wobble", GREEN, "#E6F2E6"),
    ]
    for i, (txt, col, light) in enumerate(pills):
        yy = 8.32 - i * 1.08
        _rbox(ax, 6.45, yy - 0.40, 3.30, 0.80, light, ec=col, lw=0.6, rad=0.14, z=3)
        ax.add_patch(Circle((6.68, yy), 0.10, facecolor=col, edgecolor="none", zorder=5))
        ax.text(6.86, yy, txt, fontsize=6.8, color=INK, va="center", zorder=5)
    ax.text(0.35, 1.35, "J: φ-dependent scalar coupling   •   ¹⁵N relaxation: ps–ns dynamics", fontsize=6.2, color=GREY)

    # ---------------- C: RDC / alignment ----------------
    ax = axes[1, 0]
    ax.set_title("C  RDC and alignment tensor", loc="left", fontsize=9.8, pad=3)
    _rbox(ax, 0.55, 2.45, 8.90, 5.30, "#EEF5FE", ec=BLUE, lw=0.8, rad=0.75, z=1)
    ax.text(5.0, 7.30, "weak alignment medium", fontsize=6.8, color=BLUE, ha="center", va="center", fontweight="bold")
    # aligned-medium rods
    for xr in np.linspace(1.1, 8.9, 13):
        ax.plot([xr, xr], [2.75, 3.25], color=BLUE, lw=1.2, alpha=0.18, zorder=1)
        ax.plot([xr, xr], [7.08, 7.55], color=BLUE, lw=1.2, alpha=0.18, zorder=1)
    _protein_icon(ax, 4.55, 4.85, s=0.55, z=3, alpha=0.92)
    # B0
    ax.annotate("", xy=(9.02, 8.35), xytext=(9.02, 1.55),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    ax.text(9.20, 8.38, "$B_0$", fontsize=7.5, color=INK, va="center")
    # N-H vector and angle
    p0 = np.array([5.35, 5.25]); p1 = np.array([6.45, 6.95])
    ax.plot([p0[0], p0[0]], [p0[1], p1[1] + 0.05], color=GREY, lw=0.8, ls="--", zorder=4)
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5), zorder=5)
    ax.text(6.52, 6.95, "N–H", fontsize=6.8, color=INK, va="center")
    ax.add_patch(Arc(p0, 1.55, 1.55, theta1=67, theta2=90, color=INK, lw=0.8, zorder=4))
    ax.text(5.72, 6.30, "θ", fontsize=8.0, color=INK, fontweight="bold")
    # tensor triad
    ox, oy = 1.35, 4.15
    for dx, dy in [(0.75, 0), (0, 0.72), (0.42, 0.45)]:
        ax.annotate("", xy=(ox + dx, oy + dy), xytext=(ox, oy),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0), zorder=5)
    ax.text(ox + 0.80, oy - 0.05, "$A_{xx}$", fontsize=6.2, color=GREY, ha="left", va="center")
    ax.text(ox, oy + 0.78, "$A_{yy}$", fontsize=6.2, color=GREY, ha="center", va="bottom")
    ax.text(ox + 0.50, oy + 0.50, "$A_{zz}$", fontsize=6.2, color=GREY, ha="left", va="bottom")
    ax.text(1.20, 3.35, "alignment tensor A\n(5 independent parameters)", fontsize=6.1, color=GREY, va="top")
    ax.text(4.95, 1.72, "$D_{HN} = S\\,D_{max}\\,(3\\cos^2\\theta - 1)$", fontsize=8.0, color=INK, ha="center")
    ax.text(4.95, 1.05, "orientation- and medium-dependent; not encoded by sequence alone", fontsize=6.5, color=GREY, ha="center")

    # ---------------- D: workflow ----------------
    ax = axes[1, 1]
    ax.set_title("D  Sequence-to-NMR framework", loc="left", fontsize=9.8, pad=3)
    _rbox(ax, 0.15, 7.70, 1.35, 1.55, "#F7F7F5", ec=LGREY, rad=0.16)
    ax.text(0.825, 8.78, "Sequence", fontsize=6.4, fontweight="bold", ha="center", color=INK)
    ax.text(0.825, 8.18, "MKT…Y", fontsize=6.2, ha="center", color=GREY)
    _rbox(ax, 2.00, 7.70, 1.55, 1.55, "#E8F1FC", ec=BLUE, rad=0.16)
    ax.text(2.775, 8.78, "ESM2-3B", fontsize=6.4, fontweight="bold", ha="center", color=INK)
    ax.text(2.775, 8.18, "frozen", fontsize=5.8, ha="center", va="center", color=GREY)
    _rbox(ax, 4.05, 7.70, 5.70, 1.55, "#E6F7F1", ec=AQUA, rad=0.16)
    ax.text(6.90, 8.78, "Compact head (8.2 M)", fontsize=6.8, fontweight="bold", ha="center", color=INK)
    ax.text(6.90, 8.18, "field / temp. conditioning  •  task heads", fontsize=6.0, ha="center", va="center", color=GREY)
    for xa, xb in [(1.52, 1.98), (3.57, 4.03)]:
        ax.add_patch(FancyArrowPatch((xa, 8.47), (xb, 8.47), arrowstyle="-|>", mutation_scale=7, lw=1.0, color=GREY))
    # bus from head to outputs
    ax.plot([4.05, 3.86, 3.86], [8.02, 8.02, 2.38], color=GREY, lw=1.0, zorder=1)
    outs = [
        (5.90, 1.45, "³J(HN,Hα)", ["held-out: r = 0.671; MAE = 1.31 Hz"], VIOLET),
        (3.82, 1.45, "R1  ·  R2  ·  hetNOE  ·  S²", ["cluster CV r: R1 0.64 · R2 0.47", "hetNOE 0.70 · S² 0.42"], BLUE),
        (1.74, 1.45, "RDC (1DNH)", ["sequence-only r ≈ 0.006", "requires alignment tensor"], ORANGE),
    ]
    for y0, h, title, subs, col in outs:
        _rbox(ax, 4.20, y0, 5.55, h, "white", ec=col, lw=0.8, rad=0.14, z=2)
        ax.text(4.42, y0 + h - 0.42, title, fontsize=6.6, fontweight="bold", color=INK, va="center")
        if len(subs) == 1:
            ax.text(4.42, y0 + 0.42, subs[0], fontsize=5.75, color=GREY, va="center")
        else:
            ax.text(4.42, y0 + 0.64, subs[0], fontsize=5.65, color=GREY, va="center")
            ax.text(4.42, y0 + 0.25, subs[1], fontsize=5.65, color=GREY, va="center")
        ax.add_patch(FancyArrowPatch((3.86, y0 + h / 2), (4.18, y0 + h / 2), arrowstyle="-|>",
                                     mutation_scale=6, lw=0.9, color=GREY))
    ax.text(0.30, 0.72, "BMRB: 287 J entries; 651 relaxation/RDC entries; grouped and ≥90%-identity-clustered validation",
            fontsize=5.8, color=GREY, va="center")
    save_fig(fig, outdir, "scheme1_protein_nmr_overview")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("BMRB_BASE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
    args = ap.parse_args()
    outdir = os.path.join(args.base, "results", "submission_figures")
    os.makedirs(outdir, exist_ok=True)
    scheme1_overview(args.base, outdir)
    fig1_j(args.base, outdir)
    fig2_relax_homology_cv(args.base, outdir)
    fig3_relax_comparisons(args.base, outdir)
    fig4_rdc(args.base, outdir)
    fig5_improvements_temporal(args.base, outdir)
    fig6_interpretability(args.base, outdir)
    figS1_consistency(args.base, outdir)
    print("saved to", outdir, sorted(os.listdir(outdir)))


if __name__ == "__main__":
    main()
