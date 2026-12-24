"""Scheme 1 with PyMOL-rendered ubiquitin (PDB 1UBQ).

Panels A and C use actual PyMOL ray-traced images of 1UBQ.  Panels B and D are
vector schematics drawn with matplotlib.  Run with the Anaconda base Python
(matplotlib + Pillow available).
"""
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Arc, Polygon

BASE = Path(os.environ.get("BMRB_BASE", Path(__file__).resolve().parents[2]))
PYMOL_DIR = Path(os.environ.get("BMRB_PYMOL_DIR", BASE / "data" / "pymol"))
OUT_DIR = Path(os.environ.get("BMRB_FIG_OUT", BASE / "results" / "submission_figures_afg"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT = OUT_DIR / "scheme1_protein_nmr_overview_pymol"

BLUE, AQUA, YELLOW, GREEN = "#0072b2", "#1b9e77", "#e69f00", "#117733"
VIOLET, RED, MAGENTA, ORANGE = "#6a51a3", "#d62728", "#cc79a7", "#d55e00"
INK, GREY, LGREY = "#1a1a1a", "#7f7f7f", "#c7c7c7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 9,
})


def rbox(ax, x, y, w, h, fc, ec, lw=0.85, rad=0.15, z=1):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rad}",
                       linewidth=lw, facecolor=fc, edgecolor=ec, zorder=z)
    ax.add_patch(p)
    return p


def atom(ax, xy, label, fc, tc="white", r=0.27, fs=6.5, z=5, ec=None):
    ax.add_patch(Circle(xy, r, facecolor=fc, edgecolor=ec or fc, lw=0.7, zorder=z))
    ax.text(xy[0], xy[1], label, ha="center", va="center", color=tc,
            fontsize=fs, fontweight="bold", zorder=z + 1)


def bond(ax, p, q, color=GREY, lw=1.8, z=2):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw,
            solid_capstyle="round", zorder=z)


def image_extent(ax, img, x0, y0, width):
    """Return extent that preserves the pixel aspect in the physical axes."""
    fig = ax.figure
    pos = ax.get_position()
    w_in = pos.width * fig.get_figwidth()
    h_in = pos.height * fig.get_figheight()
    r_phys = w_in / h_in
    img_aspect = img.shape[1] / img.shape[0]
    dy = width * r_phys / img_aspect
    return x0, y0, x0 + width, y0 + dy


def main():
    fig = plt.figure(figsize=(7.6, 6.1), facecolor="white")
    # Manual panel positions: top row A/B, bottom row C/D
    axA = fig.add_axes([0.035, 0.515, 0.445, 0.455])
    axB = fig.add_axes([0.515, 0.515, 0.455, 0.455])
    axC = fig.add_axes([0.035, 0.065, 0.445, 0.425])
    axD = fig.add_axes([0.515, 0.065, 0.460, 0.425])
    for ax in (axA, axB, axC, axD):
        ax.set_axis_off()
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)

    # ================= A: 1UBQ fold and NMR readouts =================
    ax = axA
    ax.set_title("A  Protein fold and NMR readouts", loc="left", fontsize=10.0,
                 fontweight="semibold", pad=4)
    imgA = plt.imread(PYMOL_DIR / "ubi_panelA_raw_crop.png")
    x0, y0, x1, y1 = image_extent(ax, imgA, 0.55, 2.35, 8.95)
    ax.imshow(imgA, extent=[x0, x1, y0, y1], origin="upper", aspect="auto",
              interpolation="lanczos", zorder=2)
    dx, dy = x1 - x0, y1 - y0
    # highlighted orange sphere: normalized (0.2785, 0.6602 from top)
    sx = x0 + 0.2785 * dx
    sy = y0 + (1 - 0.6602) * dy

    ax.text(0.35, 9.28, "Ubiquitin (PDB 1UBQ)", fontsize=6.7, color=GREY,
            style="italic", va="top", zorder=6)
    # fold annotations
    ax.annotate("α-helix", xy=(x0 + 0.50 * dx, y0 + 0.12 * dy), xytext=(6.65, 3.45),
                fontsize=6.7, color=GREY, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8, shrinkB=2), zorder=6)
    ax.annotate("β-sheet", xy=(x0 + 0.66 * dx, y0 + 0.64 * dy), xytext=(8.25, 8.45),
                fontsize=6.7, color=GREY, ha="center", va="center",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8, shrinkB=2), zorder=6)
    # Site is identified by the orange sphere; the key is given below the fold.
    ax.text(0.35, 2.02, "NMR readouts reported in this work:", fontsize=6.9,
            color=INK, fontweight="bold", va="center")
    obs = [("³J", VIOLET, 0.42), ("R1", BLUE, 1.22), ("R2", AQUA, 1.92),
           ("hetNOE", YELLOW, 2.98), ("S²", GREEN, 4.78), ("RDC", ORANGE, 5.72)]
    for name, col, xpos in obs:
        ax.add_patch(Circle((xpos, 1.30), 0.095, facecolor=col, edgecolor="none", zorder=5))
        ax.text(xpos + 0.17, 1.30, name, fontsize=6.8, color=INK, va="center")
    ax.add_patch(Circle((0.43, 0.72), 0.095, facecolor=ORANGE, edgecolor="none", zorder=5))
    ax.text(0.61, 0.72, "orange sphere: backbone amide ¹⁵N–H site (Ile23)",
            fontsize=6.3, color=GREY, va="center")

    # ================= B: amide site and parameters =================
    ax = axB
    ax.set_title("B  Amide site: ³J and ¹⁵N relaxation", loc="left", fontsize=10.0,
                 fontweight="semibold", pad=4)
    Cprev = (0.75, 4.95); N = (2.20, 5.82); H = (2.55, 7.48); CA = (3.73, 5.00)
    C = (4.95, 5.92); O = (5.82, 7.02); HA = (4.22, 3.43); R = (2.95, 2.64)
    bond(ax, Cprev, N); bond(ax, N, CA); bond(ax, CA, C); bond(ax, C, O)
    bond(ax, N, H); bond(ax, CA, HA); bond(ax, CA, R)
    ax.plot([C[0] + 0.02, O[0] + 0.02], [C[1] + 0.17, O[1] + 0.17], color=GREY, lw=1.1, zorder=2)
    atom(ax, Cprev, "C′", GREY, r=0.25, fs=6.0)
    atom(ax, N, "¹⁵N", BLUE, r=0.34, fs=6.7)
    atom(ax, H, "H", "white", tc=INK, r=0.24, fs=6.5, ec=INK)
    atom(ax, CA, "Cα", INK, r=0.27, fs=6.1)
    atom(ax, C, "C′", GREY, r=0.25, fs=6.0)
    atom(ax, O, "O", RED, r=0.24, fs=6.2)
    atom(ax, HA, "Hα", YELLOW, tc=INK, r=0.26, fs=6.2)
    atom(ax, R, "R", LGREY, tc=INK, r=0.26, fs=6.6)
    ax.text(3.08, 5.28, "φ", fontsize=8.0, color=INK, fontweight="bold")
    jarc = FancyArrowPatch(H, HA, connectionstyle="arc3,rad=-0.34", arrowstyle="<->",
                           mutation_scale=10, lw=1.3, color=VIOLET, zorder=7, shrinkA=3, shrinkB=3)
    ax.add_patch(jarc)
    ax.text(0.28, 8.80, "³J(HN,Hα)", fontsize=7.4, color=VIOLET, fontweight="bold")
    ax.plot([0.28, 1.72], [8.61, 8.61], color=VIOLET, lw=1.5)
    # S2 cone
    v = np.array(H) - np.array(N); un = v / np.linalg.norm(v)
    th = np.arctan2(un[1], un[0]); half = np.radians(22); L = 2.15
    p1 = np.array(N) + L * np.array([np.cos(th - half), np.sin(th - half)])
    p2 = np.array(N) + L * np.array([np.cos(th + half), np.sin(th + half)])
    ax.add_patch(Polygon([N, p1, p2], closed=True, facecolor=GREEN, alpha=0.13,
                         edgecolor="none", zorder=1))
    ax.plot([N[0], p1[0]], [N[1], p1[1]], color=GREEN, lw=0.8, ls="--", zorder=3)
    ax.plot([N[0], p2[0]], [N[1], p2[1]], color=GREEN, lw=0.8, ls="--", zorder=3)
    ax.text(6.45, 9.15, "NMR parameters", fontsize=7.0, color=INK, fontweight="bold")
    pills = [
        ("R1  ¹⁵N longitudinal", BLUE, "#E8F1FC"),
        ("R2  transverse", AQUA, "#E6F7F1"),
        ("hetNOE  ¹H↔¹⁵N", YELLOW, "#FFF6DD"),
        ("S²  ps–ns N–H wobble", GREEN, "#E6F2E6"),
    ]
    for i, (txt, col, light) in enumerate(pills):
        yy = 8.34 - i * 1.10
        rbox(ax, 6.38, yy - 0.40, 3.45, 0.80, light, ec=col, lw=0.85, rad=0.16, z=3)
        ax.add_patch(Circle((6.61, yy), 0.10, facecolor=col, edgecolor="none", zorder=5))
        ax.text(6.79, yy, txt, fontsize=6.7, color=INK, va="center", zorder=5)
    ax.text(0.30, 1.20, "J: φ-dependent scalar coupling   •   ¹⁵N relaxation: ps–ns dynamics",
            fontsize=6.4, color=GREY, va="center")

    # ================= C: RDC and alignment =================
    ax = axC
    ax.set_title("C  RDC and alignment tensor", loc="left", fontsize=10.0,
                 fontweight="semibold", pad=4)
    rbox(ax, 0.30, 2.12, 8.50, 6.55, "#EEF5FE", ec=BLUE, lw=1.0, rad=0.55, z=1)
    ax.text(4.55, 8.32, "weak alignment medium", fontsize=7.1, color=BLUE,
            ha="center", va="center", fontweight="bold")
    imgC = plt.imread(PYMOL_DIR / "ubi_panelC_alpha_crop.png")
    cx0, cy0, cx1, cy1 = image_extent(ax, imgC, 0.50, 2.62, 5.15)
    ax.imshow(imgC, extent=[cx0, cx1, cy0, cy1], origin="upper", aspect="auto",
              interpolation="lanczos", zorder=3)
    cdx, cdy = cx1 - cx0, cy1 - cy0
    # orange sphere: normalized (0.2847, 0.6595 from top)
    nsx = cx0 + 0.2847 * cdx
    nsy = cy0 + (1 - 0.6595) * cdy
    # B0 arrow
    ax.annotate("", xy=(9.18, 8.35), xytext=(9.18, 1.55),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, mutation_scale=12))
    ax.text(9.36, 8.40, "$B_0$", fontsize=7.8, color=INK, va="center")
    # N-H vector
    p0 = np.array([nsx, nsy])
    p1 = p0 + np.array([2.35, 2.55])
    ax.plot([p0[0], p0[0]], [p0[1], p1[1]], color=GREY, lw=0.8, ls="--", zorder=6)
    ax.annotate("", xy=tuple(p1), xytext=tuple(p0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.8, mutation_scale=12), zorder=6)
    ax.text(p1[0] + 0.06, p1[1] + 0.02, "N–H", fontsize=6.9, color=INK, va="center")
    # angle arc from vertical (90 deg) to vector angle
    theta = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    ax.add_patch(Arc(tuple(p0), 2.25, 2.25, theta1=theta, theta2=90,
                     color=INK, lw=0.9, zorder=8))
    mid = np.radians((theta + 90) / 2)
    ax.text(p0[0] + 0.82 * np.cos(mid) - 0.10, p0[1] + 0.82 * np.sin(mid) - 0.02,
            "$\\theta$", fontsize=8.0, color=INK, ha="center", va="center", zorder=9)
    # alignment tensor triad, right side of box
    ox, oy = 7.05, 4.05
    triad = [
        ((0.88, 0.00), "$A_{xx}$", (0.96, -0.02), "left", "center"),
        ((0.00, 0.88), "$A_{yy}$", (-0.06, 0.98), "center", "bottom"),
        ((0.55, 0.55), "$A_{zz}$", (0.62, 0.68), "left", "bottom"),
    ]
    for (dx1, dy1), lab, (lx, ly), ha, va in triad:
        ax.annotate("", xy=(ox + dx1, oy + dy1), xytext=(ox, oy),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.1,
                                    mutation_scale=6.5, shrinkA=0, shrinkB=0), zorder=5)
        ax.text(ox + lx, oy + ly, lab, fontsize=6.3, color=GREY,
                ha=ha, va=va, zorder=6)
    ax.text(6.50, 3.42, "alignment tensor A\n(5 independent\nparameters)", fontsize=6.1,
            color=GREY, va="top", ha="left")
    # formula and note
    ax.text(4.55, 1.55, "$D_{HN} = S\\cdot D_{max}\\cdot(3\\cos^2\\theta - 1)$",
            fontsize=8.4, color=INK, ha="center", va="center")
    ax.text(4.55, 0.85, "orientation- and medium-dependent; not encoded by sequence alone",
            fontsize=6.6, color=GREY, ha="center", va="center")

    # ================= D: modeling framework =================
    ax = axD
    ax.set_title("D  Sequence-to-NMR framework", loc="left", fontsize=10.0,
                 fontweight="semibold", pad=4)
    # top pipeline: three equal-height stages spanning the panel width
    rbox(ax, 0.15, 7.90, 2.05, 1.40, "#F7F7F5", ec=GREY, lw=0.9, rad=0.14)
    ax.text(1.175, 9.00, "Sequence", fontsize=6.3, fontweight="bold", ha="center", color=INK)
    ax.text(1.175, 8.48, "MKT…Y", fontsize=5.9, ha="center", va="center", color=GREY)
    rbox(ax, 2.65, 7.90, 2.05, 1.40, "#E8F1FC", ec=BLUE, lw=0.9, rad=0.14)
    ax.text(3.675, 9.00, "ESM2-3B", fontsize=6.4, fontweight="bold", ha="center", color=INK)
    ax.text(3.675, 8.48, "frozen", fontsize=5.9, ha="center", va="center", color=GREY)
    rbox(ax, 5.15, 7.90, 4.70, 1.40, "#E6F7F1", ec=AQUA, lw=0.9, rad=0.14)
    ax.text(7.50, 9.00, "Compact head (8.2 M)", fontsize=6.6, fontweight="bold", ha="center", color=INK)
    ax.text(7.50, 8.50, "field / temp. conditioning", fontsize=5.9,
            ha="center", va="center", color=GREY)
    ax.text(7.50, 8.18, "task heads", fontsize=5.9,
            ha="center", va="center", color=GREY)
    for xa, xb in [(2.24, 2.61), (4.74, 5.11)]:
        ax.add_patch(FancyArrowPatch((xa, 8.60), (xb, 8.60), arrowstyle="-|>",
                                     mutation_scale=6.5, lw=1.1, color=GREY,
                                     shrinkA=0, shrinkB=0))
    # fan-out bracket from the compact head to three output cards
    top_cards = 5.90
    bracket_y = 7.15
    card_xs = [0.15, 3.50, 6.85]
    card_w, card_h = 3.00, 3.35
    centers = [x + card_w / 2 for x in card_xs]
    ax.plot([centers[0], centers[-1]], [bracket_y, bracket_y], color=GREY, lw=1.0, zorder=1)
    ax.plot([7.50, 7.50], [7.90, bracket_y], color=GREY, lw=1.0, zorder=1)
    for cx in centers:
        ax.add_patch(FancyArrowPatch((cx, bracket_y), (cx, top_cards + 0.03),
                                     arrowstyle="-|>", mutation_scale=6.5, lw=1.0,
                                     color=GREY, shrinkA=0, shrinkB=0, zorder=2))
    outs = [
        ("³J(HN,Hα)", VIOLET, "#F7F2FC",
         [("held-out prediction", 5.7, GREY, "normal"),
          ("r = 0.688", 6.2, INK, "bold"),
          ("MAE = 1.26 Hz", 6.2, INK, "bold")]),
        ("¹⁵N relaxation", BLUE, "#EEF6FE",
         [("cluster CV r (3 seeds)", 5.8, GREY, "normal"),
          ("R1 0.666 · R2 0.496", 5.4, INK, "bold"),
          ("hetNOE 0.715 · S² 0.514", 5.2, INK, "bold")]),
        ("RDC (1DNH)", ORANGE, "#FFF4EC",
         [("sequence-only", 5.8, GREY, "normal"),
          ("r ≈ 0.006", 6.3, INK, "bold"),
          ("needs alignment tensor", 5.8, GREY, "normal")]),
    ]
    card_texts = []
    for x0c, (title, col, fill, lines) in zip(card_xs, outs):
        rbox(ax, x0c, 2.55, card_w, card_h, fill, ec=col, lw=1.0, rad=0.16, z=2)
        # header dot + title + fine divider
        ax.add_patch(Circle((x0c + 0.30, 5.35), 0.09, facecolor=col, edgecolor="none", zorder=5))
        ax.text(x0c + 0.48, 5.35, title, fontsize=6.1, fontweight="bold",
                color=INK, va="center", zorder=5)
        ax.plot([x0c + 0.22, x0c + card_w - 0.22], [4.93, 4.93],
                color=col, lw=0.55, alpha=0.55, zorder=4)
        for i, (txt, fs, tc, fw) in enumerate(lines):
            t = ax.text(x0c + 0.28, 4.48 - i * 0.50, txt, fontsize=fs, color=tc,
                        fontweight=fw, va="center", zorder=5)
            card_texts.append((t, x0c))
    # shrink any card line that would overrun the card's inner width
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = axD.transData.inverted()
    for t, x0c in card_texts:
        max_w = card_w - 0.54
        while t.get_fontsize() > 4.2:
            bb = t.get_window_extent(renderer)
            x_left = inv.transform((bb.x0, bb.y0))[0]
            x_right = inv.transform((bb.x1, bb.y0))[0]
            if x_right - x_left <= max_w:
                break
            t.set_fontsize(t.get_fontsize() - 0.1)
    ax.text(0.15, 1.35,
            "BMRB: 287 J entries; 651 relaxation/RDC entries; grouped and ≥90%-identity-clustered validation",
            fontsize=6.0, color=GREY, va="center")

    # Save
    fig.savefig(OUT.with_suffix(".png"), dpi=600, facecolor="white")
    fig.savefig(OUT.with_suffix(".pdf"), facecolor="white")
    fig.savefig(OUT.with_suffix(".svg"), facecolor="white")
    print("saved", OUT)


if __name__ == "__main__":
    main()