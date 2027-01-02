#!/usr/bin/env python3
"""Regenerate the paper's figures. Paper figures 1 to 5.

These reproduce the figures in the manuscript, in the same palette and at the
same page width, so what this script writes is what the paper prints. They are
drawn with plain matplotlib and no project-specific plotting helpers, so they
run anywhere the rest of the deposit runs.

Inputs, in order of preference. Each figure prefers a results/ file written by
an earlier analysis step and falls back to the paper's supplementary table, so
the script works either from a full rerun or from the deposited tables alone.

  figure 1   results/discovery_lung.csv from 01, else S11_lung_without_ciliated.csv
             plus S3_control_within_cell_type.csv
  figure 2   S10_comparator_sweep_both_organs.csv
  figure 3   results/culture_arm.csv from 04, else lab_meta.csv, else
             S5_culture_arm.csv, plus S8_culture_robustness.csv
  figure 4   results/depth_matched.csv from 07
  figure 5   results/luca_replication.csv from 02, else S24_out_of_sample_LuCA.csv

Point GENEAGE_TABLES at the directory holding the paper's supplementary CSVs.
A figure whose inputs are absent is skipped with a message rather than drawn
half-finished.

The composition diagnostic in the paper is not regenerated here. The per-type
range endpoints and the per-removal values it draws are not recorded in
S33_composition_diagnostic.csv, so it cannot be rebuilt from the deposit.

Usage:  python 05_figures.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from common import RESULTS

TABLES = os.environ.get("GENEAGE_TABLES", RESULTS)

BASE, SMALL, TINY = 9, 8, 7
WIDTH_IN = 7.2

# MIT cardinal red and silver grey carry the figures; Princeton orange is the third
# hue, used only where a mark must be told apart from the focal red. Harvard and
# Stanford cardinal are deliberately unused: both sit within a few percent of MIT
# red and would not survive a colour-vision check as separate categories.
FOCAL = "#A31F34"
MUTED = "#8A8B8C"
THIRD = "#E77500"
INK = "#000000"
PALE = "#C9CACB"


def style():
    plt.rcParams.update({
        "font.size": BASE, "axes.labelsize": BASE, "axes.titlesize": BASE,
        "legend.fontsize": SMALL, "xtick.labelsize": TINY, "ytick.labelsize": TINY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


class Missing(Exception):
    """An input this figure needs is not where the script can see it."""


def _read(name, *fallbacks):
    for p in [os.path.join(RESULTS, name)] + [os.path.join(TABLES, f) for f in fallbacks]:
        if os.path.exists(p):
            return pd.read_csv(p), p
    raise Missing(f"{name} or {fallbacks} in {RESULTS} or {TABLES}")


def panel_letter(ax, letter, dx=-0.22, dy=1.08):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=BASE + 1,
            fontweight="bold", va="bottom", ha="left")


def figure1(out):
    d, src = _read("discovery_lung.csv", "S11_lung_without_ciliated.csv")
    share, _ = _read("__none__", "S11_lung_without_ciliated.csv")
    ctrl, _ = _read("__none__", "S3_control_within_cell_type.csv")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.9), layout="constrained")

    ax = axes[0]
    for _, r in d.iterrows():
        ax.plot([0, 1], [r.with_ciliated, r.without_ciliated], color=PALE, lw=1.4, zorder=2)
    mw, mo = d.with_ciliated.mean(), d.without_ciliated.mean()
    ax.plot([0, 1], [mw, mo], color=FOCAL, lw=3.0, marker="o", ms=6, zorder=4)
    ax.axhline(0, color=MUTED, lw=0.9, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(-0.30, 1.60)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["with\nciliated", "without\nciliated"])
    ax.set_ylabel("gene-age estimate")
    ax.set_title("Reference composition", pad=8)
    ax.annotate(f"{mw:+.3f}", (0, mw), xytext=(0, -13), textcoords="offset points",
                ha="center", va="top", fontsize=TINY + 0.5, color=FOCAL)
    ax.annotate(f"{mo:+.3f}", (1, mo), xytext=(7, 0), textcoords="offset points",
                ha="left", va="center", fontsize=TINY + 0.5, color=FOCAL)
    panel_letter(ax, "a", dx=-0.26, dy=1.09)

    ax = axes[1]
    pct = share.pct_ciliated.to_numpy(float)
    chg = share.change.to_numpy(float)
    zero = pct == 0
    ax.scatter(pct[~zero], chg[~zero], s=44, color=FOCAL, edgecolor="white",
               linewidth=0.8, zorder=3)
    ax.scatter(pct[zero], chg[zero], s=48, facecolor="white", edgecolor=FOCAL,
               linewidth=1.4, zorder=3)
    if (~zero).sum() > 2:
        r = np.corrcoef(pct[~zero], chg[~zero])[0, 1]
        b = np.polyfit(pct[~zero], chg[~zero], 1)
        xs = np.linspace(0, pct.max() * 1.05, 20)
        ax.plot(xs, np.polyval(b, xs), color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.text(0.97, 0.06, f"r = {r:.2f}", transform=ax.transAxes, ha="right",
                fontsize=SMALL, color=MUTED)
    ax.set_xlabel("ciliated share of reference (%)")
    ax.set_ylabel("paired change")
    ax.set_title("Change tracks that share", pad=8)
    panel_letter(ax, "b", dx=-0.26, dy=1.09)

    ax = axes[2]
    lung = ctrl[ctrl.organ == "lung"]
    order = [g for g in ("ALL", "AT2", "Ciliated") if g in set(lung.subtype)]
    w = 0.34
    for i, g in enumerate(order):
        sub = lung[lung.subtype == g]
        ax.bar(i - w / 2, sub["shift"].mean(), w, color=FOCAL, zorder=3)
        ax.bar(i + w / 2, sub["random"].mean(), w, color=MUTED, zorder=3)
        ax.text(i, max(sub["shift"].mean(), sub["random"].mean()) + 0.014,
                f"n={len(sub)}", ha="center", fontsize=TINY, color=MUTED)
    ax.axhline(0, color=INK, lw=0.9, zorder=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["all types", "AT2 only", "ciliated"][:len(order)])
    ax.set_ylabel("cycling minus quiescent")
    ax.set_title("Holding cell type fixed", pad=8)
    ax.set_ylim(-0.09, 0.22)
    ax.legend(handles=[Patch(color=FOCAL, label="real split"),
                       Patch(color=MUTED, label="random split")],
              loc="upper right", fontsize=TINY)
    panel_letter(ax, "c", dx=-0.26, dy=1.09)

    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}  (patient panels from {os.path.basename(src)})")


def figure2(out):
    d, _ = _read("__none__", "S10_comparator_sweep_both_organs.csv")
    rows = []
    for _, r in d.iterrows():
        for part in str(r.detail).split("; "):
            if " " not in part:
                continue
            nm, v = part.rsplit(" ", 1)
            try:
                rows.append((r.organ, str(r.patient), nm, float(v)))
            except ValueError:
                pass
    det = pd.DataFrame(rows, columns=["organ", "patient", "type", "val"])

    import re

    def key(pid):
        n = re.findall(r"\d+", str(pid))
        return (int(n[0]) if n else 0, str(pid))

    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.8), layout="constrained")
    y, ticks, labels, heads = 0, [], [], []
    for organ in d.organ.unique():
        sub = d[d.organ == organ].copy()
        sub["_k"] = sub.patient.map(key)
        sub = sub.sort_values("_k")
        heads.append((y, str(organ).capitalize()))
        y -= 0.8
        for _, r in sub.iterrows():
            ax.plot([r.lo, r.hi], [y, y], color=PALE, lw=5, solid_capstyle="round", zorder=1)
            dd = det[(det.organ == organ) & (det.patient == str(r.patient))]
            if len(dd):
                ax.scatter(dd.val, [y] * len(dd), s=16, color=MUTED, zorder=3)
            if r.pooled < r.lo or r.pooled > r.hi:
                ax.scatter([r.pooled], [y], marker="D", s=54, facecolor="white",
                           edgecolor=THIRD, linewidth=1.6, zorder=4)
            else:
                ax.scatter([r.pooled], [y], marker="s", s=50, color=FOCAL,
                           edgecolor="white", linewidth=0.8, zorder=4)
            ticks.append(y)
            labels.append(str(r.patient))
            y -= 0.8
        y -= 0.3
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_ylim(y - 0.4, 1.0)
    ax.set_xlim(-0.33, 0.50)
    ax.set_xlabel("estimate against one normal cell type")
    ax.set_ylabel("patient")
    ax.set_title("Each tumour scored against every normal type in turn", pad=12)
    for yy, s in heads:
        ax.text(0.48, yy, s, fontsize=SMALL + 0.5, fontweight="bold", color=INK,
                va="center", ha="right")
    fig.legend(handles=[
        plt.Line2D([], [], marker="s", ls="", color=FOCAL, label="pooled reference used"),
        plt.Line2D([], [], marker="D", ls="", mfc="white", mec=THIRD, mew=1.6,
                   label="pooled lies outside the span"),
        plt.Line2D([], [], marker="o", ls="", color=MUTED, ms=4, label="one cell type")],
        loc="outside lower center", ncols=3, fontsize=TINY)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


SHORT = {"hepatic stellate": "hepatic\nstellate", "smooth muscle": "smooth\nmuscle",
         "fibroblast": "fibro-\nblast", "epithelial": "epi-\nthelial",
         "endothelial": "endo-\nthelial", "mesenchymal stem": "MSC"}


def figure3(out):
    d, src = _read("culture_arm.csv", "lab_meta.csv", "S5_culture_arm.csv")
    rob, _ = _read("__none__", "S8_culture_robustness.csv")
    g = d.groupby("lineage")["shift"].agg(["mean", "count"]).sort_values("mean")
    conv = rob[rob.row.isin(["headline, no genes removed", "cell cycle removed",
                             "growth machinery removed", "both removed"])]
    strat = rob[rob.row.astype(str).str.startswith("stratum")].copy()
    strat["k"] = strat.row.str.split().str[1].astype(int)

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 3.2), layout="constrained",
                             gridspec_kw={"width_ratios": [1.75, 1, 1.15]})
    ax = axes[0]
    for i, (lin, row) in enumerate(g.iterrows()):
        v = d.loc[d.lineage == lin, "shift"].to_numpy(float)
        if row["count"] > 1:
            ax.bar(i, row["mean"], 0.62, color=MUTED, zorder=2)
            ax.scatter([i] * len(v), v, s=18, color=FOCAL, zorder=4,
                       edgecolor="white", linewidth=0.5)
        else:
            ax.scatter([i] * len(v), v, s=32, facecolor="white", edgecolor=FOCAL,
                       linewidth=1.3, zorder=4)
    ax.axhline(0.1090, color=THIRD, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0, color=INK, lw=0.9, zorder=3)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels([f"{SHORT.get(l, l)}\n({int(c)})" for l, c in zip(g.index, g["count"])],
                       fontsize=TINY)
    ax.set_ylabel("cultured shift")
    ax.set_title("By cell lineage", pad=8)
    ax.set_xlim(-0.8, len(g) - 0.2)
    panel_letter(ax, "a", dx=-0.20, dy=1.09)

    ax = axes[1]
    yv, lo, hi = conv.estimate.values, conv.lo95.values, conv.hi95.values
    ax.errorbar(range(len(yv)), yv, yerr=[yv - lo, hi - yv], fmt="o", ms=6,
                color=FOCAL, ecolor=MUTED, elinewidth=1.4, capsize=0, zorder=3)
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
    ax.axhline(0.1090, color=THIRD, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(range(len(yv)))
    ax.set_xticklabels(["none", "cycle", "growth", "both"][:len(yv)], fontsize=TINY)
    ax.set_xlabel("genes removed", fontsize=SMALL)
    ax.set_xlim(-0.5, len(yv) - 0.5)
    ax.set_ylabel("cultured shift")
    ax.set_title("Under four conventions", pad=8)
    panel_letter(ax, "b", dx=-0.20, dy=1.09)

    ax = axes[2]
    ax.axvspan(0.5, 3.5, color=PALE, alpha=0.55, zorder=0)
    ax.axvspan(5.5, 9.5, color=PALE, alpha=0.55, zorder=0)
    ax.plot(strat.k, strat.estimate, color=FOCAL, lw=1.8, marker="o", ms=4, zorder=3)
    ax.axhline(0, color=INK, lw=0.9, zorder=2)
    b = np.polyfit(strat.k, strat.estimate, 1)
    r = np.corrcoef(strat.k, strat.estimate)[0, 1]
    ax.plot(strat.k, np.polyval(b, strat.k), color=MUTED, lw=1.1, ls=(0, (4, 3)), zorder=2)
    ax.set_xlabel("phylostratum")
    ax.set_ylabel("mean residual change")
    ax.set_title("A straight line, not two points", pad=8)
    ax.text(0.97, 0.95, f"slope {b[0]:+.4f}\nr = {r:.2f}", transform=ax.transAxes,
            ha="right", va="top", fontsize=TINY, color=MUTED)
    panel_letter(ax, "c", dx=-0.20, dy=1.09)

    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}  (laboratories from {os.path.basename(src)})")
    print("  caption note: in panel a, open points are lineages represented by "
          "a single laboratory, drawn without a mean bar.")


def figure4(out):
    d, src = _read("depth_matched.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.0), layout="constrained")

    ax = axes[0]
    y = np.arange(len(d))
    ax.barh(y, d.depth_ratio, color=[FOCAL if r > 1 else MUTED for r in d.depth_ratio],
            height=0.62)
    ax.axvline(1, color=INK, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.set_yticks(y)
    ax.set_yticklabels(d.patient.astype(str))
    ax.invert_yaxis()
    ax.set_xlabel("tumour library / normal library")
    ax.set_ylabel("patient")
    ax.set_title("Arms differ in depth", pad=8)
    panel_letter(ax, "a", dx=-0.20, dy=1.07)

    ax = axes[1]
    lim = (-0.015, max(0.20, d.native_change.max() * 1.15))
    ax.errorbar(d.native_change, d.matched_change, yerr=d.matched_sd, fmt="none",
                ecolor=MUTED, elinewidth=1.3, capsize=2, zorder=2)
    ax.scatter(d.native_change, d.matched_change, s=34, color=FOCAL,
               edgecolor="white", linewidth=0.8, zorder=3)
    ax.plot(lim, lim, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("removal change, as measured")
    ax.set_ylabel("after depth matching")
    ax.set_title("The change is unmoved", pad=8)
    retained = 100 * d.matched_change.mean() / d.native_change.mean()
    ax.text(0.04, 0.95, f"{retained:.1f}% retained", transform=ax.transAxes,
            ha="left", va="top", fontsize=SMALL, color=MUTED)
    panel_letter(ax, "b", dx=-0.20, dy=1.07)

    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}  (from {os.path.basename(src)})")


def figure5(out):
    try:
        d, src = _read("luca_replication.csv")
        if not {"change", "study", "n_ciliated"} <= set(d.columns):
            raise Missing("luca_replication.csv lacks change, study or n_ciliated")
    except Missing:
        d, src = _read("__none__", "S24_out_of_sample_LuCA.csv")

    d = d.copy()
    label = "donor" if "donor" in d.columns else d.columns[0]
    d["short"] = d[label].astype(str).str.replace(r"_(20\d\d)_", "_", regex=True).str.split("_").str[-1]
    d = d.sort_values(["study", "change"])
    studies = list(dict.fromkeys(d.study))
    m = d.change.mean()
    se = d.change.std(ddof=1) / len(d) ** 0.5

    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.0), layout="constrained")
    y, ticks, labels, heads = 0.0, [], [], []
    for st in studies:
        sub = d[d.study == st]
        heads.append((y, " ".join(str(st).split("_")[:3])))
        y -= 0.8
        for _, r in sub.iterrows():
            ax.plot([0, r.change], [y, y], color=PALE, lw=1.5, zorder=1,
                    solid_capstyle="butt")
            ax.scatter([r.change], [y], s=40, color=FOCAL, edgecolor="white",
                       linewidth=0.8, zorder=3)
            ticks.append(y)
            labels.append(f"{r.short}  ({int(r.n_ciliated)})")
            y -= 0.8
        y -= 0.3
    y -= 0.25
    ax.plot([m - 1.96 * se, m + 1.96 * se], [y, y], color=THIRD, lw=3.0,
            solid_capstyle="round", zorder=3)
    ax.scatter([m], [y], marker="D", s=58, color=THIRD, edgecolor="white",
               linewidth=0.9, zorder=4)
    ticks.append(y)
    labels.append(f"All {len(d)} donors")
    ax.axvline(0, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=0)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_xlim(-0.015, max(0.40, d.change.max() * 1.18))
    ax.set_ylim(y - 0.7, 1.1)
    for yy, s in heads:
        ax.text(0.395, yy, s, fontsize=SMALL, color=INK, fontweight="bold",
                va="center", ha="right")
    ax.set_xlabel("removal change (estimate without ciliated cells minus with them)")
    ax.set_title("Every replication donor moves the same way", pad=14)
    ax.text(1.0, 1.012,
            f"mean {m:+.4f} (95% {m - 1.96 * se:+.3f} to {m + 1.96 * se:+.3f}), "
            f"{int((d.change > 0).sum())} of {len(d)} positive",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=SMALL, color=MUTED)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}  (from {os.path.basename(src)})")


def main():
    style()
    os.makedirs(RESULTS, exist_ok=True)
    jobs = [
        (figure1, "figure1_composition.png"),
        (figure2, "figure2_comparator_fan.png"),
        (figure3, "figure3_culture_arm.png"),
        (figure4, "figure4_depth.png"),
        (figure5, "figure5_forest.png"),
    ]
    skipped = 0
    for fn, name in jobs:
        try:
            fn(os.path.join(RESULTS, name))
        except Missing as e:
            skipped += 1
            print(f"skipped {name}: could not find {e}")
            if fn is figure4:
                print("  run 07_depth_matched.py first; it writes results/depth_matched.csv")
    if skipped:
        print(f"\n{skipped} figure(s) skipped. Set GENEAGE_TABLES to the directory "
              f"holding the paper's supplementary CSVs, or run the analysis steps "
              f"that write the results/ files named in this script's docstring.")
    print("\ncomposition_diagnostic.png is not regenerated here: the per-type range "
          "endpoints and per-removal values it draws are not recorded in "
          "S33_composition_diagnostic.csv.")


if __name__ == "__main__":
    main()
