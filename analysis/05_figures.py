#!/usr/bin/env python3
"""Regenerate the paper's three figures. Paper figures 1 to 3.

These are drawn from the same tables the paper reports, with plain matplotlib
and no project-specific plotting helpers, so they run anywhere the rest of the
deposit runs. They are not byte-identical to the PNGs in the manuscript, which
were drawn with a house style; the numbers are the same and the panels carry
the same content.

Inputs, in order of preference:

  figure 1   results/discovery_lung.csv from 01, else the paper's S11 table,
             plus S4_three_organs.csv
  figure 2   S10_comparator_sweep_both_organs.csv
  figure 3   results/culture_arm.csv from 04, else lab_meta.csv,
             plus S13_dose_response.csv

Point GENEAGE_TABLES at the directory holding the paper's supplementary CSVs.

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

from common import RESULTS

TABLES = os.environ.get("GENEAGE_TABLES", RESULTS)
BASE, SMALL, TINY = 10, 9, 8
FOCAL, MUTED, GREY = "#B3261E", "#8A8A8A", "#6B6B6B"


def style():
    plt.rcParams.update({
        "font.size": BASE, "axes.labelsize": BASE, "axes.titlesize": BASE,
        "legend.fontsize": SMALL, "xtick.labelsize": TINY, "ytick.labelsize": TINY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "normal",
        "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def _read(name, *fallbacks):
    for p in [os.path.join(RESULTS, name)] + [os.path.join(TABLES, f) for f in fallbacks]:
        if os.path.exists(p):
            return pd.read_csv(p), p
    raise SystemExit(f"could not find {name} or {fallbacks} in {RESULTS} or {TABLES}")


def panel_letter(ax, letter):
    ax.text(-0.17, 1.03, letter, transform=ax.transAxes,
            fontsize=BASE + 1, fontweight="bold", va="bottom", ha="left")


def figure1(out):
    d, src = _read("discovery_lung.csv", "S11_lung_without_ciliated.csv")
    share, _ = _read("__none__", "S11_lung_without_ciliated.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), constrained_layout=True)

    ax = axes[0]
    for _, r in d.iterrows():
        ax.plot([0, 1], [r.with_ciliated, r.without_ciliated], color=MUTED, lw=0.8, alpha=0.7)
    ax.plot([0, 1], [d.with_ciliated.mean(), d.without_ciliated.mean()],
            color=FOCAL, lw=2.4, marker="o", ms=5, zorder=5)
    ax.axhline(0, color=GREY, lw=0.6, ls=":")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["with\nciliated", "without"])
    ax.set_xlim(-0.25, 1.25); ax.set_ylabel("gene-age shift")
    ax.set_title("Removing ciliated cells\nfrom the reference")
    panel_letter(ax, "a")

    ax = axes[1]
    pct = share.pct_ciliated.to_numpy(float)
    chg = share.change.to_numpy(float)
    zero = pct == 0
    ax.scatter(pct[~zero], chg[~zero], color=FOCAL, s=26, zorder=3)
    ax.scatter(pct[zero], chg[zero], facecolors="none", edgecolors=FOCAL, s=26, zorder=3)
    if (~zero).sum() > 2:
        r = np.corrcoef(pct[~zero], chg[~zero])[0, 1]
        ax.text(0.95, 0.06, f"r = {r:.2f}", transform=ax.transAxes,
                ha="right", fontsize=SMALL, color=GREY)
    ax.set_xlabel("ciliated share of reference (%)")
    ax.set_ylabel("paired change")
    ax.set_title("The change tracks\nhow many were there")
    panel_letter(ax, "b")

    ax = axes[2]
    try:
        org, _ = _read("__none__", "S4_three_organs.csv")
        for i, (name, sub) in enumerate(org.groupby("organ")):
            v = sub.nested.to_numpy(float)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.09, 0.09, len(v)), v,
                       color=MUTED, s=14, zorder=3)
            ax.plot([i - 0.2, i + 0.2], [v.mean()] * 2, color=FOCAL, lw=2.2, zorder=4)
        ax.set_xticks(range(org.organ.nunique()))
        ax.set_xticklabels(sorted(org.organ.unique()), rotation=20, ha="right")
        ax.axhline(0, color=GREY, lw=0.6, ls=":")
        ax.set_ylabel("gene-age shift")
        ax.set_title("Three organs,\nthree answers")
    except SystemExit:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "S4_three_organs.csv\nnot found", ha="center", va="center",
                fontsize=SMALL, color=GREY)
    panel_letter(ax, "c")

    fig.savefig(out); plt.close(fig)
    print(f"wrote {out}  (patient panel from {os.path.basename(src)})")


def figure2(out):
    d, _ = _read("__none__", "S10_comparator_sweep_both_organs.csv")
    fig, axes = plt.subplots(1, d.organ.nunique(), figsize=(7.08, 3.0),
                             constrained_layout=True, squeeze=False)
    for ax, (organ, sub) in zip(axes[0], d.groupby("organ")):
        sub = sub.sort_values("patient", key=lambda s: s.astype(str).str.zfill(4))
        y = np.arange(len(sub))
        ax.hlines(y, sub.lo, sub.hi, color=MUTED, lw=2.2)
        ax.scatter(sub.pooled, y, color=FOCAL, s=22, zorder=4, label="pooled")
        outside = (sub.pooled < sub.lo) | (sub.pooled > sub.hi)
        if outside.any():
            ax.scatter(sub.pooled[outside], y[outside.to_numpy()],
                       color="#1A3FB3", s=30, zorder=5, label="outside range")
        ax.axvline(0, color=GREY, lw=0.6, ls=":")
        ax.set_yticks(y); ax.set_yticklabels(sub.patient.astype(str))
        ax.margins(y=0.12)
        ax.set_xlabel("gene-age shift"); ax.set_title(organ)
    axes[0][0].set_ylabel("patient")
    handles, labels = axes[0][-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, frameon=False, fontsize=TINY,
                   loc="outside lower center", ncols=len(handles))
    fig.savefig(out); plt.close(fig)
    print(f"wrote {out}")


def figure3(out):
    d, src = _read("culture_arm.csv", "lab_meta.csv", "S5_culture_arm.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)

    ax = axes[0]
    order = d.groupby("lineage")["shift"].mean().sort_values(ascending=False).index
    for i, lin in enumerate(order):
        v = d.loc[d.lineage == lin, "shift"].to_numpy(float)
        single = len(v) == 1
        ax.scatter(np.full(len(v), i) + np.linspace(-0.1, 0.1, len(v)), v,
                   facecolors="none" if single else MUTED,
                   edgecolors=MUTED, s=20, zorder=3)
        if not single:
            ax.plot([i - 0.22, i + 0.22], [v.mean()] * 2, color=FOCAL, lw=2.2, zorder=4)
    ax.axhline(0, color=GREY, lw=0.6, ls=":")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=28, ha="right")
    ax.set_ylabel("gene-age shift")
    ax.set_title("Every laboratory, by lineage")
    ax.margins(y=0.08)
    panel_letter(ax, "a")

    ax = axes[1]
    try:
        dose, _ = _read("__none__", "S13_dose_response.csv")
        ax.scatter(dose["markers"], dose["shift"], color=FOCAL, s=26, zorder=3)
        if len(dose) > 2:
            r = np.corrcoef(dose["markers"].to_numpy(float), dose["shift"].to_numpy(float))[0, 1]
            ax.text(0.95, 0.06, f"r = {r:.2f}", transform=ax.transAxes,
                    ha="right", fontsize=SMALL, color=GREY)
        ax.set_xlabel("proliferation markers (log2 rise)")
        ax.set_ylabel("gene-age shift")
        ax.set_title("More division, larger shift")
    except SystemExit:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "S13_dose_response.csv\nnot found", ha="center", va="center",
                fontsize=SMALL, color=GREY)
    panel_letter(ax, "b")

    fig.savefig(out); plt.close(fig)
    print(f"wrote {out}  (laboratories from {os.path.basename(src)})")
    print("  caption note: in panel a, open points are lineages represented by "
          "a single laboratory, drawn without a mean bar.")


def main():
    style()
    os.makedirs(RESULTS, exist_ok=True)
    figure1(os.path.join(RESULTS, "figure1_composition.png"))
    figure2(os.path.join(RESULTS, "figure2_comparator_fan.png"))
    figure3(os.path.join(RESULTS, "figure3_culture_arm.png"))


if __name__ == "__main__":
    main()
