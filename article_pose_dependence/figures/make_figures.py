#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures.py
================
Makale icin iki yayin-kalitesinde figur uretir:
  1. figure_pose_dependence.(pdf|png) -- ANA FIGUR: RMSD vs performans (2 panel),
     4 core model (baseline/ESM_UW/ESM_VG/v4_Projection),
     pose_perturbation_eval_results_4model.csv'den (2026-08-18: ESM_UW, TRUBA
     job 6255217'nin sonucuyla eklendi -- eskiden 3 modeldi).
  2. figure_S_checkpoint_plateau.(pdf|png) -- SUPPLEMENTARY: egitim adimina karsi
     Test/Affinity_Pearson (7 model, kucuk-coklu), 1.9M checkpoint'i isaretli,
     checkpoint_curves_from_wandb.csv'den.

Renkler: dataviz skill'in validate edilmis kategorik paletinin ilk 4 slotu (line
chart -- adjacent pairlist -- tum 8 slot gecerli, ilk 4'u kullaniyoruz):
mavi/sari/turuncu/aqua. Sabit sira: baseline, ESM_UW (ikisi de pose-blind mimari)
sonra ESM_VG, v4_Projection (Vector-Gating ailesi) -- checkpoint plateau (S1)
figuruyle ayni model sirasi.
"""

import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
MAKALE_DIR = os.path.dirname(HERE)
FIG_DIR = os.path.join(MAKALE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ─── dataviz skill palette (slot 1-4, line chart -> adjacent pairlist, hepsi gecerli) ──
# 29 Kas 2026: 4 kol -> 3 kol (v4_Projection makalenin ana kumesinde degil) ve
# etiketler PLIANT adlandirmasina gecti (bkz. Tablo S3).
# Palet dogrulandi (dataviz validate_palette.js, light, --pairs all): uc slot da
# PASS. ESKI mavi/sari/turuncu uclusu normal-gorus esiginden kaliyordu
# (#eb6834 <-> #eda100 Delta E 13.7 < 15), sari yerine yesil kondu.
COLOR_BASELINE = "#2a78d6"   # blue
COLOR_ESM      = "#1baf7a"   # green
COLOR_PLIANT   = "#eb6834"   # orange

MODEL_STYLE = {
    "NoESM_NoUW_baseline": {"color": COLOR_BASELINE, "marker": "o", "ls": "-",  "label": "PLIANT-Baseline (no pose input)"},
    "ESM_UW":              {"color": COLOR_ESM,      "marker": "D", "ls": ":",  "label": "PLIANT-ESM (no pose input)"},
    "ESM_VG":              {"color": COLOR_PLIANT,   "marker": "s", "ls": "--", "label": "PLIANT"},
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#52514e",
    "axes.labelcolor": "#0b0b0b",
    "text.color": "#0b0b0b",
    "xtick.color": "#52514e",
    "ytick.color": "#52514e",
    "axes.grid": True,
    "grid.color": "#e5e4df",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 300,
})


# ═══════════════════════════ Figure 1: ana pose-dependence figuru ══════════════

def load_pose_perturbation_results(path):
    data = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data[row["model_label"]].append(row)
    for model in data:
        data[model].sort(key=lambda r: float(r["rmsd_bin"]))
    return data


def make_figure_pose_dependence(csv_path):
    data = load_pose_perturbation_results(csv_path)

    # JCIM/ACS Appendix 2: double-column graphics max 7.0 in wide (504 pt).
    # bbox_inches="tight" expands the saved canvas to include the external
    # below-plot legend, so the base figsize must undershoot 7.0 in to leave
    # headroom -- verified empirically (see figures format-check notes).
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.3), constrained_layout=True)

    # 2026-08-18: Panel A metrigi Global_AUROC'a degistirildi (BinderOnly_AUROC'tan) --
    # baseline (0.543) ve ESM_UW (0.789) BinderOnly_AUROC'ta 0.80-1.0 y-araliginin
    # disinda kalip cizgileri hic gorunmuyordu (sadece legend'da). Global_AUROC ise
    # metinde zaten kullanilan headline "contact AUROC" metrigi (Table 1/3.1/3.3 ile
    # tutarli) ve 4 modelin tumu 0.85-1.0 arasinda rahat sigiyor.
    panels = [
        ("Global_AUROC", "Contact AUROC", axes[0], (0.85, 1.0)),
        ("Affinity_Pearson", "Affinity Pearson r", axes[1], (0.55, 0.85)),
    ]

    for metric_key, ylabel, ax, ylim in panels:
        for model_key, style in MODEL_STYLE.items():
            rows = data[model_key]
            x = [float(r["rmsd_bin"]) for r in rows]
            y = [float(r[metric_key]) for r in rows]
            ax.plot(
                x, y,
                color=style["color"], marker=style["marker"], linestyle=style["ls"],
                linewidth=2, markersize=6, markeredgecolor="white", markeredgewidth=0.6,
                label=style["label"], zorder=3,
            )
        ax.set_xlabel("Ligand pose RMSD from native (Å)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([0, 1, 2, 3, 4])
        ax.set_ylim(*ylim)
        ax.margins(x=0.04)

    # Tek ortak lejant (alt panel), iki eksen arasinda tekrar etmesin
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, -0.20), fontsize=9,
    )

    axes[0].text(-0.14, 1.05, "A", transform=axes[0].transAxes,
                 fontsize=13, fontweight="bold", va="top")
    axes[1].text(-0.14, 1.05, "B", transform=axes[1].transAxes,
                 fontsize=13, fontweight="bold", va="top")

    out_pdf = os.path.join(FIG_DIR, "figure_pose_dependence.pdf")
    out_png = os.path.join(FIG_DIR, "figure_pose_dependence.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("yazildi:", out_pdf)
    print("yazildi:", out_png)


# ═══════════════════════════ Figure S: checkpoint plato supplementary ══════════

# 2026-08-17: 10/7 modelden 4 core modele indirildi (manuscript kapsam karari
# ile tutarli olsun diye -- bkz. manuscript_draft_v1.md "Yazar notlari" #7).
MODEL_ORDER_S = [
    "NoESM_NoUW_baseline", "ESM_UW", "ESM_VG",
]
MODEL_LABEL_S = {
    "NoESM_NoUW_baseline": "PLIANT-Baseline",
    "ESM_UW": "PLIANT-ESM",
    "ESM_VG": "PLIANT",
}
CHOSEN_STEP = 1_900_000


def load_checkpoint_curves(path):
    data = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            data[row["model"]].append(row)
    for model in data:
        data[model].sort(key=lambda r: float(r["step"]))
    return data


def make_figure_checkpoint_plateau(csv_path):
    data = load_checkpoint_curves(csv_path)

    # 3 core model -> 1x3 serit (eskiden 4 model icin 2x2, 7 model icin 2x4 idi).
    # Tek satir, paylasilan y ekseni: uc kolun platosu dogrudan kiyaslanabilsin.
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 2.5), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    line_color = "#4a3aa7"  # slot 7: violet -- ana figurden ayri, tek-seri renk

    for i, model_key in enumerate(MODEL_ORDER_S):
        ax = axes_flat[i]
        rows = data[model_key]
        x = [float(r["step"]) / 1e6 for r in rows]
        y = [float(r["Test_Affinity_Pearson"]) for r in rows]

        ax.plot(x, y, color=line_color, linewidth=1.2, alpha=0.85, zorder=2)
        ax.axvline(CHOSEN_STEP / 1e6, color="#e34948", linewidth=1.2,
                   linestyle="--", zorder=1, label="Chosen checkpoint (1.9M)")

        chosen_rows = [r for r in rows if abs(float(r["step"]) - CHOSEN_STEP) < 1]
        if chosen_rows:
            cy = float(chosen_rows[0]["Test_Affinity_Pearson"])
            ax.scatter([CHOSEN_STEP / 1e6], [cy], color="#e34948", s=28, zorder=3)

        ax.set_title(MODEL_LABEL_S[model_key], fontsize=8.5, fontweight="bold", linespacing=1.1)
        ax.tick_params(labelsize=8)

    legend_handles = [
        plt.Line2D([0], [0], color=line_color, linewidth=1.5, label="Test Affinity Pearson (per checkpoint)"),
        plt.Line2D([0], [0], color="#e34948", linewidth=1.5, linestyle="--", marker="o",
                   markersize=5, label="Chosen checkpoint (iter. 1,900,000)"),
    ]
    # 1x3 seritte tight_layout(rect=...) + supxlabel(y=...) carpisiyordu; acik
    # subplots_adjust ile yerlesim sabitlendi.
    fig.subplots_adjust(left=0.11, right=0.985, top=0.86, bottom=0.34, wspace=0.12)
    fig.supxlabel("Training step (millions)", fontsize=9.5, y=0.185)
    fig.supylabel("Test set Affinity Pearson r", fontsize=9.5, x=0.015)
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.01),
               ncol=2, fontsize=8, frameon=False)

    out_pdf = os.path.join(FIG_DIR, "figure_S_checkpoint_plateau.pdf")
    out_png = os.path.join(FIG_DIR, "figure_S_checkpoint_plateau.png")
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("yazildi:", out_pdf)
    print("yazildi:", out_png)


if __name__ == "__main__":
    make_figure_pose_dependence(os.path.join(MAKALE_DIR, "pose_perturbation", "pose_perturbation_eval_results_4model.csv"))
    make_figure_checkpoint_plateau(os.path.join(MAKALE_DIR, "checkpoint_analysis", "checkpoint_curves_from_wandb.csv"))
