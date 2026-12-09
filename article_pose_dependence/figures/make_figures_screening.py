#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_figures_screening.py
=========================
30 Kas 2026'da yazildi. Uc figurun deposunda UREten betigi yoktu, yalniz PNG vardi;
bunlar sifirdan yeniden kuruldu ve 4 kol -> 3 kol (PLIANT adlandirmasi) gecisi
yapildi:

  Fig 2  figure_dissociation_scatter.(pdf|png)
         CASF-2016 Pearson r (x) <-> tarama AUROC (y), DUD-E (A) + LIT-PCBA (B).
  Fig 4  figure_centering_artifact.(pdf|png)
         Delta AUROC (centered - original), DUD-E (A) + LIT-PCBA (B).
  Fig S2 figure_per_target_distribution.(pdf|png)
         Hedef bazli AUROC dagilimi (kutu + sacilmis nokta), DUD-E (A) + LIT-PCBA (B).

Veri (hepsi yerel):
  casf_bootstrap_ci_results.csv                   -- CASF Pearson r
  dude_results_original/dude_<kol>_targets.csv    -- 101 hedef, sutun roc_auc
  dude_results_centered/<kol>_centered.csv        -- 101 hedef, sutun ROC_AUC
  litpcba_results_{original,centered}/<kol>.csv   -- 124 satir; makale
                                                     15 (Target, Template) cifti
                                                     kullanir (asagidaki LIT15)

Palet: dataviz validate_palette.js ile dogrulandi (light, --pairs all, ucu de PASS).
ESKI mavi/sari/turuncu uclusu normal-gorus esiginden kaliyordu
(#eb6834 <-> #eda100 Delta E 13.7 < 15); sari yerine yesil kondu.
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
MAKALE_DIR = os.path.dirname(HERE)
FIG_DIR = os.path.join(MAKALE_DIR, "figures")
# Depo duzeni: Wilcoxon girdileri statistical_analysis/ altinda, CASF bootstrap
# ozeti figures/inputs/ altinda. Ikisi de ayni _read() ile okunuyor.
DATA_DIR = os.path.join(MAKALE_DIR, "statistical_analysis")
os.makedirs(FIG_DIR, exist_ok=True)

COLOR_BASELINE = "#2a78d6"   # blue
COLOR_ESM      = "#1baf7a"   # green
COLOR_PLIANT   = "#eb6834"   # orange
COLOR_RULE     = "#e34948"   # sans-serie: sans/sifir cizgisi

# Kol sirasi makale tablolariyla ayni: Baseline -> ESM -> PLIANT.
ARMS = [
    ("PLIANT-Baseline", COLOR_BASELINE, "o"),
    ("PLIANT-ESM",      COLOR_ESM,      "D"),
    ("PLIANT",          COLOR_PLIANT,   "s"),
]

CASF_KEY = {
    "PLIANT-Baseline": "NoESM_NoUW_baseline",
    "PLIANT-ESM":      "ESM_UW",
    "PLIANT":          "ESM_VG",
}
DUDE_FILES = {
    "PLIANT-Baseline": ("dude_results_original/dude_NoESM_NoUW_targets.csv",
                        "dude_results_centered/noESM_noUW_centered.csv"),
    "PLIANT-ESM":      ("dude_results_original/dude_ESM_UW_targets.csv",
                        "dude_results_centered/ESM_UW_centered.csv"),
    "PLIANT":          ("dude_results_original/dude_ESM_VG_targets.csv",
                        "dude_results_centered/ESM_VG_centered.csv"),
}
LIT_FILES = {
    "PLIANT-Baseline": ("litpcba_results_original/NoESM_NoUW.csv",
                        "litpcba_results_centered/noESM_noUW_centered.csv"),
    "PLIANT-ESM":      ("litpcba_results_original/ESM_UW.csv",
                        "litpcba_results_centered/ESM_UW_centered.csv"),
    "PLIANT":          ("litpcba_results_original/ESM_VG.csv",
                        "litpcba_results_centered/ESM_VG_centered.csv"),
}

# Makalenin LIT-PCBA sayilari 124 (Target, Template) satirinin tamamindan degil,
# tezin Tablo 4.8'indeki 15 secili ciftten gelir (litpcba_statistical_analysis.md).
LIT15 = [
    "ADRB2_4lde", "ALDH1_5l2n", "ESR1_ago_2qzo", "ESR1_ant_5ufx", "FEN1_5fv7",
    "GBA_2v3d", "IDH1_4umx", "KAT2A_5mlj", "MAPK1_4zzn", "MTORC1_4dri",
    "OPRK1_6b73", "PKM2_3gr4", "PPARG_3b1m", "TP53_3zme", "VDR_3a2j",
]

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


# ════════════════════════════════ veri okuma ═══════════════════════════════════

def _read(path, key_col, val_col, keep=None):
    """CSV'den {anahtar: deger}; keep verilirse yalniz o anahtarlar."""
    out = {}
    with open(os.path.join(DATA_DIR, path), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            k = row[key_col]
            if keep is not None and k not in keep:
                continue
            out[k] = float(row[val_col])
    return out


def load_all():
    """Uc kol icin DUD-E ve LIT-PCBA'nin orijinal/centered hedef vektorleri.

    Hedefler iki kosul arasinda ayni sirada eslestirilir (sozluk anahtari uzerinden),
    boylece centering farki hedef bazinda eslesik kalir.
    """
    casf = _read(os.path.join(os.pardir, "figures", "inputs",
                              "casf_bootstrap_ci_results.csv"), "model", "pearson_r")
    data = {}
    keep15 = set(LIT15)
    for arm, _, _ in ARMS:
        do, dc = DUDE_FILES[arm]
        lo, lc = LIT_FILES[arm]
        d_o = _read(do, "target", "roc_auc")
        d_c = _read(dc, "Target", "ROC_AUC")
        l_o = _read(lo, "Run_ID", "ROC_AUC", keep=keep15)
        l_c = _read(lc, "Run_ID", "ROC_AUC", keep=keep15)
        dk = sorted(set(d_o) & set(d_c))
        lk = sorted(set(l_o) & set(l_c))
        assert len(dk) == len(d_o) == len(d_c), (arm, "DUD-E hedefleri eslesmiyor")
        assert len(lk) == 15, (arm, "LIT-PCBA 15 cift bulunamadi", len(lk))
        data[arm] = {
            "casf": casf[CASF_KEY[arm]],
            "dude_orig": np.array([d_o[k] for k in dk]),
            "dude_cent": np.array([d_c[k] for k in dk]),
            "lit_orig":  np.array([l_o[k] for k in lk]),
            "lit_cent":  np.array([l_c[k] for k in lk]),
        }
    return data


def wilcoxon_greater(v):
    """Tek-yonlu, tek-orneklem Wilcoxon: AUROC > 0.5 (Bolum 2.8)."""
    return wilcoxon(v - 0.5, alternative="greater").pvalue


def report(data):
    print("--- kaynaktan dogrulama ---")
    for arm, _, _ in ARMS:
        d = data[arm]
        print("  %-16s CASF r=%.4f | DUD-E orig %.4f (p=%.3g) cent %.4f  d=%+.4f"
              " | LIT orig %.4f (p=%.3g) cent %.4f  d=%+.4f"
              % (arm, d["casf"],
                 d["dude_orig"].mean(), wilcoxon_greater(d["dude_orig"]),
                 d["dude_cent"].mean(), d["dude_cent"].mean() - d["dude_orig"].mean(),
                 d["lit_orig"].mean(), wilcoxon_greater(d["lit_orig"]),
                 d["lit_cent"].mean(), d["lit_cent"].mean() - d["lit_orig"].mean()))


# ═══════════════════════ Figure 2: ayrisma sacilim grafigi ═════════════════════

def make_figure_dissociation(data):
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.3), constrained_layout=True)

    panels = [
        (axes[0], "dude_orig", "DUD-E  (n = 101 targets)", "Virtual screening AUROC"),
        (axes[1], "lit_orig",  "LIT-PCBA  (n = 15 targets)", None),
    ]
    # Etiketlerin noktadan hangi yone kacacagi elle ayarlandi (carpismayi onlemek
    # icin; otomatik yerlesim uc noktada daha kotu sonuc veriyor).
    offsets = {
        "dude_orig": {"PLIANT-Baseline": (8, -11), "PLIANT-ESM": (9, 2), "PLIANT": (-9, 7)},
        "lit_orig":  {"PLIANT-Baseline": (8, -11), "PLIANT-ESM": (9, 2), "PLIANT": (-9, 7)},
    }

    for ax, key, title, ylabel in panels:
        ax.axhline(0.5, color=COLOR_RULE, linestyle="--", linewidth=1.2, zorder=1)
        for arm, color, marker in ARMS:
            x = data[arm]["casf"]
            y = data[arm][key].mean()
            ax.plot([x], [y], marker=marker, markersize=9, color=color,
                    markeredgecolor="white", markeredgewidth=1.0, linestyle="none",
                    label=arm, zorder=3)
            dx, dy = offsets[key][arm]
            ax.annotate(arm, (x, y), textcoords="offset points", xytext=(dx, dy),
                        fontsize=8, color="#0b0b0b",
                        ha="right" if dx < 0 else "left", va="center", zorder=4)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("CASF-2016 Pearson r")
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.set_xlim(0.72, 0.84)
        ax.set_xticks([0.74, 0.76, 0.78, 0.80, 0.82])
        ax.set_ylim(0.46, 0.60)
        ax.text(0.725, 0.503, "AUROC = 0.5 (random ranking)", fontsize=7.5,
                color=COLOR_RULE, va="bottom", zorder=4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.17), fontsize=9)
    for ax, letter in zip(axes, "AB"):
        ax.text(-0.14, 1.08, letter, transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top")

    _save(fig, "figure_dissociation_scatter")


# ═══════════════════════ Figure 4: merkezleme artefakti ════════════════════════

def make_figure_centering(data):
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.9), constrained_layout=True)

    panels = [
        (axes[0], "dude", "DUD-E  (n = 101 targets)", True),
        (axes[1], "lit",  "LIT-PCBA  (n = 15 targets)", False),
    ]
    for ax, key, title, show_ylabel in panels:
        # DUD-E'de poza kor kollarin farki TAM sifir (kayan nokta artigi ~1e-17,
        # yuvarlanmazsa etiket "-0.000" cikiyor). LIT-PCBA'da tam sifir DEGIL:
        # hedef basina en buyuk fark 1.4e-05 / 2.1e-05, ortalamada 1.1e-06 ve
        # 1.3e-06 -- raporlanan basamakta sifir, ama "birebir ayni" denemez.
        deltas = []
        for arm, _, _ in ARMS:
            d = data[arm][key + "_cent"].mean() - data[arm][key + "_orig"].mean()
            deltas.append(0.0 if abs(d) < 1e-4 else round(d, 6))
        print("   %-5s deltas (ham):" % key,
              ["%.3e" % (data[a]["%s_cent" % key].mean() - data[a]["%s_orig" % key].mean())
               for a, _, _ in ARMS])
        colors = [c for _, c, _ in ARMS]
        xs = np.arange(len(ARMS))
        ax.axhline(0.0, color="#52514e", linewidth=1.0, zorder=2)
        ax.bar(xs, deltas, width=0.58, color=colors, zorder=3)
        for x, d, color in zip(xs, deltas, colors):
            # Sifir fark cubuk olarak gorunmuyor; kolun rengi kaybolmasin diye
            # taban cizgisine cubuk genisliginde kalin bir parca konuyor.
            if d == 0.0:
                ax.plot([x - 0.29, x + 0.29], [0.0, 0.0], color=color,
                        linewidth=3.5, solid_capstyle="butt", zorder=4)
            ax.annotate("%+.3f" % d, (x, d), textcoords="offset points",
                        xytext=(0, 6), ha="center",
                        fontsize=8.5, fontweight="bold", zorder=5)
        ax.set_xticks(xs)
        ax.set_xticklabels([a for a, _, _ in ARMS], fontsize=8, rotation=12, ha="right")
        ax.set_ylim(-0.004, 0.108)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        if show_ylabel:
            ax.set_ylabel("Δ AUROC  (centered − original)")
        ax.grid(axis="x", visible=False)

    for ax, letter in zip(axes, "AB"):
        ax.text(-0.14, 1.10, letter, transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top")

    _save(fig, "figure_centering_artifact")


# ═══════════════ Figure S2: hedef bazli AUROC dagilimi ═════════════════════════

def make_figure_per_target(data):
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 3.3), constrained_layout=True)
    rng = np.random.default_rng(0)   # sacilma sabit: figur yeniden uretilince ayni

    panels = [
        (axes[0], "dude_orig", "DUD-E  (n = 101 targets)", True, True),
        (axes[1], "lit_orig",  "LIT-PCBA  (n = 15 targets)", False, False),
    ]
    for ax, key, title, show_ylabel, mark_sig in panels:
        xs = np.arange(len(ARMS))
        ax.axhline(0.5, color=COLOR_RULE, linestyle="--", linewidth=1.2, zorder=1)
        for x, (arm, color, _) in zip(xs, ARMS):
            v = data[arm][key]
            bp = ax.boxplot([v], positions=[x], widths=0.46, showfliers=False,
                            patch_artist=True, zorder=3)
            # Kutu saydam: dolu beyaz olunca IQR icindeki noktalar kutunun
            # arkasinda kaliyor ve dagilim oldugundan seyrek gorunuyordu.
            bp["boxes"][0].set(facecolor="none", edgecolor=color, linewidth=1.4)
            for part in ("whiskers", "caps"):
                for art in bp[part]:
                    art.set(color=color, linewidth=1.2)
            bp["medians"][0].set(color=color, linewidth=1.8)
            jitter = rng.uniform(-0.14, 0.14, size=len(v))
            ax.plot(x + jitter, v, linestyle="none", marker="o", markersize=2.6,
                    color=color, alpha=0.45, markeredgewidth=0, zorder=2)
            if mark_sig and wilcoxon_greater(v) < 0.05:
                # Yildizlar ortak bir yukseklikte; kutu basina farkli yukseklik
                # hem duzensiz goruyor hem de en ustteki nokta 1.0'a dayaninca
                # kirpiliyordu. Baslik hizasina konunca basligin yazisiyla
                # cakistigi icin eksenin icinde, 1.0'in hemen uzerinde duruyor.
                ax.annotate("*", (x, 1.02), ha="center", va="bottom",
                            fontsize=14, fontweight="bold", color=color, zorder=5)
        ax.set_xticks(xs)
        ax.set_xticklabels([a for a, _, _ in ARMS], fontsize=8, rotation=12, ha="right")
        ax.set_xlim(-0.6, len(ARMS) - 0.4)
        ax.set_ylim(0.0, 1.10)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        if show_ylabel:
            ax.set_ylabel("Per-target AUROC")
        ax.grid(axis="x", visible=False)

    # Sans cizgisinin etiketi kutularin arasina dusmesin diye panelin bos alt
    # bandina konuyor.
    axes[0].text(-0.56, 0.04, "– – –  AUROC = 0.5 (random ranking)", fontsize=7.5,
                 color=COLOR_RULE, va="bottom")
    axes[0].text(2.45, 0.04, "*  p < 0.05", fontsize=7.5, color="#52514e",
                 va="bottom", ha="right")
    for ax, letter in zip(axes, "AB"):
        ax.text(-0.14, 1.10, letter, transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top")

    _save(fig, "figure_per_target_distribution")


def _save(fig, stem):
    for ext in ("pdf", "png"):
        path = os.path.join(FIG_DIR, "%s.%s" % (stem, ext))
        fig.savefig(path, bbox_inches="tight")
        print("yazildi:", path)
    plt.close(fig)


if __name__ == "__main__":
    data = load_all()
    report(data)
    make_figure_dissociation(data)
    make_figure_centering(data)
    make_figure_per_target(data)
