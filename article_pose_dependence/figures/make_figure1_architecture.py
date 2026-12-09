# -*- coding: utf-8 -*-
"""Figure 1 -- uc cekirdek kolun mimari semasi (poz duyarliliginin kaynagi).

30 Kas 2026'da SIFIRDAN yazildi. Depoda yalniz PNG vardi (figure_architecture_asymmetry.png,
17 Agu), ureten kaynak yoktu; ustelik o gorsel kodla VE makalenin kendi metniyle celisiyordu:

  1. Panel B'de bir "Cross-Modal Gating" kutusu vardi -- ESM_UW'da gating_network YOK
     (Scripts/models/ESM_UW/layers_esm2.py; grep bos). 29 Kas'ta BASLIK duzeltilmisti,
     gorsel duzeltilmemisti.
  2. Iki ayri girdi kulesi ciziliyordu (protein grafi -> h_struct, ESM-2 -> h_seq).
     Kodda TEK rezidu girdisi var: ESM kollarinda dugum ozelligi ESM gommesinin kendisi,
     ve `structural_features = esm_features.clone()` (ESM_VG:331-332) -- h_struct,
     h_ESM'in klonu olarak basliyor, ayri bir kaynak degil.
  3. CMG, EGNN'den SONRA tek bir fuzyon kutusu olarak ciziliyordu. Kodda EGNN'in ICINDE,
     her guncelleme yinelemesinde calisiyor ve guncellenmis durumu GUNCELLENMEMIS ESM
     gommesine karsi harmanliyor (ESM_VG:361-364) -- kapili bir artik baglanti.
     Makale govdesi (satir ~2042) bunu zaten DOGRU anlatiyor; celisen tek sey figurdu.
  4. Dikkat formulu "S = QK^T/sqrt(d_k)" yaziyordu. Kodda sqrt(d_k) bolmesi yok ve
     agirlik per-cift SIGMOID: ESM_UW `torch.sigmoid(matmul(q,k))`,
     ESM_VG `torch.sigmoid(attn + geo_bias)` -- rezidüler arasi softmax yarisi DEGIL
     (makale 2.12.4 de boyle diyor).

Kullanicinin karari (30 Kas): kapi, EGNN kutusunun ICINDE tek seferde gosterilsin,
"her yinelemede" notu altyazida kalsin -- sadelik tercih edildi.

Kaynak dosyalar (hepsi dogrulandi):
  Scripts/models/baseline_noESM_noUW/chemutils.py:235 feature = BLOSUM62[residue_type] (20-d)
  Scripts/models/baseline_noESM_noUW/layers.py:263   res_embedding = Linear(20 -> f)
  Scripts/models/ESM_UW/layers_esm2.py:262           LayerNorm(512) + Linear(512 -> f), kapi YOK
  Scripts/models/ESM_VG/layers_esm2_vector_gating.py:309 gating_network ; :331-364 CMG dongusu
  Scripts/models/ESM_VG/layers_esm2_vector_gating.py:167-178 RBF(0-15 A, 32) + yon -> geo_bias
  makale/manuscript_draft_v1.md:244-245 ESM-2 1280 -> 512 (PCA) ; :888-899 B tanimi

Cikti: figures/figure_architecture_asymmetry.(png|pdf)
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(os.path.dirname(HERE), "figures")

# Kol renkleri Fig 2/4/S2 ile ayni (validate_palette.js ile dogrulanmis uclu).
C_BASELINE = "#2a78d6"
C_ESM      = "#1baf7a"
C_PLIANT   = "#eb6834"
C_GEO      = "#e34948"

STYLES = {
    "protein": dict(fc="#eaf2fc", ec="#2a78d6"),
    "ligand":  dict(fc="#e7f7f1", ec="#1baf7a"),
    "gate":    dict(fc="#fdeee7", ec="#eb6834"),
    "geo":     dict(fc="#fdeaea", ec="#e34948"),
    "out":     dict(fc="#f0f0f0", ec="#6e6e6e"),
    "dead":    dict(fc="#f7f7f7", ec="#b0b0b0"),
}

# ---- satir yukseklikleri (hepsi panelde ayni; karsilastirilabilirlik icin) ----
Y_BANNER = (94, 100)
Y_BADGE  = (86.5, 93)
Y_INPUT  = (71, 84)
Y_ENC    = (53, 69)
Y_REP    = (44, 51)
Y_ATT    = (21, 40)
Y_OUT    = (7, 17)


def box(ax, x0, x1, y0, y1, text, style="out", fs=7.6, bold_first=False, dashed=False):
    st = STYLES[style]
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                       boxstyle="round,pad=0,rounding_size=1.6",
                       linewidth=1.25, facecolor=st["fc"], edgecolor=st["ec"],
                       linestyle=(0, (4, 2)) if dashed else "solid", zorder=2)
    ax.add_patch(p)
    if bold_first:
        head, _, rest = text.partition("\n")
        ax.text((x0 + x1) / 2, y1 - (y1 - y0) * 0.26, head, ha="center", va="center",
                fontsize=fs + 0.7, weight="bold", zorder=3)
        if rest:
            ax.text((x0 + x1) / 2, y0 + (y1 - y0) * 0.33, rest, ha="center", va="center",
                    fontsize=fs - 0.3, zorder=3, linespacing=1.45)
    else:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center",
                fontsize=fs, zorder=3, linespacing=1.45)


def arrow(ax, xy_from, xy_to, color="#333333", dashed=False, lw=1.3):
    ax.add_patch(FancyArrowPatch(xy_from, xy_to, arrowstyle="-|>",
                                 mutation_scale=11, linewidth=lw, color=color,
                                 linestyle=(0, (3.5, 2.5)) if dashed else "solid",
                                 shrinkA=0, shrinkB=0, zorder=4))


def cross(ax, x, y, s=1.9, color="#b0b0b0"):
    """'okunmuyor' isareti -- yazi tipine bagli kalmamak icin elle cizildi."""
    ax.plot([x - s, x + s], [y - s, y + s], color=color, lw=1.6, zorder=5)
    ax.plot([x - s, x + s], [y + s, y - s], color=color, lw=1.6, zorder=5)


def panel(ax, which):
    ax.set_xlim(0, 100); ax.set_ylim(4.5, 100.5); ax.axis("off")

    title, accent, coord_read = {
        "A": ("(A)  PLIANT-Baseline", C_BASELINE, False),
        "B": ("(B)  PLIANT-ESM", C_ESM, False),
        "C": ("(C)  PLIANT", C_PLIANT, True),
    }[which]

    # --- baslik serisi ---
    ax.add_patch(Rectangle((0, Y_BANNER[0]), 100, Y_BANNER[1] - Y_BANNER[0],
                           facecolor=accent, edgecolor="none", zorder=2))
    ax.text(50, (Y_BANNER[0] + Y_BANNER[1]) / 2, title, ha="center", va="center",
            fontsize=11.5, weight="bold", color="white", zorder=3)

    # --- ligand koordinati rozeti ---
    badge = ("Ligand 3-D coordinates are read,\nthrough the geometric bias of Vector Attention"
             if coord_read else
             "Ligand 3-D coordinates are not read by any module\n(pose-blind by construction)")
    box(ax, 2, 98, Y_BADGE[0], Y_BADGE[1], badge,
        style="geo" if coord_read else "dead", fs=8.1)

    # --- girdiler ---
    res_in = ("Pocket residues\nBLOSUM62 substitution profile (20-d)"
              if which == "A" else
              "Pocket residues\nESM-2 embedding\n1280 $\\rightarrow$ 512 (PCA), LayerNorm")
    box(ax, 2, 52, Y_INPUT[0], Y_INPUT[1], res_in, style="protein", fs=8.0, bold_first=True)
    box(ax, 57, 98, Y_INPUT[0], Y_INPUT[1], "Ligand graph\n2-D topology\n(no coordinates)",
        style="ligand", fs=8.0, bold_first=True)

    # --- kodlayicilar ---
    if which == "C":
        box(ax, 2, 52, Y_ENC[0], Y_ENC[1], "", style="protein")
        ax.text(27, Y_ENC[1] - 2.6, "ProteinEGNN", ha="center", va="center",
                fontsize=8.7, weight="bold", zorder=3)
        ax.text(27, Y_ENC[1] - 6.2, "message passing over the pocket graph\n"
                                    "(uses protein coordinates)",
                ha="center", va="center", fontsize=7.0, zorder=3, linespacing=1.4)
        box(ax, 5, 49, Y_ENC[0] + 1.6, Y_ENC[1] - 8.4,
            "Cross-Modal Gating\n"
            "$z=\\sigma(W[\\,h_{struct};\\,h_{ESM}\\,])$\n"
            "$h=z\\odot h_{struct}+(1-z)\\odot h_{ESM}$",
            style="gate", fs=7.3, bold_first=True)
    else:
        sub = ("message passing over the pocket graph\n(uses protein coordinates)"
               if which == "A" else
               "message passing over the pocket graph\n(uses protein coordinates)\n"
               "no gate: the structural branch alone is returned")
        box(ax, 2, 52, Y_ENC[0], Y_ENC[1], "ProteinEGNN\n" + sub,
            style="protein", fs=8.0, bold_first=True)
    box(ax, 57, 98, Y_ENC[0], Y_ENC[1], "LigandGAT\ngraph attention over\nligand topology",
        style="ligand", fs=8.0, bold_first=True)

    # --- temsiller ---
    box(ax, 9, 45, Y_REP[0], Y_REP[1], "$h_{res}$   (pocket residues)", style="protein", fs=7.8)
    box(ax, 62, 93, Y_REP[0], Y_REP[1], "$h_{lig}$   (ligand atoms)", style="ligand", fs=7.8)

    # --- dikkat satiri ---
    if coord_read:
        box(ax, 1, 29, Y_ATT[0], Y_ATT[1],
            "Ligand 3-D\ncoordinates\n$(x,y,z)$\n\ndistance $d$,\ndirection $\\hat{u}$",
            style="geo", fs=7.5)
        box(ax, 33, 99, Y_ATT[0], Y_ATT[1],
            "Vector Attention\n"
            "$A=\\sigma(QK^{\\top}+B)$\n"
            "$B=f_b([\\,\\mathrm{RBF}_{32}(d),\\ \\hat{u}\\,])$\n"
            "per-pair sigmoid, not a softmax over residues",
            style="gate", fs=7.9, bold_first=True)
        arrow(ax, (29, 30.5), (33, 30.5), color=C_GEO, lw=1.7)
        ax.text(31, 33.4, "$B$", ha="center", va="bottom", fontsize=8.2, color=C_GEO,
                weight="bold", zorder=5)
    else:
        box(ax, 1, 29, Y_ATT[0], Y_ATT[1],
            "Ligand 3-D\ncoordinates\n$(x,y,z)$\n\npresent in the\ndataset, read by\nno module",
            style="dead", fs=7.5, dashed=True)
        box(ax, 33, 99, Y_ATT[0], Y_ATT[1],
            "Cross-Attention\n"
            "$A=\\sigma(QK^{\\top})$\n"
            "no geometric bias\n"
            "per-pair sigmoid, not a softmax over residues",
            style="out", fs=7.9, bold_first=True)
        arrow(ax, (29, 30.5), (32.4, 30.5), color="#b0b0b0", dashed=True, lw=1.4)
        cross(ax, 30.8, 30.5)

    # --- ciktilar ---
    box(ax, 16, 84, Y_OUT[0], Y_OUT[1],
        "Model outputs\ncontact map  ·  ligand distance  ·  affinity", style="out",
        fs=8.0, bold_first=True)

    # --- oklar ---
    arrow(ax, (27, Y_INPUT[0]), (27, Y_ENC[1]))
    arrow(ax, (77.5, Y_INPUT[0]), (77.5, Y_ENC[1]))
    arrow(ax, (27, Y_ENC[0]), (27, Y_REP[1]))
    arrow(ax, (77.5, Y_ENC[0]), (77.5, Y_REP[1]))
    arrow(ax, (27, Y_REP[0]), (45, Y_ATT[1]))
    arrow(ax, (77.5, Y_REP[0]), (80, Y_ATT[1]))
    arrow(ax, (66, Y_ATT[0]), (50, Y_OUT[1]))


fig, axes = plt.subplots(1, 3, figsize=(16.8, 9.0))
for ax, which in zip(axes, "ABC"):
    panel(ax, which)

fig.suptitle("Where ligand geometry enters, and where it does not: the three core variants",
             fontsize=14, weight="bold", y=0.985)

key = (
    "Two design choices separate the variants, and they are present or absent together.\n"
    "Cross-Modal Gating (CMG) keeps the ESM-2 embedding reachable after message passing; "
    "it is applied at every update iteration and is shown once here.\n"
    "Vector Attention (VA) injects ligand geometry through the per-pair bias $B$.   "
    "(A) has neither.   (B) has neither, and its ESM-2 embedding enters as a plain residue "
    "feature.   (C) has both, and is the only pose-aware variant.")
fig.text(0.5, 0.025, key, ha="center", va="bottom", fontsize=9.0, linespacing=1.7,
         bbox=dict(boxstyle="round,pad=0.6", facecolor="#f7f7f7", edgecolor="#cccccc"))

fig.subplots_adjust(left=0.012, right=0.988, top=0.945, bottom=0.135, wspace=0.07)
out = os.path.join(FIG_DIR, "figure_architecture_asymmetry.png")
fig.savefig(out, dpi=300)
fig.savefig(out.replace(".png", ".pdf"))
print("KAYDEDILDI:", out)
print("\nFigurde gecen, koddan dogrulanmis olgular:")
print("  baseline rezidu girdisi : BLOSUM62 satiri (20-d)  [baseline_noESM_noUW/chemutils.py:235]")
print("  ESM kollari rezidu girdisi: LayerNorm(512)+Linear(512 -> f)")
print("  CMG                     : YALNIZ ESM_VG        [layers_esm2_vector_gating.py:309]")
print("  CMG yeri                : ProteinEGNN icinde, her yinelemede  [:361-364]")
print("  dikkat agirligi         : per-cift sigmoid, sqrt(d_k) YOK")
print("  geometrik sapma B       : MLP([RBF(0-15 A, 32), yon])         [:167-178]")
