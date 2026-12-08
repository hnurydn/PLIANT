#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_toc_graphic.py
===================
JCIM Table-of-Contents (TOC) graphic.

8 Aralik 2026'da bastan yazildi. Onceki surum (bak_20261208) iki sorun
tasiyordu:
  (1) y ekseni "screening performance" diye etiketliydi ama yuklenen veri
      pose_perturbation_eval_results.csv'nin Affinity_Pearson sutunuydu,
      yani kristal-poz afinite korelasyonu. Taramayla ilgisi yoktu.
  (2) Anlattigi hikaye ("poza duyarli mimarinin tarama basarisi poz
      bozuldukca cokuyor") makalenin su anki ana bulgusu degil.

Su anki bulgu, basligin kendisi: POZ AYRIMI VAR, TARAMA KAZANCI YOK.
Iki panel, ikisi de "kendi sans duzeyinin ne kadar ustunde" olcusunde:
  sol  - CASF-2016 docking power Rank-1, sans 24,43'un ustu (Tablo 5):
         poza duyarli varyant +47 puan, poza kor ablasyon tam sansta (0).
  sag  - DUD-E tarama AUROC, rastgele 0,500'un ustu (Tablo 6, Panel A):
         ayni poza duyarli varyant, kendi poza kor ablasyonunun ALTINDA.

Iki panelin tabani da kendi bos-model duzeyi oldugu icin cubuklar ayni
cinsten okunuyor. Eksende sayi yazmiyor (ACS TOC grafiginde belirli
sayisal sonuc istenmiyor); taban cizgisi her panelde etiketli.

SARTLAR BIRINCIL KAYNAKTAN DOGRULANDI (8 Ara 2026):
  - ACS "Guidelines for Table of Contents/Abstract Graphics", 28 Sub 2024:
    "fit in an area no larger than 3.25 inches by 1.75 inches (approx. 8.25 cm
    by 4.45 cm)"; "Use a sans serif font type such as Helvetica, preferably at
    8 pt. but no smaller than 6 pt."; "TIF at 300 dpi for color"; "should give
    the reader a quick visual impression of the essence of the manuscript
    WITHOUT PROVIDING SPECIFIC RESULTS"; metin "labeling" ile sinirli, uzun
    cumle yok; grafik ozgun olmali ve metin icinde zaten gecen bir sekil
    secilmemeli; "Label the graphic 'For Table of Contents Only' and provide
    it on the last page of the submitted manuscript."
  - JCIM yazar kilavuzu (9 Kas 2026), Appendix 2: renkli sanat 300 dpi;
    "Helvetica or Arial fonts work well"; cizgiler >= 0,5 pt.
Buna gore: tam 8,25 x 4,45 cm, butun yazilar 8 pt Arial, TIFF 300 dpi RGB.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MAKALE_DIR = os.path.dirname(HERE)
FIG_DIR = os.path.join(MAKALE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

RENK_KOR = "#2a78d6"      # poza kor ablasyon
RENK_POZ = "#eb6834"      # poza duyarli varyant
RENK_CIZGI = "#52514e"
RENK_SOLUK = "#8c8a85"

CM_TO_IN = 1 / 2.54
W_CM, H_CM = 8.25, 4.45

# --- Gercek degerler (makale Tablo 5 ve Tablo 6, Panel A; 700k adim, tohum 42)
RANK1_POZ, RANK1_KOR, RANK1_SANS = 71.48, 24.43, 24.43
AUROC_POZ, AUROC_KOR, AUROC_RASTGELE = 0.545, 0.640, 0.500

YAZI = {"fontname": "Arial"}


def panel(ax, kor, poz, bos, tavan, taban_etiket, baslik):
    """Cubuklar bos-model duzeyinin ustunde; taban cizgisi = bos model."""
    yuk = [kor - bos, poz - bos]
    ax.bar([0, 1], yuk, width=0.5, color=[RENK_KOR, RENK_POZ],
           zorder=3, linewidth=0)
    for x, h in zip((0, 1), yuk):
        if h <= tavan * 0.01:                       # tam sansta: gorunur stub
            ax.plot([x - 0.25, x + 0.25], [0, 0], color=RENK_KOR,
                    linewidth=2.0, solid_capstyle="butt", zorder=4)
            ax.text(x, tavan * 0.045, "at chance", fontsize=8,
                    color=RENK_SOLUK, ha="center", va="bottom", **YAZI)
    ax.axhline(0, color=RENK_CIZGI, linewidth=0.9, zorder=2)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-tavan * 0.06, tavan)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["pose-\nblind", "pose-\naware"], fontsize=8, **YAZI)
    ax.set_yticks([])
    ax.set_ylabel(taban_etiket, fontsize=8, color=RENK_SOLUK, labelpad=1,
                  **YAZI)
    ax.set_title(baslik, fontsize=8, color=RENK_CIZGI, pad=4,
                 fontweight="bold", **YAZI)
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", length=0)


def main():
    fig, axes = plt.subplots(
        1, 2, figsize=(W_CM * CM_TO_IN, H_CM * CM_TO_IN), dpi=300)
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")

    panel(axes[0], RANK1_KOR, RANK1_POZ, RANK1_SANS, tavan=56.0,
          taban_etiket="above chance", baslik="picks the right pose")
    panel(axes[1], AUROC_KOR, AUROC_POZ, AUROC_RASTGELE, tavan=0.168,
          taban_etiket="above random", baslik="ranks the right ligand")

    fig.subplots_adjust(left=0.085, right=0.975, top=0.86, bottom=0.22,
                        wspace=0.40)

    out_png = os.path.join(FIG_DIR, "toc_graphic.png")
    out_tiff = os.path.join(FIG_DIR, "toc_graphic.tiff")
    fig.savefig(out_png, dpi=300, facecolor="white")
    fig.savefig(out_tiff, dpi=300, facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)

    from PIL import Image
    # Baskida alfa kanali sorun cikarabilir: beyaz zemine duzlestirip RGB yaz.
    im = Image.open(out_tiff)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        zemin = Image.new("RGB", im.size, (255, 255, 255))
        zemin.paste(im, mask=im.split()[-1])
        zemin.save(out_tiff, compression="tiff_lzw", dpi=(300, 300))
    im = Image.open(out_tiff)
    print("yazildi: %s  px=%s  cm=(%.2f, %.2f)"
          % (out_tiff, im.size, im.size[0] / 300 * 2.54, im.size[1] / 300 * 2.54))
    print("yazildi: %s" % out_png)


if __name__ == "__main__":
    main()
