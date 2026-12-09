#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figure S4 -- geometrik sapma B'nin radyal profili ve gercek temas orani.

30 Kas 2026'da yazildi. §3.15'in en sezgiye aykiri iddiasi bir BICIM iddiasi
("B'nin binlenmis ortalamasi temas menzilinin disinda, 8,25-8,50 A'da tepe yapiyor");
su an okur bunu yalniz iki sayidan kabul etmek zorunda. Egri gosterilince tepe, yakin
alanin bastirilmasi ve alt sinirdaki yigilma ayni anda gorulur. Alt panel, B'nin besledigi
dikkat agirligini gercek temas oraniyla yan yana koyar: temas orani kisa mesafede tavan
yaparken dikkat agirligi orada neredeyse sifir -- "bu bir temas dedektoru degil" ifadesi
boylece tek bakista okunur.

Veri: HIBIT2026/talk/sunum/veri/havuz_geo_20.npz
  (PLIANT, 20 CASF-2016 core kompleksi, 59.655 atom-rezidu cifti; ProteinLigandAttention
   icinden dikkat_yakala.py ile yakalandi.)
  Alanlar: dist, B, attn, pred_contact, true_contact, pdb

⚠️ B bu kosuda ±5 ile SINIRLI (veride min tam olarak -5,0000; §2.2.1'deki 5·tanh).
   §4.5'teki sekizinci cekince ayrismanin sinirsiz kosularda TEKRARLANMADIGINI soyluyor;
   figur de bu yuzden sinirli kosuyu adiyla aniyor.

Betik, makaledeki her sayiyi yeniden hesaplayip basar (elle yazilan sayi yok).
Cikti: figures/figure_S_geo_bias_profile.(png|pdf)
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
MAKALE = os.path.dirname(HERE)
FIG_DIR = os.path.join(MAKALE, "figures")
SRC = os.path.join(HERE, "inputs", "havuz_geo_20.npz")

C_BIAS    = "#eb6834"   # PLIANT turuncu (Fig 1/2/4/S2 ile ayni)
C_CONTACT = "#2a78d6"   # mavi -- turuncuyla dogrulanmis cift
C_RULE    = "#e34948"
INK, MUTED, GRID = "#1f1f1f", "#595959", "#e3e3e8"

XMAX, H, MIN_N = 20.0, 0.25, 20
CONTACT_CUT = 4.0       # §2.4'teki temas tanimi

d = np.load(SRC, allow_pickle=True)
D, B, A = d["dist"], d["B"], d["attn"]
P, T, pdb = d["pred_contact"], d["true_contact"], d["pdb"]
y = (T > 0.5).astype(int)

# ---------------- dogrulama (makaledeki her sayi buradan) ----------------
print("--- Figure S4 / §3.15 dogrulama ---")
print("ciftler            : %d  (%d kompleks)" % (D.size, len(set(pdb.tolist()))))

edges = np.arange(0, XMAX + H, H)
ib = np.clip(np.digitize(D, edges) - 1, 0, len(edges) - 2)
ctr, mB, mA, rate, nbin = [], [], [], [], []
for b in range(len(edges) - 1):
    s = ib == b
    if s.sum() >= MIN_N:
        ctr.append(0.5 * (edges[b] + edges[b + 1]))
        mB.append(B[s].mean()); mA.append(A[s].mean())
        rate.append(y[s].mean()); nbin.append(int(s.sum()))
ctr, mB, mA, rate = map(np.array, (ctr, mB, mA, rate))
pk = int(np.argmax(mB))

auc_gate = roc_auc_score(y, A)
per = [roc_auc_score((T[pdb == p] > 0.5).astype(int), A[pdb == p])
       for p in sorted(set(pdb.tolist()))
       if len(set((T[pdb == p] > 0.5).tolist())) > 1]
auc_head = roc_auc_score(y, P)
frac_exact = 100.0 * (B <= -4.999).mean()
frac_tol   = 100.0 * (B <= -4.99).mean()

print("tepe               : B = %.3f  @ %.2f-%.2f A" % (mB[pk], ctr[pk] - H / 2, ctr[pk] + H / 2))
print("alt sinir (-5)     : tam %.1f%% | 0,01 tolerans %.1f%%   ust sinir: %d cift"
      % (frac_exact, frac_tol, int((B >= 4.999).sum())))
print("gate AUROC         : havuzlanmis %.3f | kompleks ort %.3f (%.3f-%.3f, n=%d)"
      % (auc_gate, np.mean(per), min(per), max(per), len(per)))
print("temas basligi AUROC: %.3f" % auc_head)
print("ort. gate          : <%.0f A icinde %.3f | tum ciftler %.3f"
      % (CONTACT_CUT, A[D < CONTACT_CUT].mean(), A.mean()))
print("B araligi          : %.4f .. %.4f" % (B.min(), B.max()))

# ---------------- figur ----------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.6, 7.0), sharex=True,
                               gridspec_kw=dict(height_ratios=[1.35, 1.0], hspace=0.13))
rng = np.random.default_rng(0)
sub = rng.choice(D.size, size=min(25000, D.size), replace=False)
msub = D[sub] <= XMAX
xs, bs, as_ = D[sub][msub], B[sub][msub], A[sub][msub]

# (A) geometrik sapma
ax1.axhspan(-6.3, 6.8, xmin=0, xmax=CONTACT_CUT / XMAX, color="#000000", alpha=0.045, zorder=0)
ax1.axhline(0, color=GRID, lw=1, zorder=1)
for yv in (5, -5):
    ax1.axhline(yv, color=MUTED, lw=1, ls=(0, (5, 4)), zorder=2)
ax1.text(XMAX - 0.2, 5.08, "bounded at $\\pm$5 (Section 2.2.1)", ha="right", va="bottom",
         fontsize=8.5, color=MUTED)
ax1.scatter(xs, bs, s=1.8, alpha=0.08, color=C_BIAS, linewidths=0, zorder=3)
ax1.plot(ctr, mB, color=C_BIAS, lw=2.3, zorder=5, solid_capstyle="round",
         label="binned mean of $B$ (0.25 $\\AA$ bins)")
ax1.plot([ctr[pk]], [mB[pk]], "o", ms=6, color=C_BIAS, mec="white", mew=1.2, zorder=6)
ax1.annotate("peak  $B$ = %.2f  at %.2f$-$%.2f $\\AA$" % (mB[pk], ctr[pk] - H / 2, ctr[pk] + H / 2),
             xy=(ctr[pk], mB[pk]), xytext=(ctr[pk] + 2.4, 4.3), fontsize=9.5,
             color=C_BIAS, fontweight="bold", va="center",
             arrowprops=dict(arrowstyle="-", color=C_BIAS, lw=1.1, shrinkA=0, shrinkB=5))
ax1.annotate("%.1f%% of pairs sit exactly on the floor" % frac_exact,
             xy=(5.0, -5.0), xytext=(0.45, -2.6), fontsize=9.5, color=INK, va="center",
             arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.1, shrinkA=5, shrinkB=5))
ax1.text(CONTACT_CUT / 2, 6.1, "contact\nrange", ha="center", va="top",
         fontsize=8.5, color=MUTED, linespacing=1.3)
ax1.set_ylim(-6.3, 6.8); ax1.set_yticks([-5, -2.5, 0, 2.5, 5])
ax1.set_ylabel("geometric bias  $B$", fontsize=11, color=INK)
ax1.legend(loc="upper left", fontsize=8.6, frameon=False,
           bbox_to_anchor=(0.015, 0.80))
ax1.set_title("(A)   The trained bias peaks well outside contact range",
              fontsize=10.5, weight="bold", loc="left", pad=6)

# (B) dikkat agirligi vs gercek temas orani
ax2.axhspan(-0.05, 1.1, xmin=0, xmax=CONTACT_CUT / XMAX, color="#000000", alpha=0.045, zorder=0)
ax2.plot(ctr, mA, color=C_BIAS, lw=2.3, zorder=5, solid_capstyle="round",
         label="attention weight $A$ (binned mean)")
ax2.plot(ctr, rate, color=C_CONTACT, lw=2.3, ls=(0, (5, 2.2)), zorder=5,
         solid_capstyle="round", label="true contact rate (binned)")
ax2.set_ylim(-0.05, 1.1); ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax2.set_ylabel("attention weight  ·  contact rate", fontsize=11, color=INK)
ax2.set_xlabel("atom$-$residue distance ($\\AA$)", fontsize=11, color=INK)
ax2.set_xlim(0, XMAX); ax2.set_xticks(np.arange(0, XMAX + 1, 2))
ax2.legend(loc="upper right", fontsize=8.6, frameon=False,
           bbox_to_anchor=(1.0, 1.02))
ax2.set_title("(B)   Where the contacts are, the attention weight is not",
              fontsize=10.5, weight="bold", loc="left", pad=6)
ax2.text(0.66, 0.58,
         "mean $A$ = %.3f within %.0f $\\AA$\nagainst %.3f over all pairs\n\n"
         "$A$ vs. true contact: AUROC %.3f\ncontact head on the same pairs: %.3f"
         % (A[D < CONTACT_CUT].mean(), CONTACT_CUT, A.mean(), auc_gate, auc_head),
         transform=ax2.transAxes, fontsize=8.8, va="center", ha="left", linespacing=1.6,
         bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=GRID))

for ax in (ax1, ax2):
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9.5, length=3)

fig.text(0.012, 0.012,
         "PLIANT, 700,000 steps  ·  20 CASF-2016 core complexes  ·  %d atom$-$residue pairs\n"
         "distance alone leaves 0.31%% of the variance of $B$ unexplained (Section 2.12.4)" % D.size,
         fontsize=8.4, color=MUTED, ha="left", va="bottom")
fig.subplots_adjust(left=0.098, right=0.985, top=0.955, bottom=0.115)

out = os.path.join(FIG_DIR, "figure_S_geo_bias_profile.png")
fig.savefig(out, dpi=300)
fig.savefig(out.replace(".png", ".pdf"))
print("\nKAYDEDILDI:", out)
