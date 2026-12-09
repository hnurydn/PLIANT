# -*- coding: utf-8 -*-
"""Case-study contact-map figure (Figure 5) for the manuscript.

30 Kas 2026 revizyonu: dort model sutunu -> uc cekirdek kol, PLIANT adlandirmasi.
  - `v4_Projection` sutunu CIKARILDI (makale metni ve basligi uc kol anlatiyor).
  - Kol sirasi makale tablolariyla ayni: PLIANT-Baseline -> PLIANT-ESM -> PLIANT
    (bkz. scripts/make_figures_screening.py ARMS).
  - Satir etiketlerine protein adi eklendi (figur tek basina okunsun diye).
Palet: isi haritalari SIRALI paletler (gri-siyah = deneysel, sari-kahve = tahmin);
30 Kas'taki kategorik palet duzeltmesi buraya dokunmuyor.
Betik calisirken makaleyle karsilastirilacak dogrulama satirlarini basar.
"""
import os
import numpy as np, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_auc_score, precision_recall_curve

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
d = np.load(os.path.join(HERE, "inputs", "case_study_contacts.npz"))

TARGETS = [("3o9i", "HIV-1 protease"),
           ("3utu", "Thrombin"),
           ("1pxn", "CDK2")]
MODELS = [("NoESM_NoUW", "PLIANT-Baseline"),
          ("ESM_UW", "PLIANT-ESM"),
          ("ESM_VG", "PLIANT")]


def res_overlap(true, pred):
    """Tezin Tablo 4.10 olcutu: top-N temas rezidusu ortusmesi."""
    true_res = set(np.where((true > 0.5).any(axis=0))[0].tolist())
    N = len(true_res)
    score = pred.max(axis=0)
    top = set(np.argsort(-score)[:N].tolist())
    return len(true_res & top), N


def best_f1(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = np.divide(2 * pr * rc, pr + rc, out=np.zeros_like(pr), where=(pr + rc) > 0)
    return float(np.max(f1))


print("--- Figure 5 dogrulama (makaledeki sayilarla karsilastir) ---")
print("%-16s %-8s %8s %8s %9s" % ("model", "target", "AUROC", "F1_opt", "n_contact"))
stats = {}
for t, _pname in TARGETS:
    y = (d["true__%s" % t] > 0.5).astype(int).ravel()
    for key, _ in MODELS:
        p = d["pred__%s__%s" % (key, t)].ravel().astype(float)
        au = roc_auc_score(y, p)
        f1 = best_f1(y, p)
        tp, N = res_overlap(d["true__%s" % t], d["pred__%s__%s" % (key, t)])
        stats[(key, t)] = (au, f1, tp, N)
        print("%-16s %-8s %8.4f %8.4f %9d   res %d/%d (%d%%)"
              % (key, t, au, f1, y.sum(), tp, N, round(100*tp/N)))

# Makale govdesinin tasidigi araliklar burada hesaplanir, elle yazilmaz.
print("\n--- kol basina aralik (govde metni bunlari kullanir) ---")
for key, label in MODELS:
    aus = [stats[(key, t)][0] for t, _ in TARGETS]
    f1s = [stats[(key, t)][1] for t, _ in TARGETS]
    pcs = [round(100 * stats[(key, t)][2] / stats[(key, t)][3]) for t, _ in TARGETS]
    res = ["%d/%d" % (stats[(key, t)][2], stats[(key, t)][3]) for t, _ in TARGETS]
    print("%-16s AUROC %.3f-%.3f  F1 %.3f-%.3f  residues %s (%d-%d%%)"
          % (label, min(aus), max(aus), min(f1s), max(f1s),
             ", ".join(res), min(pcs), max(pcs)))

# ---------------- figure ----------------
cmap_true = LinearSegmentedColormap.from_list("t", ["#f7f7f7", "#1a1a1a"])
cmap_pred = LinearSegmentedColormap.from_list("p", ["#f7f7f7", "#f4d06f", "#e8871a", "#7f2704"])

ncol = len(MODELS) + 1
fig, axes = plt.subplots(len(TARGETS), ncol,
                         figsize=(2.15 * ncol, 2.35 * len(TARGETS)))

for r, (t, pname) in enumerate(TARGETS):
    true = d["true__%s" % t]
    ax = axes[r, 0]
    ax.imshow(true, cmap=cmap_true, aspect="auto", vmin=0, vmax=1,
              interpolation="nearest")
    ax.set_ylabel("%s (%s)\nligand atoms" % (pname, t), fontsize=9)
    if r == 0:
        ax.set_title("Experimental\ncontacts", fontsize=9.5, weight="bold")
    ax.set_xticks([]); ax.set_yticks([])

    for cidx, (key, label) in enumerate(MODELS, start=1):
        p = d["pred__%s__%s" % (key, t)]
        ax = axes[r, cidx]
        ax.imshow(p, cmap=cmap_pred, aspect="auto", vmin=0, vmax=1,
                  interpolation="nearest")
        au, f1, tp, N = stats[(key, t)]
        ax.set_xlabel("AUROC %.3f   F1 %.3f\nresidues %d/%d (%d%%)"
                      % (au, f1, tp, N, round(100 * tp / N)), fontsize=7.5)
        if r == 0:
            ax.set_title(label, fontsize=9.5, weight="bold")
        ax.set_xticks([]); ax.set_yticks([])

for r, (t, _pname) in enumerate(TARGETS):
    axes[r, 0].set_xlabel("pocket residues", fontsize=7.5)

fig.suptitle("Predicted protein–ligand contact maps, three CASF-2016 complexes",
             fontsize=11, weight="bold", y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.97])
out = os.path.join(HERE, "figure_case_study_contacts.png")
fig.savefig(out, dpi=300)
fig.savefig(out.replace(".png", ".pdf"))
print("\nKAYDEDILDI:", out)
