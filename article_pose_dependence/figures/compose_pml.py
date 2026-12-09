# -*- coding: utf-8 -*-
"""PyMOL render'larini figurde birlestirir (Figure 6 / Figure S3).

Kullanim: compose_pml.py <out> <t1> [t2 ...]

30 Kas 2026 revizyonu: dort model sutunu -> uc cekirdek kol, PLIANT adlandirmasi;
satir etiketlerine protein adi eklendi (Figure 5 ile ayni).
UYARI: `struct/` altindaki panel render'lari ve girdi yapilari diskte yoktu, PyMOL
da kurulu degil. Paneller `scripts/recover_pml_panels.py` ile ESKI birlesik PNG'den
geri kirpildi -- yani render, kamera ve renkler yayimlanmis figurle ayni, yalniz
yerlesim ve etiketler yeniden kuruldu. Yeniden render gerekirse once `make_pml.py`
icin struct dosyalari bulunmali (`<hedef>_protein_prepared.pdb`, `<hedef>_ligand.sdf`).
"""
import json, sys, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import Patch

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUTNAME = sys.argv[1]
TARGETS = sys.argv[2:]
MODELS = [("NoESM_NoUW", "PLIANT-Baseline"), ("ESM_UW", "PLIANT-ESM"),
          ("ESM_VG", "PLIANT")]
NAMES = {"3o9i": "3O9I  ·  HIV-1 protease",
         "3utu": "3UTU  ·  Thrombin", "1pxn": "1PXN  ·  CDK2"}

HERE = os.path.dirname(os.path.abspath(__file__))
rm = json.load(open(os.path.join(HERE, "inputs", "case_study_resmap.json"), encoding="utf-8"))
nrow, ncol = len(TARGETS), len(MODELS)
fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 4.15 * nrow), squeeze=False)

for r, t in enumerate(TARGETS):
    rec = rm[t]
    N = rec["n_true_contacts"]
    for c, (key, label) in enumerate(MODELS):
        ax = axes[r][c]
        p = os.path.join(HERE, "inputs", "struct", "pml_%s_%s.png" % (t, key))
        if not os.path.isfile(p):
            ax.axis("off"); continue
        ax.imshow(mpimg.imread(p)); ax.axis("off")
        if r == 0:
            ax.set_title(label, fontsize=12, weight="bold", pad=6)
        m = rec["models"][key]
        ax.text(0.5, -0.02, "%d / %d recovered   ·   %d missed   ·   %d spurious"
                % (len(m["TP"]), N, len(m["FN"]), len(m["FP"])),
                transform=ax.transAxes, ha="center", va="top", fontsize=9.5)
    axes[r][0].text(-0.04, 0.5, NAMES.get(t, t.upper()), transform=axes[r][0].transAxes,
                    rotation=90, va="center", ha="right", fontsize=11.5, weight="bold")

handles = [Patch(facecolor="#228B22", label="correctly predicted contact residue (TP)"),
           Patch(facecolor="#B22222", label="missed contact residue (FN)"),
           Patch(facecolor="#FFA500", label="spurious prediction (FP)"),
           Patch(facecolor="#FFD700", label="ligand")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10,
           bbox_to_anchor=(0.5, 0.004))

fig.suptitle("Predicted binding-site residues mapped onto the crystal structure",
             fontsize=13.5, weight="bold", y=0.995)
bottom = 0.075 if nrow == 1 else 0.045
fig.tight_layout(rect=[0.015, bottom, 1, 0.965])
out = os.path.join(HERE, "%s.png" % OUTNAME)
fig.savefig(out, dpi=250)
fig.savefig(out.replace(".png", ".pdf"))
print("KAYDEDILDI:", out)
for t in TARGETS:
    rec = rm[t]
    print("  %-6s N=%d | " % (t, rec["n_true_contacts"]) +
          "  ".join("%s %d" % (k, len(rec["models"][k]["TP"])) for k, _ in MODELS))
