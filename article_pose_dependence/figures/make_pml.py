# -*- coding: utf-8 -*-
"""resmap.json -> PyMOL .pml uretir: TP/FP/FN rezidulerini gercek yapi uzerinde renklendirir."""
import json, os, sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "inputs").replace("\\", "/")
rm = json.load(open(os.path.join(HERE, "case_study_resmap.json"), encoding="utf-8"))

TARGET = sys.argv[1] if len(sys.argv) > 1 else "3o9i"
# 30 Kas 2026: dort kol -> uc cekirdek kol (PLIANT-Baseline / PLIANT-ESM / PLIANT).
MODELS = ["NoESM_NoUW", "ESM_UW", "ESM_VG"]

rec = rm[TARGET]
idx2res = {r["i"]: (r["chain"], r["res_num"]) for r in rec["residues"]}


def sel(idxs):
    """PyMOL secim ifadesi: chain X and resi N"""
    if not idxs:
        return "none"
    parts = []
    for i in idxs:
        ch, num = idx2res[i]
        parts.append("(chain %s and resi %d)" % (ch, num))
    return " or ".join(parts)


lines = [
    "# Otomatik uretildi - case study temas tahmini gorsellestirme",
    "reinitialize",
    "set ray_opaque_background, 1",
    "bg_color white",
    "set ray_shadows, 0",
    "set antialias, 2",
    "set cartoon_transparency, 0.55",
    "set stick_radius, 0.16",
    "set sphere_scale, 0.22",
    "set label_size, 16",
    "",
    'load %s/struct/%s_protein_prepared.pdb, prot' % (HERE, TARGET),
    'load %s/struct/%s_ligand.sdf, lig' % (HERE, TARGET),
    "hide everything",
    "show cartoon, prot",
    "color grey80, prot",
    "show sticks, lig",
    "color yellow, lig and elem C",
    "util.cnc('lig')",
    "",
]

for mo in MODELS:
    m = rec["models"][mo]
    tag = mo.replace("_", "")
    lines += [
        "# ---------- %s ----------" % mo,
        'select TP_%s, prot and (%s)' % (tag, sel(m["TP"])),
        'select FN_%s, prot and (%s)' % (tag, sel(m["FN"])),
        'select FP_%s, prot and (%s)' % (tag, sel(m["FP"])),
        "",
    ]

# ilk gorunum: ligand merkezli
lines += [
    "orient lig",
    "zoom lig, 6",
    "",
]

for mo in MODELS:
    tag = mo.replace("_", "")
    m = rec["models"][mo]
    lines += [
        "# === render: %s ===" % mo,
        "hide sticks, prot",
        "color grey80, prot",
        "show sticks, TP_%s and not (name C+N+O)" % tag,
        "show sticks, FN_%s and not (name C+N+O)" % tag,
        "show sticks, FP_%s and not (name C+N+O)" % tag,
        "color forest, TP_%s" % tag,
        "color firebrick, FN_%s" % tag,
        "color orange, FP_%s" % tag,
        "show sticks, lig",
        "color yellow, lig and elem C",
        "util.cnc('lig')",
        "set ray_trace_mode, 0",
        'png %s/struct/pml_%s_%s.png, width=1600, height=1400, dpi=300, ray=1'
        % (HERE, TARGET, mo),
        "",
    ]

lines += ["# TP=%s  FN=%s  FP=%s" % (len(rec["models"][MODELS[0]]["TP"]),
                                     len(rec["models"][MODELS[0]]["FN"]),
                                     len(rec["models"][MODELS[0]]["FP"]))]

out = "case_study_%s.pml" % TARGET
open(out, "w").write("\n".join(lines))
print("yazildi:", out)
for mo in MODELS:
    m = rec["models"][mo]
    print("  %-14s TP=%2d FN=%2d FP=%2d  (N=%d)"
          % (mo, len(m["TP"]), len(m["FN"]), len(m["FP"]), rec["n_true_contacts"]))
