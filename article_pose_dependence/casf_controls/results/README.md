# Outputs of the three CASF-2016 control measurements

Raw outputs of the scripts one level up. Arm names inside the files are the
cluster identifiers; `+GN` marks the gate-input-normalized run:

| In these files | Manuscript |
|---|---|
| `ESM_VG+GN`, `byer0_700k` | **PLIANT** |
| `ESM_UW+GN` | **PLIANT-ESM** |
| `baseline+GN` | **PLIANT-Baseline** |
| `v4_Projection+GN` | a further variant, **not** one of the manuscript's three |

## `casf_placement_fixed_*.json` — in-pocket ranking and the placement control

One file per architecture, three seeds each (42, 123, 456):

```
Rank1_original   Rank-1 (%) with decoys as the dataset stores them, outside the pocket
Rank1_control    Rank-1 (%) after each decoy is rigidly translated onto the binder centroid
ranks_original   the binder's rank in each of the 268 pockets, under the first condition
ranks_control    the same, under the control
pose_aware       whether this architecture reads ligand coordinates
n_pockets        268
```

These are Panel B of Table 1. Reading `Rank1_original` and `Rank1_control` across
the three seeds reproduces it:

| Variant | original | control |
|---|---|---|
| PLIANT-Baseline+GN | 7.59 (8.58 / 6.72 / 7.46) | 7.59 — identical |
| PLIANT-ESM+GN | 5.97 (6.34 / 4.10 / 7.46) | 5.97 — identical |
| PLIANT+GN | 3.61 (2.99 / 2.24 / 5.60) | 5.85 (6.34 / 5.60 / 5.60) |

The two pose-blind rows being bit-identical under the control is the built-in
negative control: those architectures cannot see where a decoy was placed, so
moving it must change nothing. It doesn't.

## `casf_poserank_fixed_results.json` — within-complex pose ranking

Twelve entries, `<arm>|seed<n>`, each holding the `affinity` and `contact`
channel separately plus `per_pocket` detail. Per channel:

```
native_top1       % of complexes whose top-scored pose is the crystal pose
within2A_top1     % whose top-scored pose is within 2 A RMSD
native_mean_rank  mean rank of the crystal pose (1 = best, 38 candidates)
rho_vs_rmsd       mean per-complex Spearman(score, RMSD); correct behaviour is negative
n_tied            complexes where all 38 poses scored equal
```

The values quoted in Section 3.2 come from the `ESM_VG+GN` entries: affinity
`native_top1` = 0.0 at every seed, `rho_vs_rmsd` = +0.225 ± 0.016, mean rank
22.9 of 38 — against contact `rho_vs_rmsd` = −0.763 ± 0.014 in the same forward
pass. For the pose-blind arms `rho_vs_rmsd` is `null` because all 38 poses tie,
which is again the negative control.

## `pocket_swap_kinase/` — PLIANT's pocket-swap control

`byer0_700k_<library>_<pocket>.csv`, 7 x 7 = 49 files over the kinases abl1,
akt1, kpcb, met, mk01, src and vgfr2 (Section S7.3). Columns: `etiket` (1 =
active, 0 = decoy), `nat` (heavy-atom count), `skor` (predicted affinity).
A file where library and pocket match is the own-pocket condition.

These give the PLIANT row of Table 7: own-pocket AUROC 0.467, foreign-pocket
0.520, rank correlation +0.136, specificity index 0.449.

> **The two pose-blind rows of Table 7 are not in this folder.** They were
> produced on a different machine, which was unreachable when this package was
> assembled, and no copy exists on the cluster that holds everything else here.
> They should be added before the package is considered complete.
