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

## `pocket_swap_kinase/` — the pocket-swap control, all three arms

`<arm>_<library>_<pocket>.csv`, 7 x 7 = 49 files per arm over the kinases abl1,
akt1, kpcb, met, mk01, src and vgfr2 (Section S6.3), 147 files in total.
Columns: `etiket` (1 = active, 0 = decoy), `nat` (heavy-atom count), `skor`
(predicted affinity). A file where library and pocket match is the own-pocket
condition.

| arm prefix | manuscript variant | Table 7 row |
|---|---|---|
| `byer0_700k` | PLIANT | 0.467 / 0.520 / +0.136 / 0.449 |
| `abl1_p0_700k` | PLIANT-Baseline | 0.913 / 0.914 / +0.953 / 0.511 |
| `abl2_p0_700k` | PLIANT-ESM | 0.910 / 0.907 / +0.963 / 0.513 |

All three rows of Table 7 are reproducible from these files: own-pocket AUROC,
foreign-pocket AUROC, mean Spearman correlation between the two score vectors a
model assigns to the same library in two pockets, and the Mann-Whitney
specificity index, averaged over ordered pocket pairs (Section S6.3).

### Provenance of the two pose-blind arms

These two arms were measured on 2026-12-08, later than the rest of this package.
When the package was assembled, no output file for them existed on any machine
we hold, so the published values could not be traced to a producing run. They
were therefore re-measured with the same script that produced the PLIANT arm
(`capraz_uyum.py`, launched by `cepte/sb_capraz_abl.sh`), changing only the
model module and the DUD-E store, both taken verbatim from the project's own
ablation launcher.

The re-measurement reproduced **PLIANT-ESM exactly**, in all four values. For
**PLIANT-Baseline** it gave 0.913 / 0.914 / +0.953 / 0.511 against the values
first submitted, 0.913 / 0.915 / +0.954 / 0.512 — a difference of about 0.001
in three of the four. The manuscript was updated to the values these files
produce, so that every number in Table 7 now matches an output file in this
folder. No claim in the paper changes: both pose-blind arms still rank libraries
almost identically regardless of pocket, and their specificity indices still sit
at chance.

We tried to account for that 0.001 and could not. The obvious candidate was the
DUD-E store: the Baseline arm's store was rebuilt twice (Note S2), so an earlier
build might have produced the first numbers. The arm was therefore re-run
against all three builds that survive on the cluster:

| DUD-E store | own | foreign | rank corr. | specificity | distance from the first values |
|---|---|---|---|---|---|
| `lmdb_dude_pdbfixed_cafix` (used here) | 0.9126 | 0.9141 | +0.9526 | 0.5107 | **0.0040** |
| `lmdb_dude_pdbfixed` (intermediate build) | 0.9096 | 0.9094 | +0.9507 | 0.5144 | 0.0147 |
| `lmdb_dude` (raw) | 0.6625 | 0.6369 | +0.4372 | 0.4962 | 1.0613 |

The intermediate build is not closer to the first values but roughly four times
further away, so it does not explain them. **Which run produced
0.913 / 0.915 / +0.954 / 0.512 is not known.** The store used here is both the
one the paper describes and the closest of the three, and it is the one that
produced the files in this folder — which is why the table follows it.

The third row also confirms the warning below from the other direction: read
with the raw store, the same checkpoint scores 0.66 instead of 0.91, and
nothing in the run reports an error.

> **Store–module pairing must not be changed.** The Baseline arm reads the
> 20-dimensional BLOSUM store `lmdb_dude_pdbfixed_cafix`, the ESM arm reads
> `lmdb_dude_esm_cafix`. Passing the wrong store does not raise an error:
> `chemutils` silently pads or truncates the residue features, and the model
> returns numbers that look plausible and are wrong. The α-carbon correction
> behind the `cafix` stores is described in Note S2.
