# Derived per-complex outputs (in-pocket generation, 700k steps)

Raw predictions behind the in-pocket results of the manuscript. One file set per
variant, all at the matched 700,000-step checkpoint. The arm identifiers are the
cluster run names; the manuscript names are:

| identifier | manuscript variant |
|---|---|
| `BYER0_700k` | **PLIANT** |
| `ABL2_P0_700k` | **PLIANT-ESM** |
| `ABL1_P0_700k` | **PLIANT-Baseline** |

## `casf_700k_egt.json` — per-complex affinity, CASF-2016

```
{ "<arm>": { "<pdb id>": <predicted pK>, ... }, ... }
```

Three arms, the 271 core-set complexes that fall in the test split (the other 14
are not in the test split; see Section 2.1 of the manuscript). These are the
predictions the Pearson/Spearman/MAE values of Section 3.4 are computed from.

## `temas_harita_<arm>_700k.json` — contact-map summary

```
label        arm identifier
core         LMDB the predictions were made from (cluster path, for provenance)
n            complexes scored (271)
hata         complexes that failed to score (0)
havuz_auroc  pooled contact AUROC over all residue-ligand-atom pairs
havuz_auprc  pooled contact AUPRC
per          per-complex AUROC / AUPRC / F1
```

`havuz_auroc` and `havuz_auprc` are the pooled values of Table 4 of the manuscript:

| arm | pooled AUROC | pooled AUPRC |
|---|---|---|
| `BYER0_700k` (PLIANT) | 0.970 | 0.731 |
| `ABL2_P0_700k` (PLIANT-ESM) | 0.883 | 0.295 |
| `ABL1_P0_700k` (PLIANT-Baseline) | 0.876 | 0.279 |

## `temas_harita_<arm>_700k.npz` — per-pair contact predictions

Four arrays per complex, keyed by PDB id:

| key | contents |
|---|---|
| `<pdb>_p` | predicted contact probability, one per residue–ligand-atom pair |
| `<pdb>_y` | the binary label for that pair (1 if any atom of the residue lies within 4.0 Å of the ligand atom) |
| `<pdb>_res` | residue index of each pair |
| `<pdb>_atom` | ligand-atom index of each pair |

271 complexes x 4 arrays = 1084 entries per file. Every contact number in the
manuscript can be recomputed from these four arrays alone.

> These `.npz` files are exempted from the repository's `*.npz` ignore rule
> (see the top-level `.gitignore`) because they are small derived outputs, not
> training data.
