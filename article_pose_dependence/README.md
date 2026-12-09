# Reproducibility Package — "Pose-(In)dependence" Article

This folder contains the code, derived data, and figures supporting the
journal manuscript built on top of the PLANET thesis project (submitted to
*Journal of Chemical Information and Modeling*, JCIM). It is a sub-project of
the main [PLANET-thesis](../) repository and reuses its model definitions,
training pipeline, and datasets (see top-level [README](../README.md) and
the [Hugging Face dataset](https://huggingface.co/datasets/hnurydn/PLIANT-datasets)).

## Scope: this folder is one of two

The manuscript reports **two training generations**, and they live in different
folders of this repository:

| Generation | Training decoys | Folder |
|---|---|---|
| first | **outside** the pocket (1.9M / 2.4M steps) | **this folder** |
| second | **inside** the pocket (700k steps) | [`../pliant_hibit2026/`](../pliant_hibit2026/) |

The in-pocket generation — model modules, decoy-placement pipeline, evaluation
scripts, and per-complex outputs — is in the other folder, which also carries a
`PROVENANCE.json` giving the original cluster filename and md5 of each file.
Everything below concerns the out-of-pocket generation only.

## Variant names

Filenames here predate the current naming. The manuscript's names map as:

| Manuscript | Here |
|---|---|
| **PLIANT** | `ESM_VG` |
| **PLIANT-ESM** | `ESM_UW` |
| **PLIANT-Baseline** | `NoESM_NoUW` / `baseline` |

A `+GN` suffix marks the gate-input-normalized variants. The same mapping is
given as Table S3 of the Supporting Information.

The folder's CSVs also carry further variants — `v4_Projection`, the
`ESM_VG_Contrastive_v2_*` family, `ESM_NoUW`, `noESM_UW` — which were explored
during development but are **not** among the manuscript's three. They are kept
because the Wilcoxon analyses were run over the whole set; do not read them as
PLIANT.

## Contents

| Folder | Manuscript section | What it does |
|---|---|---|
| [`pose_perturbation/`](pose_perturbation/) | §2.5, §3.2 | RDKit rigid-body pose perturbation calibrated to a target RMSD via binary search, and GPU evaluation of 3 model variants across 5 RMSD bins |
| [`casf_controls/`](casf_controls/) | §3.2, §3.5 | The three CASF-2016 control measurements: in-pocket ranking with the placement control (`eval_fixed_placement.py`, Table 1 Panel B), pose ranking of crystal against perturbed poses (`eval_fixed_poserank.py`), and the per-example prediction dump behind the pocket-specificity and enrichment analysis (`probe_pocket_ef.py`). Each carries a built-in negative control: the pose-blind variants must return identical scores, and the script reports whether they do | Outputs and their layout: [](casf_controls/results/) |
| [`checkpoint_analysis/`](checkpoint_analysis/) | §2.3, §3.3 | Reconstructs per-checkpoint test-metric trajectories directly from WandB training logs (no extra GPU compute) |
| [`seed_robustness/`](seed_robustness/) | §2.3, §3.3 | Seeded re-training scripts (3 seeds) for the three variants, and their Slurm launchers |
| [`statistical_analysis/`](statistical_analysis/) | §2.4, §3.1 | Per-target one-sided Wilcoxon signed-rank analysis on DUD-E (101 targets) and LIT-PCBA (15 targets), for both "centered" and "original" (non-recentered) ligand-pose preprocessing |
| [`figures/`](figures/) | all manuscript and SI figures | One script per figure, with the inputs each reads listed in [`figures/README.md`](figures/README.md); re-running them reproduces all eleven committed PNGs byte for byte. Includes the JCIM Table-of-Contents graphic (`toc_graphic.tiff`, 8.25 x 4.45 cm at 300 dpi, the maximum area the ACS *Guidelines for Table of Contents/Abstract Graphics* allow) |

> ⚠️ **Centering trap.** The screening evaluations exist in a "centered" and a
> non-centered form. The manuscript uses the **non-centered** one. Recentering
> the ligand pose inflates the pose-aware variant by 0.08–0.09 AUROC and leaves
> the pose-blind ones untouched; that difference is itself a result (§3.2), not
> a preprocessing choice.

## Key finding these scripts establish

Only PLIANT, the one variant that passes ligand coordinates into its forward
computation, degrades under pose perturbation and is inflated by ligand-pose
"centering" preprocessing on DUD-E/LIT-PCBA. The two pose-blind ablations are
unaffected by both manipulations — a built-in negative control confirmed
through three independent lines of evidence (perturbation, checkpoint
trajectory, and real-benchmark centering artifact).

What this generation does **not** show is pose discrimination: with decoys
stored outside the pocket, PLIANT ranks a pocket's own binder no better than
its pose-blind ablations do. Genuine pose discrimination appears only after
retraining with in-pocket decoys, which is the other folder's subject — and
it does not carry over to screening either way. That is the manuscript's
finding.

## Requirements

Same conda environment as the main repo (`pocketgen`), plus:
- `rdkit` (pose perturbation / RMSD calibration)
- `wandb` (checkpoint-trajectory reconstruction; read access to the
  `h-nurydn-hacettepe-university/PLANET_TRAINING` and
  `PLANET_COMBINED_RESULT` projects)
- `scipy`, `pandas`, `matplotlib` (statistics and figures)

## Data not included here

- Raw benchmark data (PDBbind, CASF-2016, DUD-E, LIT-PCBA) are third-party
  and publicly available from their original sources; not redistributed.
- The base LMDB training/test datasets (`lmdb_planet/`, `lmdb_planet_v2/`,
  ~34 GB) live in the [Hugging Face dataset
  repo](https://huggingface.co/datasets/hnurydn/PLIANT-datasets), not here.
- Trained model checkpoints are not stored in this Git repo (binary weights
  belong on Hugging Face per this project's convention — see top-level
  [README](../README.md)). They are archived at
  https://huggingface.co/datasets/hnurydn/PLIANT-datasets under
  `checkpoints_article_pose_dependence/`, laid out as:

  | Folder | Files | What they are |
  |---|---|---|
  | (root) | 11 | The earlier study's ten-variant set, single runs at step 1,900,000. Table S1, and Panel A of Table 1 for the three that carry forward |
  | `out_of_pocket_seeds/` | 6 | Seeds 123 and 456 of the three unnormalized variants at 1,900,000. Table 2 |
  | `out_of_pocket_gn/` | 18 | The normalized (+GN) set: 3 architectures x 3 seeds x 2 checkpoints (1,900,000 and 2,400,000). Table 1 Panel B, Table 3 |
  | `in_pocket_700k/` | 9 | The in-pocket generation at 700,000, all three seeds. Tables 4-7 |

  `MANIFEST.json` in that folder records, for every file, its md5, byte count,
  training step, the manuscript section it belongs to, and the original path on
  the training cluster.

  Two scripts produced the archive: the root files by
  [`checkpoint_analysis/hf_upload_checkpoints.py`](checkpoint_analysis/hf_upload_checkpoints.py),
  and everything else by
  [`checkpoint_analysis/hf_upload_archive.py`](checkpoint_analysis/hf_upload_archive.py),
  which also writes the manifest.

## Notes on script provenance

`pose_perturbation/` scripts operate on two different LMDB datasets
depending on model family: `lmdb_planet/core.lmdb` (no-ESM, 20-dim residue
features) for the baseline, and `lmdb_planet_v2/core.lmdb` (512-dim ESM-2
features) for ESM_VG / v4_Projection — each perturbed LMDB copy carries an
auto-copied sibling `_meta.json` required by `ProLigDataset`.

`casf_controls/` scripts are taken verbatim from the cluster, so that the md5
of each still matches the copy that produced the reported numbers. Two
consequences for a reader: their docstrings and comments are in Turkish, and
the dataset, checkpoint and module paths at the top of each file are absolute
cluster paths (`/arf/scratch/...`) that must be pointed at a local copy of the
LMDB datasets and checkpoints before the scripts will run.

`seed_robustness/` scripts are seeded, `max_step`-patched rewrites of the
production training scripts under the main repo's `Scripts/` folder (not
`Model/` — the latter is stale/unused), with the WandB destination project
changed to `PLANET_SEED_ROBUSTNESS` to keep these runs separate from the
main `PLANET_TRAINING` history used for checkpoint analysis.
