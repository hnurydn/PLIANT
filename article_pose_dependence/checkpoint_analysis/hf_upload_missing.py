"""
Upload the checkpoints the manuscript cites that `hf_upload_checkpoints.py` did
not cover.

That script uploaded one generation at one step: the eight unnormalized core
variants at step 1,900,000 (Panel A of Table 1). The manuscript also reports the
gate-normalized (+GN) set at 1,900,000 and 2,400,000, and the in-pocket
generation at 700,000. Those are what this script stages and uploads.

Run on TRUBA (conda env `pocketgen`; it already has huggingface_hub and
hf_transfer). The token is read from the environment and is never written to
disk or into the staging folder:

    HF_TOKEN=hf_xxx python hf_upload_missing.py

Add --dry-run to stage and list without uploading; nothing leaves the machine.

NOT ALL OF IT IS HERE. Two sets are absent from TRUBA and this script will say
so loudly rather than upload a partial archive in silence:

  * PLIANT at seed 42 (`BRL4X3_byerPOZ0_gercek_seed42`, run name BYER0) — the
    checkpoint behind Tables 4-7, trained on Anzu (DENEY_KAYDI.md, rows 31 and
    201) and never copied here.
  * all three in-pocket arms at seed 456 — no directory under kont_truba/kosu
    carries that seed.

Until those are added, the manuscript's "step 700,000 for all three seeds"
overstates what the archive holds.
"""

import argparse
import os
import shutil
import time

try:
    import hf_transfer  # noqa: F401

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    FAST = True
except Exception:
    FAST = False

from huggingface_hub import HfApi

TOKEN = os.environ.get("HF_TOKEN")
REPO = "hnurydn/PLANET-datasets"
PATH_IN_REPO = "checkpoints_article_pose_dependence"

ROOT = os.environ.get("PLANET_ROOT", "/arf/scratch/hnaydin/PLANET_ORIGINAL")
STAGE = os.path.join(ROOT, "hf_staging_missing")

# --- first generation, gate-normalized (+GN), both reported steps ------------
# directory under sumln_matrix/  ->  manuscript name
GN = {
    "baseline_GATENORM":   "PLIANT-Baseline+GN",
    "ESMUW_SUMLN_GN":      "PLIANT-ESM+GN",
    "ESMVGNORM_SUMLN_GN":  "PLIANT+GN",
    "V4PNORM_SUMLN_GN":    "v4_Projection+GN",   # not one of the three; reported in Table S1
}
GN_SEEDS = [42, 123, 456]
GN_STEPS = ["1900000", "2400000"]

# --- second generation, in-pocket decoys, step 700,000 ----------------------
# directory under kont_truba/kosu/  ->  (manuscript name, seed)
# Run names: ABL1_P0 = PLIANT-Baseline, ABL2_P0 = PLIANT-ESM, BYER0 = PLIANT.
# `kontL1.0` directories are a separate control arm (KONT POZ0) and are NOT
# PLIANT; they are deliberately left out.
INPOCKET = {
    "ABL1_BLOSUMUW_byerPOZ0_gercek_seed42":      ("PLIANT-Baseline", 42),
    "ABL1_BLOSUMUW_byerPOZ0_gercek_md2_seed123": ("PLIANT-Baseline", 123),
    "ABL2_ESMUW_byerPOZ0_gercek_seed42":         ("PLIANT-ESM", 42),
    "ABL2_ESMUW_byerPOZ0_gercek_md2_seed123":    ("PLIANT-ESM", 123),
    "BRL4X3_byerPOZ0_gercek_md2_seed123":        ("PLIANT", 123),
    # "BRL4X3_byerPOZ0_gercek_seed42": ("PLIANT", 42)  <- on Anzu, see docstring
}
INPOCKET_STEP = "700000"

BEKLENEN = len(GN) * len(GN_SEEDS) * len(GN_STEPS) + len(INPOCKET)


def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def stage_one(src, dst):
    if not os.path.isfile(src):
        log("  EKSIK: %s" % src)
        return 0
    shutil.copyfile(src, dst)
    mb = os.path.getsize(dst) / 1e6
    log("  %-42s %7.1f MB" % (os.path.basename(dst), mb))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="stage and list, upload nothing")
    a = ap.parse_args()

    if not a.dry_run and not TOKEN:
        raise SystemExit("HF_TOKEN not set (or use --dry-run)")

    os.makedirs(STAGE, exist_ok=True)
    n = 0

    log("--- first generation, +GN ---")
    for d, ad in GN.items():
        for seed in GN_SEEDS:
            for step in GN_STEPS:
                src = os.path.join(ROOT, "sumln_matrix", "%s_seed%d" % (d, seed),
                                   "PLANET.iter-%s" % step)
                dst = os.path.join(STAGE, "%s.seed%d.iter-%s.pt" % (ad, seed, step))
                n += stage_one(src, dst)

    log("--- second generation, in-pocket, step %s ---" % INPOCKET_STEP)
    for d, (ad, seed) in INPOCKET.items():
        src = os.path.join(ROOT, "kont_truba", "kosu", d,
                           "PLANET.iter-%s" % INPOCKET_STEP)
        dst = os.path.join(STAGE, "%s.seed%d.iter-%s.pt" % (ad, seed, INPOCKET_STEP))
        n += stage_one(src, dst)

    toplam = sum(os.path.getsize(os.path.join(STAGE, f))
                 for f in os.listdir(STAGE)) / 1e9
    log("staged %d/%d files, %.2f GB in %s" % (n, BEKLENEN, toplam, STAGE))
    log("NOT STAGED, not on this machine: PLIANT seed 42 (BYER0), "
        "and every in-pocket arm at seed 456.")

    if a.dry_run:
        log("dry run: nothing uploaded")
        return
    if n != BEKLENEN:
        log("WARNING: %d of %d expected files were missing; "
            "uploading the rest anyway." % (BEKLENEN - n, BEKLENEN))

    log("START upload  hf_transfer=%s" % FAST)
    HfApi(token=TOKEN).upload_folder(
        repo_id=REPO,
        repo_type="dataset",
        folder_path=STAGE,
        path_in_repo=PATH_IN_REPO,
        commit_message="Add +GN checkpoints (1.9M, 2.4M) and in-pocket "
                       "checkpoints (700k) for the pose-dependence article",
    )
    log("UPLOAD DONE")


if __name__ == "__main__":
    main()
