"""
Upload the checkpoints the manuscript cites that `hf_upload_checkpoints.py` did
not cover.

That script uploaded one generation at one step: the eight unnormalized core
variants at step 1,900,000 (Panel A of Table 1). The manuscript also reports the
gate-normalized (+GN) set at 1,900,000 and 2,400,000, and the in-pocket
generation at 700,000. Those are what this script uploads: 33 files, 3.64 GB.

The files sit on two machines, so the script is run twice, once on each, and
uploads into the same folder of the dataset repo:

    # on TRUBA (conda env `pocketgen`)            29 files, 3.21 GB
    HF_TOKEN=hf_xxx python hf_upload_missing.py --machine truba

    # on Anzu (conda env `havvanur_thesis`)        4 files, 0.43 GB
    HF_TOKEN=hf_xxx python hf_upload_missing.py --machine anzu

--dry-run stages and lists without uploading; nothing leaves the machine. The
token is read from the environment only, and is never written to disk nor into
the staging folder.

Between them the two runs cover all three seeds of all three in-pocket arms,
which is what the manuscript's Data and Software Availability section claims.
Run only one of them and that claim is not met; the script says at the end what
the other machine still owes.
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

# huggingface_hub is imported only when an upload is actually about to happen,
# so that --dry-run runs anywhere, including a machine without the library.

TOKEN = os.environ.get("HF_TOKEN")
REPO = "hnurydn/PLANET-datasets"
PATH_IN_REPO = "checkpoints_article_pose_dependence"

TRUBA_ROOT = os.environ.get("PLANET_ROOT", "/arf/scratch/hnaydin/PLANET_ORIGINAL")
ANZU_ROOT = os.environ.get("ANZU_ROOT", "/media/ubuntu/8TB/havvanur")

# --- TRUBA: first generation, gate-normalized (+GN), both reported steps -----
# directory under sumln_matrix/  ->  manuscript name
GN = {
    "baseline_GATENORM":   "PLIANT-Baseline+GN",
    "ESMUW_SUMLN_GN":      "PLIANT-ESM+GN",
    "ESMVGNORM_SUMLN_GN":  "PLIANT+GN",
    "V4PNORM_SUMLN_GN":    "v4_Projection+GN",   # not one of the three; Table S1
}
GN_SEEDS = [42, 123, 456]
GN_STEPS = ["1900000", "2400000"]

STEP_IP = "700000"

# --- the in-pocket generation, split across the two machines -----------------
# Run names: ABL1_P0 = PLIANT-Baseline, ABL2_P0 = PLIANT-ESM, BYER0 = PLIANT
# (DENEY_KAYDI.md row 201). `kontL1.0` and `pozicte` directories are separate
# control arms, not PLIANT, and are deliberately excluded.
IP_TRUBA = {
    "kont_truba/kosu/ABL1_BLOSUMUW_byerPOZ0_gercek_seed42":      ("PLIANT-Baseline", 42),
    "kont_truba/kosu/ABL1_BLOSUMUW_byerPOZ0_gercek_md2_seed123": ("PLIANT-Baseline", 123),
    "kont_truba/kosu/ABL2_ESMUW_byerPOZ0_gercek_seed42":         ("PLIANT-ESM", 42),
    "kont_truba/kosu/ABL2_ESMUW_byerPOZ0_gercek_md2_seed123":    ("PLIANT-ESM", 123),
    "kont_truba/kosu/BRL4X3_byerPOZ0_gercek_md2_seed123":        ("PLIANT", 123),
}
IP_ANZU = {
    "birlesik/BRL4X3_byerPOZ0_gercek_seed42":                   ("PLIANT", 42),
    "birlesik/BRL4X3_byerPOZ0_gercek_seed456":                  ("PLIANT", 456),
    "ablasyon/kosu/ABL1_BLOSUMUW_byerPOZ0_gercek_seed456":      ("PLIANT-Baseline", 456),
    "ablasyon/kosu/ABL2_ESMUW_byerPOZ0_gercek_seed456":         ("PLIANT-ESM", 456),
}

OTEKI = {
    "truba": "Anzu still owes PLIANT seed 42 and seed 456, and "
             "PLIANT-Baseline and PLIANT-ESM at seed 456.",
    "anzu":  "TRUBA still owes the whole +GN set and the in-pocket arms at "
             "seeds 42 and 123.",
}


def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def stage_one(src, dst):
    if not os.path.isfile(src):
        log("  MISSING: %s" % src)
        return 0
    shutil.copyfile(src, dst)
    log("  %-44s %7.1f MB" % (os.path.basename(dst), os.path.getsize(dst) / 1e6))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True, choices=["truba", "anzu"])
    ap.add_argument("--dry-run", action="store_true",
                    help="stage and list, upload nothing")
    a = ap.parse_args()

    if not a.dry_run and not TOKEN:
        raise SystemExit("HF_TOKEN not set (or use --dry-run)")

    root = TRUBA_ROOT if a.machine == "truba" else ANZU_ROOT
    stage = os.path.join(root, "hf_staging_missing")
    os.makedirs(stage, exist_ok=True)
    n = beklenen = 0

    if a.machine == "truba":
        log("--- first generation, +GN ---")
        for d, ad in GN.items():
            for seed in GN_SEEDS:
                for step in GN_STEPS:
                    beklenen += 1
                    n += stage_one(
                        os.path.join(root, "sumln_matrix", "%s_seed%d" % (d, seed),
                                     "PLANET.iter-%s" % step),
                        os.path.join(stage, "%s.seed%d.iter-%s.pt" % (ad, seed, step)))

    ip = IP_TRUBA if a.machine == "truba" else IP_ANZU
    log("--- in-pocket generation, step %s ---" % STEP_IP)
    for d, (ad, seed) in ip.items():
        beklenen += 1
        n += stage_one(
            os.path.join(root, d, "PLANET.iter-%s" % STEP_IP),
            os.path.join(stage, "%s.seed%d.iter-%s.pt" % (ad, seed, STEP_IP)))

    gb = sum(os.path.getsize(os.path.join(stage, f))
             for f in os.listdir(stage)) / 1e9
    log("staged %d/%d files, %.2f GB in %s" % (n, beklenen, gb, stage))
    log("REMAINING ELSEWHERE: %s" % OTEKI[a.machine])

    if a.dry_run:
        log("dry run: nothing uploaded")
        return
    if n != beklenen:
        log("WARNING: %d of %d expected files were missing on this machine; "
            "uploading the rest anyway." % (beklenen - n, beklenen))

    from huggingface_hub import HfApi

    log("START upload  hf_transfer=%s" % FAST)
    HfApi(token=TOKEN).upload_folder(
        repo_id=REPO,
        repo_type="dataset",
        folder_path=stage,
        path_in_repo=PATH_IN_REPO,
        commit_message="Add checkpoints for the pose-dependence article (%s)"
                       % a.machine,
    )
    log("UPLOAD DONE")


if __name__ == "__main__":
    main()
