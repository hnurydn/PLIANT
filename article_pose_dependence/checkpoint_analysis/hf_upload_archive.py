"""
Upload every checkpoint the manuscript reports that the first upload missed.

`hf_upload_checkpoints.py` covered one generation at one step: the eight
unnormalized variants at step 1,900,000, which sit at the root of the archive
folder. This script adds the other 36 files the manuscript's tables rest on, so
that every number in the paper can be traced to an archived checkpoint.

What is uploaded, and why each group is needed:

  out_of_pocket_seeds/   6 files   Table 2 reports "three independent runs per
                                   unnormalized variant at the 1.9M-step
                                   checkpoint". The original run is already in
                                   the archive; seeds 123 and 456 are not.

  out_of_pocket_gn/     18 files   Section 2.3 defines the normalized (+GN) set
                                   as "3 architectures x 3 seeds x 2 checkpoints
                                   = 18 models", reported in Table 1 Panel B and
                                   Table 3. Note three architectures, not four:
                                   the +GN run of v4_Projection exists on the
                                   cluster but is not reported in the paper.

  in_pocket_700k/        9 files   Tables 4-7. The Data and Software
                                   Availability section promises "all three
                                   seeds of the in-pocket generation".

  (archive root)         3 files   Table S1's ten-variant set includes three
                                   contrastive arms (v2_Mean m=0, v2_Softmax
                                   m=0, v2_Softmax m=0.1) that the first upload
                                   did not carry. They go beside the other
                                   members of that set, in that set's naming.
                                   Their files are named
                                   PLANET_ESM2_contrastive_v2.iter-1900000, not
                                   PLANET.iter-*, which is why they are easy to
                                   miss when scanning for checkpoints.

All 36 sources are on TRUBA. Six of the in-pocket files are symlinks into the
original training directories under kont_truba/kosu/; os.path.realpath resolves
them, so the real checkpoint is uploaded rather than the link.

The script refuses to upload anything unless all 36 sources resolve, writes a
MANIFEST.json recording each file's md5, byte count, step, manuscript section
and original cluster path, and finally makes the dataset repo public.

The repository is renamed from PLANET-datasets to PLIANT-datasets on the first
run, to match the project name used in the manuscript and the code repository.
Hugging Face redirects the old URL after a rename.

The write token is taken from ~/.hf_token if that file exists, otherwise from
whatever `hf auth login` stored, otherwise from HF_TOKEN. It is validated
before the repo is touched, and is never printed, never written to disk by this
script, and never passed on a command line.

Usage:
    python hf_upload_archive.py --check     # resolve and list sources, upload nothing
    python hf_upload_archive.py             # rename, upload, write manifest, make public
    python hf_upload_archive.py --no-publish   # as above but leave visibility alone
"""

import hashlib
import json
import os
import sys
import time

ROOT = os.environ.get("PLANET_ROOT", "/arf/scratch/hnaydin/PLANET_ORIGINAL")
REPO_OLD = "hnurydn/PLANET-datasets"
REPO = "hnurydn/PLIANT-datasets"
PATH_IN_REPO = "checkpoints_article_pose_dependence"

PM = ROOT + "/Planet_model"
SM = ROOT + "/sumln_matrix"
CK = SM + "/sumaff_dude/ckpt"

# (subfolder in archive, name in archive, source path, step, manuscript section)
FILES = []

# --- out-of-pocket generation, seeds 123 and 456 at 1.9M (Table 2) -----------
for name, d in [("PLIANT", "ESM2_UW_VECTOR_GATING_1:11"),
                ("PLIANT-ESM", "ESM2_UW_1:11"),
                ("PLIANT-Baseline", "noESM_noUW_1:11_512")]:
    for seed in (123, 456):
        FILES.append(("out_of_pocket_seeds",
                      "%s_seed%d.iter-1900000.pt" % (name, seed),
                      "%s/%s_seed%d/PLANET.iter-1900000" % (PM, d, seed),
                      1900000, "3.3 (Table 2)"))

# --- normalized (+GN) set, 3 x 3 x 2 (Table 1 Panel B, Table 3) --------------
for name, d in [("PLIANT-GN", "ESMVGNORM_SUMLN_GN"),
                ("PLIANT-ESM-GN", "ESMUW_SUMLN_GN"),
                ("PLIANT-Baseline-GN", "baseline_GATENORM")]:
    for seed in (42, 123, 456):
        for step in (1900000, 2400000):
            FILES.append(("out_of_pocket_gn",
                          "%s_seed%d.iter-%d.pt" % (name, seed, step),
                          "%s/%s_seed%d/PLANET.iter-%d" % (SM, d, seed, step),
                          step, "3.2 / 3.3 (Table 1 Panel B, Table 3)"))

# --- in-pocket generation, 700k, three seeds (Tables 4-7) -------------------
for name, arm in [("PLIANT", "BYER0"), ("PLIANT-ESM", "ABL2_P0"),
                  ("PLIANT-Baseline", "ABL1_P0")]:
    for seed, suffix in [(42, "_700k"), (123, "_s123_700k"), (456, "_s456_700k")]:
        FILES.append(("in_pocket_700k",
                      "%s_seed%d.iter-700000.pt" % (name, seed),
                      "%s/%s%s/PLANET.iter-700000" % (CK, arm, suffix),
                      700000, "3.4-3.6 (Tables 4-7)"))

# --- the three contrastive arms of Table S1's ten-variant set ---------------
_V2 = "PLANET_ESM2_contrastive_v2.iter-1900000"
for name, d in [("ESM_VG_Contrastive_v2_Mean_m0", "ESM2_VG_CONTRASTIVE_v2_scratch"),
                ("ESM_VG_Contrastive_v2_Softmax_m0", "ESM2_VG_CONTRASTIVE_v2_scratch_2"),
                ("ESM_VG_Contrastive_v2_Softmax_m01",
                 "ESM2_VG_CONTRASTIVE_v2_scratch_2/margin01")]:
    FILES.append(("", "%s.iter-1900000.pt" % name,
                  "%s/%s/%s" % (PM, d, _V2), 1900000, "Table S1"))


def log(m):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), m), flush=True)


def md5(path, block=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve():
    """Return (missing, total_bytes). Symlinks are followed."""
    missing, total = [], 0
    for _, name, src, _, _ in FILES:
        real = os.path.realpath(src)
        if os.path.isfile(real):
            total += os.path.getsize(real)
        else:
            missing.append((name, src))
    return missing, total


def read_token():
    """Find a write token, in order of preference. Never prints or stores it.

    1. ~/.hf_token, a plain file holding nothing but the token (mode 600).
    2. Whatever `hf auth login` (formerly `huggingface-cli login`) saved --
       normally ~/.cache/huggingface/token. huggingface_hub finds this itself,
       but reading it here lets the script say which credential it is using and
       check it before touching the repo.
    3. The HF_TOKEN environment variable.

    A token that exists but has expired or been revoked is the likely failure
    here, so main() validates whatever is found before uploading anything.
    """
    path = os.path.expanduser("~/.hf_token")
    if os.path.isfile(path):
        with open(path) as f:
            tok = f.read().strip()
        if tok:
            return tok, "~/.hf_token"

    try:
        from huggingface_hub import get_token
        tok = get_token()
    except ImportError:          # older huggingface_hub
        try:
            from huggingface_hub import HfFolder
            tok = HfFolder.get_token()
        except Exception:
            tok = None
    except Exception:
        tok = None
    if tok:
        return tok.strip(), "hf auth login (stored credential)"

    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok, "HF_TOKEN environment variable"

    sys.exit("STOPPED: no token found. Either run `hf auth login`, or write the "
             "token to ~/.hf_token (umask 077), or set HF_TOKEN.")


def main():
    check_only = "--check" in sys.argv
    log("%d files defined" % len(FILES))
    missing, total = resolve()
    log("%.2f GiB in total" % (total / 1024.0 ** 3))
    if missing:
        for name, src in missing:
            print("  MISSING %-40s %s" % (name, src))
        sys.exit("STOPPED: %d sources did not resolve; nothing was uploaded"
                 % len(missing))
    log("every source resolves")

    if check_only:
        for sub, name, src, _, _ in FILES:
            print("  %-20s %-44s <- %s" % (sub, name, os.path.realpath(src)))
        log("check only; exiting")
        return

    token, token_from = read_token()
    log("token read from %s (%d chars; never printed)" % (token_from, len(token)))

    try:
        import hf_transfer  # noqa: F401
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        log("hf_transfer enabled")
    except Exception:
        log("hf_transfer unavailable; uploading at normal speed")

    from huggingface_hub import HfApi
    api = HfApi()

    # Validate the credential before renaming or uploading anything: a stored
    # token that has expired fails here rather than halfway through 3.45 GiB.
    try:
        who = api.whoami(token=token)
    except Exception as e:
        sys.exit("STOPPED: the token from %s was rejected (%s).\n"
                 "        Run `hf auth login` with a token that has Write "
                 "permission, or put one in ~/.hf_token." % (token_from, e))
    access = (who.get("auth") or {}).get("accessToken") or {}
    log("authenticated as %s (token role: %s)"
        % (who.get("name"), access.get("role", "unknown")))
    if access.get("role") == "read":
        sys.exit("STOPPED: this token is read-only; a Write token is needed.")

    def exists(repo_id):
        try:
            api.repo_info(repo_id=repo_id, repo_type="dataset", token=token)
            return True
        except Exception:
            return False

    # --- rename the repo to match the project name ---
    #
    # Renaming is a repo-settings change, which a fine-grained token with only
    # repo.write cannot do: the API answers 404, not 403. That must not block
    # the upload, because a later rename carries the repo's contents with it --
    # uploading first and renaming afterwards gives the same end state. So a
    # failed rename downgrades to a warning and the upload proceeds under
    # whichever name actually exists.
    rename_pending = False
    if exists(REPO):
        target = REPO
        log("target repo already present: %s" % REPO)
    elif exists(REPO_OLD):
        log("renaming %s -> %s" % (REPO_OLD, REPO))
        try:
            api.move_repo(from_id=REPO_OLD, to_id=REPO, repo_type="dataset",
                          token=token)
        except Exception as e:
            target = REPO_OLD
            rename_pending = True
            log("  rename REFUSED (%s: %s)" % (type(e).__name__, str(e)[:120]))
            log("  this token cannot change repo settings; uploading into %s"
                % REPO_OLD)
            log("  rename it later in the web UI, or with a token that may "
                "manage repo settings")
        else:
            target = REPO
            log("renamed; Hugging Face redirects the old URL")
    else:
        sys.exit("STOPPED: neither %s nor %s could be opened - token scope?"
                 % (REPO, REPO_OLD))

    manifest = {
        "repo": target,
        "path_in_repo": PATH_IN_REPO,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "note": ("Checkpoint archive for the PLIANT manuscript. Variant names "
                 "follow the manuscript (Table S3) for the three main-text arms, "
                 "and the earlier study's naming for the Table S1 set. 'source' "
                 "is the original path on the training cluster."),
        "files": [],
    }

    for i, (sub, name, src, step, section) in enumerate(FILES, 1):
        real = os.path.realpath(src)
        digest = md5(real)
        size = os.path.getsize(real)
        dest = "/".join(p for p in (PATH_IN_REPO, sub, name) if p)
        manifest["files"].append({"path_in_repo": dest, "md5": digest,
                                  "bytes": size, "step": step,
                                  "manuscript_section": section, "source": real})
        log("%2d/%d %s (%.0f MiB, md5 %s)"
            % (i, len(FILES), name, size / 1024.0 ** 2, digest[:8]))
        api.upload_file(path_or_fileobj=real, path_in_repo=dest,
                        repo_id=target, repo_type="dataset", token=token)

    tmp = "/tmp/MANIFEST_%d.json" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
    api.upload_file(path_or_fileobj=tmp,
                    path_in_repo="%s/MANIFEST.json" % PATH_IN_REPO,
                    repo_id=target, repo_type="dataset", token=token)
    os.remove(tmp)
    log("uploaded %d checkpoints and MANIFEST.json" % len(FILES))

    if "--no-publish" in sys.argv:
        log("visibility left unchanged (--no-publish)")
    else:
        published = False
        for fn_name in ("update_repo_settings", "update_repo_visibility"):
            fn = getattr(api, fn_name, None)
            if fn is None:
                continue
            try:
                fn(repo_id=target, repo_type="dataset", private=False, token=token)
                log("repo made public (%s)" % fn_name)
                published = True
                break
            except Exception as e:
                log("  %s failed: %s" % (fn_name, e))
        if not published:
            log("WARNING: could not change visibility; do it in the web UI")
            log("  (the files are uploaded; only visibility is outstanding)")

    info = api.repo_info(repo_id=target, repo_type="dataset", token=token)
    log("private=%s  files=%d" % (getattr(info, "private", "?"),
                                  len(getattr(info, "siblings", []) or [])))
    if rename_pending:
        log("OUTSTANDING: repo is still named %s; rename it to %s" % (REPO_OLD, REPO))
    log("done")


if __name__ == "__main__":
    main()
