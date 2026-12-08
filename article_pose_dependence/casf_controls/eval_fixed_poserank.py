#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Table 10 (poz siralama) — DUZELTILMIS SKORLAMA ile.
=====================================================
Poz URETIMI degismedi: casf_pose_ranking._build_poses aynen kullanilir
(md5 ile tohumlanmis, modelden bagimsiz, tekrarlanabilir). Degisen tek sey
SKORLAMA: eski surum ProLigDataset._tensorize_eval ile 38 pozu tek partide
birlestiriyordu; o birlestirme bozuk (detay planet_score.py).

Olculen (her model x seed, afinite ve temas kanallari AYRI):
  native_top1  : en yuksek skorlu pozun kristal poz olma orani
  within2A_top1: en yuksek skorlu pozun RMSD <= 2 A olma orani
  native_rank  : kristal pozun ortalama sirasi (1 = en iyi)
  rho          : kompleks basina Spearman(skor, RMSD), sonra ortalama
                 DOGRU davranis rho < 0 (yuksek RMSD -> dusuk skor)

YERLESIK NEGATIF KONTROL: poza kor modeller (baseline+GN, ESM_UW+GN) ligand
koordinati okumuyor; perturbasyon RIJIT oldugu icin graf degismez -> TUM pozlara
AYNI skor vermeliler. Script bunu her model icin raporlar.

Cikti: casf_poserank_fixed_results.json
"""
import os, sys, json, importlib, argparse, gc
import numpy as np

ROOT = "/arf/scratch/hnaydin/PLANET_ORIGINAL"
BASE = os.path.join(ROOT, "Planet_model")
SCRIPTS = os.path.join(BASE, "Scripts")
SUMLN = os.path.join(ROOT, "sumln_matrix")
LMDB_V1 = os.path.join(BASE, "datasets/pdbbind2020/lmdb_planet/core.lmdb")
LMDB_V2 = os.path.join(BASE, "datasets/pdbbind2020/lmdb_planet_v2/core.lmdb")
OUT = os.path.join(BASE, "casf_poserank_fixed_results.json")
ITER = "PLANET.iter-1900000"
RMSD_CUT = 2.0

for p in (BASE, SCRIPTS, SUMLN, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from planet_score import score_ligands
import casf_pose_ranking as PR          # poz uretimi (skorlamasini KULLANMIYORUZ)

ARCHS = [
    ("baseline+GN", "PLANET_model_gatenorm", "baseline_GATENORM_seed%d",
     "chemutils", "PLANET_datautils", LMDB_V1, False),
    ("ESM_UW+GN", "PLANET_model_esm2_sumln_gn", "ESMUW_SUMLN_GN_seed%d",
     "chemutils_esm2", "PLANET_datautils_esm2", LMDB_V2, False),
    ("ESM_VG+GN", "PLANET_model_esm2_vector_gating_normalized_sumln_gn",
     "ESMVGNORM_SUMLN_GN_seed%d", "chemutils_esm2_vector",
     "PLANET_datautils_esm2_vector", LMDB_V2, True),
    ("v4_Projection+GN",
     "PLANET_model_esm2_vector_gating_contrastive_loss_v4_normalized_sumln_gn",
     "V4PNORM_SUMLN_GN_seed%d", "chemutils_esm2_vector",
     "PLANET_datautils_esm2_vector", LMDB_V2, True),
]
SEEDS = [42, 123, 456]


def load_model(mod, ckpt, dev):
    import torch
    PLANET = importlib.import_module(mod).PLANET
    m = PLANET(512, 8, 128, 128, 3, 10, 1, dev).to(dev)
    ck = torch.load(ckpt, map_location=dev)
    sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    miss, unexp = m.load_state_dict(sd, strict=False)
    if miss or unexp:
        raise SystemExit("agirlik uyusmazligi: eksik=%d beklenmeyen=%d" % (len(miss), len(unexp)))
    m.eval()
    return m


def summarize(per, channel):
    from scipy.stats import spearmanr
    nat1 = near1 = n = tied = 0
    ranks, rhos = [], []
    for k, v in per.items():
        if "error" in v:
            continue
        s = np.asarray(v[channel], dtype=float)
        r = np.asarray(v["rmsd"], dtype=float)
        ok = np.isfinite(s) & np.isfinite(r)
        s, r = s[ok], r[ok]
        if s.size < 5:
            continue
        n += 1
        if np.allclose(s, s[0], atol=1e-6):
            tied += 1
            continue
        top = int(np.argmax(s))
        if top == 0:
            nat1 += 1
        if r[top] <= RMSD_CUT:
            near1 += 1
        ranks.append(int((s > s[0]).sum()) + 1)
        if s.std() > 0 and r.std() > 0:
            rhos.append(spearmanr(s, r).correlation)
    scored = n - tied
    return {
        "n_pockets": n, "n_tied": tied, "n_scored": scored,
        "native_top1": round(100.0 * nat1 / scored, 2) if scored else None,
        "within2A_top1": round(100.0 * near1 / scored, 2) if scored else None,
        "native_mean_rank": round(float(np.mean(ranks)), 1) if ranks else None,
        "rho_vs_rmsd": round(float(np.mean(rhos)), 3) if rhos else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Table 10 yeniden: poz siralama (DUZELTILMIS SKORLAMA) ===")
    print("checkpoint:", ITER, "| cihaz:", dev, flush=True)

    all_res = json.load(open(OUT)) if os.path.exists(OUT) else {}

    for label, mod, tpl, cu_name, du_name, lmdb, pose_aware in ARCHS:
        cu = importlib.import_module(cu_name)
        ProLig = importlib.import_module(du_name).ProLigDataset
        for seed in SEEDS:
            key = "%s|seed%d" % (label, seed)
            if key in all_res and "error" not in all_res[key]:
                print("[ATLA]", key, flush=True)
                continue
            ckpt = os.path.join(SUMLN, tpl % seed, ITER)
            print("\n%s\n%s  (poza %s)\n%s" % ("=" * 60, key,
                  "duyarli" if pose_aware else "kor", "=" * 60), flush=True)
            if not os.path.exists(ckpt):
                all_res[key] = {"error": "checkpoint yok"}
                continue
            try:
                model = load_model(mod, ckpt, dev)
            except (SystemExit, Exception) as ex:
                print("  [DURDU]", ex, flush=True)
                all_res[key] = {"error": str(ex)[:200]}
                json.dump(all_res, open(OUT, "w"))
                continue

            ds = ProLig(lmdb, batch_size=1, decoy_flag=True, decoy_count=1)
            keys = [b[0]["key"] for b in ds.batches]
            if a.limit:
                keys = keys[:a.limit]

            per = {}
            for n, k in enumerate(keys, 1):
                try:
                    obj = ds._load_pocket(k)
                    if obj is None:
                        continue
                    poses = PR._build_poses(obj, k)
                    meta = PR._pose_meta.get(k, [])
                    if len(poses) < 5:
                        continue
                    ligs = [obj.ligand] + list(poses)
                    rms = [0.0] + [m["rmsd"] for m in meta]
                    aff, con = score_ligands(model, obj, cu, ligs, dev, want_contact=True)
                    nn = min(len(aff), len(rms))
                    per[k] = {"aff": [float(x) for x in aff[:nn]],
                              "con": [float(x) for x in con[:nn]],
                              "rmsd": rms[:nn]}
                except Exception as ex:
                    per[k] = {"error": str(ex)[:110]}
                if n % 50 == 0:
                    print("    %d/%d cep" % (n, len(keys)), flush=True)

            A = summarize(per, "aff")
            C = summarize(per, "con")
            all_res[key] = {"pose_aware": pose_aware, "affinity": A, "contact": C,
                            "per_pocket": per}
            print("  AFINITE  native-top1 %s%%  <=2A %s%%  native sira %s  rho %s"
                  % (A["native_top1"], A["within2A_top1"], A["native_mean_rank"],
                     A["rho_vs_rmsd"]), flush=True)
            print("  TEMAS    native-top1 %s%%  <=2A %s%%  native sira %s  rho %s"
                  % (C["native_top1"], C["within2A_top1"], C["native_mean_rank"],
                     C["rho_vs_rmsd"]), flush=True)
            print("  esit skorlu cep: afinite %d/%d, temas %d/%d"
                  % (A["n_tied"], A["n_pockets"], C["n_tied"], C["n_pockets"]), flush=True)
            if not pose_aware:
                ok = A["n_tied"] == A["n_pockets"]
                print("  NEGATIF KONTROL: %s"
                      % ("GECTI (tum pozlara ayni skor)" if ok
                         else "KALDI — %d cepte skorlar farkli, SKORLAMA SUPHELI"
                              % (A["n_pockets"] - A["n_tied"])), flush=True)
            json.dump(all_res, open(OUT, "w"))
            del model, ds
            gc.collect()

    print("\n" + "=" * 88)
    print("%-22s %-8s | %-26s | %-26s" % ("model", "seed", "AFINITE nat/<=2A  rho",
                                          "TEMAS nat/<=2A  rho"))
    print("-" * 88)
    for k, v in all_res.items():
        if "error" in v or k.startswith("_"):
            continue
        lbl, sd = k.split("|")
        A, C = v["affinity"], v["contact"]
        print("%-22s %-8s | %6s %6s %8s | %6s %6s %8s"
              % (lbl, sd, A["native_top1"], A["within2A_top1"], A["rho_vs_rmsd"],
                 C["native_top1"], C["within2A_top1"], C["rho_vs_rmsd"]))
    print("\nSonuclar:", OUT)


if __name__ == "__main__":
    main()
