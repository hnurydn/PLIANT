#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Table 9 (in-pocket ranking + yerlesim kontrolu) — DUZELTILMIS SKORLAMA ile.
============================================================================
Onceki surum ProLigDataset'in `_tensorize_eval`'ini kullaniyordu; o fonksiyon
cok-ligand partilerinde bozuk sonuc veriyor (detay: planet_score.py). Bu script
ayni olcumu `planet_score.score_ligands` ile tekrarlar: ligandlar tek cagriyla
tensorize edilir ve cep ozellikleri her ligand icin GERCEKTEN cogaltilir.

Iki kosul (degismedi):
  A) orijinal — decoy'lar veri setindeki haliyle (cep disinda, medyan ~31 A)
  B) kontrol  — her decoy binder centroid'ine RIJIT otelenir

YERLESIK NEGATIF KONTROL: baseline+GN ve ESM_UW+GN ligand koordinati okumuyor
(PLANET_model_gatenorm.py satir 32: '..., lig_scope, *_ = mol_batch'), bu yuzden
A ve B birebir ayni cikmali. Cikmazsa skorlama hatalidir.

Cikti: casf_placement_fixed_results.json
"""
import os, sys, json, importlib, argparse, gc
import numpy as np

ROOT = "/arf/scratch/hnaydin/PLANET_ORIGINAL"
BASE = os.path.join(ROOT, "Planet_model")
SCRIPTS = os.path.join(BASE, "Scripts")
SUMLN = os.path.join(ROOT, "sumln_matrix")
LMDB_V1 = os.path.join(BASE, "datasets/pdbbind2020/lmdb_planet/core.lmdb")
LMDB_V2 = os.path.join(BASE, "datasets/pdbbind2020/lmdb_planet_v2/core.lmdb")
OUT = os.path.join(BASE, os.environ.get("PLANET_OUT", "casf_placement_fixed_results.json"))
ITER = "PLANET.iter-1900000"

for p in (BASE, SCRIPTS, SUMLN, ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from planet_score import score_ligands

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

# tek mimariyi ayri bir ise vermek icin (debug partition 4 saat sinirina bolmek amaciyla)
_only = os.environ.get("PLANET_ARCH", "").strip()
if _only:
    ARCHS = [a for a in ARCHS if a[0] == _only]
    if not ARCHS:
        raise SystemExit("PLANET_ARCH eslesmedi: %s" % _only)
    print("[FILTRE] yalniz %s" % _only, flush=True)


def coords(mol):
    c = mol.GetConformer()
    return np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y, c.GetAtomPosition(i).z]
                     for i in range(mol.GetNumAtoms())], dtype=float)


def translate(mol, shift):
    from rdkit.Geometry import Point3D
    c = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        p = c.GetAtomPosition(i)
        c.SetAtomPosition(i, Point3D(float(p.x + shift[0]), float(p.y + shift[1]),
                                     float(p.z + shift[2])))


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-decoys", type=int, default=0, help="0 = hepsi")
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=== Table 9 yeniden: in-pocket ranking + yerlesim kontrolu (DUZELTILMIS) ===")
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

            rows = {"original": [], "control": []}
            dist = {"before": [], "after": []}
            for n, k in enumerate(keys, 1):
                try:
                    obj = ds._load_pocket(k)
                    if obj is None or not getattr(obj, "decoys", None):
                        continue
                    decs = list(obj.decoys)
                    if a.max_decoys:
                        decs = decs[:a.max_decoys]
                    if len(decs) < 2:
                        continue
                    # A) orijinal
                    aff = score_ligands(model, obj, cu, [obj.ligand] + decs, dev)
                    rows["original"].append(int((aff[1:] >= aff[0]).sum()) + 1)
                    # B) kontrol — decoy'lari binder centroid'ine otele
                    bc = coords(obj.ligand.mol).mean(axis=0)
                    for d in decs:
                        c0 = coords(d.mol).mean(axis=0)
                        if len(dist["before"]) < 400:
                            dist["before"].append(float(np.linalg.norm(c0 - bc)))
                        translate(d.mol, bc - c0)
                        if len(dist["after"]) < 400:
                            dist["after"].append(
                                float(np.linalg.norm(coords(d.mol).mean(axis=0) - bc)))
                    aff2 = score_ligands(model, obj, cu, [obj.ligand] + decs, dev)
                    rows["control"].append(int((aff2[1:] >= aff2[0]).sum()) + 1)
                except Exception as ex:
                    print("  [UYARI] %s: %s" % (k, str(ex)[:90]), flush=True)
                if n % 50 == 0:
                    print("    %d/%d cep" % (n, len(keys)), flush=True)

            def r1(v):
                return round(100.0 * sum(1 for x in v if x == 1) / len(v), 2) if v else None
            res = {"pose_aware": pose_aware,
                   "n_pockets": len(rows["original"]),
                   "Rank1_original": r1(rows["original"]),
                   "Rank1_control": r1(rows["control"]),
                   "ranks_original": rows["original"],
                   "ranks_control": rows["control"]}
            all_res[key] = res
            print("  => Rank-1  orijinal %s%%  ->  kontrol %s%%  (n=%d)"
                  % (res["Rank1_original"], res["Rank1_control"], res["n_pockets"]), flush=True)
            if dist["before"]:
                print("     [oteleme] oncesi med %.1f A -> sonrasi med %.3f A"
                      % (np.median(dist["before"]), np.median(dist["after"])), flush=True)
            if not pose_aware:
                same = res["Rank1_original"] == res["Rank1_control"]
                print("     NEGATIF KONTROL: %s" % ("GECTI (A==B)" if same else "KALDI — SKORLAMA SUPHELI"),
                      flush=True)
            json.dump(all_res, open(OUT, "w"))
            del model, ds
            gc.collect()

    print("\n" + "=" * 70)
    print("%-22s %-8s %10s %10s %8s" % ("model", "seed", "orijinal", "kontrol", "fark"))
    print("-" * 70)
    for k, v in all_res.items():
        if "error" in v:
            print("%-22s HATA" % k); continue
        lbl, sd = k.split("|")
        print("%-22s %-8s %9s%% %9s%% %+8.2f"
              % (lbl, sd, v["Rank1_original"], v["Rank1_control"],
                 v["Rank1_control"] - v["Rank1_original"]))
    print("\nSonuclar:", OUT)


if __name__ == "__main__":
    main()
