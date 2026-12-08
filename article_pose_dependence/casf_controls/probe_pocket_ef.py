#!/usr/bin/env python
# -*- coding: utf-8 -*-
# ==========================================================================
# probe_pocket_ef.py
#   CASF core setinde HER ORNEK icin ham tahminleri CSV'ye doker.
#   Metrik HESAPLAMAZ -- cep-ici EF, global EF, decoy dagilimi, temas ile
#   tarama... hepsi sonradan bu CSV'den analyze_pocket_ef.py ile cikarilir.
#
#   Egitimdeki run_evaluation ile AYNI veri yolunu kullanir:
#   ProLigDataset(core.lmdb, batch_size=12, shuffle=False, decoy_flag=True,
#                 decoy_count=11)  ->  her batch = 1 binder + 11 decoy (ayni cep)
# ==========================================================================
import argparse, os, sys, time, csv, importlib
import numpy as np
import torch

EXP     = "/arf/scratch/hnaydin/PLANET_ORIGINAL/sumln_matrix"
SCRIPTS = "/arf/scratch/hnaydin/PLANET_ORIGINAL/Planet_model/Scripts"
for _p in (SCRIPTS, EXP):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# varyant -> (datautils modulu, model modulu)   [egitim scriptlerinden birebir]
VARIANTS = {
    "baseline":  ("PLANET_datautils",
                  "PLANET_model_gatenorm"),
    "esmvgn_gn": ("PLANET_datautils_esm2_vector",
                  "PLANET_model_esm2_vector_gating_normalized_sumln_gn"),
    "esmuw_gn":  ("PLANET_datautils_esm2",
                  "PLANET_model_esm2_sumln_gn"),
    "v4pn_gn":   ("PLANET_datautils_esm2_vector",
                  "PLANET_model_esm2_vector_gating_contrastive_loss_v4_normalized_sumln_gn"),
}


def move_to_device(data, device):
    if isinstance(data, torch.Tensor):
        return data.to(device)
    if isinstance(data, (list, tuple)):
        return [move_to_device(t, device) for t in data]
    return data


def pocket_key(dataset, idx):
    """batches[idx][0] kaydindan cep kimligini cikar (bulunamazsa idx dondur)."""
    try:
        rec = dataset.batches[idx][0]
        for k in ("key", "pdb_id"):
            if isinstance(rec, dict) and k in rec:
                return str(rec[k])
    except Exception:
        pass
    return "idx%d" % idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--ckpt",    required=True)
    ap.add_argument("--test",    required=True, help="core.lmdb yolu")
    ap.add_argument("--out",     required=True, help="cikti CSV")
    ap.add_argument("--tag",     required=True, help="ornek: ESMVGNORM_SUMLN_GN_seed42")
    ap.add_argument("--step",    type=int, required=True)
    ap.add_argument("--device",  default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--decoy_count", type=int, default=11)
    ap.add_argument("--batch_size",  type=int, default=12)
    # mimari hiperparametreleri -- egitim scriptlerindeki varsayilanlarla ayni
    ap.add_argument("--feature_dims", type=int, default=512)
    ap.add_argument("--nheads",       type=int, default=8)
    ap.add_argument("--key_dims",     type=int, default=128)
    ap.add_argument("--value_dims",   type=int, default=128)
    ap.add_argument("--pro_update_inters",    type=int, default=3)
    ap.add_argument("--lig_update_iters",     type=int, default=10)
    ap.add_argument("--pro_lig_update_iters", type=int, default=1)
    args = ap.parse_args()

    du_name, mdl_name = VARIANTS[args.variant]
    ProLigDataset = importlib.import_module(du_name).ProLigDataset
    PLANET        = importlib.import_module(mdl_name).PLANET

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("Cihaz: %s | varyant: %s | modul: %s" % (device, args.variant, mdl_name), flush=True)

    model = PLANET(args.feature_dims, args.nheads, args.key_dims, args.value_dims,
                   args.pro_update_inters, args.lig_update_iters,
                   args.pro_lig_update_iters, device).to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        ck_step = ckpt.get("total_step", None)
    else:
        model.load_state_dict(ckpt)
        ck_step = None
    if ck_step is not None and int(ck_step) != args.step:
        print("UYARI: ckpt icindeki total_step=%s, --step=%d ile ayni degil."
              % (ck_step, args.step), flush=True)
    model.eval()

    ds = ProLigDataset(args.test, args.batch_size, shuffle=False,
                       decoy_flag=True, decoy_count=args.decoy_count)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False,
                                         num_workers=2, collate_fn=lambda x: x[0])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fh = open(args.out, "w", newline="")
    w = csv.writer(fh)
    w.writerow(["tag", "step", "pocket_idx", "pocket_key", "mol_idx", "is_binder",
                "pK_true", "aff_pred", "contact_mean", "contact_max",
                "contact_top10_mean", "n_atoms", "n_res"])

    t0 = time.time()
    n_rows = n_ok = n_fail = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            if batch is None:
                n_fail += 1
                continue
            try:
                res_b, mol_b, tgts = batch
                res_b = move_to_device(res_b, device)
                mol_b = move_to_device(mol_b, device)
                tgts  = move_to_device(tgts,  device)

                preds = model(res_b, mol_b)
                contacts = preds[1].detach().float().cpu().numpy().ravel()
                aff      = preds[2].detach().float().cpu().numpy().ravel()

                pKs   = tgts[2].detach().cpu().numpy().ravel()
                flags = tgts[3].detach().cpu().numpy().ravel()

                res_scope = res_b[2]
                lig_scope = mol_b[4]

                key = pocket_key(ds, bi)
                off = 0
                for mi, ((_, n_res), (_, n_atoms)) in enumerate(zip(res_scope, lig_scope)):
                    n_pts = int(n_atoms) * int(n_res)
                    seg = contacts[off:off + n_pts]
                    off += n_pts
                    if seg.size == 0:
                        c_mean = c_max = c_t10 = float("nan")
                    else:
                        k = max(1, min(10, seg.size))
                        c_mean = float(seg.mean())
                        c_max  = float(seg.max())
                        c_t10  = float(np.sort(seg)[-k:].mean())
                    w.writerow([args.tag, args.step, bi, key, mi,
                                int(round(float(flags[mi]))),
                                "%.6f" % float(pKs[mi]),
                                "%.6f" % float(aff[mi]),
                                "%.6g" % c_mean, "%.6g" % c_max, "%.6g" % c_t10,
                                int(n_atoms), int(n_res)])
                    n_rows += 1
                n_ok += 1
            except Exception as ex:
                n_fail += 1
                print("batch %d atlandi: %s" % (bi, ex), flush=True)
                continue

            if (bi + 1) % 25 == 0:
                el = time.time() - t0
                print("  %4d/%d cep | %6.1f sn | %.2f cep/sn"
                      % (bi + 1, len(ds), el, (bi + 1) / el), flush=True)

    fh.close()
    el = time.time() - t0
    print("BITTI  cep_ok=%d cep_hata=%d satir=%d  sure=%.1f sn  (%.2f cep/sn, %.1f ileri-gecis/sn)"
          % (n_ok, n_fail, n_rows, el, n_ok / max(el, 1e-9), n_rows / max(el, 1e-9)), flush=True)
    print("CSV: %s" % args.out, flush=True)


if __name__ == "__main__":
    main()
