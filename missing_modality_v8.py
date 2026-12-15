"""
missing_modality_v8.py -- one modality missing at inference time (post-hoc, no training). Agreed with the author
2026-12-15: own subsection of the experiments, 5 labelled pairs per class, 3 datasets x 5 splits.

ProSeCCo (OURS_V8_SUPCON checkpoints, EMA weights): with only modality m at test time, prediction = nearest class
mean in the per-modality space p_m = psi_m(c_m) (head_p1 / head_p2): prototypes = normalized class means of the
L2-normalized p_m of the labelled images of modality m (eval mode, no augmentation, as set_prototypes() for z),
prediction = argmax of the cosine similarity. No imputation of the missing modality (author's choice: p_m only).
The 'both' column recomputes the stored-prototype prediction on z, as a check against Table main.

TCGM (from scratch, the TCGM row of Table main; checkpoints copied from Jean Zay to ckpt_jz_tcgm/<DS>/TCGM/, the
local <DS>/TCGM/5_{0,1}.pth are different, older files): with only modality m, prediction = argmax of its own
classifier h_m. 'both' = the TCGM aggregator (model.predict), as a check against Table main.

Mono-modal counterparts (V8_MONO_<MOD>, Table multimodal) are NOT recomputed here: read by the table script.

Output: results/missing_modality_v8/per_split.csv (dataset, method, setting, run, f1_weighted, acc, f1_macro)
Usage:
    CUDA_VISIBLE_DEVICES=1 python missing_modality_v8.py
"""
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score

from model import SFFCConfig
from ssl_pretrained_classif_v8_supcon import SupConModelV8
from tcgm import TCGMModel

DATASETS = [("SUNRGBD_STD", "RGB", "DEPTH"), ("EUROSAT_STD", "SAR", "MS"), ("TRISTAR_STD", "DEPTH", "THERMAL")]
PERC, N_SPLITS, BS = "5", 5, 128
OURS_DIR, TCGM_ROOT = "OURS_V8_SUPCON", "ckpt_jz_tcgm"
OUT = "results/missing_modality_v8"
FIELDS = ["dataset", "method", "setting", "run", "n_test", "f1_weighted", "acc", "f1_macro"]


def batched(fn, a, b, device):
    out = []
    with torch.no_grad():
        for i in range(0, len(a), BS):
            out.append(fn(a[i:i + BS].to(device), b[i:i + BS].to(device)).float().cpu())
    return torch.cat(out)


def load(model, path, device):
    state = torch.load(path, map_location=device)
    state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state)          # strict
    return model.to(device).eval()


def row(ds, method, setting, run, y, pred):
    return dict(dataset=ds, method=method, setting=setting, run=run, n_test=len(y),
                f1_weighted=f"{f1_score(y, pred, average='weighted'):.6f}", acc=f"{accuracy_score(y, pred):.6f}",
                f1_macro=f"{f1_score(y, pred, average='macro'):.6f}")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for ds, m1, m2 in DATASETS:
        x1 = np.load(f"{ds}/{m1}_data_normalized.npy", mmap_mode="r")
        x2 = np.load(f"{ds}/{m2}_data_normalized.npy", mmap_mode="r")
        labels = np.load(f"{ds}/labels.npy")
        train_idx = np.load(f"{ds}/train_idx.npy")
        test_idx = np.setdiff1d(np.arange(len(labels)), train_idx)
        f_te = torch.tensor(np.asarray(x1[test_idx]), dtype=torch.float32)
        s_te = torch.tensor(np.asarray(x2[test_idx]), dtype=torch.float32)
        y_te = labels[test_idx]
        n_classes = len(np.unique(labels))
        config = SFFCConfig(img_size_m1=f_te.shape[2], img_size_m2=s_te.shape[2], patch_size_m1=8, patch_size_m2=8,
                            in_chans_m1=f_te.shape[1], in_chans_m2=s_te.shape[1], num_classes=n_classes,
                            hidden_dim=256, dropout=0.1)
        print(f"== {ds} ({m1}+{m2}): {len(y_te)} test samples", flush=True)
        for run in range(N_SPLITS):
            lab = np.load(f"{ds}/labelled_samples_{PERC}_{run}.npy")
            f_lab = torch.tensor(np.asarray(x1[train_idx][lab]), dtype=torch.float32)
            s_lab = torch.tensor(np.asarray(x2[train_idx][lab]), dtype=torch.float32)
            y_lab = torch.tensor(labels[train_idx][lab], dtype=torch.int64)

            # ---- ProSeCCo
            model = load(SupConModelV8(config), f"{ds}/{OURS_DIR}/{PERC}_{run}.pth", device)
            both = batched(model.predict, f_te, s_te, device).argmax(1).numpy()
            rows.append(row(ds, "ProSeCCo", "both", run, y_te, both))
            for mod, enc, head, x_lab, x_te in ((m1, model.modality_1_encoder, model.head_p1, f_lab, f_te),
                                                (m2, model.modality_2_encoder, model.head_p2, s_lab, s_te)):
                emb = lambda a, _b: F.normalize(head(enc(a)).float(), dim=1)
                p_lab = batched(emb, x_lab, x_lab, device)
                protos = F.normalize(torch.stack([p_lab[y_lab == c].mean(0) for c in range(n_classes)]), dim=1)
                pred = (batched(emb, x_te, x_te, device) @ protos.T).argmax(1).numpy()
                rows.append(row(ds, "ProSeCCo", f"only_{mod}", run, y_te, pred))
            del model

            # ---- TCGM (from scratch)
            model = load(TCGMModel(config), f"{TCGM_ROOT}/{ds}/TCGM/{PERC}_{run}.pth", device)
            rows.append(row(ds, "TCGM", "both", run, y_te, batched(model.predict, f_te, s_te, device).argmax(1).numpy()))
            l1 = batched(lambda a, _b: model.head_M1(model.modality_1_encoder(a)), f_te, f_te, device)
            l2 = batched(lambda a, _b: model.head_M2(model.modality_2_encoder(a)), s_te, s_te, device)
            rows.append(row(ds, "TCGM", f"only_{m1}", run, y_te, l1.argmax(1).numpy()))
            rows.append(row(ds, "TCGM", f"only_{m2}", run, y_te, l2.argmax(1).numpy()))
            del model
            torch.cuda.empty_cache() if device == "cuda" else None
            print("  split %d: " % run + " | ".join(f"{r['method']} {r['setting']} {100 * float(r['f1_weighted']):.2f}"
                                                   for r in rows[-6:]), flush=True)
        with open(os.path.join(OUT, "per_split.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    print("\nmean weighted F1 over the 5 splits")
    for ds, m1, m2 in DATASETS:
        for method in ("ProSeCCo", "TCGM"):
            s = []
            for setting in ("both", f"only_{m1}", f"only_{m2}"):
                v = [100 * float(r["f1_weighted"]) for r in rows
                     if r["dataset"] == ds and r["method"] == method and r["setting"] == setting]
                s.append(f"{setting} {np.mean(v):.1f}+-{np.std(v):.1f}")
            print(f"{ds:<12s} {method:<9s} " + " | ".join(s))


if __name__ == "__main__":
    main()
