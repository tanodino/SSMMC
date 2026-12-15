"""
missing_modality_v8_sf.py -- missing modality at inference time for the score-fusion baselines of Table main
(requested by the author 2026-12-15, in addition to missing_modality_v8.py: ProSeCCo / TCGM). Post-hoc, no training,
5 labelled pairs per class, 3 datasets x 5 splits.

Score fusion = one classifier per modality, prediction = mean of the two softmax distributions. With only modality m
at test time, prediction = argmax of the classifier of modality m:
    SF              (scratch)    model.ScoreFusion   -> head_M<m>(modality_<m>_encoder(x_m))
    SF_MAE          (MAE init)   model.ScoreFusion   -> idem
    FIXMATCH_WRN_SF (scratch)    wrn.WRNScoreFusion  -> modality_<m>_encoder(x_m) (WRN-28-2 with its own classifier)
'both' = the score-fusion prediction (model.predict), as a check against Table main.
Checkpoints copied from Jean Zay to ckpt_jz/<DS>/<FOLDER>/5_<run>.pth (the local <DS>/<FOLDER>/ hold only some splits).

Output: results/missing_modality_v8/per_split_sf.csv (same columns as per_split.csv of missing_modality_v8.py)
Usage:
    CUDA_VISIBLE_DEVICES=1 python missing_modality_v8_sf.py
"""
import csv
import os

import numpy as np
import torch

from model import SFFCConfig, ScoreFusion
from wrn import WRNScoreFusion
from missing_modality_v8 import DATASETS, PERC, N_SPLITS, FIELDS, OUT, batched, load, row

CKPT_ROOT = "ckpt_jz"
METHODS = ("SF", "SF_MAE", "FIXMATCH_WRN_SF")


def build(folder, config, n_classes):
    """model, per-modality logits functions (x -> logits) for modality 1 and 2"""
    if folder == "FIXMATCH_WRN_SF":
        m = WRNScoreFusion(n_classes, config.in_chans_m1, config.in_chans_m2)
        return m, lambda a: m.modality_1_encoder(a), lambda b: m.modality_2_encoder(b)
    m = ScoreFusion(config)
    return m, lambda a: m.head_M1(m.modality_1_encoder(a)), lambda b: m.head_M2(m.modality_2_encoder(b))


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
        for folder in METHODS:
            for run in range(N_SPLITS):
                model, l1, l2 = build(folder, config, n_classes)
                model = load(model, f"{CKPT_ROOT}/{ds}/{folder}/{PERC}_{run}.pth", device)
                rows.append(row(ds, folder, "both", run, y_te,
                                batched(model.predict, f_te, s_te, device).argmax(1).numpy()))
                rows.append(row(ds, folder, f"only_{m1}", run, y_te,
                                batched(lambda a, _b: l1(a), f_te, f_te, device).argmax(1).numpy()))
                rows.append(row(ds, folder, f"only_{m2}", run, y_te,
                                batched(lambda a, _b: l2(a), s_te, s_te, device).argmax(1).numpy()))
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
                print(f"  {folder} split {run}: " + " | ".join(
                    f"{r['setting']} {100 * float(r['f1_weighted']):.2f}" for r in rows[-3:]), flush=True)
        with open(os.path.join(OUT, "per_split_sf.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    print("\nmean weighted F1 over the 5 splits")
    for ds, m1, m2 in DATASETS:
        for folder in METHODS:
            s = []
            for setting in ("both", f"only_{m1}", f"only_{m2}"):
                v = [100 * float(r["f1_weighted"]) for r in rows
                     if r["dataset"] == ds and r["method"] == folder and r["setting"] == setting]
                s.append(f"{setting} {np.mean(v):.1f}+-{np.std(v):.1f}")
            print(f"{ds:<12s} {folder:<16s} " + " | ".join(s))


if __name__ == "__main__":
    main()
