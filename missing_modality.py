"""missing_modality.py -- test-time missing modality (agreed 2026-11-28): models trained with BOTH modalities are
evaluated on the test set with i) both modalities, ii) only modality 1, iii) only modality 2.

The missing modality is replaced by MEAN IMPUTATION at the level of the modality embedding fed to the classification
part: its embedding is set to the average embedding of that modality over the training images (labels never used).
  * ours-type models (OURS_V7, A1_*, ABL_*; v7 architecture): embedding = layer-fused embedding (alf_m1 / alf_m2),
    classifier = linear layer on [fused_m1 || fused_m2];
  * TCGM / TCGM_V2: embedding = encoder CLS token, then the per-modality heads and TCGM's aggregator
    (log h1 + log h2 - log prior), exactly as TCGMModel.predict.
Models are built and loaded exactly as in export_predictions.py. Weighted F1 x 100 per split.

    CUDA_VISIBLE_DEVICES=2 python missing_modality.py --methods OURS_V7 A1_LR1E4 --out results/missing_modality
    (on Jean Zay: jz_missing_modality.sh, TCGM_V2)
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from model import SFFCConfig
from export_predictions import build_model

DEFAULT_DATASETS = ["SUNRGBD_STD:RGB:DEPTH", "EUROSAT_STD:SAR:MS", "TRISTAR_STD:DEPTH:THERMAL"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def embed(folder, model, x1, x2):
    """(e1, e2): the two modality embeddings fed to the classification part"""
    if folder in ("TCGM", "TCGM_V2"):
        return model.modality_1_encoder(x1), model.modality_2_encoder(x2)
    _, e1, e2 = model.classify_alf(x1, x2, use_checkpointing=False)
    return e1, e2


def head(folder, model, e1, e2):
    """class scores (argmax = prediction) from the two embeddings, as the model's own prediction"""
    if folder in ("TCGM", "TCGM_V2"):
        l1, l2 = model.head_M1(e1), model.head_M2(e2)
        return (F.log_softmax(l1.float(), dim=-1) + F.log_softmax(l2.float(), dim=-1)
                - torch.log(model.prior.clamp(min=1e-12)))
    return model.classifier(torch.cat([e1, e2], dim=1))


@torch.no_grad()
def all_embeddings(folder, model, a, b, idx, bs=128):
    e1s, e2s = [], []
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        x1 = torch.as_tensor(np.asarray(a[j]), dtype=torch.float32, device=DEVICE)
        x2 = torch.as_tensor(np.asarray(b[j]), dtype=torch.float32, device=DEVICE)
        e1, e2 = embed(folder, model, x1, x2)
        e1s.append(e1.float())
        e2s.append(e2.float())
    return torch.cat(e1s), torch.cat(e2s)


def aux_path(dataset, name):
    for d in (dataset, dataset.replace("_STD", "")):      # Jean Zay layout: labels/train_idx in the non-_STD folder
        if os.path.exists(f"{d}/{name}"):
            return f"{d}/{name}"
    raise FileNotFoundError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    p.add_argument("--perc", default="5")
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, missing = [], []
    for entry in args.datasets:
        ds, m1, m2 = entry.split(":")
        a = np.load(f"{ds}/{m1}_data_normalized.npy", mmap_mode="r")
        b = np.load(f"{ds}/{m2}_data_normalized.npy", mmap_mode="r")
        y = np.load(aux_path(ds, "labels.npy"))
        tr = np.load(aux_path(ds, "train_idx.npy"))
        te = np.setdiff1d(np.arange(len(y)), tr)
        n_cls = len(np.unique(y))
        config = SFFCConfig(img_size_m1=a.shape[2], img_size_m2=b.shape[2], patch_size_m1=8, patch_size_m2=8,
                            in_chans_m1=a.shape[1], in_chans_m2=b.shape[1], num_classes=n_cls, hidden_dim=256,
                            dropout=0.1)
        for folder in args.methods:
            for run in range(args.n_splits):
                ckpt = f"{ds}/{folder}/{args.perc}_{run}.pth"
                if not os.path.exists(ckpt):
                    missing.append(ckpt)
                    continue
                model, _ = build_model(folder, config, n_cls)
                state = torch.load(ckpt, map_location="cpu")
                model.load_state_dict({k.replace("_orig_mod.", "", 1): v for k, v in state.items()})
                model = model.to(DEVICE).eval()
                tr1, tr2 = all_embeddings(folder, model, a, b, tr)
                mu1, mu2 = tr1.mean(0, keepdim=True), tr2.mean(0, keepdim=True)
                te1, te2 = all_embeddings(folder, model, a, b, te)
                with torch.no_grad():
                    settings = {"both": head(folder, model, te1, te2),
                                f"only_{m1}": head(folder, model, te1, mu2.expand_as(te2)),
                                f"only_{m2}": head(folder, model, mu1.expand_as(te1), te2)}
                for name, scores in settings.items():
                    f1 = 100 * f1_score(y[te], scores.argmax(1).cpu().numpy(), average="weighted")
                    rows.append(dict(dataset=ds, folder=folder, perc=args.perc, run=run, setting=name,
                                     f1_weighted=f"{f1:.4f}"))
                print(ds, folder, run, " ".join(f"{r['setting']}={float(r['f1_weighted']):.2f}" for r in rows[-3:]),
                      flush=True)
                del model
                torch.cuda.empty_cache()
    with open(os.path.join(args.out, "missing_modality_per_split.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "folder", "perc", "run", "setting", "f1_weighted"])
        w.writeheader()
        w.writerows(rows)
    lines = []
    for entry in args.datasets:
        ds = entry.split(":")[0]
        for folder in args.methods:
            cells = []
            for s in dict.fromkeys(r["setting"] for r in rows if r["dataset"] == ds):
                v = np.array([float(r["f1_weighted"]) for r in rows
                              if r["dataset"] == ds and r["folder"] == folder and r["setting"] == s])
                if len(v):
                    cells.append(f"{s} {v.mean():.2f} +- {v.std():.2f} (n={len(v)})")
            if cells:
                lines.append(f"{ds:12s} {folder:12s} " + " | ".join(cells))
    lines += [f"missing checkpoint: {m}" for m in missing]
    open(os.path.join(args.out, "missing_modality_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
