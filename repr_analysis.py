"""repr_analysis.py -- quality of the PRETRAINED representations (frozen encoders, no training), agreed 2026-11-28.

  knn : per modality and on both modalities (concatenated L2-normalized CLS tokens), k-NN (k=5) on the final CLS token (after the encoder's final norm, the feature used by all
        methods), cosine similarity + similarity-weighted vote (knn_classify of ssl_pretrained_classif_v5, as the
        k-NN monitoring of our fine-tuning). Reference set = the labelled samples of a split (5 per class, splits
        0-4), queries = the test set. Weighted F1 x 100 per split.
  cka : linear CKA (Kornblith et al. 2019) between the two modalities of the SAME pretrained model, layer by layer
        (CLS token after each of the 12 layers, encoder norm applied), on the test pairs (all of them, or a fixed
        random subset of 2000).

Encoders ("sources"):
  ours   <DS>/PRETRAIN_V2/checkpoint_latest.pth          (L1 + L2 + L3)
  simclr <DS>/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth  (L1 + L2 only = per-modality SimCLR, same recipe/budget)
  mae    <DS>/MAE/<MOD>_encoder.pth                       (per-modality MAE, same architecture and budget)
A source whose files do not exist yet is skipped (reported).

    CUDA_VISIBLE_DEVICES=2 python repr_analysis.py knn      # -> results/repr_analysis/knn_per_split.csv + summary
    CUDA_VISIBLE_DEVICES=2 python repr_analysis.py cka      # -> results/repr_analysis/cka_crossmodal.csv
"""
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from model import ViTEncoder
from ssl_pretrained_classif_v5 import knn_classify, encoder_forward_all_layers

DATASETS = [("SUNRGBD_STD", "RGB", "DEPTH"), ("EUROSAT_STD", "SAR", "MS"), ("TRISTAR_STD", "DEPTH", "THERMAL")]
SOURCES = ["ours", "simclr", "mae"]
PERC, N_SPLITS, K = 5, 5, 5
CKA_MAX, SEED = 2000, 0
OUT = "results/repr_analysis"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_encoders(source, ds, m1, m2, shape1, shape2):
    """two ViTEncoders (modality 1, modality 2) with the pretrained weights of `source`, or None if missing"""
    encs = [ViTEncoder(img_size=s[1], patch_size=8, in_chans=s[0]) for s in (shape1, shape2)]
    if source in ("ours", "simclr"):
        path = f"{ds}/{'PRETRAIN_V2' if source == 'ours' else 'PRETRAIN_V2_NOCROSS'}/checkpoint_latest.pth"
        if not os.path.exists(path):
            return None, path
        sd = torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        for i, enc in enumerate(encs):
            pre = f"modality_{i + 1}_encoder."
            enc.load_state_dict({k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}, strict=True)
    else:
        paths = [f"{ds}/MAE/{m}_encoder.pth" for m in (m1, m2)]
        if not all(os.path.exists(p) for p in paths):
            return None, paths
        for enc, p in zip(encs, paths):
            enc.load_state_dict(torch.load(p, map_location="cpu"), strict=True)
    return [e.to(DEVICE).eval() for e in encs], path if source != "mae" else paths


@torch.no_grad()
def features(enc, x, all_layers=False, bs=256):
    out = []
    for i in range(0, len(x), bs):
        xb = torch.as_tensor(np.asarray(x[i:i + bs]), dtype=torch.float32, device=DEVICE)
        out.append((encoder_forward_all_layers(enc, xb, list(range(12)), use_checkpointing=False) if all_layers
                    else enc(xb)).float().cpu())
    return torch.cat(out)


def linear_cka(x, y):
    x = x.double() - x.double().mean(0, keepdim=True)
    y = y.double() - y.double().mean(0, keepdim=True)
    hsic = (y.T @ x).norm() ** 2
    return float(hsic / ((x.T @ x).norm() * (y.T @ y).norm()))


def data(ds, m1, m2):
    a = np.load(f"{ds}/{m1}_data_normalized.npy", mmap_mode="r")
    b = np.load(f"{ds}/{m2}_data_normalized.npy", mmap_mode="r")
    y = np.load(f"{ds}/labels.npy")
    tr = np.load(f"{ds}/train_idx.npy")
    te = np.setdiff1d(np.arange(len(y)), tr)
    return a, b, y, tr, te


def run_knn():
    rows, skipped = [], []
    for ds, m1, m2 in DATASETS:
        a, b, y, tr, te = data(ds, m1, m2)
        n_cls = len(np.unique(y))
        for src in SOURCES:
            encs, where = load_encoders(src, ds, m1, m2, a.shape[1:], b.shape[1:])
            if encs is None:
                skipped.append(f"{ds} {src} (missing {where})")
                continue
            feats = {}
            for mod, x, enc in zip((m1, m2), (a, b), encs):
                feats[mod] = (F.normalize(features(enc, x[tr]), dim=1),   # all training images once
                              F.normalize(features(enc, x[te]), dim=1))
            # both modalities: concatenation of the two L2-normalized CLS tokens (equal weight), re-normalized
            feats["CONCAT"] = tuple(F.normalize(torch.cat([feats[m1][i], feats[m2][i]], dim=1), dim=1)
                                    for i in (0, 1))
            for mod, (f_tr, f_te) in feats.items():
                for run in range(N_SPLITS):
                    lab = np.load(f"{ds}/labelled_samples_{PERC}_{run}.npy")
                    ref, ref_y = f_tr[lab], torch.as_tensor(y[tr][lab], dtype=torch.long)
                    pred = knn_classify(f_te, ref, ref_y, n_cls, k=K).numpy()
                    rows.append(dict(dataset=ds, source=src, modality=mod, perc=PERC, run=run,
                                     f1_weighted=f"{100 * f1_score(y[te], pred, average='weighted'):.4f}"))
                print(ds, src, mod, "done", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/knn_per_split.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = [f"k-NN (k={K}) on frozen final CLS tokens, {PERC} labelled samples per class, weighted F1 x100, "
             f"mean +- std over {N_SPLITS} splits"]
    for ds, m1, m2 in DATASETS:
        for mod in (m1, m2, "CONCAT"):
            cells = []
            for src in SOURCES:
                v = np.array([float(r["f1_weighted"]) for r in rows
                              if r["dataset"] == ds and r["source"] == src and r["modality"] == mod])
                cells.append(f"{src} {v.mean():.2f} +- {v.std():.2f}" if len(v) else f"{src} --")
            lines.append(f"{ds:12s} {mod:8s} " + " | ".join(cells))
    lines += [f"skipped: {s}" for s in skipped]
    open(f"{OUT}/knn_summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def run_cka():
    rows, skipped = [], []
    rng = np.random.RandomState(SEED)
    for ds, m1, m2 in DATASETS:
        a, b, y, tr, te = data(ds, m1, m2)
        idx = np.sort(rng.choice(te, CKA_MAX, replace=False)) if len(te) > CKA_MAX else te
        for src in SOURCES:
            encs, where = load_encoders(src, ds, m1, m2, a.shape[1:], b.shape[1:])
            if encs is None:
                skipped.append(f"{ds} {src} (missing {where})")
                continue
            f1, f2 = features(encs[0], a[idx], all_layers=True), features(encs[1], b[idx], all_layers=True)
            for layer in range(12):
                rows.append(dict(dataset=ds, source=src, layer=layer + 1, n_samples=len(idx),
                                 cka=f"{linear_cka(f1[:, layer], f2[:, layer]):.4f}"))
            print(ds, src, " ".join(r["cka"] for r in rows[-12:]), flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/cka_crossmodal.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for s in skipped:
        print("skipped:", s)


if __name__ == "__main__":
    {"knn": run_knn, "cka": run_cka}[sys.argv[1]]()
