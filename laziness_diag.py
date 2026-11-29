"""laziness_diag.py -- is the fine-tuned model "modality lazy"? (diagnostics agreed 2026-11-29; evaluation only, no training)

On the fine-tuned checkpoints <DS>/<FOLDER>/5_<run>.pth (v7 architecture: OURS_V7, A1_*), test set, weighted F1 x100:

  D1  contribution of each modality to the decision. The linear classifier on [f1 || f2] is W1 f1 + W2 f2 + b:
        * norm_m       mean over test samples of ||W_m f_m - mean||_2 (centred partial logits; the part of the
                       logits that changes with the input), and share_m = norm_m / (norm_1 + norm_2)
        * f1_partial_m F1 of the partial head W_m f_m + b alone (the joint classifier read through one modality)
        * f1_joint     F1 of the full classifier (sanity check vs the main table)
  D2  quality of each modality's features after fine-tuning, k-NN (k=5, cosine, similarity-weighted vote, as in
      repr_analysis.py; reference = the labelled samples of the split, queries = test set) on
        * knn_cls_m    the encoder's final CLS token (same feature as the frozen pretrained k-NN of repr_analysis.py)
        * knn_fused_m  the layer-fused embedding f_m fed to the classifier
      compared with the frozen pretrained encoder (results/repr_analysis/knn_per_split.csv, source "ours").

    CUDA_VISIBLE_DEVICES=2 python laziness_diag.py --methods OURS_V7 A1_LR1E4 --out results/laziness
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
from ssl_pretrained_classif_v5 import knn_classify

DATASETS = [("SUNRGBD_STD", "RGB", "DEPTH"), ("EUROSAT_STD", "SAR", "MS"), ("TRISTAR_STD", "DEPTH", "THERMAL")]
PRETRAINED_KNN = "results/repr_analysis/knn_per_split.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def forward_all(model, a, b, idx, bs=128):
    """final CLS of each encoder, layer-fused embeddings, joint logits"""
    out = {k: [] for k in ("cls1", "cls2", "f1", "f2", "logits")}
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        x1 = torch.as_tensor(np.asarray(a[j]), dtype=torch.float32, device=DEVICE)
        x2 = torch.as_tensor(np.asarray(b[j]), dtype=torch.float32, device=DEVICE)
        logits, f1, f2 = model.classify_alf(x1, x2, use_checkpointing=False)
        for k, v in zip(out, (model.modality_1_encoder(x1), model.modality_2_encoder(x2), f1, f2, logits)):
            out[k].append(v.float())
    return {k: torch.cat(v) for k, v in out.items()}


def wf1(y, pred):
    return 100 * f1_score(y, pred, average="weighted")


def knn_f1(ref, ref_y, query, y_query, n_cls):
    pred = knn_classify(F.normalize(query, dim=1), F.normalize(ref, dim=1),
                        torch.as_tensor(ref_y, dtype=torch.long, device=ref.device), n_cls, k=5)
    return wf1(y_query, pred.cpu().numpy())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=["OURS_V7", "A1_LR1E4"])
    p.add_argument("--perc", default="5")
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--out", default="results/laziness")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, missing = [], []
    for ds, m1, m2 in DATASETS:
        a = np.load(f"{ds}/{m1}_data_normalized.npy", mmap_mode="r")
        b = np.load(f"{ds}/{m2}_data_normalized.npy", mmap_mode="r")
        y = np.load(f"{ds}/labels.npy")
        tr = np.load(f"{ds}/train_idx.npy")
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
                lab = tr[np.load(f"{ds}/labelled_samples_{args.perc}_{run}.npy")]
                R, Q = forward_all(model, a, b, lab), forward_all(model, a, b, te)
                W, bias = model.classifier.weight.float(), model.classifier.bias.float()
                d = W.shape[1] // 2
                part1, part2 = Q["f1"] @ W[:, :d].T, Q["f2"] @ W[:, d:].T
                n1 = (part1 - part1.mean(0)).norm(dim=1).mean().item()
                n2 = (part2 - part2.mean(0)).norm(dim=1).mean().item()
                yt = y[te]
                row = dict(dataset=ds, folder=folder, perc=args.perc, run=run,
                           f1_joint=wf1(yt, Q["logits"].argmax(1).cpu().numpy()),
                           norm_m1=n1, norm_m2=n2, share_m1=100 * n1 / (n1 + n2),
                           f1_partial_m1=wf1(yt, (part1 + bias).argmax(1).cpu().numpy()),
                           f1_partial_m2=wf1(yt, (part2 + bias).argmax(1).cpu().numpy()),
                           knn_cls_m1=knn_f1(R["cls1"], y[lab], Q["cls1"], yt, n_cls),
                           knn_cls_m2=knn_f1(R["cls2"], y[lab], Q["cls2"], yt, n_cls),
                           knn_fused_m1=knn_f1(R["f1"], y[lab], Q["f1"], yt, n_cls),
                           knn_fused_m2=knn_f1(R["f2"], y[lab], Q["f2"], yt, n_cls))
                rows.append(row)
                print(ds, folder, run, " ".join(f"{k}={v:.2f}" for k, v in row.items() if isinstance(v, float)),
                      flush=True)
                del model
                torch.cuda.empty_cache()
    fields = list(rows[0].keys())
    with open(f"{args.out}/laziness_per_split.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])

    pre = {}
    if os.path.exists(PRETRAINED_KNN):
        for r in csv.DictReader(open(PRETRAINED_KNN)):
            if r["source"] == "ours" and r["perc"] == args.perc:
                pre.setdefault((r["dataset"], r["modality"]), []).append(float(r["f1_weighted"]))
    num = [k for k in fields if k not in ("dataset", "folder", "perc", "run")]
    lines = [f"modality laziness diagnostics, {args.perc} labels/class, weighted F1 x100, mean +- std over splits"]
    for ds, m1, m2 in DATASETS:
        for folder in args.methods:
            sel = [r for r in rows if r["dataset"] == ds and r["folder"] == folder]
            if not sel:
                continue
            mean = {k: np.mean([r[k] for r in sel]) for k in num}
            std = {k: np.std([r[k] for r in sel]) for k in num}
            f = lambda k: f"{mean[k]:.2f}+-{std[k]:.2f}"
            p1, p2 = (np.mean(pre.get((ds, m), [np.nan])) for m in (m1, m2))
            lines += [f"{ds} {folder} (n={len(sel)}): joint {f('f1_joint')}",
                      f"  D1 share of logit variation: {m1} {mean['share_m1']:.1f}% / {m2} {100 - mean['share_m1']:.1f}%"
                      f" | partial-head F1: {m1} {f('f1_partial_m1')}  {m2} {f('f1_partial_m2')}",
                      f"  D2 k-NN final CLS: {m1} {f('knn_cls_m1')} (pretrained frozen {p1:.2f})  "
                      f"{m2} {f('knn_cls_m2')} (pretrained frozen {p2:.2f})",
                      f"  D2 k-NN fused f_m: {m1} {f('knn_fused_m1')}  {m2} {f('knn_fused_m2')}"]
    lines += [f"missing checkpoint: {m}" for m in missing]
    open(f"{args.out}/laziness_summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
