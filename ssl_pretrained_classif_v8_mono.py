"""
v8 mono-modal counterpart (agreed 2026-11-30, analysis "Benefit of multi-modality", 5 labels per class): our
framework run on ONE modality only, so that the comparison with the bi-modal v8 is not confounded by cross-modal
information.
  * pretraining: the encoder of the chosen modality from <DS>/PRETRAIN_V2_NOCROSS (pretrain_v2.py --no_cross: L1 + L2,
    the two encoders share no parameter nor loss term, so each one is a SimCLR encoder of its modality alone, same
    recipe and budget as ours); the checkpoint MUST have been trained with no_cross (checked);
  * fine-tuning (same as v8 with one modality, head agreed with the author: phi_mono only, NO psi term):
        z = phi_mono(c),  phi_mono = MLP 384 -> 384 -> 128 (Linear, ReLU, Linear),  c = final CLS token
        loss = SupCon(z) on the labelled images (2 augmented views, T = 0.1)
               + 0.1 * L_m on the unlabelled images (SimCLR: NT-Xent between the projector outputs of two augmented
                 views, T = 0.2, projector inherited from the pretraining, BN over both views -- as L1 / L2 of v8)
  * prediction: nearest class mean on the normalized z (prototypes of the labelled images stored in the checkpoint).
Everything else as v8: data / splits, 16 labelled + 96 unlabelled images per batch, augmentations of pretrain_v2
(the paired augmentation applied to the chosen modality), AdamW lr 5e-6 (encoder, projector) / 5e-5 (phi_mono),
weight decay 1e-4, fp16 autocast, gradient clipping 1.0, EMA momentum 0.95 per epoch from epoch 30, 400 epochs.

Usage (the two modality prefixes are those of the pair / of the pretraining, --modality selects the one used):
    python ssl_pretrained_classif_v8_mono.py SUNRGBD_STD RGB DEPTH 5 0 SUNRGBD_STD/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth --modality 1
    python ssl_pretrained_classif_v8_mono.py --self_check
Output: <DS>/V8_MONO_<MOD>/<perc>_<run>.pth (EMA weights + prototypes; prediction = model.predict(x).argmax(1)).
"""

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torch.amp import autocast, GradScaler
from sklearn.metrics import f1_score

from model import ViTEncoder
from functions import MOMENTUM_EMA, cumulate_EMA, WARM_UP_EPOCH_EMA, EPOCHS, RATIO_LABELED_UNLABELED_BATCHES
from ssl_pretrained_classif_v5 import wrap_gradient_checkpointing, knn_classify
from pretrain_v2 import make_projector, augment_pair, nt_xent, AUGS, RECIPES
from ssl_pretrained_classif_v8_supcon import supcon_loss, class_prototypes, ncm_predict

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SSL = RECIPES["standard"]


class MonoSupConModelV8(nn.Module):
    """one encoder + its SimCLR projector (from the pretraining) + phi_mono + class prototypes"""

    def __init__(self, img_size, in_chans, num_classes, patch_size=8, embed_dim=384, z_hidden=384, z_dim=128):
        super().__init__()
        self.encoder = ViTEncoder(img_size=img_size, patch_size=patch_size, in_chans=in_chans)
        self.projector = make_projector(embed_dim)
        self.phi = nn.Sequential(nn.Linear(embed_dim, z_hidden), nn.ReLU(), nn.Linear(z_hidden, z_dim))
        self.register_buffer("prototypes", torch.zeros(num_classes, z_dim))

    def embed(self, x):
        c = self.encoder(x)
        return c, self.phi(c)

    @torch.no_grad()
    def predict(self, x):
        z = F.normalize(self.embed(x)[1].float(), dim=1)
        return z @ self.prototypes.T


def load_mono_from_pretrain_v2(model, path, modality, device, require_no_cross=True):
    """encoder + projector of modality m (1 or 2) of a pretrain_v2 checkpoint; phi and prototypes stay new"""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if require_no_cross and ckpt.get("args", {}).get("no_cross") is not True:
        raise RuntimeError(f"{path} was not pretrained with --no_cross: the mono-modal model must not see the other "
                           f"modality (use <DS>/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth)")
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    sub = {}
    for src, dst in ((f"modality_{modality}_encoder.", "encoder."), (f"projector_m{modality}.", "projector.")):
        sub.update({dst + k[len(src):]: v for k, v in sd.items() if k.startswith(src)})
    result = model.load_state_dict(sub, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith(("phi.", "prototypes"))]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint {path} does not match MonoSupConModelV8: missing {missing[:8]} "
                           f"unexpected {list(result.unexpected_keys)[:8]}")
    print(f"Loaded encoder + projector of modality {modality} from {path} (phi_mono is new)")


def augment_one(x, A):
    """one augmented view of a single-modality batch: the paired augmentation of pretrain_v2 (shared spatial ops,
    radiometric ops per modality) applied to this modality alone"""
    return augment_pair(x, x, A)[0]


@torch.no_grad()
def all_embeddings(model, x, device, bs=128):
    cs, zs = [], []
    for i in range(0, len(x), bs):
        with autocast('cuda', enabled=(device == "cuda")):
            c, z = model.embed(x[i:i + bs].to(device))
        cs.append(c.float())
        zs.append(z.float())
    return torch.cat(cs), torch.cat(zs)


@torch.no_grad()
def set_prototypes(model, x_lab, y_lab, n_classes, device):
    model.eval()
    z = all_embeddings(model, x_lab, device)[1]
    model.prototypes.copy_(class_prototypes(z, y_lab.to(device), n_classes))


@torch.no_grad()
def evaluate_mono(model, x_lab, y_lab, x_te, n_classes, device, k=5):
    """dict head -> test predictions; 'ncm_z' is the method's prediction (k-NN on z and NCM on the CLS: logs only)"""
    model.eval()
    (rc, rz), (qc, qz) = all_embeddings(model, x_lab, device), all_embeddings(model, x_te, device)
    y = y_lab.to(device)
    preds = {"ncm_z": ncm_predict(rz, y, qz, n_classes),
             "knn_z": knn_classify(F.normalize(qz, dim=1), F.normalize(rz, dim=1), y, n_classes, k=k),
             "ncm_cls": ncm_predict(rc, y, qc, n_classes)}
    return {h: p.cpu().numpy() for h, p in preds.items()}


def parse_args():
    p = argparse.ArgumentParser(description="v8 mono-modal counterpart: SimCLR (L_m) on unlabelled images + SupCon on "
                                            "labelled images, nearest-class-mean prediction, one modality only")
    p.add_argument("dataset_path", nargs="?")
    p.add_argument("first_prefix", nargs="?")
    p.add_argument("second_prefix", nargs="?")
    p.add_argument("perc", nargs="?")
    p.add_argument("run_id", nargs="?")
    p.add_argument("checkpoint_path", nargs="?")
    p.add_argument("--modality", type=int, choices=(1, 2), help="1 = first_prefix, 2 = second_prefix")
    p.add_argument("--output_dir", default=None, help="default V8_MONO_<prefix of the chosen modality>")
    p.add_argument("--lambda-ssl", type=float, default=0.1)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--backbone-lr", type=float, default=5e-6)
    p.add_argument("--fresh-lr", type=float, default=5e-5)
    p.add_argument("--k-neighbors", type=int, default=5)
    p.add_argument("--epochs", type=int, default=EPOCHS, help="only for short tests; default = v8's 400")
    p.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--self_check", action="store_true")
    a = p.parse_args()
    if not a.self_check and (None in (a.dataset_path, a.first_prefix, a.second_prefix, a.perc, a.run_id,
                                      a.checkpoint_path) or a.modality is None):
        p.error("dataset_path first_prefix second_prefix perc run_id checkpoint_path --modality are required")
    return a


def self_check():
    import tempfile
    from pretrain_v2 import PretrainModel as PretrainModelV2
    torch.manual_seed(0)
    ok = True
    pre = PretrainModelV2(32, 32, 3, 1, patch_size=8, cross_heads=True)
    for m, chans in ((1, 3), (2, 1)):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.pth")
            torch.save({"model_state_dict": pre.state_dict(), "args": {"no_cross": True}}, path)
            model = MonoSupConModelV8(32, chans, num_classes=4)
            load_mono_from_pretrain_v2(model, path, m, "cpu")
            torch.save({"model_state_dict": pre.state_dict(), "args": {"no_cross": False}}, path)
            try:
                load_mono_from_pretrain_v2(MonoSupConModelV8(32, chans, 4), path, m, "cpu")
                refused = False
            except RuntimeError:
                refused = True
        psd = pre.state_dict()
        same = all(torch.equal(v, psd[f"modality_{m}_encoder." + k[len("encoder."):]])
                   for k, v in model.state_dict().items() if k.startswith("encoder.")) and \
            all(torch.equal(v, psd[f"projector_m{m}." + k[len("projector."):]])
                for k, v in model.state_dict().items() if k.startswith("projector."))
        ok &= same and refused
        print(f"[{'OK  ' if same else 'FAIL'}] modality {m}: encoder + projector loaded exactly")
        print(f"[{'OK  ' if refused else 'FAIL'}] modality {m}: checkpoint pretrained WITH L3 refused")
    c, z = model.eval().embed(torch.randn(4, 1, 32, 32))
    good = tuple(c.shape) == (4, 384) and tuple(z.shape) == (4, 128)
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] shapes cls {tuple(c.shape)} z {tuple(z.shape)}")
    v = augment_one(torch.randn(6, 1, 32, 32), AUGS[SSL["aug"]])
    good = tuple(v.shape) == (6, 1, 32, 32)
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] augmented view shape {tuple(v.shape)}")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    batch_size = 16
    args = parse_args()
    if args.self_check:
        sys.exit(0 if self_check() else 1)
    mod_prefix = args.first_prefix if args.modality == 1 else args.second_prefix
    args.output_dir = args.output_dir or f"V8_MONO_{mod_prefix}"
    print(vars(args))
    A = AUGS[SSL["aug"]]
    T = args.temperature
    print(f"MONO-MODAL ({mod_prefix}): loss = {args.lambda_ssl} * L_m + SupCon(z), T = {T}, "
          f"T_intra = {SSL['temp_intra']}")

    # ---------------- data (as v8, one modality) ----------------
    ds = args.dataset_path
    data = np.load("%s/%s_data_normalized.npy" % (ds, mod_prefix))
    full_labels = np.load("%s/labels.npy" % ds)
    train_idx = np.load("%s/train_idx.npy" % ds)
    labelled_idx = np.load("%s/labelled_samples_%s_%s.npy" % (ds, args.perc, args.run_id))
    unlabelled_idx = np.setdiff1d(np.arange(len(train_idx)), labelled_idx)
    x_lab = torch.tensor(data[train_idx][labelled_idx], dtype=torch.float32)
    y_lab = torch.tensor(full_labels[train_idx][labelled_idx], dtype=torch.int64)
    n_classes = len(np.unique(y_lab.numpy()))
    test_idx = np.setdiff1d(np.arange(full_labels.shape[0]), train_idx)
    x_te = torch.tensor(data[test_idx], dtype=torch.float32)
    y_te = full_labels[test_idx]
    print("labelled %d | unlabelled %d | test %d | classes %d" % (len(x_lab), len(unlabelled_idx), len(y_te),
                                                                  n_classes))
    dir_name = os.path.join(ds, args.output_dir)
    os.makedirs(dir_name, exist_ok=True)
    output_file = os.path.join(dir_name, "%s_%s.pth" % (args.perc, args.run_id))

    dataloader_lab_train = DataLoader(TensorDataset(x_lab, y_lab), shuffle=True, batch_size=batch_size,
                                      num_workers=0, pin_memory=True, drop_last=False)
    dataloader_unl_train = DataLoader(
        TensorDataset(torch.tensor(data[train_idx][unlabelled_idx], dtype=torch.float32)),
        shuffle=True, batch_size=batch_size * RATIO_LABELED_UNLABELED_BATCHES, num_workers=6, pin_memory=True,
        persistent_workers=True, prefetch_factor=4, drop_last=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------------- model ----------------
    model = MonoSupConModelV8(x_lab.shape[2], x_lab.shape[1], n_classes).to(device)
    load_mono_from_pretrain_v2(model, args.checkpoint_path, args.modality, device)
    if args.grad_checkpointing:
        model.encoder.transformer = wrap_gradient_checkpointing(model.encoder.transformer)
    optimizer = torch.optim.AdamW([
        {"params": [p for m in (model.encoder, model.projector) for p in m.parameters()], "lr": args.backbone_lr,
         "weight_decay": 1e-4},
        {"params": list(model.phi.parameters()), "lr": args.fresh_lr, "weight_decay": 1e-4},
    ])
    scaler = GradScaler('cuda')
    sys.stdout.flush()

    # ---------------- training ----------------
    ema_weights = None
    for epoch in range(args.epochs):
        model.train()
        start_time = time.time()
        sums = torch.zeros(3, device=device)   # total, L_m, SupCon_z
        n_batches = 0
        for (x_unl,) in dataloader_unl_train:
            optimizer.zero_grad(set_to_none=True)
            x_unl = x_unl.to(device, non_blocking=True)
            x_l, y_l = next(iter(dataloader_lab_train))
            x_l, y_l = x_l.to(device), y_l.to(device)

            ua, ub = augment_one(x_unl, A), augment_one(x_unl, A)       # outside autocast, fp32
            la, lb = augment_one(x_l, A), augment_one(x_l, A)          # two views of the labelled images
            y2 = torch.cat([y_l, y_l])
            n = x_unl.shape[0]
            with autocast('cuda'):
                h = model.encoder(torch.cat([ua, ub]))
                pa, pb = model.projector(h).split(n)                    # BN over both views (as L1 / L2 of v8)
                _, z = model.embed(torch.cat([la, lb]))
            loss_m = nt_xent(pa, pb, SSL["temp_intra"])
            sc_z = supcon_loss(z, y2, T)
            loss = args.lambda_ssl * loss_m + sc_z

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            sums += torch.stack([loss.detach().float(), loss_m.detach().float(), sc_z.detach()])
            n_batches += 1
        elapsed_time = time.time() - start_time

        if epoch >= WARM_UP_EPOCH_EMA:
            ema_weights = cumulate_EMA(model, ema_weights, MOMENTUM_EMA)

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            if epoch >= WARM_UP_EPOCH_EMA:
                current_state_dict = copy.deepcopy(model.state_dict())
                model.load_state_dict(ema_weights)
            preds = evaluate_mono(model, x_lab, y_lab, x_te, n_classes, device, k=args.k_neighbors)
            if epoch >= WARM_UP_EPOCH_EMA:
                model.load_state_dict(current_state_dict)
            m = (sums / max(n_batches, 1)).tolist()
            f1s = " ".join(f"F1-{h}={100 * f1_score(y_te, p, average='weighted'):.2f}" for h, p in preds.items())
            print(f"epoch {epoch} total={m[0]:.4f} L_m={m[1]:.4f} SupCon_z={m[2]:.4f} {f1s} "
                  f"one_epoch_time={elapsed_time:.2f}")
            sys.stdout.flush()

    if ema_weights is not None:
        model.load_state_dict(ema_weights)
    set_prototypes(model, x_lab, y_lab, n_classes, device)
    torch.save(model.state_dict(), output_file)
    model.eval()
    p = torch.cat([model.predict(x_te[i:i + 128].to(device)).argmax(1).cpu()
                   for i in range(0, len(x_te), 128)]).numpy()
    print("final (stored prototypes): F1 = %.2f" % (100 * f1_score(y_te, p, average="weighted")))
    print("Saved to %s" % output_file)
