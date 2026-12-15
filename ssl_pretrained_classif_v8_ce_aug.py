"""
v8 CE ablation WITH AUGMENTED VIEWS (author 2026-12-15): copy of ssl_pretrained_classif_v8_ce.py where the labelled
pairs are seen exactly as in ProSeCCo (two augmented views per pair, pretrain_v2.make_views "two_aug", CE on both
views), so that ONLY the head / loss differs from the full model (SupCon + prototypes -> linear classifier + CE).
Purpose: disentangle the effect of the head from the effect of the (non-)augmentation of the labelled pairs.
Output: <DS>/V8_ABL_CE_LINEAR_AUG/<perc>_<run>.pth. Everything else identical to ssl_pretrained_classif_v8_ce.py:

v8 CE ablation: ProSeCCo with a LINEAR CLASSIFIER trained with cross-entropy instead of the supervised contrastive
stage (agreed with the author 2026-12-15, ablation table, 5 labelled pairs per class, 3 datasets x 5 splits).

Identical to ssl_pretrained_classif_v8_supcon.py (same data, splits, encoders initialized from PRETRAIN_V2, fusion MLP
phi = fusion_g 768 -> 384 -> 128 on [CLS_1 || CLS_2], batch sizes 16 labelled + 96 unlabelled, unlabelled loss
0.1 * (L1 + L2 + L3), optimizer AdamW with backbone lr 5e-6 / fresh lr 5e-5, weight decay 1e-4, fp16 autocast,
gradient clipping 1.0, EMA momentum 0.95 per epoch from epoch 30, 400 epochs, saved EMA checkpoint), EXCEPT:
  (a) classifier: a linear layer W on the joint embedding z = phi([CLS_1 || CLS_2]) (128 -> n_classes); phi is kept;
  (b) labelled loss = CE(W z) with weight 1; NO SupCon(z), NO per-modality heads psi_m / p_m (removed from the model);
      total loss = 0.1 * (L1 + L2 + L3) + CE(W z);
  (c) the labelled pairs are used as they are (original images, NO augmentation, one view) -- author's choice;
      the unlabelled pairs keep the augmented views of the self-supervised loss;
  (d) prediction = argmax of the linear classifier (no prototypes).
The new modules (fusion_g, classifier) use the fresh learning rate (5e-5).

Usage:
    python ssl_pretrained_classif_v8_ce.py SUNRGBD_STD RGB DEPTH 5 0 SUNRGBD_STD/PRETRAIN_V2/checkpoint_latest.pth
    python ssl_pretrained_classif_v8_ce.py --self_check
Output: <DS>/V8_ABL_CE_LINEAR/<perc>_<run>.pth (EMA weights; prediction = model.predict(x1, x2).argmax(1)).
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

from model import SFFCConfig, ViTEncoder
from functions import MOMENTUM_EMA, cumulate_EMA, WARM_UP_EPOCH_EMA, EPOCHS, RATIO_LABELED_UNLABELED_BATCHES
from ssl_pretrained_classif_v5 import wrap_gradient_checkpointing
from pretrain_v2 import compute_losses, make_views, make_projector, AUGS, RECIPES

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SSL = RECIPES["standard"]
NEW_MODULES = ("fusion_g.", "classifier.")


class LinearCEModelV8(nn.Module):
    """same encoders / projectors / cross heads / fusion MLP as SupConModelV8; linear classifier on z instead of the
    per-modality heads and prototypes"""

    def __init__(self, config: SFFCConfig, embed_dim: int = 384, z_hidden: int = 384, z_dim: int = 128):
        super().__init__()
        self.modality_1_encoder = ViTEncoder(img_size=config.img_size_m1, patch_size=config.patch_size_m1,
                                             in_chans=config.in_chans_m1)
        self.modality_2_encoder = ViTEncoder(img_size=config.img_size_m2, patch_size=config.patch_size_m2,
                                             in_chans=config.in_chans_m2)
        self.projector_m1 = make_projector(embed_dim)     # L1
        self.projector_m2 = make_projector(embed_dim)     # L2
        self.cross_head_m1 = make_projector(embed_dim)    # L3
        self.cross_head_m2 = make_projector(embed_dim)
        self.fusion_g = nn.Sequential(nn.Linear(2 * embed_dim, z_hidden), nn.ReLU(), nn.Linear(z_hidden, z_dim))
        self.classifier = nn.Linear(z_dim, config.num_classes)

    def forward(self, x1, x2):
        """class logits [B, C]"""
        c1, c2 = self.modality_1_encoder(x1), self.modality_2_encoder(x2)
        return self.classifier(self.fusion_g(torch.cat([c1, c2], dim=1)))

    @torch.no_grad()
    def predict(self, x1, x2):
        return self.forward(x1, x2).float()


def load_pretrain_v2_checkpoint(model, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    result = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith(NEW_MODULES)]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint {path} does not match LinearCEModelV8: missing {missing[:8]} "
                           f"unexpected {list(result.unexpected_keys)[:8]}")
    print(f"Loaded encoders + projectors + cross-modal heads from {path} (fusion_g, classifier are new)")


@torch.no_grad()
def predict_all(model, x1, x2, device, bs=128):
    model.eval()
    out = []
    for i in range(0, len(x1), bs):
        with autocast('cuda', enabled=(device == "cuda")):
            out.append(model.predict(x1[i:i + bs].to(device), x2[i:i + bs].to(device)).argmax(1).cpu())
    return torch.cat(out).numpy()


def parse_args():
    p = argparse.ArgumentParser(description="v8 CE ablation: L1+L2+L3 on unlabelled data, CE with a linear "
                                            "classifier on z on the (non-augmented) labelled data")
    p.add_argument("dataset_path", nargs="?")
    p.add_argument("first_prefix", nargs="?")
    p.add_argument("second_prefix", nargs="?")
    p.add_argument("perc", nargs="?")
    p.add_argument("run_id", nargs="?")
    p.add_argument("checkpoint_path", nargs="?")
    p.add_argument("--output_dir", default="V8_ABL_CE_LINEAR_AUG")
    p.add_argument("--lambda-ssl", type=float, default=0.1)
    p.add_argument("--backbone-lr", type=float, default=5e-6)
    p.add_argument("--fresh-lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=int, default=EPOCHS, help="only for short tests; default = v8's 400")
    p.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--self_check", action="store_true")
    a = p.parse_args()
    if not a.self_check and None in (a.dataset_path, a.first_prefix, a.second_prefix, a.perc, a.run_id,
                                     a.checkpoint_path):
        p.error("dataset_path first_prefix second_prefix perc run_id checkpoint_path are required")
    return a


def self_check():
    import tempfile
    from pretrain_v2 import PretrainModel as PretrainModelV2
    from ssl_pretrained_classif_v8_supcon import SupConModelV8
    torch.manual_seed(0)
    ok = True
    cfg = SFFCConfig(img_size_m1=32, img_size_m2=32, patch_size_m1=8, patch_size_m2=8, in_chans_m1=3,
                     in_chans_m2=1, num_classes=4)
    pre = PretrainModelV2(32, 32, 3, 1, patch_size=8, cross_heads=True)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "c.pth")
        torch.save({"model_state_dict": pre.state_dict()}, path)
        m = LinearCEModelV8(cfg)
        load_pretrain_v2_checkpoint(m, path, "cpu")
    same = all(torch.equal(v, m.state_dict()[k]) for k, v in pre.state_dict().items())
    ok &= same
    print(f"[{'OK  ' if same else 'FAIL'}] all pretrained tensors loaded exactly")
    # same backbone + fusion MLP as v8 (only the heads differ)
    v8 = {k: v.shape for k, v in SupConModelV8(cfg).state_dict().items() if not k.startswith(("head_p", "prototypes"))}
    ce = {k: v.shape for k, v in m.state_dict().items() if not k.startswith("classifier")}
    good = v8 == ce
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] same modules as v8 except the heads (v8: head_p1/p2 + prototypes, "
          f"here: classifier)")
    out = m.eval().predict(torch.randn(4, 3, 32, 32), torch.randn(4, 1, 32, 32))
    good = tuple(out.shape) == (4, 4)
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] logits shape {tuple(out.shape)}")
    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    batch_size = 16
    args = parse_args()
    if args.self_check:
        sys.exit(0 if self_check() else 1)
    print(vars(args))
    A = AUGS[SSL["aug"]]
    ssl_kw = dict(shared_dim=192, temp_intra=SSL["temp_intra"], temp_cross=SSL["temp_cross"], use_cross=True,
                  views=SSL["views"], cross_mode=SSL["cross_mode"], intra_weight=SSL["intra_weight"])
    print(f"loss = {args.lambda_ssl} * (L1 + L2 + L3) + CE(W z), two augmented views of the labelled pairs")

    # ---------------- data (as v8) ----------------
    ds = args.dataset_path
    first_data = np.load("%s/%s_data_normalized.npy" % (ds, args.first_prefix))
    second_data = np.load("%s/%s_data_normalized.npy" % (ds, args.second_prefix))
    full_labels = np.load("%s/labels.npy" % ds)
    train_idx = np.load("%s/train_idx.npy" % ds)
    labelled_idx = np.load("%s/labelled_samples_%s_%s.npy" % (ds, args.perc, args.run_id))
    unlabelled_idx = np.setdiff1d(np.arange(len(train_idx)), labelled_idx)
    f_lab = torch.tensor(first_data[train_idx][labelled_idx], dtype=torch.float32)
    s_lab = torch.tensor(second_data[train_idx][labelled_idx], dtype=torch.float32)
    y_lab = torch.tensor(full_labels[train_idx][labelled_idx], dtype=torch.int64)
    n_classes = len(np.unique(y_lab.numpy()))
    test_idx = np.setdiff1d(np.arange(full_labels.shape[0]), train_idx)
    f_te = torch.tensor(first_data[test_idx], dtype=torch.float32)
    s_te = torch.tensor(second_data[test_idx], dtype=torch.float32)
    y_te = full_labels[test_idx]
    print("labelled %d | unlabelled %d | test %d | classes %d" % (len(f_lab), len(unlabelled_idx), len(y_te),
                                                                  n_classes))
    dir_name = os.path.join(ds, args.output_dir)
    os.makedirs(dir_name, exist_ok=True)
    output_file = os.path.join(dir_name, "%s_%s.pth" % (args.perc, args.run_id))

    dataloader_lab_train = DataLoader(TensorDataset(f_lab, s_lab, y_lab), shuffle=True, batch_size=batch_size,
                                      num_workers=0, pin_memory=True, drop_last=False)
    dataloader_unl_train = DataLoader(
        TensorDataset(torch.tensor(first_data[train_idx][unlabelled_idx], dtype=torch.float32),
                      torch.tensor(second_data[train_idx][unlabelled_idx], dtype=torch.float32)),
        shuffle=True, batch_size=batch_size * RATIO_LABELED_UNLABELED_BATCHES, num_workers=6, pin_memory=True,
        persistent_workers=True, prefetch_factor=4, drop_last=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------------- model ----------------
    config = SFFCConfig(img_size_m1=f_lab.shape[2], img_size_m2=s_lab.shape[2], patch_size_m1=8, patch_size_m2=8,
                        in_chans_m1=f_lab.shape[1], in_chans_m2=s_lab.shape[1], num_classes=n_classes,
                        hidden_dim=256, dropout=0.1)
    model = LinearCEModelV8(config).to(device)
    load_pretrain_v2_checkpoint(model, args.checkpoint_path, device)
    if args.grad_checkpointing:
        model.modality_1_encoder.transformer = wrap_gradient_checkpointing(model.modality_1_encoder.transformer)
        model.modality_2_encoder.transformer = wrap_gradient_checkpointing(model.modality_2_encoder.transformer)
    backbone_modules = (model.modality_1_encoder, model.modality_2_encoder, model.projector_m1, model.projector_m2,
                        model.cross_head_m1, model.cross_head_m2)
    optimizer = torch.optim.AdamW([
        {"params": [p for m in backbone_modules for p in m.parameters()], "lr": args.backbone_lr,
         "weight_decay": 1e-4},
        {"params": [p for m in (model.fusion_g, model.classifier) for p in m.parameters()],
         "lr": args.fresh_lr, "weight_decay": 1e-4},
    ])
    scaler = GradScaler('cuda')
    ssl_loss_fn = torch.compile(compute_losses)
    sys.stdout.flush()

    # ---------------- training ----------------
    ema_weights = None
    for epoch in range(args.epochs):
        model.train()
        start_time = time.time()
        sums = torch.zeros(5, device=device)   # total, L1, L2, L3, CE
        n_batches = 0
        for f_unl, s_unl in dataloader_unl_train:
            optimizer.zero_grad(set_to_none=True)
            f_unl = f_unl.to(device, non_blocking=True)
            s_unl = s_unl.to(device, non_blocking=True)
            f_l, s_l, y_l = next(iter(dataloader_lab_train))
            f_l, s_l, y_l = f_l.to(device), s_l.to(device), y_l.to(device)

            views = make_views(f_unl, s_unl, SSL["views"], A)                 # outside autocast, fp32
            x1a, x2a, x1b, x2b = make_views(f_l, s_l, "two_aug", A)            # two views of the labelled pairs (as v8)
            with autocast('cuda'):
                loss_ssl, parts = ssl_loss_fn(model, *views, **ssl_kw)
                logits = model(torch.cat([x1a, x1b]), torch.cat([x2a, x2b]))
            ce = F.cross_entropy(logits.float(), torch.cat([y_l, y_l]))
            loss = args.lambda_ssl * loss_ssl + ce

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            sums += torch.stack([loss.detach().float(), parts[0].float(), parts[1].float(), parts[2].float(),
                                 ce.detach()])
            n_batches += 1
        elapsed_time = time.time() - start_time

        if epoch >= WARM_UP_EPOCH_EMA:
            ema_weights = cumulate_EMA(model, ema_weights, MOMENTUM_EMA)

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            if epoch >= WARM_UP_EPOCH_EMA:
                current_state_dict = copy.deepcopy(model.state_dict())
                model.load_state_dict(ema_weights)
            p = predict_all(model, f_te, s_te, device)
            if epoch >= WARM_UP_EPOCH_EMA:
                model.load_state_dict(current_state_dict)
            m = (sums / max(n_batches, 1)).tolist()
            print(f"epoch {epoch} total={m[0]:.4f} L1={m[1]:.4f} L2={m[2]:.4f} L3={m[3]:.4f} CE={m[4]:.4f} "
                  f"F1={100 * f1_score(y_te, p, average='weighted'):.2f} one_epoch_time={elapsed_time:.2f}")
            sys.stdout.flush()

    if ema_weights is not None:
        model.load_state_dict(ema_weights)
    torch.save(model.state_dict(), output_file)
    p = predict_all(model, f_te, s_te, device)
    print("final (EMA weights): F1 = %.2f" % (100 * f1_score(y_te, p, average="weighted")))
    print("Saved to %s" % output_file)
