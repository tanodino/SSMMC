"""
v8 (SupCon): semi-supervised fine-tuning with a DISTANCE-BASED supervised stage (design agreed 2026-11-29, option (c)).

Motivation (diagnostics of 2026-11-29): with 5 labels per class, distance-based heads on the fine-tuned FINAL CLS
tokens beat v7's head (layer fusion + linear classifier trained with CE); the pretraining is contrastive as well.

What changes relative to v7 (everything else identical: data, splits, batch sizes 16 labelled + 96 unlabelled,
unlabelled loss 0.1 * (L1 + L2 + L3) computed by pretrain_v2.compute_losses, optimiser, learning rates, fp16
autocast, gradient clipping, EMA momentum 0.95 per epoch from epoch 30, 400 epochs, saved EMA checkpoint):
  * features = the FINAL CLS token of each encoder (no layer fusion, no classifier, no CE);
  * joint embedding  z  = g([CLS_1 || CLS_2]),  g = 2-layer MLP 768 -> 384 -> 128 (Linear, ReLU, Linear);
  * per-modality embeddings  p_m = head_pm(CLS_m),  Linear 384 -> 128;
  * labelled loss = SupCon(z) + beta * [SupCon(p_1) + SupCon(p_2)],  beta = 0.5, temperature 0.1
    (Khosla et al. 2020, positives = same class; per-modality terms: positives within the modality only, no
    cross-modal positives); each labelled pair is seen in two augmented views (pretrain_v2.make_views, same
    augmentation as the self-supervised branch), so every anchor has at least one positive;
  * total loss = 0.1 * (L1 + L2 + L3) + SupCon(z) + 0.5 * [SupCon(p_1) + SupCon(p_2)];
  * prediction = nearest class mean: prototypes = class means of the L2-normalized z of the labelled pairs
    (no augmentation), cosine similarity. Also reported every 10 epochs (analysis only): k-NN (k=5) on z, nearest
    class mean on the concatenated normalized CLS tokens, and on each per-modality space p_m.

The new modules (fusion_g, head_p1, head_p2) use the "fresh" learning rate (5e-5), the pretrained ones (encoders,
projectors, cross-modal heads) the backbone learning rate (5e-6), as in v7.

Usage:
    python ssl_pretrained_classif_v8_supcon.py SUNRGBD_STD RGB DEPTH 5 0 SUNRGBD_STD/PRETRAIN_V2/checkpoint_latest.pth
    python ssl_pretrained_classif_v8_supcon.py --self_check
Output: <DS>/OURS_V8_SUPCON/<perc>_<run>.pth (EMA weights + the class prototypes, buffer "prototypes";
        prediction = model.predict(x1, x2).argmax(1)).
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
from ssl_pretrained_classif_v5 import wrap_gradient_checkpointing, knn_classify
from pretrain_v2 import compute_losses, make_views, make_projector, AUGS, RECIPES

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

SSL = RECIPES["standard"]


# ==========================================================================
# Model: same names as pretrain_v2.PretrainModel (encoders, projectors, cross heads) + new SupCon heads
# ==========================================================================
class SupConModelV8(nn.Module):
    def __init__(self, config: SFFCConfig, embed_dim: int = 384, z_hidden: int = 384, z_dim: int = 128,
                 p_dim: int = 128):
        super().__init__()
        self.modality_1_encoder = ViTEncoder(img_size=config.img_size_m1, patch_size=config.patch_size_m1,
                                             in_chans=config.in_chans_m1)
        self.modality_2_encoder = ViTEncoder(img_size=config.img_size_m2, patch_size=config.patch_size_m2,
                                             in_chans=config.in_chans_m2)
        self.projector_m1 = make_projector(embed_dim)     # L1
        self.projector_m2 = make_projector(embed_dim)     # L2
        self.cross_head_m1 = make_projector(embed_dim)    # L3
        self.cross_head_m2 = make_projector(embed_dim)
        # new modules
        self.fusion_g = nn.Sequential(nn.Linear(2 * embed_dim, z_hidden), nn.ReLU(), nn.Linear(z_hidden, z_dim))
        self.head_p1 = nn.Linear(embed_dim, p_dim)
        self.head_p2 = nn.Linear(embed_dim, p_dim)
        # class prototypes of the nearest-class-mean prediction (normalized class means of z over the labelled
        # pairs, set at the end of training by set_prototypes(); saved in the checkpoint)
        self.register_buffer("prototypes", torch.zeros(config.num_classes, z_dim))

    def embed(self, x1, x2):
        """final CLS tokens, joint embedding z, per-modality embeddings p1, p2 (not normalized)"""
        c1, c2 = self.modality_1_encoder(x1), self.modality_2_encoder(x2)
        return c1, c2, self.fusion_g(torch.cat([c1, c2], dim=1)), self.head_p1(c1), self.head_p2(c2)

    @torch.no_grad()
    def predict(self, x1, x2):
        """cosine similarity of the normalized z to the stored class prototypes [B, C] (argmax = prediction)"""
        z = F.normalize(self.embed(x1, x2)[2].float(), dim=1)
        return z @ self.prototypes.T


NEW_MODULES = ("fusion_g.", "head_p1.", "head_p2.", "prototypes")


def load_pretrain_v2_checkpoint(model, path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    result = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith(NEW_MODULES)]
    if missing or result.unexpected_keys:
        raise RuntimeError(f"checkpoint {path} does not match SupConModelV8: missing {missing[:8]} "
                           f"unexpected {list(result.unexpected_keys)[:8]}")
    print(f"Loaded encoders + projectors + cross-modal heads from {path} (fusion_g, head_p1, head_p2 are new)")


def supcon_loss(feats, labels, temperature):
    """Supervised contrastive loss (Khosla et al. 2020, 'L_out'): feats [N, d] (normalized here), labels [N].
    For each anchor: -mean over its positives of log( exp(s_ap / T) / sum_{a' != a} exp(s_aa' / T) ).
    Anchors without positives are ignored."""
    f = F.normalize(feats.float(), dim=1)
    sim = f @ f.T / temperature
    n = f.shape[0]
    self_mask = torch.eye(n, dtype=torch.bool, device=f.device)
    pos = (labels[:, None] == labels[None, :]) & ~self_mask
    sim = sim.masked_fill(self_mask, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    valid = n_pos > 0
    mean_log_prob_pos = log_prob.masked_fill(~pos, 0.0).sum(1)[valid] / n_pos[valid]
    return -mean_log_prob_pos.mean()


@torch.no_grad()
def all_embeddings(model, x1, x2, device, bs=128):
    out = {k: [] for k in ("c1", "c2", "z", "p1", "p2")}
    for i in range(0, len(x1), bs):
        with autocast('cuda', enabled=(device == "cuda")):
            e = model.embed(x1[i:i + bs].to(device), x2[i:i + bs].to(device))
        for k, v in zip(out, e):
            out[k].append(v.float())
    return {k: torch.cat(v) for k, v in out.items()}


def class_prototypes(ref, ref_y, n_classes):
    ref = F.normalize(ref, dim=1)
    return F.normalize(torch.stack([ref[ref_y == c].mean(0) for c in range(n_classes)]), dim=1)


@torch.no_grad()
def set_prototypes(model, x1_lab, x2_lab, y_lab, n_classes, device):
    """stores in model.prototypes the normalized class means of z over the labelled pairs (eval mode, no aug)"""
    model.eval()
    z = all_embeddings(model, x1_lab, x2_lab, device)["z"]
    model.prototypes.copy_(class_prototypes(z, y_lab.to(device), n_classes))


def ncm_predict(ref, ref_y, query, n_classes):
    ref, query = F.normalize(ref, dim=1), F.normalize(query, dim=1)
    protos = F.normalize(torch.stack([ref[ref_y == c].mean(0) for c in range(n_classes)]), dim=1)
    return (query @ protos.T).argmax(1)


@torch.no_grad()
def evaluate_v8(model, x1_lab, x2_lab, y_lab, x1_te, x2_te, n_classes, device, k=5):
    """returns dict head -> predictions (numpy) on the test set; 'ncm_z' is the method's prediction"""
    model.eval()
    R, Q = all_embeddings(model, x1_lab, x2_lab, device), all_embeddings(model, x1_te, x2_te, device)
    y = y_lab.to(device)
    cat = lambda d: torch.cat([F.normalize(d["c1"], dim=1), F.normalize(d["c2"], dim=1)], dim=1)
    preds = {"ncm_z": ncm_predict(R["z"], y, Q["z"], n_classes),
             "knn_z": knn_classify(F.normalize(Q["z"], dim=1), F.normalize(R["z"], dim=1), y, n_classes, k=k),
             "ncm_cls": ncm_predict(cat(R), y, cat(Q), n_classes),
             "ncm_p1": ncm_predict(R["p1"], y, Q["p1"], n_classes),
             "ncm_p2": ncm_predict(R["p2"], y, Q["p2"], n_classes)}
    return {h: p.cpu().numpy() for h, p in preds.items()}


def parse_args():
    p = argparse.ArgumentParser(description="v8: L1+L2+L3 on unlabelled data, SupCon (joint + per-modality) on "
                                            "labelled data, nearest-class-mean prediction")
    p.add_argument("dataset_path", nargs="?")
    p.add_argument("first_prefix", nargs="?")
    p.add_argument("second_prefix", nargs="?")
    p.add_argument("perc", nargs="?")
    p.add_argument("run_id", nargs="?")
    p.add_argument("checkpoint_path", nargs="?")
    p.add_argument("--output_dir", default="OURS_V8_SUPCON")
    p.add_argument("--lambda-ssl", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=0.5, help="weight of each per-modality SupCon term")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--backbone-lr", type=float, default=5e-6)
    p.add_argument("--fresh-lr", type=float, default=5e-5)
    p.add_argument("--k-neighbors", type=int, default=5)
    p.add_argument("--epochs", type=int, default=EPOCHS, help="only for short tests; default = v7's 400")
    p.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--self_check", action="store_true")
    p.add_argument("--add_prototypes", action="store_true",
                   help="only compute and store the prototypes in an existing checkpoint "
                        "<DS>/<output_dir>/<perc>_<run>.pth (saved before prototypes were stored), then exit")
    a = p.parse_args()
    if not a.self_check and None in (a.dataset_path, a.first_prefix, a.second_prefix, a.perc, a.run_id) + (
            () if a.add_prototypes else (a.checkpoint_path,)):
        p.error("dataset_path first_prefix second_prefix perc run_id checkpoint_path are required")
    return a


def self_check():
    import tempfile
    from pretrain_v2 import PretrainModel as PretrainModelV2
    torch.manual_seed(0)
    ok = True
    # SupCon vs a naive per-anchor loop
    f, y = torch.randn(12, 8), torch.tensor([0, 0, 1, 1, 2, 2, 0, 1, 2, 3, 3, 0])
    fn = F.normalize(f, dim=1)
    ref = []
    for a in range(12):
        others = [j for j in range(12) if j != a]
        denom = torch.logsumexp(torch.stack([fn[a] @ fn[j] / 0.1 for j in others]), 0)
        ps = [j for j in others if y[j] == y[a]]
        ref.append(-torch.stack([fn[a] @ fn[j] / 0.1 - denom for j in ps]).mean())
    err = (supcon_loss(f, y, 0.1) - torch.stack(ref).mean()).abs().item()
    ok &= err < 1e-5
    print(f"[{'OK  ' if err < 1e-5 else 'FAIL'}] SupCon == naive implementation  |diff| = {err:.1e}")
    # checkpoint loading
    cfg = SFFCConfig(img_size_m1=32, img_size_m2=32, patch_size_m1=8, patch_size_m2=8, in_chans_m1=3,
                     in_chans_m2=1, num_classes=4)
    pre = PretrainModelV2(32, 32, 3, 1, patch_size=8, cross_heads=True)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "c.pth")
        torch.save({"model_state_dict": pre.state_dict()}, path)
        m = SupConModelV8(cfg)
        load_pretrain_v2_checkpoint(m, path, "cpu")
    same = all(torch.equal(v, m.state_dict()[k]) for k, v in pre.state_dict().items())
    ok &= same
    print(f"[{'OK  ' if same else 'FAIL'}] all pretrained tensors loaded exactly")
    # shapes
    c1, c2, z, p1, p2 = m.eval().embed(torch.randn(4, 3, 32, 32), torch.randn(4, 1, 32, 32))
    good = tuple(z.shape) == (4, 128) and tuple(p1.shape) == (4, 128) and tuple(c1.shape) == (4, 384)
    ok &= good
    print(f"[{'OK  ' if good else 'FAIL'}] embedding shapes z {tuple(z.shape)} p1 {tuple(p1.shape)} cls {tuple(c1.shape)}")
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
    T, BETA = args.temperature, args.beta
    print(f"loss = {args.lambda_ssl} * (L1 + L2 + L3) + SupCon(z) + {BETA} * [SupCon(p1) + SupCon(p2)], T = {T}")

    # ---------------- data (as v7) ----------------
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
    model = SupConModelV8(config).to(device)
    if args.add_prototypes:
        state = torch.load(output_file, map_location=device)
        state.pop("prototypes", None)
        missing = model.load_state_dict(state, strict=False).missing_keys
        assert missing == ["prototypes"], missing
        set_prototypes(model, f_lab, s_lab, y_lab, n_classes, device)
        torch.save(model.state_dict(), output_file)
        p = model.predict(f_te[:256].to(device), s_te[:256].to(device)).argmax(1).cpu().numpy()
        print("prototypes stored in %s (accuracy on the first 256 test pairs: %.3f)" % (output_file,
                                                                                    (p == y_te[:256]).mean()))
        sys.exit(0)
    load_pretrain_v2_checkpoint(model, args.checkpoint_path, device)
    if args.grad_checkpointing:
        model.modality_1_encoder.transformer = wrap_gradient_checkpointing(model.modality_1_encoder.transformer)
        model.modality_2_encoder.transformer = wrap_gradient_checkpointing(model.modality_2_encoder.transformer)
    backbone_modules = (model.modality_1_encoder, model.modality_2_encoder, model.projector_m1, model.projector_m2,
                        model.cross_head_m1, model.cross_head_m2)
    optimizer = torch.optim.AdamW([
        {"params": [p for m in backbone_modules for p in m.parameters()], "lr": args.backbone_lr,
         "weight_decay": 1e-4},
        {"params": [p for m in (model.fusion_g, model.head_p1, model.head_p2) for p in m.parameters()],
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
        sums = torch.zeros(7, device=device)   # total, L1, L2, L3, SupCon_z, SupCon_p1, SupCon_p2
        n_batches = 0
        for f_unl, s_unl in dataloader_unl_train:
            optimizer.zero_grad(set_to_none=True)
            f_unl = f_unl.to(device, non_blocking=True)
            s_unl = s_unl.to(device, non_blocking=True)
            f_l, s_l, y_l = next(iter(dataloader_lab_train))
            f_l, s_l, y_l = f_l.to(device), s_l.to(device), y_l.to(device)

            views = make_views(f_unl, s_unl, SSL["views"], A)                 # outside autocast, fp32
            x1a, x2a, x1b, x2b = make_views(f_l, s_l, "two_aug", A)            # two views of the labelled pairs
            y2 = torch.cat([y_l, y_l])
            with autocast('cuda'):
                loss_ssl, parts = ssl_loss_fn(model, *views, **ssl_kw)
                _, _, z, p1, p2 = model.embed(torch.cat([x1a, x1b]), torch.cat([x2a, x2b]))
            sc_z = supcon_loss(z, y2, T)
            sc_p1, sc_p2 = supcon_loss(p1, y2, T), supcon_loss(p2, y2, T)
            loss = args.lambda_ssl * loss_ssl + sc_z + BETA * (sc_p1 + sc_p2)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            sums += torch.stack([loss.detach().float(), parts[0].float(), parts[1].float(), parts[2].float(),
                                 sc_z.detach(), sc_p1.detach(), sc_p2.detach()])
            n_batches += 1
        elapsed_time = time.time() - start_time

        if epoch >= WARM_UP_EPOCH_EMA:
            ema_weights = cumulate_EMA(model, ema_weights, MOMENTUM_EMA)

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            if epoch >= WARM_UP_EPOCH_EMA:
                current_state_dict = copy.deepcopy(model.state_dict())
                model.load_state_dict(ema_weights)
            preds = evaluate_v8(model, f_lab, s_lab, y_lab, f_te, s_te, n_classes, device, k=args.k_neighbors)
            if epoch >= WARM_UP_EPOCH_EMA:
                model.load_state_dict(current_state_dict)
            m = (sums / max(n_batches, 1)).tolist()
            f1s = " ".join(f"F1-{h}={100 * f1_score(y_te, p, average='weighted'):.2f}" for h, p in preds.items())
            print(f"epoch {epoch} total={m[0]:.4f} L1={m[1]:.4f} L2={m[2]:.4f} L3={m[3]:.4f} SupCon_z={m[4]:.4f} "
                  f"SupCon_p1={m[5]:.4f} SupCon_p2={m[6]:.4f} {f1s} one_epoch_time={elapsed_time:.2f}")
            sys.stdout.flush()

    if ema_weights is not None:
        model.load_state_dict(ema_weights)
    set_prototypes(model, f_lab, s_lab, y_lab, n_classes, device)
    torch.save(model.state_dict(), output_file)
    preds = model.eval().predict
    p = torch.cat([preds(f_te[i:i + 128].to(device), s_te[i:i + 128].to(device)).argmax(1).cpu()
                   for i in range(0, len(f_te), 128)]).numpy()
    print("final (stored prototypes): F1 = %.2f" % (100 * f1_score(y_te, p, average="weighted")))
    print("Saved to %s" % output_file)
