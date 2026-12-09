"""simclr_init.py -- copy of ours_init.py (left unchanged): load the per-modality SimCLR encoders (pretrain_v2.py with
--no_cross, i.e., L1 + L2 only, same recipe and budget as our pretraining; <DS>/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth)
into modality_1_encoder / modality_2_encoder of a competitor model. Extension of the same-initialization table with a
standard SimCLR initialization (agreed with the author 2026-12-09): ONLY the initial encoder weights change.
The checkpoint MUST come from the no-cross pretraining (no_cross is True), the reverse check of ours_init.py."""
import torch


def simclr_encoder_state_dicts(dataset_path, device="cpu"):
    path = "%s/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth" % dataset_path
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("args", {}).get("no_cross") is not True:
        raise RuntimeError("%s was not pretrained with --no_cross: not the SimCLR (L1 + L2) pretraining" % path)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    out = []
    for m in (1, 2):
        prefix = "modality_%d_encoder." % m
        enc = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        if not enc:
            raise RuntimeError("no %s* tensors in %s" % (prefix, path))
        out.append(enc)
    return path, out


def load_simclr_encoders(model, dataset_path, first_prefix=None, second_prefix=None, device="cuda"):
    """same signature as mae_init.load_mae_encoders (the modality prefixes are not needed: one checkpoint per dataset)"""
    path, (sd1, sd2) = simclr_encoder_state_dicts(dataset_path, device)
    model.modality_1_encoder.load_state_dict(sd1, strict=True)
    model.modality_2_encoder.load_state_dict(sd2, strict=True)
    print("SimCLR encoders (L1 + L2, no cross-modal term) loaded from %s" % path, flush=True)
