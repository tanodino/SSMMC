"""ours_init.py -- load OUR cross-modal pretrained encoders (pretrain_v2.py, L1 + L2 + L3,
<DS>/PRETRAIN_V2/checkpoint_latest.pth) into modality_1_encoder / modality_2_encoder of a competitor model, in place of
the MAE encoders (mae_init.load_mae_encoders). Controlled comparison "competitors with the same initialization as
ProSeCCo" (agreed with the author 2026-12-04): ONLY the initial encoder weights change, nothing else.
Same class (model.ViTEncoder), same parameter names and shapes as the MAE encoders (checked: 150 tensors) -> strict
loading. The checkpoint must come from the full pretraining (no_cross is not True)."""
import torch


def ours_encoder_state_dicts(dataset_path, device="cpu"):
    path = "%s/PRETRAIN_V2/checkpoint_latest.pth" % dataset_path
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("args", {}).get("no_cross") is True:
        raise RuntimeError("%s was pretrained with --no_cross (L1 + L2 only): not the ProSeCCo pretraining" % path)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    out = []
    for m in (1, 2):
        prefix = "modality_%d_encoder." % m
        enc = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
        if not enc:
            raise RuntimeError("no %s* tensors in %s" % (prefix, path))
        out.append(enc)
    return path, out


def load_ours_encoders(model, dataset_path, first_prefix=None, second_prefix=None, device="cuda"):
    """same signature as mae_init.load_mae_encoders (the modality prefixes are not needed: one checkpoint per dataset)"""
    path, (sd1, sd2) = ours_encoder_state_dicts(dataset_path, device)
    model.modality_1_encoder.load_state_dict(sd1, strict=True)
    model.modality_2_encoder.load_state_dict(sd2, strict=True)
    print("OUR pretrained encoders (L1 + L2 + L3) loaded from %s" % path, flush=True)
