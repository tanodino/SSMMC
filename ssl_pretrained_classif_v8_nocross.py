"""
v8 ablation (ii) "w/o cross-modal loss L3 in both stages" (agreed 2026-11-30).
  * pretraining: the encoders of <DS>/PRETRAIN_V2_NOCROSS (pretrain_v2.py --no_cross, i.e. L1 + L2 only = SimCLR on
    each modality, same recipe and budget as ours); the checkpoint MUST have been trained with no_cross (checked);
  * fine-tuning: the source of ssl_pretrained_classif_v8_supcon.py UNCHANGED except one token: use_cross=False in the
    self-supervised loss on the unlabelled pairs, i.e. 0.1 * (L1 + L2) instead of 0.1 * (L1 + L2 + L3). SupCon (joint +
    per-modality), views, learning rates (5e-6 / 5e-5), EMA, epochs, prototypes, saving are exactly those of v8.
    The cross-modal heads are loaded but receive no gradient (unused).
Usage:
    python ssl_pretrained_classif_v8_nocross.py SUNRGBD_STD RGB DEPTH 5 0 SUNRGBD_STD/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth
        default --output_dir V8_ABL_NO_CROSS
"""
import os
import sys

V8 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssl_pretrained_classif_v8_supcon.py")
CROSS_ON = "use_cross=True,"
src = open(V8).read()
if src.count(CROSS_ON) != 1:
    sys.exit(f"cannot build the variant: '{CROSS_ON}' occurs {src.count(CROSS_ON)} times in {V8}")
src = src.replace(CROSS_ON, "use_cross=False,")
FORMULA = 'print(f"loss = {args.lambda_ssl} * (L1 + L2 + L3) + '
if src.count(FORMULA) != 1:
    sys.exit(f"cannot build the variant: loss print line not found in {V8}")
src = src.replace(FORMULA, 'print("v8 ablation: L3 OFF in fine-tuning (use_cross=False), L3 logged as 0", flush=True); '
                           'print(f"loss = {args.lambda_ssl} * (L1 + L2) + ')
argv = sys.argv[1:]
if "--self_check" not in argv:
    if len(argv) < 6 or any(a.startswith("-") for a in argv[:6]):
        sys.exit("usage: ssl_pretrained_classif_v8_nocross.py DATASET MOD1 MOD2 PERC RUN NOCROSS_CHECKPOINT [v8 flags]")
    import torch
    ckpt_args = torch.load(argv[5], map_location="cpu", weights_only=False).get("args", {})
    if ckpt_args.get("no_cross") is not True:
        sys.exit(f"{argv[5]} was not pretrained with --no_cross (args: no_cross={ckpt_args.get('no_cross')}); "
                 f"use <DS>/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth")
    if not any(a == "--output_dir" or a.startswith("--output_dir=") for a in argv):
        argv += ["--output_dir", "V8_ABL_NO_CROSS"]
sys.argv = [V8] + argv
exec(compile(src, V8 + " (ablation: no L3 in both stages)", "exec"), {"__name__": "__main__", "__file__": V8})
