"""
v8 ablation (i) "w/o pretraining" (agreed 2026-11-30): the v8 fine-tuning (ssl_pretrained_classif_v8_supcon.py)
WITHOUT pretraining. Runs the source of ssl_pretrained_classif_v8_supcon.py UNCHANGED except one line: the pretrain_v2
checkpoint is not loaded, so encoders, projectors, cross-modal heads, fusion network and per-modality heads all start
from random init. Losses (SupCon joint + per-modality, 0.1 * (L1 + L2 + L3)), views, EMA, epochs, batch sizes,
prototypes, evaluation and saving are exactly those of v8.
Learning rates: 1e-4 for all modules by default (agreed 2026-11-30, as the v7 ablation A1_LR1E4; can be overridden
with v8's flags --backbone-lr / --fresh-lr).
Usage (no checkpoint argument):
    python ssl_pretrained_classif_v8_scratch.py SUNRGBD_STD RGB DEPTH 5 0 [v8 flags]
        default --output_dir V8_ABL_NO_PRETRAIN
"""
import os
import sys

V8 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssl_pretrained_classif_v8_supcon.py")
LOAD_LINE = "    load_pretrain_v2_checkpoint(model, args.checkpoint_path, device)\n"
NO_LOAD = ('    print("v8 ablation: NO pretraining -- pretrain_v2 checkpoint NOT loaded, '
           'all modules from random init", flush=True)\n')
src = open(V8).read()
if src.count(LOAD_LINE) != 1:
    sys.exit(f"cannot build the variant: the checkpoint-loading line occurs {src.count(LOAD_LINE)} times in {V8}")
src = src.replace(LOAD_LINE, NO_LOAD)
argv = sys.argv[1:]
if "--self_check" not in argv:
    if len(argv) < 5 or any(a.startswith("-") for a in argv[:5]):
        sys.exit("usage: ssl_pretrained_classif_v8_scratch.py DATASET MOD1 MOD2 PERC RUN [v8 flags]")
    argv = argv[:5] + ["NO_PRETRAINING"] + argv[5:]      # v8's parser needs a checkpoint_path positional
    defaults = {"--output_dir": "V8_ABL_NO_PRETRAIN", "--backbone-lr": "1e-4", "--fresh-lr": "1e-4"}
    for flag, value in defaults.items():
        if not any(a == flag or a.startswith(flag + "=") for a in argv):
            argv += [flag, value]
sys.argv = [V8] + argv
exec(compile(src, V8 + " (ablation: no pretraining)", "exec"), {"__name__": "__main__", "__file__": V8})
