"""
Ablation (agreed 2026-11-28): our fine-tuning (ssl_pretrained_classif_v7.py) with the LAST ViT layer only.

Runs the source of ssl_pretrained_classif_v7.py UNCHANGED except one line: the fused layers are [depth - 1]
(layer 12) instead of the quarterly layers [2, 5, 8, 11] (0-based). Pretraining initialisation (pretrain_v2
checkpoint), losses (CE + 0.1 * (L1 + L2 + L3)), views, EMA, learning rates, epochs, evaluation and saving are
exactly those of v7. With a single layer, layer dropout has no effect (v7 always keeps at least one layer) and the
gating reduces to one scalar weight.

Usage: same arguments as v7, default --output_dir ABL_LAST_LAYER
    python ssl_pretrained_classif_v7_lastlayer.py SUNRGBD_STD RGB DEPTH 5 0 SUNRGBD_STD/PRETRAIN_V2/checkpoint_latest.pth
"""
import os
import sys

V7 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssl_pretrained_classif_v7.py")
LAYERS_LINE = ("    layer_indices = list(range(depth)) if args.all_layers_combination "
               "else get_quarterly_layer_indices(depth)\n")
LAST_ONLY = ('    layer_indices = [depth - 1]\n'
             '    print(f"ablation: LAST ViT layer only, layer_indices (0-based) = {layer_indices}", flush=True)\n')

src = open(V7).read()
if src.count(LAYERS_LINE) != 1:
    sys.exit(f"cannot build the last-layer variant: the layer line occurs {src.count(LAYERS_LINE)} times in {V7}")
src = src.replace(LAYERS_LINE, LAST_ONLY)

argv = sys.argv[1:]
if "--self_check" not in argv and not any(a.startswith("--output_dir") for a in argv):
    argv += ["--output_dir", "ABL_LAST_LAYER"]
if "--all_layers_combination" in argv:
    sys.exit("--all_layers_combination contradicts this ablation")
sys.argv = [V7] + argv
exec(compile(src, V7 + " (ablation: last layer only)", "exec"), {"__name__": "__main__", "__file__": V7})
