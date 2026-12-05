#!/bin/bash
# Read-only check (2026-12-05): which pretraining is in each PRETRAIN_V2 / PRETRAIN_V2_NOCROSS checkpoint on Jean Zay.
# Reason: ours_init.py refused TRISTAR_STD/PRETRAIN_V2/checkpoint_latest.pth ("pretrained with --no_cross"), while the
# workstation copy is correct (no_cross = False). Prints md5 (vs the workstation values in pretrain_v2_ckpts.md5),
# file dates and the no_cross flag stored in each checkpoint.
#   cd $WORK/SSMMC/SSMMC && git pull && bash jz_check_pretrain.sh > pretrain_check.txt 2>&1
cd $WORK/SSMMC/SSMMC
module purge > /dev/null 2>&1; module load pytorch-gpu/py3/2.3.0 > /dev/null 2>&1
echo "== md5 vs workstation (OK = identical to the workstation file)"; md5sum -c pretrain_v2_ckpts.md5
echo; echo "== file dates"
ls -l --time-style=full-iso {EUROSAT_STD,TRISTAR_STD}/PRETRAIN_V2*/checkpoint_latest.pth
echo; echo "== other files in the PRETRAIN_V2 folders (a pretraining run on Jean Zay would leave logs / other checkpoints)"
ls -la --time-style=full-iso TRISTAR_STD/PRETRAIN_V2/ TRISTAR_STD/PRETRAIN_V2_NOCROSS/
echo; echo "== no_cross flag stored in each checkpoint"
python - <<'PY'
import torch
for d in ("EUROSAT_STD", "TRISTAR_STD"):
    for f in ("PRETRAIN_V2", "PRETRAIN_V2_NOCROSS"):
        c = torch.load(f"{d}/{f}/checkpoint_latest.pth", map_location="cpu", weights_only=False)
        print(d, f, "no_cross =", c.get("args", {}).get("no_cross"), "| epoch", c.get("epoch"))
PY
echo; echo "== Jean Zay jobs since 2026-11-28 whose name suggests a pretraining run"
sacct -u $USER -S 2026-11-28 -X --format=JobID,JobName%28,State%12,Start,End -n | grep -iE "pre|nocross|pv2" || echo "(none)"
