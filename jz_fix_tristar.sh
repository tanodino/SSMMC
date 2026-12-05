#!/bin/bash
# Fix of the TRISTAR pretraining mix-up (found 2026-12-05): from 2026-11-30 16:57 to 2026-12-05 11:11,
# TRISTAR_STD/PRETRAIN_V2/checkpoint_latest.pth on Jean Zay was the no_cross (L1 + L2) checkpoint (upload mix-up).
# The correct file is now in place (md5 OK, no_cross = False). This script, run ONCE:
#   1. moves aside (never deletes) the TRISTAR checkpoints trained from the wrong encoders, into
#      TRISTAR_STD/INVALID_PRETRAIN_NOCROSS_2026-11-30/<folder>/ :
#        OURS_V8_SUPCON/25_*.pth, 50_*.pth (main table)   V8_ABL_NO_FT_SSL/5_*.pth (lambda = 0)
#        V8_ABL_NO_MOD_SUPCON/5_*.pth (beta = 0)
#      (NOT touched: OURS_V8_SUPCON/5_* (workstation), V8_ABL_NO_CROSS and V8_MONO_* (use PRETRAIN_V2_NOCROSS on
#       purpose), V8_ABL_NO_PRETRAIN (no pretraining), all EUROSAT_STD / SUNRGBD_STD folders);
#   2. cancels the jobs stuck in DependencyNeverSatisfied (Semi-ViT stage 2 whose FC stage 1 failed).
#   cd $WORK/SSMMC/SSMMC && bash jz_fix_tristar.sh --dry   # only print what would be done
#   bash jz_fix_tristar.sh                                 # do it
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
run() { echo "$*"; [ $DRY -eq 1 ] || "$@"; }
bad=TRISTAR_STD/INVALID_PRETRAIN_NOCROSS_2026-11-30
n=0
for spec in "OURS_V8_SUPCON 25_ 50_" "V8_ABL_NO_FT_SSL 5_" "V8_ABL_NO_MOD_SUPCON 5_"; do
  set -- $spec; f=$1; shift
  for pre in "$@"; do
    for ck in TRISTAR_STD/$f/${pre}[0-9].pth; do
      [ -f "$ck" ] || continue
      run mkdir -p $bad/$f; run mv "$ck" $bad/$f/; n=$((n + 1))
    done
  done
done
echo "$n checkpoint(s) moved aside$([ $DRY -eq 1 ] && echo ' (dry run)')"
stuck=$(squeue -u $USER -h -o "%i %j %r" | awk '$3=="DependencyNeverSatisfied" {print $1}')
for j in $stuck; do run scancel $j; done
echo "$(echo $stuck | wc -w) stuck job(s) cancelled$([ $DRY -eq 1 ] && echo ' (dry run)')"
