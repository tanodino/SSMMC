#!/bin/bash
# After jz_fix_tristar.sh (2026-12-05): run the 4 submit scripts; each one skips done or queued jobs, so only the
# moved-aside TRISTAR runs and the failed same-initialization runs are resubmitted.
#   bash jz_resubmit_after_fix.sh --dry   # counts only
#   bash jz_resubmit_after_fix.sh         # submit
cd $WORK/SSMMC/SSMMC
for s in submit_v8_main_v100.sh submit_v8_beta0_v100.sh submit_v8_abl_v100.sh submit_oursinit_v100.sh; do
  echo "== $s"; bash $s $1 2>&1 | grep -vE "^sbatch" | tail -4
  [ "$1" == "--dry" ] && bash $s --dry 2>&1 | grep -E "^sbatch" | grep -oE "job-name=[^ ]+"
done
