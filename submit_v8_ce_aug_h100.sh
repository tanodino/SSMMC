#!/bin/bash
# v8 ablation "linear classifier + CE, two augmented views" (author 2026-12-15): ssl_pretrained_classif_v8_ce_aug.py, from our
# pretrained encoders (<DS>/PRETRAIN_V2), loss 0.1 * (L1 + L2 + L3) + CE(W z), labelled pairs in two augmented views (as ProSeCCo).
# all 3 datasets, 5 labels x 5 splits = 15 individual H100 jobs
# (xfp@v100 exhausted). Time limit 19:59 (local RTX 3090: EuroSAT ~10 h, TRISTAR ~15 h; the script has no resume).
# Tasks whose result exists or that are already queued are skipped. Safe to run again.
#   cd $WORK/SSMMC/SSMMC && bash submit_v8_ce_aug_h100.sh --dry   # only print the commands
#   bash submit_v8_ce_aug_h100.sh                                 # submit
# Results: <DS>/V8_ABL_CE_LINEAR_AUG/5_<run>.pth (+ logs in slurm_logs/v8ceaug_<DS>_5_<run>_<jobid>.out)
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
mkdir -p slurm_logs
queued=$(squeue -u $USER -h -o "%j" 2>/dev/null)
n=0; failed=()
for ds in "SUNRGBD_STD RGB DEPTH" "EUROSAT_STD SAR MS" "TRISTAR_STD DEPTH THERMAL"; do
  set -- $ds; d=$1; m1=$2; m2=$3
  for f in labels.npy train_idx.npy ${m1}_data_normalized.npy ${m2}_data_normalized.npy PRETRAIN_V2/checkpoint_latest.pth; do
    [ -f $d/$f ] || echo "WARNING: missing $d/$f"
  done
  for perc in 5; do for run in 0 1 2 3 4; do
    [ -f $d/labelled_samples_${perc}_${run}.npy ] || { echo "WARNING: missing $d/labelled_samples_${perc}_${run}.npy"; continue; }
    [ -f $d/V8_ABL_CE_LINEAR_AUG/${perc}_${run}.pth ] && continue
    name=v8ceaug_${d%%_*}_${perc}_${run}
    echo "$queued" | grep -qx "$name" && continue
    cmd="sbatch --job-name=$name task_h100.sh ssl_pretrained_classif_v8_ce_aug.py $d $m1 $m2 $perc $run $d/PRETRAIN_V2/checkpoint_latest.pth"
    if [ $DRY -eq 1 ]; then echo "$cmd"; else $cmd || failed+=("$cmd"); fi
    n=$((n + 1))
  done; done
done
echo "$n job(s)$([ $DRY -eq 1 ] && echo ' (dry run, nothing submitted)'), ${#failed[@]} refused"
for c in "${failed[@]}"; do echo "REFUSED: $c"; done
