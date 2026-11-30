#!/bin/bash
# v8 ablation (i) "w/o pretraining" (agreed 2026-11-30): ssl_pretrained_classif_v8_scratch.py = v8 fine-tuning
# (SupCon joint + per-modality, 0.1 * (L1 + L2 + L3), nearest class mean) from RANDOMLY initialized encoders,
# lr 1e-4 for all modules (script default). Needs NO pretrained checkpoint.
# 5 labels per class x 5 splits x 3 datasets = 15 INDIVIDUAL jobs:
#   task_v100.sh plain ssl_pretrained_classif_v8_scratch.py <DS> <m1> <m2> 5 <run>   (one retry)
#   --time SUNRGBD 6 h, EUROSAT / TRISTAR 20 h (local RTX 3090 shared by 2 jobs, 400 epochs: SUNRGBD ~2.2 h,
#   EUROSAT ~10.3 h, TRISTAR ~15.2 h; the script has no resume, so the limit must cover the whole run)
# Tasks whose result exists or that are already queued are skipped. Safe to run again.
#   cd $WORK/SSMMC/SSMMC && bash submit_v8_scratch_v100.sh --dry   # only print the commands
#   bash submit_v8_scratch_v100.sh                                 # submit
# Results: <DS>_STD/V8_ABL_NO_PRETRAIN/5_<run>.pth (+ logs in slurm_logs/v8scr_<DS>_5_<run>_<jobid>.out)
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
mkdir -p slurm_logs
queued=$(squeue -u $USER -h -o "%j" 2>/dev/null)
n=0; failed=()
for ds in "SUNRGBD_STD RGB DEPTH 06:00:00" "EUROSAT_STD SAR MS 20:00:00" "TRISTAR_STD DEPTH THERMAL 20:00:00"; do
  set -- $ds; d=$1; m1=$2; m2=$3; t=$4
  for f in labels.npy train_idx.npy ${m1}_data_normalized.npy ${m2}_data_normalized.npy; do
    [ -f $d/$f ] || echo "WARNING: missing $d/$f"
  done
  for perc in 5; do for run in 0 1 2 3 4; do
    [ -f $d/labelled_samples_${perc}_${run}.npy ] || { echo "WARNING: missing $d/labelled_samples_${perc}_${run}.npy"; continue; }
    [ -f $d/V8_ABL_NO_PRETRAIN/${perc}_${run}.pth ] && continue
    name=v8scr_${d%%_*}_${perc}_${run}
    echo "$queued" | grep -qx "$name" && continue
    cmd="sbatch --time=$t --job-name=$name task_v100.sh plain ssl_pretrained_classif_v8_scratch.py $d $m1 $m2 $perc $run"
    if [ $DRY -eq 1 ]; then echo "$cmd"; else $cmd || failed+=("$cmd"); fi
    n=$((n + 1))
  done; done
done
echo "$n job(s)$([ $DRY -eq 1 ] && echo ' (dry run, nothing submitted)'), ${#failed[@]} refused"
for c in "${failed[@]}"; do echo "REFUSED: $c"; done
