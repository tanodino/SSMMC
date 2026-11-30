#!/bin/bash
# v8 main table on Jean Zay (agreed 2026-11-30: SUN RGB-D runs locally, the remaining blocks on Jean Zay):
#   ssl_pretrained_classif_v8_supcon.py (default settings, = the local pilot) with the pretrain_v2 checkpoint
#   EUROSAT 50 labels x 5 splits + TRISTAR 25 and 50 labels x 5 splits = 15 INDIVIDUAL jobs
#   task_v100.sh plain ssl_pretrained_classif_v8_supcon.py <DS> <m1> <m2> <perc> <run> <DS>/PRETRAIN_V2/checkpoint_latest.pth
#   --time 20 h (local RTX 3090 shared by 2 jobs, 400 epochs: EUROSAT ~10.3 h, TRISTAR ~15.2 h; no resume)
# Needs <DS>/PRETRAIN_V2/checkpoint_latest.pth (csv steps 53-54). Done or queued tasks are skipped. Safe to run again.
#   cd $WORK/SSMMC/SSMMC && bash submit_v8_main_v100.sh --dry   # only print the commands
#   bash submit_v8_main_v100.sh                                 # submit
# Results: <DS>_STD/OURS_V8_SUPCON/<perc>_<run>.pth (+ logs in slurm_logs/v8main_<DS>_<perc>_<run>_<jobid>.out)
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
mkdir -p slurm_logs
queued=$(squeue -u $USER -h -o "%j" 2>/dev/null)
n=0; failed=()
for ds in "EUROSAT_STD SAR MS 50" "TRISTAR_STD DEPTH THERMAL 25 50"; do
  set -- $ds; d=$1; m1=$2; m2=$3; shift 3; percs="$*"
  ck=$d/PRETRAIN_V2/checkpoint_latest.pth
  [ -f $ck ] || { echo "WARNING: missing $ck, $d skipped"; continue; }
  for f in labels.npy train_idx.npy ${m1}_data_normalized.npy ${m2}_data_normalized.npy; do
    [ -f $d/$f ] || echo "WARNING: missing $d/$f"
  done
  for perc in $percs; do for run in 0 1 2 3 4; do
    [ -f $d/labelled_samples_${perc}_${run}.npy ] || { echo "WARNING: missing $d/labelled_samples_${perc}_${run}.npy"; continue; }
    [ -f $d/OURS_V8_SUPCON/${perc}_${run}.pth ] && continue
    name=v8main_${d%%_*}_${perc}_${run}
    echo "$queued" | grep -qx "$name" && continue
    cmd="sbatch --time=20:00:00 --job-name=$name task_v100.sh plain ssl_pretrained_classif_v8_supcon.py $d $m1 $m2 $perc $run $ck"
    if [ $DRY -eq 1 ]; then echo "$cmd"; else $cmd || failed+=("$cmd"); fi
    n=$((n + 1))
  done; done
done
echo "$n job(s)$([ $DRY -eq 1 ] && echo ' (dry run, nothing submitted)'), ${#failed[@]} refused"
for c in "${failed[@]}"; do echo "REFUSED: $c"; done
