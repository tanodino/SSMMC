#!/bin/bash
# v8 ablation (iv) "w/o per-modality SupCon" (beta = 0) on EUROSAT and TRISTAR (asked by the author 2026-12-01, after
# SUN RGB-D 5 labels showed beta = 0 close to the full method): ssl_pretrained_classif_v8_supcon.py UNCHANGED with
# --beta 0, i.e. labelled loss = SupCon(z) only (no SupCon(p_1), SupCon(p_2)); everything else (PRETRAIN_V2 encoders,
# 0.1 * (L1 + L2 + L3), learning rates, epochs, NCM prototypes) exactly as OURS_V8_SUPCON.
# 5 labels per class x 5 splits x 2 datasets (EUROSAT SAR / MS, TRISTAR DEPTH / THERMAL) = 10 jobs.
# (SUN RGB-D runs on the workstation.)
#   sbatch task_v100_v2.sh out V8_ABL_NO_MOD_SUPCON ssl_pretrained_classif_v8_supcon.py <DS> <m1> <m2> 5 <run> <ckpt> --beta 0 --output_dir V8_ABL_NO_MOD_SUPCON
# task_v100_v2.sh "out" checks only the job's own checkpoint (OURS_V8_SUPCON / mono / other ablations of the same split
# may run at the same time). --time 20 h (no resume). Needs <DS>/PRETRAIN_V2/checkpoint_latest.pth (csv steps 53-54).
# Done or queued tasks are skipped. Safe to run again.
#   cd $WORK/SSMMC/SSMMC && bash submit_v8_beta0_v100.sh --dry   # only print the commands
#   bash submit_v8_beta0_v100.sh                                 # submit
# Results: <DS>_STD/V8_ABL_NO_MOD_SUPCON/5_<run>.pth (+ logs in slurm_logs/v8b0_<DS>_5_<run>_<jobid>.out)
# Exported by jz_export_v8.sh (V8_ABL_NO_MOD_SUPCON is in its method list).
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
mkdir -p slurm_logs
queued=$(squeue -u $USER -h -o "%j" 2>/dev/null)
n=0; failed=()
out=V8_ABL_NO_MOD_SUPCON
for ds in "EUROSAT_STD SAR MS" "TRISTAR_STD DEPTH THERMAL"; do
  set -- $ds; d=$1; m1=$2; m2=$3
  ck=$d/PRETRAIN_V2/checkpoint_latest.pth
  [ -f $ck ] || { echo "WARNING: missing $ck, $d skipped"; continue; }
  for f in labels.npy train_idx.npy ${m1}_data_normalized.npy ${m2}_data_normalized.npy; do
    [ -f $d/$f ] || echo "WARNING: missing $d/$f"
  done
  for perc in 5; do for run in 0 1 2 3 4; do
    [ -f $d/labelled_samples_${perc}_${run}.npy ] || { echo "WARNING: missing $d/labelled_samples_${perc}_${run}.npy"; continue; }
    [ -f $d/$out/${perc}_${run}.pth ] && continue
    name=v8b0_${d%%_*}_${perc}_${run}
    echo "$queued" | grep -qx "$name" && continue
    cmd="sbatch --time=20:00:00 --job-name=$name task_v100_v2.sh out $out ssl_pretrained_classif_v8_supcon.py $d $m1 $m2 $perc $run $ck --beta 0 --output_dir $out"
    if [ $DRY -eq 1 ]; then echo "$cmd"; else $cmd || failed+=("$cmd"); fi
    n=$((n + 1))
  done; done
done
echo "$n job(s)$([ $DRY -eq 1 ] && echo ' (dry run, nothing submitted)'), ${#failed[@]} refused"
for c in "${failed[@]}"; do echo "REFUSED: $c"; done
