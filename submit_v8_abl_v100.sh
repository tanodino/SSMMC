#!/bin/bash
# v8 ablations (ii) "w/o cross-modal loss L3 in both stages" and (iii) "w/o self-supervised loss in fine-tuning"
# (lambda = 0) on EUROSAT and TRISTAR (agreed 2026-11-30; Jean Zay run asked by the author 2026-12-01, after the SUN RGB-D
# runs on the workstation validated both scripts). Same commands as the SUN RGB-D runs (logs/pilot_v8/jobs_r3.txt):
#   (ii)  ssl_pretrained_classif_v8_nocross.py <DS> <m1> <m2> 5 <run> <DS>/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth
#         (L1 + L2 pretraining; fine-tuning = v8 with use_cross=False; the script refuses a checkpoint not pretrained
#         with --no_cross)                                                        -> <DS>/V8_ABL_NO_CROSS/5_<run>.pth
#   (iii) ssl_pretrained_classif_v8_supcon.py <DS> <m1> <m2> 5 <run> <DS>/PRETRAIN_V2/checkpoint_latest.pth --lambda-ssl 0
#         (SupCon joint + per-modality only, no L1 + L2 + L3 on the unlabelled pairs)  -> <DS>/V8_ABL_NO_FT_SSL/5_<run>.pth
# 5 labels per class x 5 splits x 2 datasets x 2 variants = 20 jobs, task_v100_v2.sh "out" (checks only the job's own
# checkpoint: the other ablations / main / mono jobs of the same split may run at the same time). --time 20 h (no resume).
# Needs the PRETRAIN_V2 and PRETRAIN_V2_NOCROSS checkpoints of EUROSAT / TRISTAR (csv steps 53-54).
# Done or queued tasks are skipped. Safe to run again.
#   cd $WORK/SSMMC/SSMMC && bash submit_v8_abl_v100.sh --dry   # only print the commands
#   bash submit_v8_abl_v100.sh                                 # submit
# Logs: slurm_logs/v8nox_<DS>_5_<run>_<jobid>.out (no L3), slurm_logs/v8l0_<DS>_5_<run>_<jobid>.out (lambda = 0)
# Exported by jz_export_v8.sh (V8_ABL_NO_CROSS and V8_ABL_NO_FT_SSL are in its method list).
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
mkdir -p slurm_logs
queued=$(squeue -u $USER -h -o "%j" 2>/dev/null)
n=0; failed=()
for ds in "EUROSAT_STD SAR MS" "TRISTAR_STD DEPTH THERMAL"; do
  set -- $ds; d=$1; m1=$2; m2=$3
  for f in labels.npy train_idx.npy ${m1}_data_normalized.npy ${m2}_data_normalized.npy; do
    [ -f $d/$f ] || echo "WARNING: missing $d/$f"
  done
  # variant: tag output_folder script checkpoint extra_args
  for v in "v8nox V8_ABL_NO_CROSS ssl_pretrained_classif_v8_nocross.py PRETRAIN_V2_NOCROSS" \
           "v8l0 V8_ABL_NO_FT_SSL ssl_pretrained_classif_v8_supcon.py PRETRAIN_V2 --lambda-ssl 0"; do
    set -- $v; tag=$1; out=$2; script=$3; ck=$d/$4/checkpoint_latest.pth; shift 4; extra="$*"
    [ -f $ck ] || { echo "WARNING: missing $ck, $d $out skipped"; continue; }
    for perc in 5; do for run in 0 1 2 3 4; do
      [ -f $d/labelled_samples_${perc}_${run}.npy ] || { echo "WARNING: missing $d/labelled_samples_${perc}_${run}.npy"; continue; }
      [ -f $d/$out/${perc}_${run}.pth ] && continue
      name=${tag}_${d%%_*}_${perc}_${run}
      echo "$queued" | grep -qx "$name" && continue
      cmd="sbatch --time=20:00:00 --job-name=$name task_v100_v2.sh out $out $script $d $m1 $m2 $perc $run $ck $extra --output_dir $out"
      if [ $DRY -eq 1 ]; then echo "$cmd"; else $cmd || failed+=("$cmd"); fi
      n=$((n + 1))
    done; done
  done
done
echo "$n job(s)$([ $DRY -eq 1 ] && echo ' (dry run, nothing submitted)'), ${#failed[@]} refused"
for c in "${failed[@]}"; do echo "REFUSED: $c"; done
