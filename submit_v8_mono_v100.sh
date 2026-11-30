#!/bin/bash
# v8 mono-modal counterpart (analysis "Benefit of multi-modality", agreed 2026-11-30; Jean Zay run asked by the
# author 2026-11-30): ssl_pretrained_classif_v8_mono.py = our framework on ONE modality (phi_mono, SupCon + NCM,
# 0.1 * SimCLR on the unlabelled images) from the encoder of that modality in <DS>/PRETRAIN_V2_NOCROSS (L1 + L2 only).
# 5 labels per class x 5 splits x 2 modalities x 2 datasets (EUROSAT SAR / MS, TRISTAR DEPTH / THERMAL) = 20 jobs.
# (SUN RGB-D RGB / DEPTH run on the workstation.)
#   sbatch task_v100_v2.sh out V8_MONO_<MOD> ssl_pretrained_classif_v8_mono.py <DS> <m1> <m2> 5 <run> <NOCROSS ckpt> --modality <1|2>
# task_v100_v2.sh "out" checks only the job's own checkpoint (the two modalities of a split may run at the same time).
# --time 20 h (no resume). Needs <DS>/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth (csv steps 53-54).
# Done or queued tasks are skipped. Safe to run again.
#   cd $WORK/SSMMC/SSMMC && bash submit_v8_mono_v100.sh --dry   # only print the commands
#   bash submit_v8_mono_v100.sh                                 # submit
# Results: <DS>_STD/V8_MONO_<MOD>/5_<run>.pth (+ logs in slurm_logs/v8mono_<DS>_<MOD>_5_<run>_<jobid>.out)
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
mkdir -p slurm_logs
queued=$(squeue -u $USER -h -o "%j" 2>/dev/null)
n=0; failed=()
for ds in "EUROSAT_STD SAR MS" "TRISTAR_STD DEPTH THERMAL"; do
  set -- $ds; d=$1; m1=$2; m2=$3
  ck=$d/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth
  [ -f $ck ] || { echo "WARNING: missing $ck, $d skipped"; continue; }
  for f in labels.npy train_idx.npy ${m1}_data_normalized.npy ${m2}_data_normalized.npy; do
    [ -f $d/$f ] || echo "WARNING: missing $d/$f"
  done
  for perc in 5; do for run in 0 1 2 3 4; do for mi in 1 2; do
    [ $mi -eq 1 ] && mod=$m1 || mod=$m2
    [ -f $d/labelled_samples_${perc}_${run}.npy ] || { echo "WARNING: missing $d/labelled_samples_${perc}_${run}.npy"; continue; }
    [ -f $d/V8_MONO_${mod}/${perc}_${run}.pth ] && continue
    name=v8mono_${d%%_*}_${mod}_${perc}_${run}
    echo "$queued" | grep -qx "$name" && continue
    cmd="sbatch --time=20:00:00 --job-name=$name task_v100_v2.sh out V8_MONO_${mod} ssl_pretrained_classif_v8_mono.py $d $m1 $m2 $perc $run $ck --modality $mi"
    if [ $DRY -eq 1 ]; then echo "$cmd"; else $cmd || failed+=("$cmd"); fi
    n=$((n + 1))
  done; done; done
done
echo "$n job(s)$([ $DRY -eq 1 ] && echo ' (dry run, nothing submitted)'), ${#failed[@]} refused"
for c in "${failed[@]}"; do echo "REFUSED: $c"; done
