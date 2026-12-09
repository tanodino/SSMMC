#!/bin/bash
# Extension of the same-initialization table with a standard SimCLR initialization (agreed with the author 2026-12-09):
# the 3 competitors of the table start from the per-modality SimCLR encoders (<DS>/PRETRAIN_V2_NOCROSS/
# checkpoint_latest.pth = our pretraining recipe and budget WITHOUT the cross-modal term L3, simclr_init.py);
# ONLY the initial encoder weights change. Copy of submit_oursinit_v100.sh (left unchanged), same structure and --time.
# 5 labels per class x 5 splits, EUROSAT and TRISTAR (SUNRGBD runs on the workstation, logs/simclrinit/):
#   TCGM      tcgm_main_v4.py        (copy of tcgm_main_v3.py)        -> <DS>/TCGM_SIMCLRINIT/5_<run>.pth
#   KDMvC     kdmvc_training_v5.py   (copy of kdmvc_training_v4.py)   -> <DS>/KDMvC_SIMCLRINIT/5_<run>.pth
#   Semi-ViT  stage 1 baselines_main_v8.py ... FC (copy of v6)       -> <DS>/FC_SIMCLRINIT/5_<run>.pth
#             stage 2 semivit_main_v4.py ... FC (copy of semivit_main_v2.py), --dependency=afterok on stage 1
#             -> <DS>/SEMIVIT_FC_SIMCLRINIT/5_<run>.pth
# All jobs: task_v100_v2.sh out (checks only the job's own checkpoint, one retry).
# Needs <DS>/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth (on Jean Zay since 2026-11-30, md5 checked 2026-12-09:
# EUROSAT 11a0abbb..., TRISTAR 5984a247...). Done or queued tasks are skipped. Safe to run again.
#   cd $WORK/SSMMC/SSMMC && bash submit_simclrinit_v100.sh --dry   # only print the commands
#   bash submit_simclrinit_v100.sh                                 # submit
# Logs: slurm_logs/si<tcgm|kdmvc|fc|svit>_<DS>_5_<run>_<jobid>.out.
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
mkdir -p slurm_logs
queued=$(squeue -u $USER -h -o "%j" 2>/dev/null)
n=0
sub() {   # sub <job name> <sbatch args...>; prints the job id (or DRY)
  local name=$1; shift
  if [ $DRY -eq 1 ]; then echo "sbatch --job-name=$name $*" >&2; echo DRY; return 0; fi
  sbatch --parsable --job-name=$name "$@" || { echo "REFUSED: $name" >&2; return 1; }
}
for ds in "EUROSAT_STD SAR MS 10:00:00 20:00:00 20:00:00" "TRISTAR_STD DEPTH THERMAL 10:00:00 20:00:00 20:00:00"; do
  set -- $ds; d=$1; m1=$2; m2=$3; t_tcgm=$4; t_kdmvc=$5; t_svit=$6; s=${d%%_*}
  ck=$d/PRETRAIN_V2_NOCROSS/checkpoint_latest.pth
  [ -f $ck ] || { echo "WARNING: missing $ck, $d skipped"; continue; }
  for perc in 5; do for run in 0 1 2 3 4; do
    [ -f $d/labelled_samples_${perc}_${run}.npy ] || { echo "WARNING: missing $d/labelled_samples_${perc}_${run}.npy"; continue; }
    args="$d $m1 $m2 $perc $run"
    if [ ! -f $d/TCGM_SIMCLRINIT/${perc}_${run}.pth ] && ! echo "$queued" | grep -qx "sitcgm_${s}_${perc}_${run}"; then
      sub sitcgm_${s}_${perc}_${run} --time=$t_tcgm task_v100_v2.sh out TCGM_SIMCLRINIT tcgm_main_v4.py $args > /dev/null; n=$((n + 1))
    fi
    if [ ! -f $d/KDMvC_SIMCLRINIT/${perc}_${run}.pth ] && ! echo "$queued" | grep -qx "sikdmvc_${s}_${perc}_${run}"; then
      sub sikdmvc_${s}_${perc}_${run} --time=$t_kdmvc task_v100_v2.sh out KDMvC_SIMCLRINIT kdmvc_training_v5.py $args > /dev/null; n=$((n + 1))
    fi
    if [ ! -f $d/SEMIVIT_FC_SIMCLRINIT/${perc}_${run}.pth ] && ! echo "$queued" | grep -qx "sisvit_${s}_${perc}_${run}"; then
      dep=""
      if [ ! -f $d/FC_SIMCLRINIT/${perc}_${run}.pth ]; then
        if echo "$queued" | grep -qx "sifc_${s}_${perc}_${run}"; then
          echo "WARNING: stage 1 sifc_${s}_${perc}_${run} queued but not finished: run this script again after it"; continue
        fi
        jid=$(sub sifc_${s}_${perc}_${run} --time=02:00:00 task_v100_v2.sh out FC_SIMCLRINIT baselines_main_v8.py $args FC) || continue
        n=$((n + 1)); [ "$jid" != DRY ] && dep="--dependency=afterok:$jid"
      fi
      sub sisvit_${s}_${perc}_${run} --time=$t_svit $dep task_v100_v2.sh out SEMIVIT_FC_SIMCLRINIT semivit_main_v4.py $args FC > /dev/null
      n=$((n + 1))
    fi
  done; done
done
echo "$n job(s)$([ $DRY -eq 1 ] && echo ' (dry run, nothing submitted)') -- any refused sbatch is printed as REFUSED above"
# NB: if a stage-1 job (sifc_*) fails, its Semi-ViT job (sisvit_*) stays pending (DependencyNeverSatisfied): scancel it
# and run this script again.
