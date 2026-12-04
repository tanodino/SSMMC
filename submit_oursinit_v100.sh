#!/bin/bash
# Controlled comparison "competitors with the same initialization as ProSeCCo" (agreed with the author 2026-12-04):
# the 3 best competitors of the main table start from OUR cross-modal pretrained encoders (<DS>/PRETRAIN_V2/
# checkpoint_latest.pth, ours_init.py) instead of the MAE encoders; ONLY the initial encoder weights change.
# 5 labels per class x 5 splits x 3 datasets:
#   TCGM      tcgm_main_v3.py        (copy of tcgm_main_v2.py)        -> <DS>/TCGM_OURSINIT/5_<run>.pth
#   KDMvC     kdmvc_training_v4.py   (copy of kdmvc_training_v3.py)   -> <DS>/KDMvC_OURSINIT/5_<run>.pth
#   Semi-ViT  stage 1 baselines_main_v6.py ... FC (copy of v5)       -> <DS>/FC_OURSINIT/5_<run>.pth
#             stage 2 semivit_main_v2.py ... FC (copy of semivit_main.py), submitted with --dependency=afterok on
#             stage 1 (or directly if the stage-1 checkpoint exists) -> <DS>/SEMIVIT_FC_OURSINIT/5_<run>.pth
# All jobs: task_v100_v2.sh out (checks only the job's own checkpoint, one retry). Same --time as the MAE runs:
#   TCGM SUNRGBD 4 h / others 10 h; KDMvC SUNRGBD 4 h / others 20 h; FC stage 1 2 h; Semi-ViT SUNRGBD 6 h / others 20 h.
# Needs the 3 <DS>/PRETRAIN_V2/checkpoint_latest.pth (csv steps 53-54 for EUROSAT / TRISTAR). Done or queued tasks are
# skipped. Safe to run again.
#   cd $WORK/SSMMC/SSMMC && bash submit_oursinit_v100.sh --dry   # only print the commands
#   bash submit_oursinit_v100.sh                                 # submit
# Logs: slurm_logs/oi<tcgm|kdmvc|fc|svit>_<DS>_5_<run>_<jobid>.out. Exported by jz_export_v8.sh.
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
for ds in "SUNRGBD_STD RGB DEPTH 04:00:00 04:00:00 06:00:00" "EUROSAT_STD SAR MS 10:00:00 20:00:00 20:00:00" \
          "TRISTAR_STD DEPTH THERMAL 10:00:00 20:00:00 20:00:00"; do
  set -- $ds; d=$1; m1=$2; m2=$3; t_tcgm=$4; t_kdmvc=$5; t_svit=$6; s=${d%%_*}
  ck=$d/PRETRAIN_V2/checkpoint_latest.pth
  [ -f $ck ] || { echo "WARNING: missing $ck, $d skipped"; continue; }
  for perc in 5; do for run in 0 1 2 3 4; do
    [ -f $d/labelled_samples_${perc}_${run}.npy ] || { echo "WARNING: missing $d/labelled_samples_${perc}_${run}.npy"; continue; }
    args="$d $m1 $m2 $perc $run"
    if [ ! -f $d/TCGM_OURSINIT/${perc}_${run}.pth ] && ! echo "$queued" | grep -qx "oitcgm_${s}_${perc}_${run}"; then
      sub oitcgm_${s}_${perc}_${run} --time=$t_tcgm task_v100_v2.sh out TCGM_OURSINIT tcgm_main_v3.py $args > /dev/null; n=$((n + 1))
    fi
    if [ ! -f $d/KDMvC_OURSINIT/${perc}_${run}.pth ] && ! echo "$queued" | grep -qx "oikdmvc_${s}_${perc}_${run}"; then
      sub oikdmvc_${s}_${perc}_${run} --time=$t_kdmvc task_v100_v2.sh out KDMvC_OURSINIT kdmvc_training_v4.py $args > /dev/null; n=$((n + 1))
    fi
    if [ ! -f $d/SEMIVIT_FC_OURSINIT/${perc}_${run}.pth ] && ! echo "$queued" | grep -qx "oisvit_${s}_${perc}_${run}"; then
      dep=""
      if [ ! -f $d/FC_OURSINIT/${perc}_${run}.pth ]; then
        if echo "$queued" | grep -qx "oifc_${s}_${perc}_${run}"; then
          echo "WARNING: stage 1 oifc_${s}_${perc}_${run} queued but not finished: run this script again after it"; continue
        fi
        jid=$(sub oifc_${s}_${perc}_${run} --time=02:00:00 task_v100_v2.sh out FC_OURSINIT baselines_main_v6.py $args FC) || continue
        n=$((n + 1)); [ "$jid" != DRY ] && dep="--dependency=afterok:$jid"
      fi
      sub oisvit_${s}_${perc}_${run} --time=$t_svit $dep task_v100_v2.sh out SEMIVIT_FC_OURSINIT semivit_main_v2.py $args FC > /dev/null
      n=$((n + 1))
    fi
  done; done
done
echo "$n job(s)$([ $DRY -eq 1 ] && echo ' (dry run, nothing submitted)') -- any refused sbatch is printed as REFUSED above"
# NB: if a stage-1 job (oifc_*) fails, its Semi-ViT job (oisvit_*) stays pending (DependencyNeverSatisfied): scancel it
# and run this script again.
