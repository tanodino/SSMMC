#!/bin/bash
# 2026-12-11: rerun of the 2 SimCLR-init FC stages that failed on EUROSAT (sifc_EUROSAT_5_1 / 5_4: DataLoader worker
# segfault, job memory) with baselines_main_v9.py (num_workers=0, same output folder FC_SIMCLRINIT), then their
# Semi-ViT stage (semivit_main_v4.py) with --dependency=afterok. The 2 old Semi-ViT jobs of these splits (sisvit_EUROSAT_5_1
# / 5_4, DependencyNeverSatisfied) are cancelled first. Submit from a LOGIN shell (module must be defined):
#   cd $WORK/SSMMC/SSMMC && bash jz_simclr_fix_fc.sh --dry   # only print
#   bash jz_simclr_fix_fc.sh
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
for run in 1 4; do
  old=$(squeue -u $USER -h -o "%i %j" | awk -v n="sisvit_EUROSAT_5_${run}" '$2 == n {print $1}')
  if [ -f EUROSAT_STD/FC_SIMCLRINIT/5_${run}.pth ]; then echo "FC_SIMCLRINIT/5_${run}.pth exists, nothing to do"; continue; fi
  args="EUROSAT_STD SAR MS 5 $run"
  if [ $DRY -eq 1 ]; then
    echo "scancel $old  (old sisvit_EUROSAT_5_${run})"
    echo "sbatch --job-name=sifc2_EUROSAT_5_${run} --time=04:00:00 task_v100_v2.sh out FC_SIMCLRINIT baselines_main_v9.py $args FC"
    echo "sbatch --job-name=sisvit2_EUROSAT_5_${run} --time=20:00:00 --dependency=afterok:<fc job> task_v100_v2.sh out SEMIVIT_FC_SIMCLRINIT semivit_main_v4.py $args FC"
    continue
  fi
  [ -n "$old" ] && scancel $old
  jid=$(sbatch --parsable --job-name=sifc2_EUROSAT_5_${run} --time=04:00:00 task_v100_v2.sh out FC_SIMCLRINIT baselines_main_v9.py $args FC) || { echo "REFUSED sifc2 $run"; continue; }
  sbatch --parsable --job-name=sisvit2_EUROSAT_5_${run} --time=20:00:00 --dependency=afterok:$jid task_v100_v2.sh out SEMIVIT_FC_SIMCLRINIT semivit_main_v4.py $args FC > /dev/null || echo "REFUSED sisvit2 $run"
  echo "split $run: FC job $jid + Semi-ViT submitted"
done
