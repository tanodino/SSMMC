#!/bin/bash
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --hint=nomultithread
#SBATCH --time=19:59:00
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --constraint=h100
#SBATCH --account=xfp@h100

# H100 copy of task_v100.sh (2026-12-15: xfp@v100 allocation exhausted), "plain" kind only:
#   python $1 <dataset> <mod1> <mod2> <perc> <run> [...], checkpoint verified, one automatic retry.
# Modules as ours_pretrain_h100.sh (arch/h100 + pytorch-gpu/py3/2.4.0).
# Example: sbatch --time=08:00:00 task_h100.sh ssl_pretrained_classif_v8_ce.py EUROSAT_STD SAR MS 5 0 \
#              EUROSAT_STD/PRETRAIN_V2/checkpoint_latest.pth

module purge
module load arch/h100
module load pytorch-gpu/py3/2.4.0
export PYTHONUSERBASE=$WORK/.local
export TMPDIR=${JOBSCRATCH:-$SCRATCH/tmp_${SLURM_JOB_ID}}
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export TRITON_CACHE_DIR=$TMPDIR/triton
mkdir -p $TMPDIR $TORCHINDUCTOR_CACHE_DIR $TRITON_CACHE_DIR
export TORCHINDUCTOR_COMPILE_THREADS=1      # Triton cache race (see task_v100.sh)
ulimit -c 0                                  # no core dumps in $WORK (see task_v100.sh)
cd $WORK/SSMMC/SSMMC
marker=$TMPDIR/job_start_marker; touch $marker

ok_ckpts() {   # <ds> <perc> <run>: checkpoints written by THIS job must load, a broken one is deleted
  local bad=0 f
  for f in $(find $1 -mindepth 2 -maxdepth 2 -name "${2}_${3}.pth" -newer $marker 2>/dev/null); do
    if python -c "import sys, torch; torch.load(sys.argv[1], map_location='cpu')" $f > /dev/null 2>&1; then
      echo "checkpoint OK: $f ($(stat -c %s $f) bytes)"
    else
      echo "BROKEN checkpoint (does not load), deleted: $f ($(stat -c %s $f) bytes)"; rm -f $f; bad=1
    fi
  done
  return $bad
}

echo "job $SLURM_JOB_ID: $*"
# $1 = script, $2 = dataset, $5 = perc, $6 = run
{ srun python -u "$@" && ok_ckpts $2 $5 $6; } && exit 0
echo "failed or broken checkpoint, retrying once"; touch $marker
srun python -u "$@" && ok_ckpts $2 $5 $6
