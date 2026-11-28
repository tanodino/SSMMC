#!/bin/bash
#SBATCH --job-name=missing_modality
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --qos=qos_gpu-t3
#SBATCH --constraint=v100-32g
#SBATCH --account=xfp@v100

# Test-time missing modality (missing_modality.py, mean imputation of the missing modality's embedding) for
# TCGM (MAE init) = TCGM_V2, 5 labels x 5 splits x 3 datasets. Small output to download:
#   results/missing_modality_jz/missing_modality_per_split.csv and missing_modality_summary.txt
#   Submit with:  sbatch jz_missing_modality.sh
module purge
module load pytorch-gpu/py3/2.3.0
export PYTHONUSERBASE=$WORK/.local
cd $WORK/SSMMC/SSMMC
mkdir -p results/missing_modality_jz
srun python -u missing_modality.py --methods TCGM_V2 --out results/missing_modality_jz 2>&1 | grep -v -i warn \
  | tee results/missing_modality_jz/log.txt
