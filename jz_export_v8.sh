#!/bin/bash
#SBATCH --job-name=export_v8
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

# Export of the v8 runs done on Jean Zay (same format as jz_export_full.sh, separate output): main table
# (OURS_V8_SUPCON), ablations (V8_ABL_*), mono-modal counterparts (V8_MONO_<MOD>), all datasets / budgets / splits.
# Checkpoints that do not exist yet are skipped; already-exported ones are not redone, so it can be re-submitted
# later to add the newly finished runs. Tested on the workstation 2026-11-30 (V8_MONO_* and V8_ABL_NO_PRETRAIN
# checkpoints: exported F1 = F1 printed by the training script).   Submit with:  sbatch jz_export_v8.sh
#   -> results/preds_jz_v8/{per_split.csv, <DS>/<FOLDER>/<perc>_<run>.npz, summary_table.*, export_log.txt}
#      packed in preds_jz_v8.tar.gz (+ preds_jz_v8.md5)
module purge
module load pytorch-gpu/py3/2.3.0
export PYTHONUSERBASE=$WORK/.local
cd $WORK/SSMMC/SSMMC
mkdir -p results/preds_jz_v8
srun python -u export_predictions.py --out results/preds_jz_v8 \
  --methods OURS_V8_SUPCON V8_ABL_NO_PRETRAIN V8_ABL_NO_CROSS V8_ABL_NO_FT_SSL V8_ABL_NO_MOD_SUPCON \
            V8_MONO_RGB V8_MONO_DEPTH V8_MONO_SAR V8_MONO_MS V8_MONO_THERMAL \
            TCGM_OURSINIT KDMvC_OURSINIT FC_OURSINIT SEMIVIT_FC_OURSINIT \
  2>&1 | grep -v -i warn | grep -v "^   .*read from" | tee results/preds_jz_v8/export_log.txt
srun python -u summarize_per_split.py results/preds_jz_v8      # summary_table.csv / .txt (mean +- std over splits)
tar czf preds_jz_v8.tar.gz results/preds_jz_v8 && md5sum preds_jz_v8.tar.gz > preds_jz_v8.md5
ls -la preds_jz_v8.tar.gz preds_jz_v8.md5
