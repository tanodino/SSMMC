#!/bin/bash
# MSC v5 collapse, training curves (decision 2026-11-26: MSC reported with its collapse explained). Login node, a few s.
# For a few collapsed runs: every 10th 'epoch' line (test weighted F1 during training) of the latest Slurm log,
# plus the first 3 and last 3 lines, so that the peak-then-decay of the F1 can be quoted in the paper.
#   cd $WORK/SSMMC/SSMMC && bash jz_msc_logs.sh      -> msc_collapse_logs.txt (download it)
cd $WORK/SSMMC/SSMMC
out=msc_collapse_logs.txt
: > $out
for n in SUNRGBD_STD_5_0 TRISTAR_STD_5_0 EUROSAT_STD_5_0 SUNRGBD_STD_5_1 TRISTAR_STD_5_1 SUNRGBD_STD_25_0 TRISTAR_STD_25_0; do
  ds=${n%%_*}; rest=${n#*_STD_}
  f=$(ls -t slurm_logs/msc5_t_${ds}_${rest}_*.out 2>/dev/null | head -1)
  echo "===== $n  log: ${f:-NOT FOUND}" >> $out
  [ -z "$f" ] && continue
  grep -m 3 -E "f_lab_data_train|f_unlab_data_train|batch_size" $f >> $out
  grep '^epoch' $f | awk 'NR <= 3 || NR % 10 == 0' >> $out
  echo "-- last lines:" >> $out
  grep '^epoch' $f | tail -3 >> $out
  echo "-- best F1 during training:" >> $out
  grep '^epoch' $f | sed 's/.*F1-score=//' | sort -g | tail -1 >> $out
done
echo "written $out ($(wc -l < $out) lines)"
