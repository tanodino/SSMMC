#!/bin/bash
# Complete Table 1 (main table, 2026-12-08): the 4 competitor split results still missing, all on EUROSAT:
#   SF (MAE init) 50 split 0 | FC (MAE init) 25 split 3 | Semi-ViT 25 split 3 | Semi-SST 25 split 3
# Stage 2 (supervised from MAE) and the semi-supervised stages are submitted as SEPARATE jobs, chained with Slurm
# dependencies. 2026-12-08: the scripts are the low-memory copies (num_workers=0: baselines_main_v7.py,
# semivit_main_v3.py, semisst_main_v2.py), because the 6 DataLoader workers of the originals exceeded the 80 GB job
# memory (147 GB peak) and were killed (segfault -> EOFError); run with task_v100.sh plain, same output folders:
#   A  SF_MAE 50_0    task_v100.sh plain baselines_main_v7.py ... 50 0 SF     4 h
#   B  FC_MAE 25_3    task_v100.sh plain baselines_main_v7.py ... 25 3 FC     4 h
#   C  Semi-ViT 25_3  task_v100.sh plain semivit_main_v3.py ... 25 3 FC (stage 3, starts from FC_MAE)  20 h, after B
#   D  Semi-SST 25_3  task_v100.sh plain semisst_main_v2.py ... 25 3 FC                       20 h, after B succeeds AND
#                     after C ended (never at the same time as C: task_v100.sh checks every <ds>/*/25_3.pth it sees)
# Results that exist or jobs already queued (same name) are skipped. Safe to run again.
#   cd $WORK/SSMMC/SSMMC && git pull && bash jz_complete_table1.sh --dry   # print only
#   bash jz_complete_table1.sh                                             # submit
cd $WORK/SSMMC/SSMMC
DRY=0; [ "$1" == "--dry" ] && DRY=1
q=$(squeue -u $USER -h -o "%j" 2>/dev/null); D=EUROSAT_STD; M="SAR MS"
sub() {   # sub <name> <done-file> <sbatch args...> ; echoes the job id ("" if skipped, DRY in dry run)
  local name=$1 done=$2; shift 2
  if [ -f "$done" ]; then echo "skip $name: $done exists" >&2; return 0; fi
  if echo "$q" | grep -qx "$name"; then echo "skip $name: already queued" >&2; return 0; fi
  if [ $DRY -eq 1 ]; then echo "sbatch --job-name=$name $*" >&2; echo DRY; return 0; fi
  sbatch --parsable --job-name=$name "$@"
}
dep() { local d=""; for x in "$@"; do [ -n "${x#*:}" ] && [ "${x#*:}" != DRY ] && d="$d,$x"; done; [ -n "$d" ] && echo "--dependency=${d#,}"; }
A=$(sub sfmae_EUROSAT_50_0 $D/SF_MAE/50_0.pth --time=04:00:00 task_v100.sh plain baselines_main_v7.py $D $M 50 0 SF)
B=$(sub fcmae_EUROSAT_25_3 $D/FC_MAE/25_3.pth --time=04:00:00 task_v100.sh plain baselines_main_v7.py $D $M 25 3 FC)
C=$(sub semivit_t_FC_EUROSAT_25_3 $D/SEMIVIT_FC/25_3.pth --time=20:00:00 $(dep afterok:$B) task_v100.sh plain semivit_main_v3.py $D $M 25 3 FC)
Dj=$(sub semisst_EUROSAT_25_3 $D/SEMISST_FC/25_3.pth --time=20:00:00 $(dep afterok:$B afterany:$C) task_v100.sh plain semisst_main_v2.py $D $M 25 3 FC)
echo "submitted (job ids, empty = skipped): A=$A B=$B C=$C D=$Dj$([ $DRY -eq 1 ] && echo '  (dry run)')"
