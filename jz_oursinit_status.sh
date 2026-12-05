#!/bin/bash
# Status of the "same initialization" jobs (submit_oursinit_v100.sh, job names oitcgm_* / oikdmvc_* / oifc_* / oisvit_*):
# for each job since 2026-12-04: Slurm state, elapsed time, exit code, whether its checkpoint exists, and the last
# meaningful line of its log (final F1, or the error). Read-only, safe to run any time.
#   cd $WORK/SSMMC/SSMMC && git pull && bash jz_oursinit_status.sh
cd $WORK/SSMMC/SSMMC
echo "== Slurm accounting (finished and running)"
sacct -u $USER -S 2026-12-04 -X --format=JobID,JobName%22,State%14,Elapsed,ExitCode -n | grep -E " oi(tcgm|kdmvc|fc|svit)_" | sort -k2
echo; echo "== queued now"; squeue -u $USER -h -o "%i %j %T %M %R" | grep -E " oi(tcgm|kdmvc|fc|svit)_" | sort -k2
echo; echo "== checkpoints present"
for f in TCGM_OURSINIT KDMvC_OURSINIT FC_OURSINIT SEMIVIT_FC_OURSINIT; do
  for d in EUROSAT_STD TRISTAR_STD; do echo "$d/$f: $(ls $d/$f 2>/dev/null | tr '\n' ' ')"; done
done
echo; echo "== end of each log (last F1 / error line)"
for log in $(ls -t slurm_logs/oi*_*.out 2>/dev/null); do
  last=$(grep -aE "Error|error|CANCELLED|TIME LIMIT|DUE TO|checkpoint OK|MISSING|BROKEN|F1-score=|F1 =" $log | tail -2 | tr '\n' ' ' | cut -c1-220)
  echo "$(basename $log): $last"
done
echo; echo "== error logs (.err) of the FAILED jobs: last lines"
for j in $(sacct -u $USER -S 2026-12-04 -X --format=JobID,JobName%22,State%14 -n | awk '$3=="FAILED" && $2 ~ /^oi/ {print $2"_"$1}'); do
  f=slurm_logs/${j}.err; echo "-- $f"; [ -f $f ] && grep -av "Warning\|warn(" $f | tail -6 | cut -c1-200
done
