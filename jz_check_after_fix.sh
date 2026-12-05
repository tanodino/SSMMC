#!/bin/bash
# Read-only check after steps 70-73 (TRISTAR fix): what was moved aside, what is left in the TRISTAR folders, and
# the queued jobs grouped by name / state / reason.
#   cd $WORK/SSMMC/SSMMC && git pull && bash jz_check_after_fix.sh > after_fix.txt 2>&1 && more after_fix.txt
cd $WORK/SSMMC/SSMMC
echo "== moved aside (expected 20 files)"
find TRISTAR_STD/INVALID_PRETRAIN_NOCROSS_2026-11-30 -name "*.pth" | sort | sed 's|.*/INVALID_PRETRAIN_NOCROSS_2026-11-30/||' | tr '\n' ' '
echo; echo "count: $(find TRISTAR_STD/INVALID_PRETRAIN_NOCROSS_2026-11-30 -name '*.pth' | wc -l)"
echo; echo "== left in the TRISTAR folders (expected: OURS_V8_SUPCON only 5_*, the other two empty)"
for f in OURS_V8_SUPCON V8_ABL_NO_FT_SSL V8_ABL_NO_MOD_SUPCON; do echo "$f: $(ls TRISTAR_STD/$f 2>/dev/null | tr '\n' ' ')"; done
echo; echo "== queued jobs grouped (name without split / state / reason)"
squeue -u $USER -h -o "%j %T %r" | sed -E 's/_[0-9]+ / /' | sort | uniq -c
