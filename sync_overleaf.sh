#!/bin/bash
# Sync the paper (paper/ in this repo = reference copy) to the Overleaf project on texleaf.inria.fr, through Inria's
# git-slatex (python-sharelatex; wrapper ~/tools/git-slatex, clone in overleaf/, set up 2026-12-04, see
# overleaf_setup.txt). Same files as paper_overleaf.zip.
#   bash sync_overleaf.sh --dry   # pull from Overleaf, show what would change on Overleaf, push nothing
#   bash sync_overleaf.sh "msg"   # pull, copy paper/ -> overleaf/, commit, push to Overleaf
# Safety (author's rule, 2026-12-04: always pull and check before any push): edits made ON OVERLEAF since the last sync
# (tag last_sync in overleaf/) are never overwritten: they are copied back into paper/ (or reported as conflicts) and
# the script stops without pushing, so that they are checked and committed first.
set -e
ROOT=/mnt/DATA/DINO/SSMMClassif
OL=$ROOT/overleaf
SLATEX=~/tools/git-slatex
FILES="main.tex llncs.cls splncs04.bst references.bib sections tables figures/framework_v8.pdf"
# texleaf.inria.fr closes the connection after ~8 requests in a row (seen 2026-12-04): each git-slatex call is retried
# up to 6 times with a 90 s pause; an interrupted push resumes where it stopped (uploaded files are kept).
# An AUTHENTICATION failure is never retried (repeated failed logins can lock the author's Inria account, 2026-12-04).
retry() { local i log=$(mktemp); for i in 1 2 3 4 5 6; do "$@" < /dev/null 2>&1 | tee $log; [ ${PIPESTATUS[0]} -eq 0 ] && { rm -f $log; return 0; }
  if grep -qiE "authenticat|password|Username:" $log; then echo "!! authentication failed: NOT retrying (account lock risk). Re-authenticate by hand (overleaf_setup.txt)."; rm -f $log; exit 4; fi
  echo "   attempt $i failed, retrying in 90 s"; sleep 90; done; rm -f $log; return 1; }
DRY=0; [ "$1" == "--dry" ] && { DRY=1; shift; }
MSG=${1:-"paper sync from the SSMMC repository ($(git -C $ROOT log --oneline -1 -- paper | cut -c1-60))"}

cd $OL
[ -z "$(git status --porcelain)" ] || { echo "overleaf/ has uncommitted changes, stopping:"; git status --short; exit 1; }
echo "== pull from Overleaf"
retry $SLATEX pull
# Overleaf edits since the last sync (the author edits the paper on Overleaf too)? They are brought back into paper/
# BEFORE anything is pushed: a file edited on Overleaf and NOT changed in paper/ since the last sync is copied to paper/;
# a file edited on both sides is a conflict -> stop (merge by hand). Nothing is pushed when Overleaf had edits: the
# merged paper/ must be checked (and committed to the repository) first, then the script is run again.
if git rev-parse -q --verify last_sync > /dev/null; then
  changed=$(git diff --name-only last_sync HEAD)
  if [ -n "$changed" ]; then
    echo "!! edits made on Overleaf since the last sync:"
    git diff --stat last_sync HEAD
    conflicts=""
    for f in $changed; do
      if [ -f "$ROOT/paper/$f" ] && ! git show "last_sync:$f" 2>/dev/null | cmp -s - "$ROOT/paper/$f"; then
        conflicts="$conflicts $f"                       # also changed in paper/ since the last sync
      fi
    done
    if [ -n "$conflicts" ]; then
      echo "!! CONFLICT (changed on Overleaf AND in paper/ since the last sync), merge by hand:$conflicts"
      exit 3
    fi
    if [ $DRY -eq 1 ]; then echo "(dry run: Overleaf edits NOT copied to paper/)"; exit 2; fi
    for f in $changed; do
      if [ -f "$f" ]; then mkdir -p "$ROOT/paper/$(dirname $f)"; cp -p "$f" "$ROOT/paper/$f"; echo "   copied to paper/$f"
      else echo "   deleted on Overleaf (NOT deleted in paper/, check): $f"; fi
    done
    git tag -f last_sync > /dev/null      # Overleaf content now merged into paper/
    echo "Overleaf edits copied into paper/ -- check them (git diff paper/), commit, then run this script again. Nothing pushed."
    exit 2
  fi
fi

echo "== copy paper/ -> overleaf/"
cd $ROOT/paper
for f in $FILES; do
  [ -e "$f" ] || { echo "missing paper/$f"; exit 1; }
  if [ -d "$f" ]; then mkdir -p "$OL/$f"; rsync -a --delete "$f/" "$OL/$f/"; else mkdir -p "$OL/$(dirname $f)"; cp -p "$f" "$OL/$f"; fi
done
cd $OL
git add -A
if git diff --cached --quiet; then echo "nothing to sync, Overleaf is up to date"; git tag -f last_sync > /dev/null; exit 0; fi
git diff --cached --stat
if [ $DRY -eq 1 ]; then git reset -q --hard HEAD; echo "(dry run: nothing committed or pushed)"; exit 0; fi
git commit -q -m "$MSG"
echo "== push to Overleaf"
retry $SLATEX push
git tag -f last_sync > /dev/null
echo "done: $(git log --oneline -1)"
