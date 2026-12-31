#!/bin/bash
#SBATCH --job-name=exp46-l7-push
#SBATCH --partition=all
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00
# exp_46 L7, push variant (Yixun 2026-11-24: "批准，用 Slurm 作业"): push the four SEALED run dirs from neuronic into the
# A6000 box's staging dirs $DST/$RUN.incoming, which the A6000 session created EXCLUSIVELY first (`exp46_nas_publish.py
# stage`, reported "staged x4"). The A6000 session then runs, per run, sha256sum -c -> training-check -> publish.
#
# Usage (from the records worktree):  sbatch --output=<exp_46 folder>/<ts>_l7_push_job.log exp46_l7_push_neuronic.sbatch <exp_46 folder (abs)>
# Guarantees: the neuronic source dirs are only read; nothing is rsynced into a dir that is missing or not empty (rsync
# would otherwise create .incoming itself and the A6000 `stage` invariant would break); the A6000 host key is pinned to
# the fingerprint the A6000 session reported; the first non-zero exit stops the job; one log per run.
set -euo pipefail
LOGDIR="${1:?usage: sbatch ... exp46_l7_push_neuronic.sbatch <exp_46 folder (absolute)>}"
SRCROOT=/n/fs/gatrdp/codespace/FLAC/outputs_FLAC/exp46_c4flip_data_curve
DST=/media/diskstation/yixunhu/FLAC/checkpoints/exp46_c4flip_data_curve
HOST=10.249.7.49
DEST="yixunhu@${HOST}"
HOSTKEY_FP="SHA256:2z+40Wzfpt2f4DsQO3j6OYuQ6IpRPuwRp67253i5MbU"
RUNS=(exp46_C4Ff025_l40_2x32 exp46_C4Ff050_l40_2x32 exp46_C4Ff075_l40_2x32 exp46_C4Ff100_l40_2x32)

echo "EXP46 L7 PUSH start $(date -Is) node=$(hostname) job=${SLURM_JOB_ID:-none}"

# 1. pin the A6000 host key in a job-local known_hosts (the user's ~/.ssh is never written)
KH=$(mktemp "${TMPDIR:-/tmp}/exp46_kh.XXXXXX")
trap 'rm -f "$KH"' EXIT
ssh-keyscan -T 20 -t ed25519 "$HOST" 2>/dev/null > "$KH"
FP=$(ssh-keygen -lf "$KH" | awk '{print $2}')
if [ "$FP" != "$HOSTKEY_FP" ]; then echo "EXP46 L7 PUSH REFUSED: host key $FP != $HOSTKEY_FP" >&2; exit 3; fi
SSH="ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30"

# 2. pre-check every run before copying anything: local source sealed, remote staging dir present and empty
for RUN in "${RUNS[@]}"; do
  SRC="$SRCROOT/$RUN"
  test -f "$SRC/TRAINING_COMMITTED.json" || { echo "EXP46 L7 PUSH REFUSED: $RUN has no TRAINING_COMMITTED.json" >&2; exit 4; }
  test -f "$SRC/CHECKPOINTS.sha256"      || { echo "EXP46 L7 PUSH REFUSED: $RUN has no CHECKPOINTS.sha256" >&2; exit 4; }
  STATE=$($SSH "$DEST" "if [ -L '$DST/$RUN.incoming' ]; then echo LINK; elif [ ! -d '$DST/$RUN.incoming' ]; then echo MISSING; elif [ -n \"\$(ls -A '$DST/$RUN.incoming')\" ]; then echo NONEMPTY; elif [ -e '$DST/$RUN' ]; then echo PUBLISHED; else echo EMPTY; fi")
  if [ "$STATE" != EMPTY ]; then echo "EXP46 L7 PUSH REFUSED: $DST/$RUN.incoming is $STATE (expected an empty staged dir)" >&2; exit 5; fi
  echo "pre-check $RUN: source sealed, $DST/$RUN.incoming staged and empty"
done

# 3. push, one run after another; stop at the first non-zero exit
for RUN in "${RUNS[@]}"; do
  SRC="$SRCROOT/$RUN"
  RLOG="$LOGDIR/c4flip_data_curve_$(date +%Y-%m-%d_%H-%M-%S)_l7_push_${RUN}.log"
  T0=$(date +%s)
  echo "push $RUN -> $DEST:$DST/$RUN.incoming/  log=$RLOG"
  rc=0
  # 2026-12-28 (A6000 session, receiver-tested): $DST is a cifs mount (forceuid 0, mode 0777) where chmod and utime fail
  # with EPERM, so `-a` (job 4590777) stored nothing, rc 23. -rlD skips perms/times/owner/group; --chmod=a=rwx plus a
  # receiver umask 000 makes the target mode equal the mount's 0777, so rsync attempts no chmod. Contents are unchanged
  # and still checked by sha256sum -c CHECKPOINTS.sha256 on the A6000.
  rsync -rlD --partial --exclude .exp46_tools --chmod=a=rwx --rsync-path='umask 000 && rsync' --stats -e "$SSH" "$SRC/" "$DEST:$DST/$RUN.incoming/" > "$RLOG" 2>&1 || rc=$?
  T1=$(date +%s)
  echo "rc=$rc elapsed_s=$((T1 - T0)) source_bytes=$(du -sb --exclude .exp46_tools "$SRC" | cut -f1)" | tee -a "$RLOG"
  if [ "$rc" -ne 0 ]; then echo "EXP46 L7 PUSH FAILED at $RUN (rc $rc); later runs not pushed" >&2; exit "$rc"; fi
done

echo "EXP46 L7 PUSH COMPLETE $(date -Is): 4 runs pushed; next: A6000 sha256sum -c -> training-check -> publish per run"
