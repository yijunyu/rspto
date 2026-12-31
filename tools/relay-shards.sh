#!/usr/bin/env bash
# Relay a directory of large files between two hosts that cannot route to each other,
# through the one machine that can reach both, WITHOUT staging anything on its disk.
#
# Why this exists: the campaign's only revision-exact torch-readable checkpoint is 727.7
# GiB in 142 shards on one host, which has 512 GiB of accelerator memory and therefore
# cannot serve it; the host with 1024 GiB cannot route to it and has no internet. The
# only path is a pipe through a third machine whose own disk has about 10 GiB free, and
# no process started from an agent session survives the session, so the design
# requirement is not "run it once" but "resume exactly where it stopped, per byte, every
# time it is run".
#
# MEASURE THE UPLOAD DIRECTION BEFORE TRUSTING AN ESTIMATE. The relay's cost is set by
# the slower leg, and on an asymmetric line that is the one AWAY from the relay machine.
# `ssh host 'dd if=/dev/zero'` measures the DOWNLOAD; the relay needs
# `dd if=/dev/zero | ssh host 'cat > /dev/null'`. On this fleet those differ by about
# 12x -- 0.774 MB/s down against 0.066 MB/s up on one leg -- so an estimate built from
# two download measurements was wrong by nearly two orders of magnitude: 116 hours
# predicted against 3150 hours implied by the upload. This script is correct and
# self-tested; whether a given payload can cross a given path is an arithmetic question
# to settle first, with DRY_RUN=1 and a measured upload rate.
#
# Properties:
#   * nothing is written to the relay machine's disk -- each file is a single pipe
#   * per-BYTE resume: a file interrupted at 3.1 of 5.1 GiB continues at 3.1 GiB
#   * a completed file is skipped on the next run, by size
#   * a destination file LARGER than the source aborts that file instead of truncating
#   * metadata (small files) is transferred first, so the destination is inspectable early
#   * progress is appended to a log on the DESTINATION, so losing the relay session
#     loses no record
#
# Usage:
#   SRC_HOST=910b SRC_DIR=/data0/ds4v41-1017-w8a8 \
#   DST_HOST=ops  DST_DIR=/mnt/ds4v41-1017-w8a8 \
#   ./relay-shards.sh            # resumes; safe to run again any number of times
#
# Options:
#   ONLY=<glob>    transfer only matching names (e.g. ONLY='quant_model_weights-0001*')
#   VERIFY_SHA=1   after each file, compare sha256 on both ends (slow: reads the file twice)
#   DRY_RUN=1      print the plan and the remaining byte count, transfer nothing
set -uo pipefail

SRC_HOST="${SRC_HOST:?set SRC_HOST to an ssh target that holds the files}"
SRC_DIR="${SRC_DIR:?set SRC_DIR}"
DST_HOST="${DST_HOST:?set DST_HOST to an ssh target with room for them}"
DST_DIR="${DST_DIR:?set DST_DIR}"
ONLY="${ONLY:-*}"
VERIFY_SHA="${VERIFY_SHA:-0}"
DRY_RUN="${DRY_RUN:-0}"
LOG="${DST_DIR}/.relay-progress.log"

say () { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }

# One ssh call per end for the inventory: name and size, tab separated.
# stat's %s is the byte count; find avoids ls parsing.
src_list=$(ssh "$SRC_HOST" "cd '$SRC_DIR' && find . -maxdepth 1 -type f -name '$ONLY' -printf '%f\t%s\n' | sort")
[ -n "$src_list" ] || { say "FATAL: no files matched $ONLY in $SRC_HOST:$SRC_DIR"; exit 1; }

ssh "$DST_HOST" "mkdir -p '$DST_DIR'"
dst_list=$(ssh "$DST_HOST" "cd '$DST_DIR' && find . -maxdepth 1 -type f -printf '%f\t%s\n' | sort" || true)

dst_size () { printf '%s\n' "$dst_list" | awk -F'\t' -v n="$1" '$1 == n {print $2; found=1} END {if (!found) print 0}'; }

# Metadata first, then shards: sort by size so the small files lead.
plan=$(printf '%s\n' "$src_list" | sort -t$'\t' -k2,2n)

total=0; todo=0; ndone=0; ntodo=0
while IFS=$'\t' read -r name size; do
    [ -n "$name" ] || continue
    have=$(dst_size "$name")
    total=$((total + size))
    if [ "$have" -eq "$size" ]; then ndone=$((ndone + 1)); else
        todo=$((todo + size - have)); ntodo=$((ntodo + 1))
    fi
done <<< "$plan"

say "plan: $ntodo file(s) to move, $ndone already complete; $todo bytes ($(( todo / 1048576 )) MiB) remaining of $total ($(( total / 1073741824 )) GiB)"
[ "$DRY_RUN" = "1" ] && exit 0

while IFS=$'\t' read -r name size; do
    [ -n "$name" ] || continue
    have=$(dst_size "$name")

    if [ "$have" -eq "$size" ]; then
        continue
    elif [ "$have" -gt "$size" ]; then
        say "SKIP $name: destination is $have bytes, larger than the source's $size -- refusing to touch it"
        continue
    fi

    if [ "$have" -gt 0 ]; then
        say "RESUME $name at $have of $size bytes"
    else
        say "START  $name ($size bytes)"
    fi

    # tail -c +N is 1-based, so +have+1 starts at the first missing byte.
    # The destination append is the only writer, so a partial file is always a prefix.
    # -n on the SOURCE side is load-bearing: without it ssh reads the loop's own
    # here-string from stdin and the loop silently ends after one file. The
    # destination's stdin is the pipe and must NOT be redirected.
    if ssh -n "$SRC_HOST" "tail -c +$((have + 1)) '$SRC_DIR/$name'" \
         | ssh "$DST_HOST" "cat >> '$DST_DIR/$name'"; then
        now=$(ssh -n "$DST_HOST" "stat -c %s '$DST_DIR/$name' 2>/dev/null || echo 0")
        if [ "$now" -eq "$size" ]; then
            say "DONE   $name"
            ssh -n "$DST_HOST" "printf '%s DONE %s %s\n' \"$(date -u +%FT%TZ)\" '$name' '$size' >> '$LOG'"
            if [ "$VERIFY_SHA" = "1" ]; then
                a=$(ssh -n "$SRC_HOST" "sha256sum '$SRC_DIR/$name' | cut -d' ' -f1")
                b=$(ssh -n "$DST_HOST" "sha256sum '$DST_DIR/$name' | cut -d' ' -f1")
                if [ "$a" = "$b" ]; then say "SHA OK $name"; else say "SHA MISMATCH $name: $a vs $b"; fi
            fi
        else
            say "SHORT  $name: $now of $size bytes -- rerun to resume"
        fi
    else
        say "BROKE  $name: pipe failed -- rerun to resume from whatever arrived"
    fi
    # refresh the destination view so a rerun inside one invocation stays correct
    dst_list=$(ssh -n "$DST_HOST" "cd '$DST_DIR' && find . -maxdepth 1 -type f -printf '%f\t%s\n' | sort" || true)
done <<< "$plan"

say "pass complete; run again to verify nothing is left"
