#!/usr/bin/env bash
# Re-launch an ALREADY BUILT direct-invoke binary with the CANN environment.
#
# setup.sh sources "${ASCEND_HOME_PATH}/set_env.sh" and then builds and runs in that
# one shell, so the binary it leaves behind is not runnable on its own: a bare
# ./build/vec_add_run fails in the dynamic loader and the shell reports 127, which in
# a results table is indistinguishable from a kernel that failed. Three separate
# pass-rate measurements were lost to exactly that -- 12 of 12 false "wrong" verdicts
# in one round, 24 of 24 false failures in another -- before this wrapper existed.
# Any loop that re-launches a built arm must go through here.
#
# Usage:  ./run.sh [args forwarded to vec_add_run]
set -e
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Mirror setup.sh's default exactly: the two must agree on which CANN install the
# binary was linked against, and the ASC language driver is not in every install.
: "${ASCEND_HOME_PATH:=/opt/cann9-yuyijun/cann-9.0.0-alpha.1}"
export ASCEND_HOME_PATH

# set_env.sh expands these unguarded, so it aborts under `set -u` in a caller's
# shell; defaulting them here makes this wrapper safe to call from either.
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-}"

# shellcheck disable=SC1090
source "${ASCEND_HOME_PATH}/set_env.sh"

if [ ! -x "${here}/build/vec_add_run" ]; then
    echo "run.sh: no built binary at ${here}/build/vec_add_run -- run setup.sh first" >&2
    exit 1
fi
exec "${here}/build/vec_add_run" "$@"
