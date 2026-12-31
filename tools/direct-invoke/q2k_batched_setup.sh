#!/usr/bin/env bash

# Build the EXPERT-BATCHED Q2_K driver (op_host/q2k_batched_main.asc) against one kernel
# file, in the tree this script lives in.
#
#   ./q2k_batched_setup.sh <kernel.cpp>
#
# It only BUILDS; every arm is then one invocation of build/vec_add_run, whose argv is
# (arm, n, cores, limit, vec, stage, trace_row, in_dir, device). Keeping the sweep out of
# the script is deliberate: each arm's rc must be read on its own, and a shell loop that
# aborted on the first fault would hide the arms after it.
#
# A SEPARATE tree from arm_q2k_dev (round 389/390 evidence) and arm_and_probe (round 391
# evidence) on purpose: those builds must stay untouched.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
kernel="${1:?usage: q2k_batched_setup.sh <kernel.cpp>}"

mkdir -p "${here}/op_kernel"
cp "${kernel}" "${here}/op_kernel/vec_add_kernel.asc"

: "${ASCEND_HOME_PATH:=/opt/cann9-yuyijun/cann-9.0.0-alpha.1}"
export ASCEND_HOME_PATH
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${PYTHONPATH:-}"
export CMAKE_PREFIX_PATH="${CMAKE_PREFIX_PATH:-}"
# shellcheck disable=SC1090
source "${ASCEND_HOME_PATH}/set_env.sh"

case "$(uname -m)" in
    aarch64|arm64) asc_arch="aarch64-linux" ;;
    *)             asc_arch="x86_64-linux" ;;
esac
if [ ! -f "${ASCEND_HOME_PATH}/${asc_arch}/lib64/cmake/asc-config.cmake" ]; then
    echo "q2k_batched_setup.sh: no asc-config.cmake under ${ASCEND_HOME_PATH}/${asc_arch}/lib64/cmake" >&2
    exit 1
fi

rm -rf "${here}/build"
cmake -S "${here}" -B "${here}/build" \
    -DASC_DIR="${ASCEND_HOME_PATH}/${asc_arch}/lib64/cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DARCH=dav-2201 \
    -DMAIN_SRC="op_host/q2k_batched_main.asc" >/dev/null
cmake --build "${here}/build" --target vec_add_run -j 8 2>&1 | tail -40
if [ ! -x "${here}/build/vec_add_run" ]; then
    echo "q2k_batched_setup.sh: build produced no binary" >&2
    exit 1
fi
echo "q2k_batched_setup.sh: built ${here}/build/vec_add_run"
