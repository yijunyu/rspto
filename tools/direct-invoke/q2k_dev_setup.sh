#!/usr/bin/env bash

# Build ONE emitted Q2_K matvec and run it over a list of blockDims, requiring every
# multi-core run to be BIT-IDENTICAL to the single-core one.
#
#   ./q2k_dev_setup.sh <kernel.cpp> <launcher_do> <rows> <k> <in_dir> [blockdims...]
#
# Defaults to "1 48": one core establishes the answer, 48 tests the partition. The
# first blockDim in the list is the reference and is compared only against ref.bin;
# every later one is ALSO required to match the first bit for bit.
#
# Separate from setup.sh because that harness hard-codes KERNEL_DO(1, ...) and computes
# its oracles in-process; this one chooses the blockDim and reads the oracle from disk.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
kernel="${1:?usage: q2k_dev_setup.sh <kernel.cpp> <launcher_do> <rows> <k> <in_dir> [blockdims...]}"
launcher="${2:?launcher symbol, e.g. q2k_gate_up_1x2048_k4096_do}"
rows="${3:?output rows}"
k="${4:?contraction width}"
in_dir="${5:?directory holding a.bin, v.bin and ref.bin}"
shift 5
blockdims=("$@")
if [ "${#blockdims[@]}" -eq 0 ]; then blockdims=(1 48); fi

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
    echo "q2k_dev_setup.sh: no asc-config.cmake under ${ASCEND_HOME_PATH}/${asc_arch}/lib64/cmake" >&2
    exit 1
fi

rm -rf "${here}/build"
cmake -S "${here}" -B "${here}/build" \
    -DASC_DIR="${ASCEND_HOME_PATH}/${asc_arch}/lib64/cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DARCH=dav-2201 \
    -DMAIN_SRC="op_host/q2k_dev_main.asc" \
    -DKERNEL_DO="${launcher}" >/dev/null
cmake --build "${here}/build" --target vec_add_run -j 8 2>&1 | grep -E "error|Error" || true
if [ ! -x "${here}/build/vec_add_run" ]; then
    echo "q2k_dev_setup.sh: build produced no binary" >&2
    exit 1
fi

# The first blockDim writes the reference output; later ones are diffed against it.
ref_out=""
rc_all=0
for bd in "${blockdims[@]}"; do
    if [ -z "${ref_out}" ]; then
        "${here}/build/vec_add_run" "${bd}" "${rows}" "${k}" "${in_dir}" || rc_all=$?
        ref_out="${in_dir}/out_${bd}.bin"
    else
        "${here}/build/vec_add_run" "${bd}" "${rows}" "${k}" "${in_dir}" "${ref_out}" || rc_all=$?
    fi
done
exit "${rc_all}"
