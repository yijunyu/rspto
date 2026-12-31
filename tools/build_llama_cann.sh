#!/bin/bash
# Build llama.cpp WITH its CANN (Ascend NPU) backend on the 910b host.
#
# Two non-obvious requirements, both found the hard way (round 345):
#   * the backend CMake reads ASCEND_TOOLKIT_HOME (not ASCEND_HOME_PATH) to locate CANN;
#   * linking the tools pulls libnnopbase.so, whose transitive symbols are not on the link
#     line, so executables need -Wl,--unresolved-symbols=ignore-in-shared-libs (they resolve
#     against the CANN runtime at load time).
# Running it also needs the toolkit environment sourced (ASCEND_OPP_PATH and friends):
#   source /usr/local/Ascend/cann-9.2.0/set_env.sh
#   LD_LIBRARY_PATH=$PWD/build-cann/bin:$LD_LIBRARY_PATH build-cann/bin/llama-cli --list-devices
set -eu
SRC=${1:-/data0/llamacpp-oracle}
cd "$SRC"
export ASCEND_TOOLKIT_HOME=${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}
export PATH="$ASCEND_TOOLKIT_HOME/tools/bisheng_compiler/bin:$PATH"
cmake -B build-cann -DGGML_CANN=ON -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
    -DCMAKE_EXE_LINKER_FLAGS="-Wl,--unresolved-symbols=ignore-in-shared-libs"
cmake --build build-cann -j "${JOBS:-64}" --target llama-cli
ls -la build-cann/bin/llama-cli
