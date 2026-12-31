#!/bin/bash
# Link the multi-core q8mv projection kernels the engine's slot table expects into a copy of the
# existing engine ELF. layer0.elf predates the _mc kernels: LAYER0_KERNELS names
# proj_q8mv_engine_1x8192_k4096_mc etc., none of which are in that ELF, so those slots register
# "not in ELF — left on CPU" and the dispatcher then panics on a shape it believes is supported.
set -eu
C=/usr/local/Ascend/cann-9.2.0
CCEC=$C/tools/bisheng_compiler/bin/ccec
LLD=$C/tools/bisheng_compiler/bin/ld.lld
INCS="-I$C/aarch64-linux/tikcpp/tikcfw -I$C/aarch64-linux/tikcpp/tikcfw/impl -I$C/aarch64-linux/tikcpp/tikcfw/interface -I$C/aarch64-linux/tikcpp -I$C/aarch64-linux/include -I$C/aarch64-linux/include/ascendc/basic_api"
FLAGS="--cce-aicore-arch=dav-c220-vec --cce-aicore-only --cce-aicore-lang --cce-disable-kernel-global-attr-check --cce-auto-sync -mllvm -cce-aicore-stack-size=0x8000 -mllvm -cce-aicore-function-stack-size=0x8000 -mllvm -cce-aicore-record-overflow=true -mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false -DTILING_KEY_VAR=0 -O3 -std=c++17"
cd /data0
OBJS=""
for f in proj_q8mv_engine_1x12288_k4096_mc proj_q8mv_engine_1x1536_k4096_mc \
         proj_q8mv_engine_1x4096_k12288_mc proj_q8mv_engine_1x4096_k4096_mc \
         proj_q8mv_engine_1x4096_k8192_mc proj_q8mv_engine_1x8192_k4096_mc; do
    echo "=== compiling $f ==="
    $CCEC $FLAGS $INCS -c $f.cpp -o $f.acl.o
    OBJS="$OBJS $f.acl.o"
done
echo "=== relinking with layer0.elf ==="
$LLD -m aicorelinux -r -Ttext=0 /root/ds4-device-elf/layer0.elf $OBJS -static -o /root/ds4-device-elf/layer0_mc.elf
echo "=== symbols ==="
readelf -Ws /root/ds4-device-elf/layer0_mc.elf | grep -E "FUNC.*(proj_q8mv|proj_mxfp4|ds4_q8mv)" | sed -E 's/.*DEFAULT[[:space:]]+[0-9]+ //' | sort -u | head -20
ls -la /root/ds4-device-elf/layer0_mc.elf
