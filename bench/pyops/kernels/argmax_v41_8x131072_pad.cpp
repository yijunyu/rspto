/**
 * kernel_entry shim for the RsPTO operator `bm_argmax_8_131072`.
 *
 * The compute body in argmax_v41_8x131072_pad.body.cpp is the output of
 *   ptoas 0.72 --enable-insert-sync (--pto-level defaults to level2)
 * on bench/deepseek_v41/pto/argmax_v41_8x131072_pad.pto, passed through PyPTO's own
 * preprocess_ptoas_output. ptoas emits a standalone AscendC entry taking the
 * kernel's own __gm__ float* arguments; PyPTO's runtime dispatches external
 * incore kernels by func_id through one fixed kernel_entry symbol, so the body
 * is included as a sibling file and re-exported behind that entry. Regenerate
 * with tools/regen_kernels.py -- do not edit either file by hand.
 *
 * Arguments are packed tensors-first, matching the order the declaring Python
 * function lists them in:
 *   args[0] = in0 (In), float
 *   args[1] = out (Out), int32_t
 */

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#define __aicore__ [aicore]  // NOLINT(whitespace/braces)
#endif

#include <cstdint>
#include <pto/pto-inst.hpp>

#include "tensor.h"  // NOLINT(build/include_subdir)

// preprocess_ptoas_output strips ptoas's own `using namespace pto;` along with
// its includes, and PyPTO's generated file re-emits it in this position
// (pto_backend.py, _PREAMBLE). A shim that includes a preprocessed body must do
// the same, or every pto:: template in the body is an undeclared identifier.
using namespace pto;  // NOLINT(build/namespaces)

#include "argmax_v41_8x131072_pad.body.cpp"  // static __aicore__ void bm_argmax_8_131072(...)

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  __gm__ Tensor* in0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
  __gm__ float* in0 = reinterpret_cast<__gm__ float*>(in0_tensor->buffer.addr) + in0_tensor->start_offset;
  __gm__ Tensor* out_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
  __gm__ int32_t* out = reinterpret_cast<__gm__ int32_t*>(out_tensor->buffer.addr) + out_tensor->start_offset;

  bm_argmax_8_131072(in0, out);
}
