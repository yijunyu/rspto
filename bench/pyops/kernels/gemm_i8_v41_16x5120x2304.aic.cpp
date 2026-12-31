/**
 * kernel_entry shim for the RsPTO operator `bm_gemm_i8_16_5120_2304_aic`.
 *
 * The compute body in gemm_i8_v41_16x5120x2304.body.cpp is the output of
 *   ptoas 0.72 --enable-insert-sync (--pto-level defaults to level2)
 * on bench/deepseek_v41/pto/gemm_i8_v41_16x5120x2304.pto, passed through PyPTO's own
 * preprocess_ptoas_output. ptoas emits a standalone AscendC entry taking the
 * kernel's own __gm__ float* arguments; PyPTO's runtime dispatches external
 * incore kernels by func_id through one fixed kernel_entry symbol, so the body
 * is included as a sibling file and re-exported behind that entry. Regenerate
 * with tools/regen_kernels.py -- do not edit either file by hand.
 *
 * Arguments are packed tensors-first, matching the order the declaring Python
 * function lists them in:
 *   args[0] = in0 (In), int8_t
 *   args[1] = in1 (In), int8_t
 *   args[2] = in3 (In), uint64_t
 *   args[3] = out (Out), half
 *   args[4] = pipe_buffer (Out), float
 *
 * The body takes these in a DIFFERENT order -- in0, in1, out, in3, pipe_buffer -- because the .pto signature does not satisfy PyPTO's
 * In -> InOut -> Out rule for tensor parameters.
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

#include "gemm_i8_v41_16x5120x2304.body.cpp"  // static __aicore__ void bm_gemm_i8_16_5120_2304_aic(...)

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  __gm__ Tensor* in0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
  __gm__ int8_t* in0 = reinterpret_cast<__gm__ int8_t*>(in0_tensor->buffer.addr) + in0_tensor->start_offset;
  __gm__ Tensor* in1_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
  __gm__ int8_t* in1 = reinterpret_cast<__gm__ int8_t*>(in1_tensor->buffer.addr) + in1_tensor->start_offset;
  __gm__ Tensor* in3_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
  __gm__ uint64_t* in3 = reinterpret_cast<__gm__ uint64_t*>(in3_tensor->buffer.addr) + in3_tensor->start_offset;
  __gm__ Tensor* out_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
  __gm__ half* out = reinterpret_cast<__gm__ half*>(out_tensor->buffer.addr) + out_tensor->start_offset;
  __gm__ Tensor* pipe_buffer_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
  __gm__ float* pipe_buffer = reinterpret_cast<__gm__ float*>(pipe_buffer_tensor->buffer.addr) + pipe_buffer_tensor->start_offset;

  bm_gemm_i8_16_5120_2304_aic(in0, in1, out, in3, pipe_buffer);
}
