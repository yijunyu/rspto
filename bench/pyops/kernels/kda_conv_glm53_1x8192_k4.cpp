/**
 * kernel_entry shim for the RsPTO operator `glm53_kda_conv_8192`.
 *
 * The compute body in kda_conv_glm53_1x8192_k4.body.cpp is the output of
 *   ptoas 0.72 --enable-insert-sync (--pto-level defaults to level2)
 * on bench/glm_5_3/pto/kda_conv_glm53_1x8192_k4.pto, passed through PyPTO's own
 * preprocess_ptoas_output. ptoas emits a standalone AscendC entry taking the
 * kernel's own __gm__ float* arguments; PyPTO's runtime dispatches external
 * incore kernels by func_id through one fixed kernel_entry symbol, so the body
 * is included as a sibling file and re-exported behind that entry. Regenerate
 * with tools/regen_kernels.py -- do not edit either file by hand.
 *
 * Arguments are packed tensors-first, matching the order the declaring Python
 * function lists them in:
 *   args[0] = in0 (In), float
 *   args[1] = in1 (In), float
 *   args[2] = in2 (In), float
 *   args[3] = in3 (In), float
 *   args[4] = in4 (In), float
 *   args[5] = in5 (In), float
 *   args[6] = in6 (In), float
 *   args[7] = in7 (In), float
 *   args[8] = out (Out), float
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

#include "kda_conv_glm53_1x8192_k4.body.cpp"  // static __aicore__ void glm53_kda_conv_8192(...)

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  __gm__ Tensor* in0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
  __gm__ float* in0 = reinterpret_cast<__gm__ float*>(in0_tensor->buffer.addr) + in0_tensor->start_offset;
  __gm__ Tensor* in1_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
  __gm__ float* in1 = reinterpret_cast<__gm__ float*>(in1_tensor->buffer.addr) + in1_tensor->start_offset;
  __gm__ Tensor* in2_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
  __gm__ float* in2 = reinterpret_cast<__gm__ float*>(in2_tensor->buffer.addr) + in2_tensor->start_offset;
  __gm__ Tensor* in3_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
  __gm__ float* in3 = reinterpret_cast<__gm__ float*>(in3_tensor->buffer.addr) + in3_tensor->start_offset;
  __gm__ Tensor* in4_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
  __gm__ float* in4 = reinterpret_cast<__gm__ float*>(in4_tensor->buffer.addr) + in4_tensor->start_offset;
  __gm__ Tensor* in5_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
  __gm__ float* in5 = reinterpret_cast<__gm__ float*>(in5_tensor->buffer.addr) + in5_tensor->start_offset;
  __gm__ Tensor* in6_tensor = reinterpret_cast<__gm__ Tensor*>(args[6]);
  __gm__ float* in6 = reinterpret_cast<__gm__ float*>(in6_tensor->buffer.addr) + in6_tensor->start_offset;
  __gm__ Tensor* in7_tensor = reinterpret_cast<__gm__ Tensor*>(args[7]);
  __gm__ float* in7 = reinterpret_cast<__gm__ float*>(in7_tensor->buffer.addr) + in7_tensor->start_offset;
  __gm__ Tensor* out_tensor = reinterpret_cast<__gm__ Tensor*>(args[8]);
  __gm__ float* out = reinterpret_cast<__gm__ float*>(out_tensor->buffer.addr) + out_tensor->start_offset;

  glm53_kda_conv_8192(in0, in1, in2, in3, in4, in5, in6, in7, out);
}
