// Torch binding for the Rust toolchain's arm of the vendor recipe
// `scatter_nd_update_asc`.
//
// This file is NOT part of cann-recipes-infer. It is installed into that
// tree's ops/ascendc/torch_ops_extension/custom_ops/csrc/ by
// install_rspto_binding.sh, so the recipe's own harness can call both arms
// through one dispatch path (aclnn) and a before/after comparison is a
// comparison of KERNELS rather than of call paths.
//
// WHY `var` IS PASSED TWICE
// ------------------------
// The two arms do not declare the same aclnn signature:
//
//   vendor:  aclnnScatterNdUpdateAscGetWorkspaceSize(varRef, indices, updates, ...)
//   rspto:   aclnnScatterNdUpdateRsptoGetWorkspaceSize(var, indices, updates, out, ...)
//
// The vendor operator declares its output under the SAME name as input 0, so
// aclnn folds the two into one in-place `varRef`. The generated arm declares a
// distinct `out` that mirrors input 0's shape and dtype.
//
// That difference is not cosmetic: the kernel writes only the rows an index
// selects, so every other row of `out` would be whatever that buffer already
// held. Passing `var` as BOTH `var` and `out` makes the write land in `var`
// itself, which is exactly the vendor's in-place semantics -- the untouched
// rows keep their original values because they were never written. The kernel
// never reads `var`, so the aliasing is safe.

#include <torch/library.h>
#include "ops_common.h"

namespace custom {
using namespace at_npu::native;

namespace {
constexpr int64_t kBLimit = 32768;
}  // namespace

// Mirrors check_scatter_nd_update_asc_shape_and_dtype, with the dtype set
// NARROWED to what this arm declares: float16 / bfloat16 var and int64
// indices. int8 var and int32 indices are rejected here rather than dispatched
// to a kernel that would copy the wrong number of bytes per row.
void check_scatter_nd_update_rspto_shape_and_dtype(const at::Tensor& var, const at::Tensor& indices,
                                                   const at::Tensor& update) {
    TORCH_CHECK(var.dim() == 2, "Input tensor var's dim num should be 2, actual ", var.dim(), ".");
    TORCH_CHECK(var.size(0) > 0 && var.size(1) > 0, "Input tensor var's shape should be positive, actual [",
                var.size(0), ", ", var.size(1), "].");
    auto b = var.size(1);
    TORCH_CHECK(b <= kBLimit, "The d of var only support ", kBLimit, ", actual ", b, ".");

    TORCH_CHECK(indices.dim() == 2, "Input tensor indices's dim num should be 2, actual ", indices.dim(), ".");
    auto c = indices.size(0);
    TORCH_CHECK(c > 0, "Input tensor indices's shape should be positive, actual ", c, ".");
    TORCH_CHECK(indices.size(1) == 1, "The indices.shape[1] should be 1, actual ", indices.size(1), ".");

    TORCH_CHECK(update.dim() == 2, "Input tensor update's dim num should be 2, actual ", update.dim(), ".");
    TORCH_CHECK(update.size(0) == c, "The update.shape[0] should be ", c, ", actual ", update.size(0), ".");
    TORCH_CHECK(update.size(1) == b, "The update.shape[1] should be ", b, ", actual ", update.size(1), ".");

    TORCH_CHECK(var.dtype() == at::kHalf || var.dtype() == at::kBFloat16,
                "scatter_nd_update_rspto declares FLOAT16 and BFLOAT16 only; int8 needs a second, "
                "1-byte kernel body that this arm does not yet carry. Got ", var.dtype(), ".");
    TORCH_CHECK(update.dtype() == var.dtype(), "var's dtype should be equal to update's dtype.");
    TORCH_CHECK(indices.dtype() == at::kLong,
                "scatter_nd_update_rspto declares int64 indices only; int32 needs a second kernel "
                "body or a runtime branch that this arm does not yet carry. Got ", indices.dtype(), ".");
}

void scatter_nd_update_rspto_npu(at::Tensor& var, const at::Tensor& indices, const at::Tensor& update) {
    check_scatter_nd_update_rspto_shape_and_dtype(var, indices, update);
    // `var` twice: see the file comment. The fourth argument is the generated
    // operator's distinct `out`.
    EXEC_NPU_CMD_V1(aclnnScatterNdUpdateRspto, var, indices, update, var);
    return;
}

void scatter_nd_update_rspto_meta(at::Tensor& var, const at::Tensor& indices, const at::Tensor& update) {
    check_scatter_nd_update_rspto_shape_and_dtype(var, indices, update);
    return;
}

TORCH_LIBRARY_IMPL(custom, PrivateUse1, m) {
    m.impl("scatter_nd_update_rspto", &custom::scatter_nd_update_rspto_npu);
}

TORCH_LIBRARY_IMPL(custom, Meta, m) {
    m.impl("scatter_nd_update_rspto", &custom::scatter_nd_update_rspto_meta);
}
}  // namespace custom
