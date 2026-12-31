# Compare the Rust toolchain's arm of `scatter_nd_update_asc` against the
# vendor's hand-written AscendC, case by case, on the recipe's own harness.
#
# Run this ON the device, from the recipe checkout's ops/ascendc/examples
# directory (it needs `custom_ops`, which that extension installs):
#
#     python3 compare_scatter_nd_update.py
#
# WHAT IT COMPARES
# ----------------
# Per case, three tensors: the CPU reference, the vendor arm's output, and the
# Rust arm's output. Both device arms are run on INDEPENDENT COPIES of the same
# inputs. The comparison is EXACT -- this operator copies rows of bits and never
# arithmetically combines them, so there is no tolerance to state and none to
# tune. A single differing element fails the case.
#
# WHICH CASES
# -----------
# `RECIPE_CASES` is copied verbatim from the recipe's own
# examples/test_npu_scatter_nd_update_asc.py (`cases_real`). It is NOT edited to
# suit the Rust arm. Eight of its ten cases use dtypes this arm does not
# declare (int32 indices, int8 var); those are reported as NOT COVERED, with the
# reason, and counted in the denominator. Narrowing the case list to make the
# pass rate look better is the one thing this script must never do.
#
# `ADDED_CASES` holds cases the recipe's generator cannot produce: it draws
# indices with np.random.choice(a, ...), so a NEGATIVE index never appears,
# even though the recipe's own CPU reference guards for one
# (`if (indices[i][0] >= 0)`) and the vendor kernel guards every store
# (`if (updateoffset >= 0)`). These are reported separately so they can never
# be mistaken for recipe coverage.

import numpy as np
import torch
import torch_npu
import custom_ops  # noqa: F401  -- registers torch.ops.custom.*

DEVICE_ID = 0
torch_npu.npu.set_device(int(DEVICE_ID))

# The recipe's harness maps 'bfloat16' to np.float16 / torch.float16. Keeping
# its mapping means a case labelled bfloat16 runs as float16 here too, exactly
# as it does in the recipe -- a difference would make this not the same case.
NP_DTYPE = {"float16": np.float16, "bfloat16": np.float16, "int8": np.int8,
            "int32": np.int32, "int64": np.int64}
TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.float16, "int8": torch.int8,
               "int32": torch.int32, "int64": torch.int64}

# cases_real, verbatim from the recipe harness.
RECIPE_CASES = [
    (5088, 512, 128, "bfloat16", "int64"),
    (16512, 512, 128, "bfloat16", "int32"),
    (8656, 1, 128, "float16", "int32"),
    (8656, 128, 128, "int8", "int32"),
    (8656, 512, 128, "bfloat16", "int32"),
    (2304, 1, 2047, "float16", "int32"),
    (2304, 128, 2047, "int8", "int32"),
    (2304, 512, 2047, "bfloat16", "int32"),
    (256, 512, 63, "bfloat16", "int32"),
    (8448, 512, 8192, "bfloat16", "int64"),
]

# Shapes drawn from the recipe's own list, re-run with some indices negative.
ADDED_CASES = [
    (5088, 512, 128, "bfloat16", "int64"),
    (256, 512, 63, "bfloat16", "int64"),
]


def declared_by_rust_arm(var_dtype: str, idx_dtype: str) -> str | None:
    """Reason this arm does not declare the combination, or None if it does."""
    if var_dtype == "int8":
        return "int8 var: needs a second, 1-byte kernel body"
    if idx_dtype == "int32":
        return "int32 indices: needs a second kernel body or a runtime branch"
    return None


def cpu_reference(var, indices, update, c):
    """The recipe's own reference, including its negative-index guard."""
    out = var.copy()
    for i in range(c):
        if indices[i][0] >= 0:
            out[indices[i][0]][:] = update[i][:]
    return out


def make_inputs(a, b, c, var_dtype, idx_dtype, negatives=0, seed=0):
    rng = np.random.default_rng(seed)
    np_var = NP_DTYPE[var_dtype]
    var = rng.uniform(-10, 10, (a, b)).astype(np_var)
    idx = rng.choice(a, size=c, replace=False).reshape(c, 1).astype(NP_DTYPE[idx_dtype])
    if negatives:
        # Mark the first `negatives` rows as "no destination", the way the
        # recipe's reference expects a caller to.
        where = rng.choice(c, size=min(negatives, c), replace=False)
        idx[where, 0] = -1
    upd = rng.uniform(20, 40, (c, b)).astype(np_var)
    return var, idx, upd


def run_arm(op, var, idx, upd, var_dtype, idx_dtype):
    """Run one arm on its own copy of the inputs; return its output as numpy."""
    t_var = torch.tensor(var.copy()).to(TORCH_DTYPE[var_dtype]).to(f"npu:{DEVICE_ID}")
    t_idx = torch.tensor(idx.copy()).to(TORCH_DTYPE[idx_dtype]).to(f"npu:{DEVICE_ID}")
    t_upd = torch.tensor(upd.copy()).to(TORCH_DTYPE[var_dtype]).to(f"npu:{DEVICE_ID}")
    op(t_var, t_idx, t_upd)
    torch.npu.synchronize()
    return t_var.cpu().numpy().astype(NP_DTYPE[var_dtype])


def compare_case(label, a, b, c, var_dtype, idx_dtype, negatives=0, seed=0):
    var, idx, upd = make_inputs(a, b, c, var_dtype, idx_dtype, negatives, seed)
    ref = cpu_reference(var, idx, upd, c)

    vendor = run_arm(torch.ops.custom.scatter_nd_update_asc, var, idx, upd, var_dtype, idx_dtype)
    rust = run_arm(torch.ops.custom.scatter_nd_update_rspto, var, idx, upd, var_dtype, idx_dtype)

    v_bad = int(np.count_nonzero(vendor != ref))
    r_bad = int(np.count_nonzero(rust != ref))
    arm_bad = int(np.count_nonzero(vendor != rust))

    ok = v_bad == 0 and r_bad == 0 and arm_bad == 0
    print(f"{label} a={a} b={b} c={c} {var_dtype}/{idx_dtype} neg={negatives}: "
          f"{'PASS' if ok else 'FAIL'} "
          f"(vendor-vs-ref {v_bad}, rust-vs-ref {r_bad}, vendor-vs-rust {arm_bad})")
    return ok


def main():
    covered = skipped = passed = failed = 0

    print("== recipe cases (cases_real, verbatim) ==")
    for i, (a, b, c, vd, idd) in enumerate(RECIPE_CASES):
        reason = declared_by_rust_arm(vd, idd)
        if reason is not None:
            print(f"case_{i} a={a} b={b} c={c} {vd}/{idd}: NOT COVERED -- {reason}")
            skipped += 1
            continue
        covered += 1
        if compare_case(f"case_{i}", a, b, c, vd, idd):
            passed += 1
        else:
            failed += 1

    print("\n== added cases (negative indices; the recipe's generator makes none) ==")
    added_pass = added_fail = 0
    for i, (a, b, c, vd, idd) in enumerate(ADDED_CASES):
        if compare_case(f"added_{i}", a, b, c, vd, idd, negatives=max(1, c // 8), seed=100 + i):
            added_pass += 1
        else:
            added_fail += 1

    print(f"\nrecipe: {passed} passed, {failed} failed, {skipped} not covered, "
          f"of {len(RECIPE_CASES)}")
    print(f"added:  {added_pass} passed, {added_fail} failed, of {len(ADDED_CASES)}")
    raise SystemExit(1 if (failed or added_fail or covered == 0) else 0)


if __name__ == "__main__":
    main()
