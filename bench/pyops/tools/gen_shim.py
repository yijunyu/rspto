"""Emit a kernel_entry shim for one ptoas-produced RsPTO kernel.

The shim exists because the two sides disagree about the launch ABI, and only
about that: ptoas emits a standalone AscendC entry taking the kernel's own
``__gm__ T*`` arguments, while PyPTO's runtime dispatches every external incore
kernel by func_id through one fixed ``kernel_entry(__gm__ int64_t* args)``
symbol.  The compute body is therefore pulled in as a sibling include -- the
multi-file external kernel that docs/en/dev/language/04-external-kernels.md
documents -- and re-exported behind that entry.

The body is first passed through PyPTO's own preprocess_ptoas_output, which
strips ptoas's pto-inst/tensor.h includes and its ``using namespace pto;`` and
gives the entry static linkage.  Doing it with PyPTO's function rather than a
second implementation of the same three rewrites is deliberate: a divergence
between them would show up as a device-link error far from its cause.
"""

import re
import sys

HEADER = ""


ENTRY_RE = re.compile(r"static __aicore__ void (\w+)\(([^)]*)\)")


def body_param_types(body: str) -> tuple[str, list[str]]:
    """Read the entry's own parameter C types out of the preprocessed body.

    The element type is not assumable: a kernel taking `!pto.ptr<i8>` gets
    `__gm__ int8_t*`, and a shim that passes `__gm__ float*` is rejected with
    `no matching function for call to '<entry>'` -- 24 of 65 kernels, every one
    of them a pointer-type mismatch. Reading the types from the body keeps the
    shim correct for any dtype ptoas emits, with no mapping table to fall behind.
    """
    m = ENTRY_RE.search(body)
    if not m:
        raise ValueError("no `static __aicore__ void <entry>(...)` in the body")
    types = [re.sub(r"^__gm__\s+|\s*\*.*$", "", t.strip())
             for t in m.group(2).split(",")]
    return m.group(1), types


def body_entries(body: str) -> list[tuple[str, list[str]]]:
    """Every entry the preprocessed body defines, with its parameter C types.

    A c2v kernel's body defines two (the cube half and the vector half); an
    ordinary one defines a single entry.
    """
    out = []
    for m in ENTRY_RE.finditer(body):
        out.append((m.group(1),
                    [re.sub(r"^__gm__\s+|\s*\*.*$", "", t.strip())
                     for t in m.group(2).split(",")]))
    return out


def shim(entry: str, params: list[str], body_include: str, pto_path: str,
         ptoas_version: str, ptoas_flags: str,
         ctypes: list[str] | None = None,
         call_order: list[int] | None = None,
         directions: list[str] | None = None) -> str:
    """Emit the kernel_entry shim.

    `params`/`ctypes`/`directions` are in DECLARED order -- the order the Python
    function lists them, which PyPTO requires to be In -> InOut -> Out. The
    compute body keeps the .pto's own parameter order, which need not satisfy
    that rule (an int8 gemm declares its dequant scales AFTER its output). The
    shim is where the two orders meet: args[i] is the i-th DECLARED parameter,
    and `call_order` maps body position -> declared position, so the body is
    called with its own operands in its own order.
    """
    ctypes = ctypes or ["float"] * len(params)
    call_order = call_order if call_order is not None else list(range(len(params)))
    directions = directions or ["In"] * len(params)
    if sorted(call_order) != list(range(len(params))):
        raise ValueError(f"{entry}: call_order {call_order} is not a permutation")
    if len(ctypes) != len(params):
        raise ValueError(
            f"{entry}: body declares {len(ctypes)} parameters, the .pto declares "
            f"{len(params)} -- the two disagree, so the shim is not written")
    args = "\n".join(
        f" *   args[{i}] = {name} ({d}), {t}"
        for i, (name, t, d) in enumerate(zip(params, ctypes, directions))
    )
    if call_order != list(range(len(params))):
        args += ("\n *\n * The body takes these in a DIFFERENT order -- "
                 + ", ".join(params[i] for i in call_order)
                 + " -- because the .pto signature does not satisfy PyPTO's\n"
                   " * In -> InOut -> Out rule for tensor parameters.")
    unpack = "\n".join(
        f"  __gm__ Tensor* {n}_tensor = reinterpret_cast<__gm__ Tensor*>(args[{i}]);\n"
        f"  __gm__ {t}* {n} = reinterpret_cast<__gm__ {t}*>({n}_tensor->buffer.addr)"
        f" + {n}_tensor->start_offset;"
        for i, (n, t) in enumerate(zip(params, ctypes))
    )
    return f"""{HEADER}
/**
 * kernel_entry shim for the RsPTO operator `{entry}`.
 *
 * The compute body in {body_include} is the output of
 *   {ptoas_version} {ptoas_flags}
 * on {pto_path}, passed through PyPTO's own
 * preprocess_ptoas_output. ptoas emits a standalone AscendC entry taking the
 * kernel's own __gm__ float* arguments; PyPTO's runtime dispatches external
 * incore kernels by func_id through one fixed kernel_entry symbol, so the body
 * is included as a sibling file and re-exported behind that entry. Regenerate
 * with tools/regen_kernels.py -- do not edit either file by hand.
 *
 * Arguments are packed tensors-first, matching the order the declaring Python
 * function lists them in:
{args}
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

#include "{body_include}"  // static __aicore__ void {entry}(...)

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {{
{unpack}

  {entry}({", ".join(params[i] for i in call_order)});
}}
"""


if __name__ == "__main__":
    entry, params, body, pto, ver, flags = (
        sys.argv[1], sys.argv[2].split(","), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
    sys.stdout.write(shim(entry, params, body, pto, ver, flags))
