"""Extract a kernel's Python-visible signature from its .pto.

What the declaration needs that the .pto is the only source for: the entry
symbol, each pointer argument's dtype and 2-D shape, and which arguments the
kernel WRITES. The last one decides where `pl.Out` goes, and getting it wrong
is not a compile error -- it mis-declares the direction the orchestration uses
to build the task payload, so the kernel would read a buffer nobody filled.

A store target is traced, not guessed: `pto.tstore ... outs(%ptoX)` back
through `partition_view` / `make_tensor_view` to the `%argN` it views. A kernel
whose stores cannot all be traced is reported rather than emitted.
"""

import json
import re
import sys
from pathlib import Path

RE_FUNC = re.compile(r"func\.func @(\w+)\(([^)]*)\)")
# A c2v kernel is ONE module with TWO func.func, @..._aic and @..._aiv, whose
# parameter lists are identical and differ only in pto.kernel_kind. ptoas emits
# both entries into one .cpp and marks neither, so which half a translation unit
# is depends entirely on the --cce-aicore-arch it is compiled with.
RE_KIND = re.compile(r"pto\.kernel_kind<(\w+)>")
# The GM pipe slot buffer: a bare pointer reached through pto.addptr and handed
# to initialize_pipe as gm_slot_buffer. It is never make_tensor_view'd, so it
# has no 2-D shape in the .pto -- its extent is slot_stride per block.
RE_ADDPTR = re.compile(r'"pto\.addptr"\(%arg(\d+),')
RE_SLOT_STRIDE = re.compile(r"%slot_stride = arith\.constant (\d+) : index")
RE_ARG = re.compile(r"%arg(\d+): !pto\.ptr<(\w+)>")
# An index constant is not always named %cN: a .pto may call it %pto12. Both
# forms are the same thing, so match the VALUE, not the naming convention.
RE_CONST = re.compile(r"%(\w+) = arith\.constant (\d+) : index")
# A dimension can also be READ AT RUNTIME -- tgetval off a metadata tensor, then
# fptosi/index_cast. That is a genuinely dynamic extent, not a constant this
# reader failed to find, and no static pl.Tensor annotation can express it.
RE_RUNTIME = re.compile(r"%(\w+) = arith\.(?:index_cast|fptosi|ceildivsi|muli|addi) ")
RE_TGETVAL = re.compile(r'%(\w+) = "pto\.tgetval"')
# SSA names are NOT all %ptoN: a hand-written .pto names them (%out_tv,
# %out_part, %slot_b), and the c2v gemms do. Matching only %pto\d+ silently
# loses every store those kernels make, which reads as "no store traced to any
# arg" -- a missing feature of the reader reported as a defect in the kernel.
SSA = r"%([A-Za-z_]\w*)"
RE_MTV = re.compile(SSA + r" = pto\.make_tensor_view %arg(\d+), shape = \[%(\w+), %(\w+)\]")
RE_PV = re.compile(SSA + r" = pto\.partition_view " + SSA)
RE_STORE_OUT = re.compile(r"pto\.tstore .*?outs\(" + SSA)

# Blocks the GM pipe buffer must cover. The .pto indexes it by get_block_idx
# and the vendor table gives Ascend910B2 24 cube cores, but CODEGEN owns the
# real workspace size (inject_gm_pipe_buffer_pass.cpp), so this is an assumption
# that must match the launch blockDim -- named here so it is visible.
CUBE_CORES = 24

# Every dtype token the .pto corpus uses, surveyed exhaustively rather than
# added one failure at a time: f16 f32 i32 i8 si8 ui64. `si8` and `i8` are the
# same signed byte spelled two ways by different generators.
DTYPE = {"f32": "FP32", "f16": "FP16", "bf16": "BF16", "i32": "INT32",
         "si32": "INT32", "i8": "INT8", "si8": "INT8", "u8": "UINT8",
         "ui8": "UINT8", "i64": "INT64", "si64": "INT64", "ui64": "UINT64",
         "ui32": "UINT32"}


def dtype_of(tok: str) -> str:
    """Map a .pto dtype token to its pl name, refusing an unknown one.

    Passing an unmapped token through is what emitted `pl.si8` into a generated
    module: valid Python, no error here, and an AttributeError only when the
    module was imported much later.
    """
    if tok not in DTYPE:
        raise ValueError(f"unmapped .pto dtype {tok!r}; add it to DTYPE")
    return DTYPE[tok]


def extract(path: Path) -> dict:
    text = path.read_text()
    funcs = RE_FUNC.findall(text)
    if not funcs:
        return {"file": path.name, "error": "no func.func"}
    if len(funcs) > 2:
        return {"file": path.name, "error": f"{len(funcs)} func.func, expected 1 or 2"}
    entry, arglist = funcs[0]
    halves = None
    if len(funcs) == 2:
        if funcs[0][1].strip() != funcs[1][1].strip():
            return {"file": path.name,
                    "error": "two func.func with DIFFERENT parameter lists -- "
                             "a mixed declaration needs one shared signature"}
        kinds = RE_KIND.findall(text)
        halves = {}
        for (name, _), kind in zip(funcs, kinds):
            halves["aic" if kind == "cube" else "aiv"] = name
        if set(halves) != {"aic", "aiv"}:
            return {"file": path.name, "error": f"kernel_kind pair not cube/vector: {kinds}"}
    args = [(int(i), t) for i, t in RE_ARG.findall(arglist)]
    consts = {k: int(v) for k, v in RE_CONST.findall(text)}
    # %ptoN -> the %argK it views, and that view's shape
    view_of, shape_of = {}, {}
    dim_names: dict[int, tuple[str, str]] = {}
    for pto, arg, d0, d1 in RE_MTV.findall(text):
        view_of[pto] = int(arg)
        dim_names.setdefault(int(arg), (d0, d1))
        if d0 in consts and d1 in consts:
            shape_of[int(arg)] = [consts[d0], consts[d1]]
    parent = dict(RE_PV.findall(text))

    def root_arg(pto: str) -> int | None:
        seen = set()
        while pto not in view_of:
            if pto in seen or pto not in parent:
                return None
            seen.add(pto)
            pto = parent[pto]
        return view_of[pto]

    stored = []
    untraced = []
    for out in RE_STORE_OUT.findall(text):
        a = root_arg(out)
        (stored if a is not None else untraced).append(a if a is not None else out)
    pipe_args = set(int(a) for a in RE_ADDPTR.findall(text))
    stride = RE_SLOT_STRIDE.search(text)
    rec = {"file": path.name, "entry": entry,
           "core_type": "mixed" if halves else "aiv",
           "halves": halves,
           "pipe_arg": sorted(pipe_args)[0] if len(pipe_args) == 1 else None,
           "slot_stride": int(stride.group(1)) if stride else None,
           "args": [{"index": i, "dtype": dtype_of(t), "pto_dtype": t,
                     "shape": shape_of.get(i), "out": i in stored} for i, t in args],
           "n_stores": len(stored) + len(untraced)}
    problems = []
    if untraced:
        problems.append(f"{len(untraced)} store(s) not traced to an arg: {untraced}")
    pipe = rec["pipe_arg"]
    if pipe is not None and rec["slot_stride"]:
        for a in rec["args"]:
            if a["index"] == pipe:
                a["pipe_buffer"] = True
                a["shape"] = [CUBE_CORES, rec["slot_stride"]]
                a["out"] = True
    # Separate "this reader could not resolve it" from "the .pto computes it at
    # run time": the first is a gap here, the second is a property of the kernel
    # and needs PyPTO's dynamic-shape surface rather than a better regex.
    derived = set(RE_RUNTIME.findall(text)) | set(RE_TGETVAL.findall(text))
    dyn_args, unknown_args = [], []
    for a in rec["args"]:
        if a["shape"] is not None:
            continue
        dims = dim_names.get(a["index"], ())
        (dyn_args if any(d in derived for d in dims) else unknown_args).append(a["index"])
    if dyn_args:
        rec["dynamic_args"] = dyn_args
        problems.append(
            f"arg(s) {dyn_args} have a RUN-TIME extent (read via pto.tgetval, not a "
            f"constant), so a static pl.Tensor annotation cannot express them")
    if unknown_args:
        problems.append(f"no shape for arg(s) {unknown_args}")
    if not stored:
        problems.append("no store traced to any arg")
    if problems:
        rec["problems"] = problems
    return rec


if __name__ == "__main__":
    recs = [extract(Path(p)) for p in sys.argv[1:]]
    clean = [r for r in recs if "problems" not in r and "error" not in r]
    print(json.dumps(recs, indent=1))
    print(f"\n# {len(clean)}/{len(recs)} extracted cleanly", file=sys.stderr)
    for r in recs:
        if "problems" in r or "error" in r:
            print(f"# {r['file']}: {r.get('error') or '; '.join(r['problems'])}", file=sys.stderr)
