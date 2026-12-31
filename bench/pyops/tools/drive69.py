"""Put every generated declaration through PyPTO's own compile().

The question this answers is the one a ccec run cannot: whether
`@pl.jit.extern` ACCEPTS a ptoas-produced body behind a kernel_entry shim --
the declaration's parameter directions, the returned-parameter contract that
`ReturnParamsExplicit` validates, and, for a c2v kernel, whether a `mixed`
extern with an explicitly declared GM pipe buffer is well formed at all.

Nothing here calls ccec. PyPTO assembles the include set and the compile flags
itself; a hand-rolled command line was already shown to build these objects, and
that is exactly why it proves nothing about the Python side.

Each operator is reported on its own line so one failure does not hide the rest,
and the first traceback line that names a PyPTO frame is kept -- a bare
exception type would not say which contract refused.
"""

import json
import pathlib
import sys
import traceback

# The modules and kernels/ sit one level up, in pyops/.
OUT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(OUT))

import pypto  # noqa: E402

print(f"pypto {getattr(pypto, '__version__', '?')} from {pypto.__file__}\n")

summary = json.loads((OUT / "GENERATED.json").read_text())
by_model: dict[str, list[dict]] = {}
for e in summary["emitted"]:
    by_model.setdefault(e["model"], []).append(e)

MODULE = {"DeepSeek V4.1": "deepseek_v41", "GLM 5.3": "glm_5_3", "Kimi K3": "kimi_k3"}
totals = {"ok": 0, "fail": 0}
failures: dict[str, int] = {}

for model, ops in by_model.items():
    mod = __import__(MODULE[model])
    print(f"=== {model} ({len(ops)} operators)")
    for e in ops:
        name = e["kernel"]
        try:
            getattr(mod, name).compile()
        except Exception:
            tb = traceback.format_exc().strip().splitlines()
            last = tb[-1][:150]
            failures[last] = failures.get(last, 0) + 1
            totals["fail"] += 1
            print(f"  FAIL {name:<42} [{e['core_type']}] {last}")
        else:
            totals["ok"] += 1
            print(f"  ok   {name:<42} [{e['core_type']}]")

print(f"\n=== compiled {totals['ok']} ok, {totals['fail']} failed")
if failures:
    print("=== distinct failure messages, by count:")
    for msg, n in sorted(failures.items(), key=lambda kv: -kv[1]):
        print(f"  {n:3d}x {msg}")
