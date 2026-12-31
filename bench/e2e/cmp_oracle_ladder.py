#!/usr/bin/env python3
"""Compare the engine's per-layer oracle taps against a llama.cpp eval-callback trace.

The rspto V4.1 arm prints one `ORACLE_TAP <name> n=.. sum=.. first3=[..] last3=[..]`
line per tapped tensor when `DS4_DUMP_ORACLE_TAPS=1` is set, with the SAME names
llama.cpp's `llama-eval-callback` gives its graph nodes. This reads both and prints
reference | ours | relative difference for the per-layer rungs, so a divergence can be
attributed to a layer instead of to the whole decode.

TWO caveats about RESOLUTION, both measured in round 238. The oracle printed
`%12.4f` (llama.cpp common/debug.cpp line 112), i.e. four DECIMALS -- two or three
significant digits on a tensor whose elements are 0.03, which cannot tell "exact"
from "0.15% off"; patch it to `%14.9g` and rebuild `llama-eval-callback` before
reading a rung finer than that (`cp common/debug.cpp common/debug.cpp.orig` first;
the computation is untouched, only the readout). And the `sum` it prints is
accumulated in an f32, sequentially, so compare it only against an f32 sum -- which
is why the engine now prints `sum_f32` beside its f64 one.

A caveat the numbers carry: `sum` over a tensor whose elements nearly cancel (ffn_norm,
attn_out) amplifies a small per-element difference, so a few percent here is not by
itself a defect. Prefer a rung whose quantity is DISCRETE (the router's top-k expert
ids) or whose elements are printed, when one is available.

Usage:
    cmp_oracle_ladder.py <eval-callback trace> <engine stderr> [tap ...]
    cmp_oracle_ladder.py --router <eval-callback trace> <engine stderr>

`--router` compares the per-layer top-k expert SELECTION instead, which is the
discrete rung: a set of ids is either the reference's or it is not.

With no tap names it compares `ffn_norm-L` and `l_out-L` for every layer present,
then `hc_out` and `result_norm`.
"""

import re
import sys


ROW = re.compile(r"^\s+\[\s*(-?[\d.eE+-]+),\s+(-?[\d.eE+-]+),\s+(-?[\d.eE+-]+),")


def parse_reference(path):
    """name -> (sum, first3), from an eval-callback trace (first occurrence).

    The trace prints the tensor's first row abbreviated as
    `[ v0, v1, v2, ..., vn-3, vn-2, vn-1 ]` and then its total as `sum = x`.
    The first three values are comparable to the engine's `first3` for every
    tap; the trailing three are only comparable when the printed view is 1-D,
    so they are deliberately not read here.
    """
    out = {}
    pending = None
    first3 = None
    for line in open(path, errors="replace"):
        node = re.match(r"common_debug_cb_eval:\s+(\S+) = ", line)
        if node:
            pending, first3 = node.group(1), None
            continue
        if pending is None:
            continue
        if first3 is None:
            row = ROW.match(line)
            if row:
                first3 = tuple(float(g) for g in row.groups())
                continue
        total = re.match(r"\s+sum = (-?[\d.eE+]+)", line)
        if total:
            out.setdefault(pending, (float(total.group(1)), first3))
            pending, first3 = None, None
    return out


def parse_engine(path):
    """name -> (sum, first3), from ORACLE_TAP lines (first occurrence per name).

    Prefers the engine's `sum_f32` over its f64 `sum` when the line carries one:
    the reference accumulates its printed sum in an f32 (llama.cpp
    common/debug.cpp), so only an f32 sum is comparable with it. On a tensor of
    thousands of elements the two accumulators differ by about 1e-4 relative on
    their own -- the same size as the disagreements this ladder hunts.
    """
    out = {}
    pat = re.compile(
        r"ORACLE_TAP (\S+) .*?sum=(-?[\d.eE+]+)"
        r"(?:\s+sum_f32=(-?[\d.eE+-]+))?.*?"
        r"first3=\[(-?[\d.eE+-]+), (-?[\d.eE+-]+), (-?[\d.eE+-]+)\]"
    )
    for line in open(path, errors="replace"):
        tap = pat.match(line)
        if tap:
            g = tap.groups()
            total = float(g[2]) if g[2] is not None else float(g[1])
            out.setdefault(g[0], (total, tuple(float(v) for v in g[3:6])))
    return out


def parse_reference_router(path):
    """layer -> tuple of selected expert ids, from `ffn_moe_topk-L` nodes."""
    out = {}
    pending = None
    for line in open(path, errors="replace"):
        node = re.match(r"common_debug_cb_eval:\s+ffn_moe_topk-(\d+) = ", line)
        if node:
            pending = int(node.group(1))
            continue
        if pending is None:
            continue
        if line.lstrip().startswith("["):
            # The oracle prints %14.9g once it has been patched for resolution
            # (round 238), and %g drops a trailing ".0000" -- so an expert id
            # reads as "315", not "315.0000". Accept both, or the whole router
            # comparison silently reports zero agreement (it did, in round 239).
            ids = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", line)
            if ids:
                out.setdefault(pending, tuple(int(float(v)) for v in ids))
                pending = None
    return out


def parse_engine_router(path):
    """layer -> tuple of selected expert ids, from ORACLE_TAP_ROUTER lines."""
    out = {}
    for line in open(path, errors="replace"):
        tap = re.match(r"ORACLE_TAP_ROUTER ffn_moe_topk-(\d+) ids=\[([^\]]*)\]", line)
        if tap:
            ids = tuple(int(v) for v in re.findall(r"\d+", tap.group(2)))
            out.setdefault(int(tap.group(1)), ids)
    return out


def compare_router(ref_path, ours_path):
    # The first file is normally an eval-callback trace, but an engine stderr is
    # accepted there too: comparing two of OUR OWN runs that differ only by an
    # arithmetic knob (reduction order, activation rounding) measures how many
    # selections flip from noise alone, which is the control a reference-vs-ours
    # count has to be read against.
    ref = parse_reference_router(ref_path) or parse_engine_router(ref_path)
    ours = parse_engine_router(ours_path)
    if not ref or not ours:
        print("no router nodes found (need ffn_moe_topk-L and ORACLE_TAP_ROUTER)")
        return 2
    agree = 0
    total = 0
    for layer in sorted(set(ref) & set(ours)):
        r, o = ref[layer], ours[layer]
        total += 1
        same = set(r) == set(o)
        agree += same
        mark = "same" if same else "DIFF"
        extra = "" if same else "  ours only %s / ref only %s" % (
            sorted(set(o) - set(r)),
            sorted(set(r) - set(o)),
        )
        print("L%-3d %s ref %s ours %s%s" % (layer, mark, list(r), list(o), extra))
    print("%d of %d layers select the reference's expert set" % (agree, total))
    return 0


def main(argv):
    if len(argv) > 1 and argv[1] == "--router":
        if len(argv) < 4:
            print(__doc__)
            return 2
        return compare_router(argv[2], argv[3])
    if len(argv) < 3:
        print(__doc__)
        return 2
    ref = parse_reference(argv[1])
    ours = parse_engine(argv[2])
    names = argv[3:]
    if not names:
        layers = sorted(
            {int(m.group(1)) for m in (re.match(r"l_out-(\d+)$", k) for k in ours) if m}
        )
        names = [f"{base}-{layer}" for layer in layers for base in ("ffn_norm", "l_out")]
        names += ["hc_out", "result_norm"]
    # Units are PPM, not percent: with both sides printing full f32 precision the
    # rungs that agree sit at a few ppm and percent would show "0.0%" for every
    # one of them, which is how round 236 came to read a 4-decimal tie as exact.
    print(
        "%-18s %14s %14s %9s   %-44s %-44s %9s"
        % ("tap", "ref sum", "our sum", "rel ppm", "ref first3", "our first3", "e_rel ppm")
    )
    worst = (0.0, None)
    for name in names:
        if name not in ref or name not in ours:
            continue
        (r, rf), (o, of) = ref[name], ours[name]
        rel = abs(o - r) / max(abs(r), 1e-9)
        # Element-wise relative difference on the three printed leading values,
        # scaled by the largest of them so a value that is near zero on its own
        # does not report a meaningless ratio. This is the statistic to trust:
        # `sum` over a nearly cancelling tensor amplifies a 1e-3 per-element
        # difference into tens of percent and says nothing about a defect.
        erel = float("nan")
        if rf and of:
            scale = max(max(abs(v) for v in rf), 1e-12)
            erel = max(abs(a - b) for a, b in zip(rf, of)) / scale
        fmt = lambda t: "[" + ", ".join("%.9g" % v for v in t) + "]" if t else "--"
        print(
            "%-18s %14.7g %14.7g %9.1f   %-44s %-44s %9.1f"
            % (name, r, o, 1e6 * rel, fmt(rf), fmt(of), 1e6 * erel)
        )
        if erel == erel and erel > worst[0]:
            worst = (erel, name)
    if worst[1]:
        print("worst element-wise: %s at %.1f ppm" % (worst[1], 1e6 * worst[0]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
