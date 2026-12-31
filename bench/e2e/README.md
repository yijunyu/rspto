# E — end-to-end decode throughput (axis E)

This directory holds the instrument for the campaign's goal KPI:

> **E := the number of models (of 3) that get decode throughput end to end through
> rspto-generated kernels, at or above the torch-ascend baseline on the same shape
> and batch, each model judged on its own run. E / 3.**

The bar was ratified 2026-11-15. Until a run of this directory exists, **E is
`NOT INSTRUMENTED` and no percentage for it may be displayed.** Nothing here
guesses; every number below is produced by a run and stored next to the run that
produced it.

## Why this is not the kernel bench

`bench/<model>/manifest.json` records kernels verified one at a time by
direct-invoke against a CPU oracle. That is the right instrument for `M`
(every kernel in a model verified) and it is why `M` is 3/3.

It is the **wrong** instrument for `E`, and the distinction is not bookkeeping:

| | `M` / kernel records | `E` / this directory |
|---|---|---|
| unit | one kernel | one whole model, one forward/decode pass |
| measured by | direct-invoke, CPU oracle | timed decode loop |
| metric | correctness (`max_rel`) | throughput (tokens/s) |
| batch | n/a | required — a tokens/s figure without it is not comparable |

Even the 14 engine kernels that do carry `device_metrics.time_ms` cannot be summed
into a tokens/s figure. That sum would omit host-side launch gaps, exclude the
DataCopy/DMA stalls a real pass overlaps, and have no batch. The operator chose
`tokens/s` precisely because it is a property of a whole pass; only a whole pass
produces it.

## Contract

`run_e2e.py` writes one artifact per (model, arm, shape) and then, if both arms
are present and their shapes are **asserted equal**, one verdict per model.

```
bench/e2e/out/<model>.<arm>.<shape_tag>.json     one arm's run
bench/e2e/out/<model>.verdict.json               the per-model ratio
```

Artifact — one arm:

```json
{
  "model": "deepseek_v41",
  "arm": "rspto",              // "rspto" | "torch-ascend"
  "shape": {"batch": 1, "seq": 128, "tag": "b1_s128"},
  "tokens": 128,
  "seconds": 1.234,
  "tokens_per_s": 103.7,
  "repeat": 5,
  "warmup": 1,
  "device": "910B2",
  "cann": "9.2.0",
  "host": "910b",
  "command": "...",
  "log": "...",
  "utc": "2026-11-15T04:00:00Z"
}
```

Verdict — one model (written by `--judge`):

```json
{
  "model": "deepseek_v41",
  "shape_tag": "b1_s128",
  "rspto_tokens_per_s": 103.7,
  "baseline_tokens_per_s": 100.1,
  "ratio": 1.036,
  "pass": true,
  "shape_matched": true
}
```

`pass` is `ratio >= 1.0`. `E` is the count of `pass: true` over the 3 models.

## The two rules that make this an instrument

**1. Shapes must be asserted equal before a ratio is formed.** `--judge` refuses
to emit a verdict when the two arms' `shape.tag` differ, exits non-zero, and says
so. A ratio between runs of different shape is not a measurement, it is two
numbers adjacent to each other.

**2. A missing arm is not a zero.** With only the `rspto` arm present, `--judge`
writes no verdict and E stays unknown for that model. It never imputes a baseline.
The campaign has already been burned once by an unset threshold quietly becoming
a met one (`corpus.denominator_rule`), and this is the same failure mode.

## Running it

Needs an Ascend part — the probe recorded 2026-11-15 that the development machine
has no `/dev/davinci*`, no `/usr/local/Ascend`, no `npu-smi`, so this cannot run
there. Run it where the part is.

```bash
# one arm, one shape. --checkpoint/--revision/--framework are REQUIRED: a timing
# with no recorded checkpoint cannot be judged, and this harness used to take one.
python3 bench/e2e/run_e2e.py --model deepseek_v41 --arm rspto \
    --batch 1 --seq 128 --tokens 128 --repeat 5 \
    --checkpoint /data0/ds4v41-unsloth-ud-iq1s/UD-IQ1_S/DeepSeek-V4.1-Flash-1017-UD-IQ1_S-00001-of-00005.gguf \
    --revision deepseek/deepseek-v4.1-flash-1017 \
    --framework rspto-engine --quant UD-IQ1_S \
    --command '<the decode loop>' --out bench/e2e/out

# the baseline arm for the same model and shape. The REVISION must match the arm
# above; the checkpoint path and the quantisation differ by design.
python3 bench/e2e/run_e2e.py --model deepseek_v41 --arm torch-ascend \
    --batch 1 --seq 128 --tokens 128 --repeat 5 \
    --checkpoint /data0/ds4v41-1017-w8a8 \
    --revision deepseek/deepseek-v4.1-flash-1017 \
    --framework torch-2.14.1+torch_npu-2.14.0 --quant w8a8 \
    --command '<the torch-ascend decode loop>' --out bench/e2e/out

# ask for the verdict (refuses on shape mismatch, a missing arm, an arm with no
# recorded revision, two arms on different revisions, or a baseline that does not
# name torch). --policy additionally asserts which release the pair must be.
python3 bench/e2e/run_e2e.py --judge --model deepseek_v41 \
    --policy deepseek/deepseek-v4.1-flash-1017 --out bench/e2e/out

# the whole of E
python3 bench/e2e/run_e2e.py --judge-all \
    --policy deepseek/deepseek-v4.1-flash-1017 --out bench/e2e/out
```

`--tokens` is the generated-token count used for the throughput calculation.
The harness trusts this value, so the runner must confirm it matches the actual
decode count. `--batch` and `--seq` describe the input shape and travel with each
artifact so the two arms can be compared on the same work. The harness measures
the command's wall time and does not parse model output to verify tokens or
decode duration.

`--revision` is the field the verdict COMPARES across arms, and it is the release
identity rather than the bytes: the engine reads a GGUF and the baseline a w8a8
package of the same release, so the two checkpoints are different files on
purpose. `--checkpoint` is fingerprinted by the file names and sizes beside it --
contents are never read, so this costs a directory scan even for a 728 GiB
package -- and the fingerprint travels with the artifact for audit. A directory
holding 1 of 46 shards fingerprints differently from the full set, which is the
accident that read for four rounds as "the baseline arm does not exist".

`--framework` is checked for the arm named after one: the `torch-ascend` arm is
refused unless its framework names torch. The charter asks for "a genuine
torch-ascend baseline", and this is the only place that phrase can be enforced.

## What still has to be written

`run_e2e.py` is the **measurement and accounting** half: it times a command,
derives tokens/s, enforces shape equality, and refuses to judge on missing data.
The model execution paths exist, but there is not yet a valid comparable pair
for each model. In particular, the recorded DS4 CPU fallback is not a
torch-ascend baseline, and the old `ascendc` artifacts must not be used to score E:

- [ ] a repeatable decode runner for each model that records actual generated
      tokens and tokens/s for the chosen shape
- [ ] confirm each rspto arm dispatches the intended RsPTO-generated kernels
- [ ] a torch-ascend baseline for the same checkpoint, shape, batch, and work
- [ ] record both arms with this script, then run `--judge-all`

Until those exist, `--judge-all` prints `NOT INSTRUMENTED` and exits 2. That is
the honest answer, not a placeholder.
