#!/usr/bin/env python3

"""Run one decode command and refuse it if it generated a different token count.

WHY THIS EXISTS
---------------
`run_e2e.py` times the command and divides `--tokens` by the wall time. The E
contract deliberately does not parse model output (see README.md), so the token
count it divides by is whatever the caller declared. That makes the runner
responsible for one thing: a timed run must have generated exactly the declared
number of tokens, or the throughput figure is over something other than the work
it claims.

`ds4-generate` already reports the actual count on stderr, for both the
DeepSeek path and the GLM/K3 path:

    [ds4_generate] 128 tokens in 43.2s (2.963 tok/s)

This wrapper runs the command unchanged, passes its output through so the E
harness still records it, and exits non-zero unless that line is present and its
count equals `--expect-tokens`. An early EOS stop (n < max_new) therefore fails
the run instead of silently shrinking the divisor of nobody's attention: the
artifact is never written, and `--judge` cannot form a ratio from it.

Exit codes: 0 the count matched; the command's own code if it failed; 3 count
mismatch; 4 the count line is missing or unparseable.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

# The printed line is the only source of truth for the actual count. Keep the
# pattern narrow: matching a generic "N tokens" would also match the prefill
# line, whose number is the prompt length, not the generated output.
COUNT_RE = re.compile(r"\[ds4_generate\]\s+(\d+)\s+tokens\s+in\s+[\d.]+s")

OK = 0
EXIT_MISMATCH = 3
EXIT_UNPARSEABLE = 4


def actual_tokens(stderr: str) -> int | None:
    """Return the last reported generated-token count, or None if unreported.

    The last match is used because a command may print the line once per phase;
    the final one is the completed decode.
    """
    matches = COUNT_RE.findall(stderr)
    if not matches:
        return None
    return int(matches[-1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Run a decode command and fail unless it generated --expect-tokens")
    ap.add_argument("--expect-tokens", type=int, required=True,
                    help="the count the E harness will divide by")
    ap.add_argument("command", nargs=argparse.REMAINDER,
                    help="the decode command; a leading '--' is stripped")
    args = ap.parse_args(argv)

    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        ap.error("a command is required after --")

    run = subprocess.run(command, capture_output=True, text=True)

    # Pass the command's output through unchanged. The E harness stores the
    # tail of stdout in its artifact, and the count line is on stderr, so both
    # streams are forwarded rather than swallowed.
    sys.stdout.write(run.stdout)
    sys.stderr.write(run.stderr)
    sys.stdout.flush()
    sys.stderr.flush()

    if run.returncode != 0:
        # A failed command is not a measured run. Propagate its code so the
        # harness reports the failure it actually saw.
        return run.returncode

    got = actual_tokens(run.stderr)
    if got is None:
        print(f"runner: REFUSED - no '[ds4_generate] N tokens in Xs' line; "
              f"cannot confirm {args.expect_tokens} tokens were generated",
              file=sys.stderr)
        return EXIT_UNPARSEABLE
    if got != args.expect_tokens:
        print(f"runner: REFUSED - generated {got} tokens, harness would divide "
              f"{args.expect_tokens}; a different count is a different job",
              file=sys.stderr)
        return EXIT_MISMATCH
    return OK


if __name__ == "__main__":
    raise SystemExit(main())
