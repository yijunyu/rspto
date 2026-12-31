#!/usr/bin/env bash
#
# Build and install the Rust frontend tools from source.
#
# Source rather than a prebuilt binary, deliberately: the tools are a few
# seconds of stable-Rust compilation with no third-party dependencies, so a
# release-artefact pipeline would add a supply chain to save almost nothing.
#
#   curl -fsSL <raw url>/install.sh | bash
#
# Honours PREFIX (default ~/.local/bin) and PYPTO_BUILD_JOBS (default 2).

set -euo pipefail

PREFIX="${PREFIX:-$HOME/.local/bin}"
JOBS="${PYPTO_BUILD_JOBS:-2}"
# This script lives in, and installs, THIS repository. The default used to be
# hw-native-sys/pypto with the tools under `rust/`, which is where they started
# -- but the README advertises
#   curl -fsSL .../yijunyu/rspto/main/install.sh | bash
# and with no local checkout that form took the fallback branch below and built
# a DIFFERENT repository than the one it was fetched from. `PYPTO_REPO` and
# `PYPTO_BRANCH` are still honoured so anything that set them keeps working.
REPO_URL="${RSPTO_REPO:-${PYPTO_REPO:-https://github.com/yijunyu/rspto}}"
BRANCH="${RSPTO_BRANCH:-${PYPTO_BRANCH:-main}}"

say() { printf 'install: %s\n' "$*" >&2; }
die() { printf 'install: %s\n' "$*" >&2; exit 1; }

command -v cargo >/dev/null 2>&1 || die \
  "cargo not found. Install Rust from https://rustup.rs and re-run. Stable is
   enough -- these tools need no nightly toolchain."

# Run from a checkout when there is one, so a contributor installs what they
# have rather than what is on a branch somewhere.
if [ -f "$(dirname "$0")/Cargo.toml" ]; then
    WORKSPACE="$(cd "$(dirname "$0")" && pwd)"
    say "building from $WORKSPACE"
    CLEANUP=""
else
    command -v git >/dev/null 2>&1 || die "git not found, and no local checkout to build from"
    TMP="$(mktemp -d)"
    CLEANUP="$TMP"
    say "cloning $REPO_URL ($BRANCH)"
    git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$TMP/src" >/dev/null 2>&1 \
        || die "clone failed: $REPO_URL ($BRANCH)"
    # Two layouts, detected rather than assumed: this repository puts the
    # workspace at the root, and pypto keeps the same crates under `rust/`.
    if [ -f "$TMP/src/Cargo.toml" ]; then
        WORKSPACE="$TMP/src"
    elif [ -f "$TMP/src/rust/Cargo.toml" ]; then
        WORKSPACE="$TMP/src/rust"
    else
        die "no Cargo.toml at the root or under rust/ in $REPO_URL ($BRANCH)"
    fi
fi

say "building with $JOBS job(s)"
( cd "$WORKSPACE" && cargo build --release --locked --jobs "$JOBS" )

mkdir -p "$PREFIX"
installed=0
for bin in rspto ptoas-rs pto-diff pto-to-ascendc tile-search; do
    src="$WORKSPACE/target/release/$bin"
    [ -x "$src" ] || { say "skipping $bin: not built"; continue; }
    install -m 0755 "$src" "$PREFIX/$bin"
    say "installed $PREFIX/$bin"
    installed=$((installed + 1))
done
[ "$installed" -gt 0 ] || die "nothing was installed"

if [ -n "$CLEANUP" ]; then
    rm -rf "$CLEANUP"
fi

case ":$PATH:" in
    *":$PREFIX:"*) ;;
    *) say "note: $PREFIX is not on PATH" ;;
esac

say "done. Try: rspto --help"
say "note: the ds4-rs-ascend serving utility is a separate workspace; build it"
say "      with: cd ds4-rs-ascend && cargo build --release"
