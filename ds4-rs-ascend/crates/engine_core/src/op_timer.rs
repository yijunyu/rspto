//! Per-op cost attribution timer for decode_step.
//!
//! Gated on `DS4_TIME_OPS=1`. When off, all `time!` invocations are
//! near-zero cost (one env-var check on first use cached in a thread-local).
//!
//! Usage:
//!
//! ```text
//! let r = crate::op_timer::time!("moe_routed_step", { k.moe_routed_step(...) });
//! ```
//!
//! At end of decode loop, call `crate::op_timer::report_and_reset()` to
//! print a CSV-ish summary to stderr:
//!
//! ```text
//! OP_TIME_TOTAL,op_name,calls,total_ms,avg_us,share_pct
//! ```
//!
//! The aggregator is global (`Mutex<HashMap<...>>`) because decode_step is
//! single-threaded and we want layer×op aggregation across the whole token.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

thread_local! {
    static ENABLED: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Whether `DS4_TIME_OPS=1` is set, cached per thread.
///
/// Public so a site that already measures its own stages with `Instant` can feed
/// them to the aggregator without nesting `op_time!` blocks around code that
/// would then be timed twice -- which is how `decode_attn_prefix_with` reports.
pub fn enabled() -> bool {
    ENABLED.with(|c| {
        if let Some(v) = c.get() {
            return v;
        }
        let v = std::env::var("DS4_TIME_OPS").ok().as_deref() == Some("1");
        c.set(Some(v));
        v
    })
}

static AGG: Mutex<Option<HashMap<&'static str, (u64, u128)>>> = Mutex::new(None);

/// Worker threads created by the parallel matvec sites, counted so the cost of
/// thread CREATION can be priced against the arithmetic. Measured on 910b, a
/// std::thread spawn+join costs 54.9 us there and it sits on the spawning
/// thread's critical path, so a count is a time.
pub static SPAWNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Called once per spawned worker; a plain relaxed add, and only when timing is on.
#[inline]
pub fn count_spawn(n: u64) {
    if enabled() {
        SPAWNS.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
}

pub fn record(name: &'static str, ns: u128) {
    let mut guard = AGG.lock().unwrap();
    let map = guard.get_or_insert_with(HashMap::new);
    let e = map.entry(name).or_insert((0u64, 0u128));
    e.0 += 1;
    e.1 += ns;
}

/// Print aggregated per-op timings to stderr as CSV rows, then clear.
/// Header row precedes the data. Sorted by total_ns descending.
pub fn report_and_reset() {
    report_and_reset_against(0.0)
}

/// Same report, with the share column taken against the arm's DECODE WALL TIME.
///
/// ROUND 427, and the reason this variant exists: `share_pct` is only as
/// meaningful as its denominator. The original report divides each op by the sum
/// of the INSTRUMENTED ops, so it answers "of the time we measured, how much was
/// this op" -- never "of the token". On a path where few ops are wrapped that
/// ratio approaches 100% for whichever op is wrapped, which reads exactly like
/// "this op is the whole decode" and is not evidence of anything. GLM's path was
/// in precisely that state: every `op_time!` region lives in `decode_step.rs`,
/// which is DS4's path, so a `DS4_TIME_OPS=1` run on GLM reported three CPU
/// `quant_row_*` records and nothing else.
///
/// Pass the decode-only wall seconds (both `ds4_generate` arms have it beside the
/// `DECODE_ONLY_SECONDS=` line) and the share becomes a share of the token, with
/// an `_uninstrumented` row carrying whatever is not accounted for. Pass 0.0 when
/// no wall is known; the header then SAYS the denominator is the instrumented
/// subset, so a reader cannot mistake one for the other.
pub fn report_and_reset_against(decode_secs: f64) {
    if !enabled() {
        return;
    }
    let mut guard = AGG.lock().unwrap();
    let map = guard.take().unwrap_or_default();
    drop(guard);
    let mut rows: Vec<(&'static str, u64, u128)> = map
        .into_iter()
        .map(|(name, (calls, ns))| (name, calls, ns))
        .collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.2));
    let instrumented_ns: u128 = rows.iter().map(|r| r.2).sum();
    // The denominator, and which one it is, travel together in the header.
    let wall_ns = (decode_secs * 1.0e9) as u128;
    let against_decode = wall_ns > instrumented_ns;
    let total_ns = if against_decode { wall_ns } else { instrumented_ns };
    eprintln!(
        "OP_TIME_HEADER,op,calls,total_ms,avg_us,{}",
        if against_decode { "share_pct_of_decode" } else { "share_pct_of_instrumented" }
    );
    for (name, calls, ns) in rows {
        let total_ms = (ns as f64) / 1.0e6;
        let avg_us = if calls > 0 {
            (ns as f64) / (calls as f64) / 1.0e3
        } else {
            0.0
        };
        let share_pct = if total_ns > 0 {
            (ns as f64) / (total_ns as f64) * 100.0
        } else {
            0.0
        };
        eprintln!(
            "OP_TIME_ROW,{},{},{:.3},{:.1},{:.2}",
            name, calls, total_ms, avg_us, share_pct
        );
    }
    let spawns = SPAWNS.swap(0, std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "OP_TIME_SPAWNS,_worker_threads_created,{spawns},{:.3},54.9,0.00",
        (spawns as f64) * 54.9 / 1.0e3
    );
    if against_decode {
        // What the instrumented ops do NOT explain. A large value here is the
        // honest signal that the profile is still mostly blind, and it is the
        // number that stops a 100%-looking share from being believed.
        let gap_ns = total_ns - instrumented_ns;
        let gap_ms = (gap_ns as f64) / 1.0e6;
        eprintln!(
            "OP_TIME_ROW,_uninstrumented,1,{:.3},{:.1},{:.2}",
            gap_ms,
            gap_ms * 1000.0,
            (gap_ns as f64) / (total_ns as f64) * 100.0
        );
    }
    let total_ms = (total_ns as f64) / 1.0e6;
    eprintln!(
        "OP_TIME_TOTAL,_total,1,{:.3},{:.1},100.00",
        total_ms,
        total_ms * 1000.0
    );
}

/// Time `$body`; record under `$name` when enabled. Returns the body's value.
#[macro_export]
macro_rules! op_time {
    ($name:expr, $body:expr) => {{
        if $crate::op_timer::__is_on() {
            let __t = std::time::Instant::now();
            let __r = { $body };
            $crate::op_timer::record($name, __t.elapsed().as_nanos());
            __r
        } else {
            $body
        }
    }};
}

#[doc(hidden)]
pub fn __is_on() -> bool {
    enabled()
}

// Keep an unused Instant import so the macro expansion compiles even when
// the body uses none of std::time directly.
#[doc(hidden)]
pub fn __touch_instant() -> Instant {
    Instant::now()
}
