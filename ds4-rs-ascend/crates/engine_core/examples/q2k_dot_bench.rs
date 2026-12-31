//! Price the Q2_K row dot on ONE core, at a chosen working-set size.
//!
//! WHY THIS EXISTS. Round 514 measured the GLM 5.3 Q2_K MoE bucket at 93.2% of a decode token's
//! CPU and 0.586 GMAC per CPU-second. Round 515 disassembled `glm5_stream::dot_q2k_f32` and named
//! four removable costs weighing roughly 4%, 2%, 1% and unknown. Round 516 then tried to price the
//! first of them with a paired 16-token decode and could not: the same-arm rep-to-rep spread of the
//! MoE CPU bucket is 3.43%, so the between-arm difference (at most 1.85%, and its SIGN flipped with
//! the pooling choice) was inside the noise of repeating one arm. Three of the four named costs are
//! below that floor. The protocol, not the change, was the thing that had to move.
//!
//! WHAT THIS MEASURES AND WHAT IT DELIBERATELY DOES NOT.
//!
//! It calls the SHIPPING `matvec_q2k_raw`, not a copy. That function takes a provably serial path
//! when the pool is one worker wide -- `n_jobs = pool::width().min(d_out.div_ceil(8)).max(1)` and
//! `n_jobs <= 1` runs a plain `for r in 0..d_out`. So `DS4_POOL_THREADS=1` gives the real
//! `dot_q2k_f32` on the calling thread with no pool involved, no new public surface, and no second
//! copy of the kernel to drift out of step with the one that ships.
//!
//! Weights are SYNTHETIC. That is not a convenience: round 516's first paired run took 425.86 s
//! against 71.94 s for the SAME binary warm, a 5.9x page-cache artefact on a 96.5 GB mmap'd
//! checkpoint. A deterministic in-memory buffer removes that confound rather than trying to
//! control for it.
//!
//! WORKING SET IS A PARAMETER, because cache residency is the one thing a microbenchmark can
//! silently change about the question. A decode token reads about 3.12 GB of expert weights, so it
//! STREAMS; a 2 MB benchmark buffer sits in L2 and measures a different machine. Both are reported,
//! and the streaming figure is the one comparable to the decode's 0.586.
//!
//! THE READING IS PER CPU-SECOND, not per wall-second. This box routinely runs at load1 above 20
//! with nine foreign processes at ~99% each; contention inflates wall and leaves on-core CPU nearly
//! unchanged. `cpu_over_wall` is printed so that claim is checked on every run rather than assumed:
//! for one thread it must sit near 1.0, and a value well below says the thread WAITED and the
//! figure is not a pure arithmetic cost.
//!
//! ROUND 519 EXTENSION: AN IQ2_XXS PAIR, BECAUSE THE DECODE NEVER RUNS THE Q2_K DOT.
//!
//! Round 518 found that this checkpoint's `ffn_gate_exps` and `ffn_up_exps` are IQ2_XXS, not
//! Q2_K, so `moe_stream`'s `all_q2k` guard fails and its `thread::scope` arm materialises three
//! full f32 planes per expert -- 100.66 MB each, 33.82 GB per token. Meanwhile the crate ALREADY
//! has a fused IQ2_XXS dot (`dot_iq2xxs_f64`, held by its own bit-identity test) dispatched by the
//! public `matvec_quant_rows`. GLM 5.3's MoE simply does not route through it.
//!
//! `--type iq2xxs` prices the two against each other on one core:
//!   arm `dequant`  dequant_blocks(IQ2_XXS, ..) then forward::matvec_f32  -- what the decode does
//!   arm `fused`    matvec_quant_rows(IQ2_XXS, ..)                        -- what exists, unused
//! and asserts they agree BIT-FOR-BIT before reporting any timing, because a faster kernel that
//! answers differently is not a faster kernel.
//!
//! usage: DS4_POOL_THREADS=1 q2k_dot_bench [--type q2k|iq2xxs] [--din N] [--rows N] [--mb N] [--repeats N]
//!   --din      columns per row, must be a multiple of 256 (default 4096, GLM 5.3's hidden size)
//!   --rows     rows per matvec (default 2048, GLM 5.3's expert_feed_forward_length)
//!   --mb       size of the synthetic weight buffer in MiB; the matvec cycles through it, so this
//!              IS the working set (default 2 = L2-resident; pass 512 to stream)
//!   --repeats  repeats of the whole measurement, each reported separately (default 5)

use std::time::Instant;

/// On-core CPU time of THIS thread, in nanoseconds.
///
/// `CLOCK_THREAD_CPUTIME_ID` excludes every interval the thread was off-core -- preempted by
/// another tenant, or stalled in the kernel -- which is exactly why it is the honest clock on a
/// contended box. It is NOT honest when the work happens on a different thread; round 514 measured
/// a 98% undercount that way and round 510's `cpu > wall` check could not see it, because that
/// check only ever catches a thread clock OVERcounting. Here the serial path keeps the work on this
/// thread, and `cpu_over_wall` near 1.0 is the evidence for that rather than the assumption.
fn thread_cpu_ns() -> u128 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: an owned, aligned timespec that clock_gettime only writes through. A failure leaves
    // `ts` zeroed, which reads as a zero delta rather than as a wrong one.
    unsafe {
        libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts);
    }
    ts.tv_sec as u128 * 1_000_000_000 + ts.tv_nsec as u128
}

/// A deterministic Q2_K byte stream.
///
/// The VALUES do not matter for timing -- `dot_q2k_f32` is branch-free over the data and its cost
/// is the same for any block contents -- but determinism does, so that two runs of two binaries are
/// comparing the same work. The f16 scale bytes are kept in the NORMAL exponent range (0x3c00
/// neighbourhood, i.e. around 1.0) rather than random, because round 516 found the conversion's
/// subnormal and inf/nan arms take different paths; feeding exotic scales would measure a mixture
/// no real checkpoint produces.
fn synth_q2k(bytes: &mut [u8]) {
    let mut s: u32 = 0x9e37_79b9;
    let mut i = 0usize;
    while i + 84 <= bytes.len() {
        for k in 0..80 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            bytes[i + k] = (s >> 16) as u8;
        }
        // d and dmin as f16 near 1.0 and near 0.06: exp fields 15 and 11, both normal.
        bytes[i + 80] = 0x00;
        bytes[i + 81] = 0x3c;
        bytes[i + 82] = 0x00;
        bytes[i + 83] = 0x2d;
        i += 84;
    }
}

fn arg(name: &str, dflt: usize) -> usize {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|v| v == name)
        .and_then(|i| a.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(dflt)
}

/// A deterministic IQ2_XXS byte stream (66 bytes per 256 weights: f16 d, then 32 u16).
///
/// The sign and grid-index nibbles are pseudo-random, which is what the format's own decoder sees
/// from a real checkpoint: every one of the 256 grid entries and all 128 sign patterns are
/// reachable, so neither arm gets a branch-predictor or cache advantage a real plane would not
/// give it. The block scale `d` is held near 1.0 for the reason `synth_q2k` gives.
fn synth_iq2xxs(bytes: &mut [u8]) {
    let mut s: u32 = 0x1234_5677;
    let mut i = 0usize;
    while i + 66 <= bytes.len() {
        // ROUND 522: ARBITRARY f16 BLOCK SCALES, because pinning them at 1.0 made the value gate
        // unable to do its job. With d = 1.0 every weight is dl * grid_byte where dl is a multiple
        // of 0.125, every x value is a multiple of 1/8, so all products are dyadic rationals small
        // enough that a 4096-term sum is EXACT in f32 -- an f32 four-accumulator fold and a scalar
        // f64 one then compute the same exact answer and agreement is forced. A checkpoint's scales
        // are arbitrary. The exponent is held in [10, 18] (f16 scales roughly 2^-5 to 2^3) so no
        // block is inf, nan or denormal: the point is non-dyadic mantissas, not edge cases, and
        // `synth_iq2xxs`'s sibling `f16_bits_to_f32` arms are tested exhaustively elsewhere.
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let mant = ((s >> 13) & 0x3ff) as u16;
        let exp = 10 + ((s >> 24) % 9) as u16; // 10..=18
        let half = (exp << 10) | mant;
        bytes[i] = (half & 0xff) as u8;
        bytes[i + 1] = (half >> 8) as u8;
        for k in 0..64 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            bytes[i + 2 + k] = (s >> 16) as u8;
        }
        i += 66;
    }
}

fn arg_str(name: &str, dflt: &str) -> String {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|v| v == name)
        .and_then(|i| a.get(i + 1))
        .cloned()
        .unwrap_or_else(|| dflt.to_string())
}

/// Price `dequant_blocks` + `matvec_f32` against the fused `matvec_quant_rows` for IQ2_XXS.
/// ROUND 520: PER-REPEAT ACCEPTANCE, AND WHY IT IS NOT A FILTER ON THE ANSWER.
///
/// Round 519 reported this pair at 7%-19% run-to-run spread against a 2% bar, and the cause was
/// visible in the instrument's own control: `cpu_over_wall` read 0.38-0.67 against 0.995-1.000 in
/// round 517, so the single thread was off-core between a third and two thirds of the time at
/// load1 30.44. Preemption does not inflate a CPU-TIME denominator -- CLOCK_THREAD_CPUTIME_ID
/// excludes the off-core gap -- but it destroys cache and core affinity, so identical work costs
/// more ON-CORE cycles each time the thread is rescheduled.
///
/// So a repeat is now ACCEPTED only at `cpu_over_wall >= min_cow`, and rejected repeats are
/// counted and printed but excluded from the median and the spread. The reason this is legitimate
/// and not a way to pick a favourable number: the acceptance condition is measured on a DIFFERENT
/// quantity (the ratio of two clocks) from the one being reported (MACs per CPU-second), and the
/// threshold is fixed in round 520's prediction file before the run. Reporting accepted/attempted
/// is part of the result, because a window that needed 24 attempts for 6 repeats is not the same
/// evidence as one that needed 6.
/// One matvec by whichever arm is named. Shared by the warm-up, the serial path and each nested
/// worker so the three cannot drift apart.
/// ROUND 524: the dequant arm's THREAD COUNT, which round 522 got wrong by using a convenience
/// wrapper. `dequant_blocks` passes `available_parallelism()` = 20; the decode's fallback passes
/// `thr_per = (cores/8).max(1)` = 2. Round 523 measured dequantisation at 95-99% of the decode's
/// expert wall, and round 522's bench -- running it ten times wider -- found removing it bought
/// nothing. `--deq-threads` makes the width explicit so the two can be compared directly; 0 keeps
/// the wide wrapper.
static DEQ_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn one_call(
    arm: &str,
    ty: engine_core::gguf::GgmlType,
    s: &[u8],
    x: &[f32],
    rows: usize,
    d_in: usize,
) -> Vec<f32> {
    if arm == "fused" {
        engine_core::glm5_stream::matvec_quant_rows(ty, s, x, rows).expect("fused")
    } else {
        let dt = DEQ_THREADS.load(std::sync::atomic::Ordering::Relaxed);
        let plane = if dt > 0 {
            engine_core::glm5_stream::dequant_blocks_n(ty, s, rows * d_in, dt).expect("dequant")
        } else {
            engine_core::glm5_stream::dequant_blocks(ty, s, rows * d_in).expect("dequant")
        };
        if arm == "linear" {
            engine_core::glm5_ref::linear(x, 1, d_in, &plane, rows)
        } else {
            engine_core::forward::matvec_f32(&plane, x, rows)
        }
    }
}

/// ROUND 522: `experts` replicates the decode's NESTING, which a flat pool width cannot see.
///
/// `moe_stream`'s fallback spawns one scoped thread per needed expert (8 for this checkpoint) and
/// each one calls `swiglu_mlp` -> `glm5_ref::linear`, which ignores the caller's thread budget and
/// spawns `min(available_parallelism(), out_dim/64+1)` = 20 of its own, three times per expert.
/// So the matvec phase runs about 160 runnable threads on a 20-core box. The fused route instead
/// draws on a FIXED pool shared by all callers, so eight concurrent experts do not multiply its
/// thread count. Round 521 showed the sign of the comparison depends on thread count, so the
/// comparison has to be made at the shape the decode actually has.
fn bench_iq2xxs(d_in: usize, rows: usize, mb: usize, repeats: usize, min_cow: f64, experts: usize) {
    use engine_core::gguf::GgmlType;
    let ty = GgmlType::IQ2_XXS;
    let row_bytes = (d_in / ty.block_size()) * ty.type_size();
    let matvec_bytes = rows * row_bytes;
    let n_mats = ((mb * 1024 * 1024) / matvec_bytes).max(1);
    let total = n_mats * matvec_bytes;
    let mut w = vec![0u8; total];
    synth_iq2xxs(&mut w);
    let x: Vec<f32> = (0..d_in).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect();
    let calls = (n_mats * 8).max(16);
    let macs_per_call = (rows * d_in) as f64;
    // ROUND 520: FOOTPRINT, NOT INPUT BYTES. Round 519 labelled a 2.06 MiB configuration
    // "cache-resident" for both arms, which is false for arm A: it materialises a d_out x d_in
    // f32 plane per call, so its resident footprint is the input PLUS that plane. Printing both
    // is the fix -- the two arms cannot be put in the same cache regime by sizing the input, so
    // the comparison is made only where both footprints far exceed any cache.
    let plane_mb = (rows * d_in * 4) as f64 / (1024.0 * 1024.0);
    let in_mb = total as f64 / (1024.0 * 1024.0);
    println!(
        "config: type=IQ2_XXS din={d_in} rows={rows} row_bytes={row_bytes} matvec_bytes={matvec_bytes} \
         n_mats={n_mats} input={in_mb:.2}MiB calls_per_repeat={calls} pool_width={} min_cow={min_cow:.2} experts={experts} deq_threads={}",
        engine_core::pool::width(),
        DEQ_THREADS.load(std::sync::atomic::Ordering::Relaxed)
    );
    println!(
        "footprint: arm=dequant input={in_mb:.2}MiB + f32_plane={plane_mb:.2}MiB = {:.2}MiB   \
         arm=fused input={in_mb:.2}MiB + output={:.4}MiB = {:.2}MiB",
        in_mb + plane_mb,
        (rows * 4) as f64 / (1024.0 * 1024.0),
        in_mb + (rows * 4) as f64 / (1024.0 * 1024.0)
    );

    // THE GATE, and it runs before a single timing repeat. If the two arms disagree there is
    // nothing to compare and the tree's own bit-identity test is wrong about something.
    let s0 = &w[0..matvec_bytes];
    let a_ref = {
        let plane = engine_core::glm5_stream::dequant_blocks(ty, s0, rows * d_in).expect("dequant");
        engine_core::forward::matvec_f32(&plane, &x, rows)
    };
    let b_ref = engine_core::glm5_stream::matvec_quant_rows(ty, s0, &x, rows).expect("fused");
    let diff = a_ref
        .iter()
        .zip(&b_ref)
        .filter(|(p, q)| p.to_bits() != q.to_bits())
        .count();
    println!("GATE bit_identical_rows={}/{rows} differing={diff}", rows - diff);
    if diff != 0 {
        let first = a_ref
            .iter()
            .zip(&b_ref)
            .position(|(p, q)| p.to_bits() != q.to_bits())
            .unwrap();
        println!(
            "GATE FAILED at row {first}: dequant {:#010x} ({}), fused {:#010x} ({}) -- NOT TIMING",
            a_ref[first].to_bits(),
            a_ref[first],
            b_ref[first].to_bits(),
            b_ref[first]
        );
        return;
    }

    // ROUND 521: THE DECODE'S OWN ARM, WHICH THIS CAMPAIGN HAD NEVER MEASURED.
    //
    // `moe_stream`'s executed fallback calls `swiglu_mlp` -> `glm5_ref::linear` -> `linear_band`
    // -> `glm5_ref::dot_f32`, which folds in f32 through four `vfmaq_f32` accumulators.
    // `forward::matvec_f32`'s default reduction is scalar f64. Rounds 519 and 520 priced the f64
    // one as "what the decode does"; it is not. Arm "linear" is the real path, arm "dequant" is
    // kept as the straw so the correction is visible in one run rather than across two rounds.
    //
    // THE VALUE GATE, before any timing: arms "linear" and "fused" cannot be bit-identical,
    // because one folds f32 and the other accumulates f64. Measuring HOW FAR apart they are is
    // what decides whether routing the decode to the fused path is admissible at all -- the
    // contract on `swiglu_mlp_q2k` is that decoded token values must not move.
    {
        let plane = engine_core::glm5_stream::dequant_blocks(ty, s0, rows * d_in).expect("dequant");
        let a_lin = engine_core::glm5_ref::linear(&x, 1, d_in, &plane, rows);
        let ident = a_lin
            .iter()
            .zip(&b_ref)
            .filter(|(p, q)| p.to_bits() == q.to_bits())
            .count();
        let maxrel = a_lin
            .iter()
            .zip(&b_ref)
            .map(|(p, q)| {
                let d = (*p - *q).abs();
                let s = p.abs().max(q.abs());
                if s > 0.0 {
                    d / s
                } else {
                    0.0
                }
            })
            .fold(0.0f32, f32::max);
        // ROUND 522: a max RELATIVE difference is dominated by whichever row cancels hardest,
        // where the true dot is near zero and any reduction order looks catastrophic. To tell
        // "reduction order plus cancellation" from "one kernel is wrong", report the worst row's
        // CONDITION NUMBER -- sum|w_i x_i| / |result|, the standard amplification factor for a
        // dot product -- alongside the difference, plus the distribution of relative differences
        // and the error measured against the row NORM rather than against the row's own value.
        let mut worst = 0usize;
        let mut maxabs = 0.0f32;
        let mut rels: Vec<f32> = Vec::with_capacity(rows);
        for (i, (p, q)) in a_lin.iter().zip(&b_ref).enumerate() {
            let d = (*p - *q).abs();
            if d > maxabs {
                maxabs = d;
                worst = i;
            }
            let s = p.abs().max(q.abs());
            rels.push(if s > 0.0 { d / s } else { 0.0 });
        }
        rels.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let plane_row = &plane[worst * d_in..(worst + 1) * d_in];
        let absum: f64 = plane_row.iter().zip(&x).map(|(w, v)| (*w as f64 * *v as f64).abs()).sum();
        let cond = absum / (b_ref[worst].abs() as f64).max(f64::MIN_POSITIVE);
        let l2: f64 = b_ref.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
        println!(
            "VALUE GATE linear_vs_fused: bit_identical={ident}/{rows} max_rel_diff={maxrel:.3e} \
             median_rel_diff={:.3e} p99_rel_diff={:.3e} max_abs_diff={maxabs:.3e} \
             worst_row={worst} worst_row_value={:.6e} worst_row_condition={cond:.3e} \
             max_abs_over_output_l2={:.3e} \
             (linear folds f32 via vfmaq_f32 x4; fused accumulates scalar f64)",
            rels[rows / 2],
            rels[(rows * 99) / 100],
            b_ref[worst],
            maxabs as f64 / l2
        );
    }

    let mut sink = 0.0f64;
    for arm in ["linear", "dequant", "fused"] {
        // One untimed pass per arm, for the reason the q2k path gives: first touch belongs
        // outside every reported figure.
        for c in 0..n_mats {
            let s = &w[c * matvec_bytes..(c + 1) * matvec_bytes];
            sink += one_call(arm, ty, s, &x, rows, d_in)[0] as f64;
        }
        let mut gmacs: Vec<f64> = Vec::with_capacity(repeats);
        let max_attempts = repeats * 4;
        let mut attempts = 0usize;
        let mut rejected = 0usize;
        while gmacs.len() < repeats && attempts < max_attempts {
            let rep = attempts;
            attempts += 1;
            let t0 = Instant::now();
            let c0 = thread_cpu_ns();
            if experts <= 1 {
                for c in 0..calls {
                    let m = c % n_mats;
                    let s = &w[m * matvec_bytes..(m + 1) * matvec_bytes];
                    let o = one_call(arm, ty, s, &x, rows, d_in);
                    sink += o[m % rows] as f64;
                }
            } else {
                // The decode's shape: `experts` concurrent workers, each doing its own share of
                // the calls on its own slice of the weights, exactly as each expert thread works
                // on its own three planes.
                let per = calls.div_ceil(experts);
                let partials: Vec<f64> = std::thread::scope(|sc| {
                    let hs: Vec<_> = (0..experts)
                        .map(|e| {
                            let w = &w;
                            let x = &x;
                            sc.spawn(move || {
                                let mut acc = 0.0f64;
                                for k in 0..per {
                                    let c = e * per + k;
                                    if c >= calls {
                                        break;
                                    }
                                    let m = c % n_mats;
                                    let s = &w[m * matvec_bytes..(m + 1) * matvec_bytes];
                                    let o = one_call(arm, ty, s, x, rows, d_in);
                                    acc += o[m % rows] as f64;
                                }
                                acc
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().expect("expert thread")).collect()
                });
                sink += partials.iter().sum::<f64>();
            }
            let cpu = thread_cpu_ns().saturating_sub(c0);
            let wall = t0.elapsed().as_nanos();
            let macs = macs_per_call * calls as f64;
            let cow = cpu as f64 / wall as f64;
            // The acceptance test, on a quantity independent of the figure being reported.
            let accepted = cow >= min_cow;
            if accepted {
                gmacs.push(macs / cpu as f64);
            } else {
                rejected += 1;
            }
            println!(
                "{arm} attempt {rep}: macs={:.3}G cpu={:.1}ms wall={:.1}ms cpu_over_wall={cow:.4} \
                 GMAC_per_CPU_s={:.4} GMAC_per_WALL_s={:.4} {}",
                macs / 1e9,
                cpu as f64 / 1e6,
                wall as f64 / 1e6,
                macs / cpu as f64,
                macs / wall as f64,
                if accepted { "ACCEPTED" } else { "REJECTED (preempted)" }
            );
        }
        if gmacs.is_empty() {
            println!(
                "SUMMARY arm={arm} NO ACCEPTED REPEATS in {attempts} attempts at min_cow={min_cow:.2} \
                 -- the host never left the measurement on-core; nothing is reported for this arm"
            );
            continue;
        }
        let lo = gmacs.iter().cloned().fold(f64::MAX, f64::min);
        let hi = gmacs.iter().cloned().fold(f64::MIN, f64::max);
        let mut srt = gmacs.clone();
        srt.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "SUMMARY arm={arm} input={in_mb:.2}MiB accepted={}/{attempts} rejected={rejected} \
             median_GMAC_per_CPU_s={:.4} min={lo:.4} max={hi:.4} spread={:.4}",
            gmacs.len(),
            srt[srt.len() / 2],
            hi / lo - 1.0
        );
    }
    println!("sink={sink:.6e}");
}

fn main() {
    if arg_str("--type", "q2k") == "iq2xxs" {
        // min_cow default 0.95, fixed in round 520's prediction file before the run.
        let min_cow = arg("--min-cow-pct", 95) as f64 / 100.0;
        DEQ_THREADS.store(arg("--deq-threads", 0), std::sync::atomic::Ordering::Relaxed);
        bench_iq2xxs(
            arg("--din", 4096),
            arg("--rows", 2048),
            arg("--mb", 512),
            arg("--repeats", 6),
            min_cow,
            arg("--experts", 1),
        );
        return;
    }
    let d_in = arg("--din", 4096);
    let rows = arg("--rows", 2048);
    let mb = arg("--mb", 2);
    let repeats = arg("--repeats", 5);
    assert!(d_in % 256 == 0, "--din {d_in} is not a multiple of 256");

    let row_bytes = (d_in / 256) * 84;
    let matvec_bytes = rows * row_bytes;
    // The buffer holds a whole number of matvecs so each call reads a contiguous, aligned slice;
    // cycling through them is what makes the working set `mb` rather than one matvec's footprint.
    let n_mats = ((mb * 1024 * 1024) / matvec_bytes).max(1);
    let total = n_mats * matvec_bytes;
    let mut w = vec![0u8; total];
    synth_q2k(&mut w);
    let x: Vec<f32> = (0..d_in).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect();

    // Enough matvecs that one measurement is tens of milliseconds even cache-resident, so the
    // clock's 42 ns resolution is six orders of magnitude below the quantity.
    let calls = (n_mats * 8).max(16);
    let macs_per_call = (rows * d_in) as f64;

    println!(
        "config: din={d_in} rows={rows} row_bytes={row_bytes} matvec_bytes={matvec_bytes} \
         n_mats={n_mats} working_set={:.2}MiB calls_per_repeat={calls} pool_width={}",
        total as f64 / (1024.0 * 1024.0),
        engine_core::pool::width()
    );

    // One untimed pass: fault the buffer in and let the first-touch cost land outside every
    // reported figure. Without it repeat 1 prices page faults and repeats 2..n do not, which is the
    // shape of round 516's cold-run confound at a smaller scale.
    let mut sink = 0.0f64;
    for c in 0..n_mats {
        let s = &w[c * matvec_bytes..(c + 1) * matvec_bytes];
        sink += engine_core::glm5_stream::matvec_q2k_raw(s, &x, rows)[0] as f64;
    }

    let mut gmacs = Vec::with_capacity(repeats);
    for rep in 0..repeats {
        let t0 = Instant::now();
        let c0 = thread_cpu_ns();
        for c in 0..calls {
            let m = c % n_mats;
            let s = &w[m * matvec_bytes..(m + 1) * matvec_bytes];
            let out = engine_core::glm5_stream::matvec_q2k_raw(s, &x, rows);
            // Consume the result so the whole call cannot be eliminated as dead.
            sink += out[m % rows] as f64;
        }
        let cpu = thread_cpu_ns().saturating_sub(c0);
        let wall = t0.elapsed().as_nanos();
        let macs = macs_per_call * calls as f64;
        let gmac_per_cpu_s = macs / (cpu as f64);
        gmacs.push(gmac_per_cpu_s);
        println!(
            "rep {rep}: macs={:.3}G cpu={:.1}ms wall={:.1}ms cpu_over_wall={:.4} \
             GMAC_per_CPU_s={:.4} GMAC_per_wall_s={:.4}",
            macs / 1e9,
            cpu as f64 / 1e6,
            wall as f64 / 1e6,
            cpu as f64 / wall as f64,
            gmac_per_cpu_s,
            macs / (wall as f64)
        );
    }
    let lo = gmacs.iter().cloned().fold(f64::MAX, f64::min);
    let hi = gmacs.iter().cloned().fold(f64::MIN, f64::max);
    let mut sorted = gmacs.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "SUMMARY working_set={:.2}MiB median_GMAC_per_CPU_s={:.4} min={lo:.4} max={hi:.4} \
         spread={:.4} (decode reference 0.586)",
        total as f64 / (1024.0 * 1024.0),
        sorted[sorted.len() / 2],
        hi / lo - 1.0
    );
    // Printed so no optimiser can argue the accumulated results are unused.
    println!("sink={sink:.6e}");
}
