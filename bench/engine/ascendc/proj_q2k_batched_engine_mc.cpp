/*
 * Expert-BATCHED native Q2_K projections for GLM-5.3-Flash (round 355).
 *
 * The per-expert kernels (proj_q2k_engine_1x*_mc) cost one launch + one stream sync per
 * projection per expert: 8 experts x 3 projections x 42 layers = 1008 launches per token, and
 * at ~27 ms each the arm measured 0.036 tok/s against 0.941 on the CPU two-wave path. Here one
 * launch carries a WHOLE projection for every selected expert: the host uploads an array of
 * device pointers (`ptrs`) and the kernel loops the experts inside the launch.
 *
 *   proj_q2k_gu_engine_1x2048_k4096_mc : gate+up, y[e*OUT+r] = gate, y[(n+e)*OUT+r] = up
 *   proj_q2k_dn_engine_1x4096_k2048_mc : down,   y[e*OUT+r]
 *
 * Block layout (the repo's `dot_q2k_f32`, which the CPU arm uses as ground truth):
 *   84 bytes = scales[0..16] | qs[16..80] | d(f16)@80 | dmin(f16)@82
 * A 256-element block is 16 sub-blocks of 16 elements. qs[32*g .. 32*g+32] (g in {0,1})
 * carries, for plane p, the elements of sub-blocks 2p and 2p+1 (g=0, x[32p..32p+32]) and
 * 8+2p, 9+2p (g=1, x[128+32p..+32]); so one 32-byte chunk-plane maps to a CONTIGUOUS
 * 32-element x run and a single 32-lane vector chain decodes it.
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t NB = 16;      // 256-element blocks per 4096 row
// ROUND 403: how many super-blocks the ladder and the four code planes process per op.
// 4 divides both entry points' nsb (gu 16, dn 8) and keeps the Level-0 scatter Cast's
// repeatTime (2*GW) well inside its uint8_t, while costing 9.7 KB of extra UB staging.
constexpr int32_t GW = 4;
// ROUND 406: rows of scale bytes staged per DataCopyPad. Two slots, because the gu entry
// point is dual and alternates two GM weight tensors every row.
constexpr int32_t RW = 8;
constexpr int32_t ROWB = NB * 84;
constexpr int32_t HIDDEN = 4096;
constexpr int32_t INTER = 2048;

// No static tables in this translation unit: `ld -r -Ttext=0` places a `.rodata.cst4` at VMA 0,
// which overlapped .text in the merged ELF and broke an unrelated q8 kernel's launch (round 355).
// Every constant below is built at run time from integer operands.

__aicore__ inline float f16_bits_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) & 1u;
    uint32_t e = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s << 31;
        } else {
            int shift = 0;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                ++shift;
            }
            m &= 0x3FFu;
            uint32_t exp = 127u - 15u - (uint32_t)shift + 1u;
            bits = (s << 31) | (exp << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = (s << 31) | 0x7F800000u | (m << 13);
    } else {
        bits = (s << 31) | ((e + 112u) << 23) | (m << 13);
    }
    union {
        uint32_t u;
        float f;
    } cv;
    cv.u = bits;
    return cv.f;
}

class Q2KBatched {
public:
    __aicore__ inline void Init(GM_ADDR ptrs, GM_ADDR x, GM_ADDR y, GM_ADDR meta, int32_t k,
                                int32_t out, bool dual) {
        k_ = k;
        out_ = out;
        dual_ = dual;
        pT.SetGlobalBuffer((__gm__ uint64_t*)ptrs, 32);
        xT.SetGlobalBuffer((__gm__ float*)x, k);
        yT.SetGlobalBuffer((__gm__ float*)y, 32 * out);
        metaT.SetGlobalBuffer((__gm__ uint32_t*)meta, 3);
        pipe.InitBuffer(tb_w, ROWB);
        pipe.InitBuffer(tb_x, k * 4);
        pipe.InitBuffer(tb_y, 256 * GW * 4);  // GW code planes of 256 lanes (round 403)
        pipe.InitBuffer(tb_acc, 256 * 4);
        // 32 floats, not 16: dot_row writes sc[0..16) = (scale & 0xF) and sc[16..32) =
        // (scale >> 4) for all 16 sub-blocks of a super-block. At 64 bytes the second half
        // over-ran 64 bytes into tb_qa -- measured on ops chip 0 (910B2C) 2026-12-05 with
        // sc at UB 0x4d40 and qa at 0x4d80, exactly 64 bytes apart, and the sc[16..32)
        // values appearing verbatim in tb_qa. It returned rc=0, so it corrupted silently;
        // it is the likely source of round 358's 1e34 with random signs.
        pipe.InitBuffer(tb_s, 128);
        pipe.InitBuffer(tb_qa, 64);   // one block's 64 qs bytes, 32-byte aligned
        pipe.InitBuffer(tb_qb, 32);   // second masked u8, 32 lanes
        pipe.InitBuffer(tb_fa, 32 * 4);
        pipe.InitBuffer(tb_fb, 32 * 4);
        pipe.InitBuffer(tb_dl, 64 * 4);  // 4 x 16 lanes of scale
        pipe.InitBuffer(tb_ml, 64 * 4);  // 4 x 16 lanes of min
        pipe.InitBuffer(tb_msk, 128);  // four 32-byte plane masks
        pipe.InitBuffer(tb_ws, 1024);       // ReduceSum workspace (was reusing the 256 B dl vector)
        pipe.InitBuffer(tb_you, out * 4);   // this core's gate rows, staged for one DataCopy
        pipe.InitBuffer(tb_yup, out * 4);
        pipe.InitBuffer(tb_hb, 64);
        // --- the 256-LANE decode's buffers (round 398) ---
        // Eleven more buffers, 5536 B, on top of the 32-lane set above. The 32-lane path is
        // NOT removed: both decodes stay selectable from meta so a paired A/B runs on ONE
        // build, which is the discipline that found the round-396 mask defect.
        //
        // Every size is a whole number of 32-byte blocks, because the vector ops below read
        // and write them at 32-byte-aligned offsets and a misaligned band faults the vector
        // core with 507035 rather than returning wrong values (round 389).
        pipe.InitBuffer(tb_qs, NB * 64);  // the whole row's qs bytes, COMPACTED to [nsb][64]
        pipe.InitBuffer(tb_qh, 64 * GW * 2);   // the int8 -> half -> float -> int32 ladder:
        pipe.InitBuffer(tb_qf, 64 * GW * 4);   // dav-2201 has no float <- int8 cast, so the half
        pipe.InitBuffer(tb_qi, 64 * GW * 4);   // hop is not optional; the int32 hop is what lets
        pipe.InitBuffer(tb_ish, 64 * GW * 4);  // the 2-bit fields come out with ShiftRight/And
        pipe.InitBuffer(tb_ico, 64 * GW * 4);  // instead of a float floor chain.
        pipe.InitBuffer(tb_dl2, 256 * 4);  // DL and ML as 256-lane planes: s == lane/16, so
        pipe.InitBuffer(tb_ml2, 256 * 4);  // each sub-block is a flat run of 16 lanes.
        pipe.InitBuffer(tb_tv, 256 * GW * 4);   // GW super-blocks of products at once (round 405)   // (dl*code - ml)*x, 256 lanes at a time
        // A CONSTANT 3 as a TENSOR, because `Ands` -- the scalar form that would need no
        // buffer -- is declared in basic_api/kernel_operator_vec_binary_scalar_intf.h but is
        // NOT in namespace AscendC on dav-2201 under CANN 9.0.0-alpha.1 (bisheng: "no member
        // named 'Ands' in namespace 'AscendC'; did you mean 'Acos'?"). The tensor-tensor
        // `And` at int32 is available.
        pipe.InitBuffer(tb_c3, 64 * GW * 4);
        // ROUND 404. The scale tile stages 32 bytes per block, not 16: 32 is a whole 32-byte
        // block, so DataCopyPad's sub-block defect (it replicates element 0 across the
        // destination block) cannot apply, and the 16 bytes we want are the block's low half.
        pipe.InitBuffer(tb_sc8, 2 * RW * NB * 32);
        // ROUND 412: bytes 52..84 of every block in the same window, the float view of one
        // row's worth, and the extracted scale vector at the level-0 Cast's stride of 8.
        pipe.InitBuffer(tb_sd8, 2 * RW * NB * 32);
        pipe.InitBuffer(tb_sdf, 16 * NB * 4);
        pipe.InitBuffer(tb_dv, 8 * NB * 4);
        // ROUND 414: tb_cell lost its InitBuffer in round 408 when the per-row ReduceSum was
        // retired, while its member DECLARATION survived -- Get<float>() then returns an
        // unbacked pointer and the first write faults rc 507015 from every stage. Round 411
        // lost eight device builds to exactly that.
        pipe.InitBuffer(tb_cell, 32);
        // The junk-lane mask: 32 int16 lanes per 16-float block, 0xFFFF only on the four that
        // cover floats 14 and 15. Built once per core.
        pipe.InitBuffer(tb_mk, 32 * NB * 2);  // 2 slots x RW rows of scale blocks (round 406)
        pipe.InitBuffer(tb_sch, 16 * GW * 2);
        pipe.InitBuffer(tb_scf, 16 * GW * 4);
        pipe.InitBuffer(tb_sci, 16 * GW * 4);
        pipe.InitBuffer(tb_loi, 16 * GW * 4);
        pipe.InitBuffer(tb_hii, 16 * GW * 4);
        // ROUND 408: three tiles become ROW-WIDE and each carries TWO regions of 16*nsb lanes,
        // indexed by (super-block b, sub-block s) as lane 16*b + s:
        //   tb_lo  = [ LO   | HI   ]  the decoded scale nibbles, HI at lane 16*nsb
        //   tb_a16 = [ A    | B    ]  the group sums of code*x and of x alone, B at lane 16*nsb
        //   tb_t16 = [ LO*A | HI*B ]  the products, formed for the WHOLE row in ONE Mul
        // The region boundary is 16*nsb floats, 1 KB at gu's nsb = 16 and 512 B at dn's 8, both
        // whole numbers of 32-byte blocks -- the alignment invariant whose breach faults the
        // vector core with 507035 (round 389). tb_hi, tb_b16, tb_acc16 and tb_cell are RETIRED:
        // HI and B are the high regions above, and the row no longer has a vector accumulator
        // to clear or a vector cell to fold into, because its tail is scalar.
        pipe.InitBuffer(tb_lo, 32 * NB * 4);
        pipe.InitBuffer(tb_c15, 16 * GW * 4);
        pipe.InitBuffer(tb_a16, 32 * NB * 4);
        pipe.InitBuffer(tb_t16, 32 * NB * 4);
        // P[0..nsb) and Q[0..nsb): one per super-block per side, what the scalar tail reads.
        pipe.InitBuffer(tb_u16, 2 * NB * 4);
    }

    __aicore__ inline void Process() {
        const int32_t nf = (int32_t)metaT.GetValue(0);
        const bool vec = (nf & 0x20000000) != 0;
        // WIDE (bit 28): with vec, select the 256-LANE decode (round 398) instead of the
        // 32-lane one. Both stay in the binary on purpose: the paired A/B then runs on ONE
        // build, which is what makes the comparison a measurement rather than two builds'
        // difference -- the discipline that found the round-396 mask defect.
        const bool wide = (nf & 0x10000000) != 0;
        // The mask must clear EVERY flag bit meta[0] carries, not just the two the first
        // version defined. Round 393 added the PROBE bit 0x08000000 and left this mask at
        // 0x1FFFFFFF, which KEEPS it: with the probe bit set, n came back as n | 0x08000000
        // = 134217736 instead of 8. That single stale mask is the root cause of all three
        // faults rounds 389-395 chased, and round 396 found it only after the device refuted
        // both remaining hypotheses:
        //   * pT.GetValue(n + e) read element 134217736 of a 32-element GlobalTensor, so the
        //     up-plane pointer was garbage and dot_row's GM DataCopy raised MTE DDR out of
        //     range -- "F3", and gu-only because dn never takes the n + e path.
        //   * the expert loop ran to 134 million, so at e >= 32 the epilogue's
        //     yT[e * out_ + r0] left the 32 * out_ extent -- "F2", both entry points.
        //   * at limit=0 the epilogue is guarded out, so the loop instead ran pT.GetValue(e)
        //     past pT's 32-element extent, a scalar GM read that reports as the
        //     D-cache-to-UB bus error -- "F1", both entry points.
        // TRACE mode clears the probe bit, which is why the trace arm has always been exact
        // to 4.8e-09 while the rows arm has never completed.
        int32_t n = nf & 0x07FFFFFF;
        // The plane masks must exist before ANY decode path runs: rows-mode and trace-mode use
        // them, and leaving the fill below them read uninitialised UB (rc=507035 at R=1).
        auto msk = tb_msk.Get<uint8_t>();
        for (int32_t p = 0; p < 4; ++p) {
            for (int32_t i = 0; i < 32; ++i) {
                msk.SetValue(p * 32 + i, (uint8_t)(3u << (2 * p)));
            }
        }
        // The 2-bit mask as an int32 TENSOR, once per launch: `Ands` is not in namespace
        // AscendC on this toolkit, so the 256-lane decode's And needs a tensor operand.
        Duplicate(tb_c3.Get<int32_t>(), (int32_t)3, 64 * GW);
            // 0x0F masks a scale nibble. It also UNDOES the sign extension the int8 ladder
            // introduces: the scale byte is UNSIGNED, so a byte u >= 128 arrives as
            // v = u - 256 and an ARITHMETIC v >> 4 gives (u >> 4) - 16. Masking with 0x0F
            // recovers u >> 4 exactly, because u >> 4 <= 15. The low nibble needs no fix:
            // two's complement leaves the low four bits alone.
            Duplicate(tb_c15.Get<int32_t>(), (int32_t)15, 16 * GW);
        PipeBarrier<PIPE_ALL>();
        // TRACE mode (meta bit 31): write the DECODED value of sub-block 0 of row 0 into y[0..16]
        // so the host can compare against its own decode of the same 84 bytes. Nothing else runs.
        if ((nf & 0x40000000) != 0) {
            const int32_t cid0 = (int32_t)GetBlockIdx();
            const int32_t trace_row = (int32_t)metaT.GetValue(1);
            // ROUND 412: stage_ is normally taken from meta[2] AFTER this branch returns, so a
            // trace run has ALWAYS had stage_ = 4 -- which is why the trace arm has always been
            // exact, and why the extraction probes below printed the scalar path's own scales
            // and looked four-for-four correct. The stage-17 candidate reads a lane that cannot
            // hold dmin by construction; it agreeing with dmin is what exposed the inert probe.
            // The driver keeps the PROBE bit in trace mode only for stages >= 14.
            if ((nf & 0x08000000) != 0) {
                stage_ = (int32_t)metaT.GetValue(2) >> 12;
            }
            // ROUND 422: the omit-one sentinel (row += stage*1e6) exists so a TIMING arm proves
            // it entered the gate it prices. In TRACE mode it is not merely unnecessary -- the
            // trace oracle grades y[19], so the stamp lands inside the graded value and made all
            // three round-422 candidates read rowdot_rel ~1e6 regardless of whether their
            // arithmetic was right. Suppress it here so candidate correctness can be graded.
            trace_ = true;
            if (cid0 == 0) {
                auto w = tb_w.Get<uint8_t>();
                GlobalTensor<uint8_t> tr;
                __gm__ uint8_t* base = (__gm__ uint8_t*)(uintptr_t)pT.GetValue(0);
                tr.SetGlobalBuffer(base, out_ * (k_ / 256) * 84);
                // Named-tensor indexing is the form that actually applies the row offset on this
                // core (a pointer-arithmetic SetGlobalBuffer was ignored).
                DataCopy(w, tr[trace_row * (k_ / 256) * 84], 96);
                PipeBarrier<PIPE_ALL>();
                auto xvv = tb_x.Get<float>();
                DataCopy(xvv, xT, k_);
                PipeBarrier<PIPE_ALL>();
                PipeBarrier<PIPE_ALL>();
                const uint8_t scb = w.GetValue(0);
                const float d = f16_bits_to_f32((uint16_t)w.GetValue(80) | ((uint16_t)w.GetValue(81) << 8));
                const float dmin = f16_bits_to_f32((uint16_t)w.GetValue(82) | ((uint16_t)w.GetValue(83) << 8));
                const float dl = d * (float)(int32_t)(scb & 0x0F);
                const float ml = dmin * (float)(int32_t)(scb >> 4);
                for (int32_t i = 0; i < 16; ++i) {
                    const uint8_t q = (uint8_t)(w.GetValue(16 + i) & 0x03);
                    yT.SetValue(i, dl * (float)(int32_t)q - ml);
                }
                yT.SetValue(16, d);
                yT.SetValue(17, dmin);
                yT.SetValue(18, (float)(int32_t)scb);
                // Full-row dot through the same scalar path the batched launch uses.
                auto scv = tb_s.Get<float>();
                auto yyv = tb_y.Get<float>();
                auto accv = tb_acc.Get<float>();
                auto qav = tb_qa.Get<uint8_t>();
                auto qbv = tb_qb.Get<uint8_t>();
                auto fav = tb_fa.Get<float>();
                auto fbv = tb_fb.Get<float>();
                auto dlv2 = tb_dl.Get<float>();
                auto mlv2 = tb_ml.Get<float>();
                auto mskv = tb_msk.Get<uint8_t>();
                auto hbv = tb_hb.Get<half>();
                yT.SetValue(19, vec
                    ? (wide ? dot_row_wide(tr, xvv, trace_row, 0)
                            : dot_row(tr, w, xvv, yyv, accv, scv, qav, qbv, fav, fbv, dlv2, mlv2, mskv, hbv, trace_row))
                    : dot_row_scalar(tr, w, xvv, scv, trace_row));
                yT.SetValue(20, (float)(int32_t)trace_row);
                // ROUND 412: dot_row_wide ran above, so if a stage-14..17 extraction probe was
                // selected it has filled tr_d_ / tr_dmin_. Overwrite slots 16 and 17, which the
                // host grades against the fixture's own f16 decode -- that print IS the verdict.
                if ((stage_ >= 14 && stage_ <= 19) || stage_ == 36) {
                    yT.SetValue(16, tr_d_);
                    yT.SetValue(17, tr_dmin_);
                }
            }
            return;
        }
        auto xv = tb_x.Get<float>();
        DataCopy(xv, xT, k_);
        PipeBarrier<PIPE_ALL>();

        const int32_t cores = (int32_t)metaT.GetValue(1);  // the launched grid, not the physical core count
        // Probe only (bit27): stop each core at `limit` rows, meta[2].
        const int32_t m2 = (nf & 0x08000000) != 0 ? (int32_t)metaT.GetValue(2) : 0x7FFFFFFF;
        const int32_t limit = (nf & 0x08000000) != 0 ? (m2 & 0xFFF) : 0x7FFFFFFF;
        if ((nf & 0x08000000) != 0) {
            stage_ = m2 >> 12;
        }
        trace_ = false;
        const int32_t cid = (int32_t)GetBlockIdx();
        if (cid >= cores) {
            return;
        }
        // BALANCED partition (round 397). The previous form gave every core out_/cores rows
        // and let the LAST core absorb the whole remainder, so at out_=2048 over 48 cores 47
        // cores took 42 rows and one took 74. Round 397 measured that this kernel's time is
        // (rows on the critical path) x (a constant per row) to within 2% across six core
        // counts, so the tail core WAS 43% of the launch. Spreading the remainder one row at a
        // time gives every core out_/cores or one more.
        const int32_t base = out_ / cores;
        const int32_t rem = out_ % cores;
        const int32_t r0 = cid * base + (cid < rem ? cid : rem);
        const int32_t r1 = r0 + base + (cid < rem ? 1 : 0);

        auto w = tb_w.Get<uint8_t>();
        auto yy = tb_y.Get<float>();
        auto acc = tb_acc.Get<float>();
        auto sc = tb_s.Get<float>();
        auto qa = tb_qa.Get<uint8_t>();
        auto qb = tb_qb.Get<uint8_t>();
        auto fa = tb_fa.Get<float>();
        auto fb = tb_fb.Get<float>();
        auto dlv = tb_dl.Get<float>();
        auto mlv = tb_ml.Get<float>();
        auto hb = tb_hb.Get<half>();

        for (int32_t e = 0; e < n; ++e) {
            // The twelve probe stops 5..16 that bisected this loop in rounds 394-396 are
            // RETIRED here: the fault they were built to find was one stale mask (round 396),
            // and a per-row branch is exactly what a timing arm would otherwise measure. They
            // are recoverable verbatim from commits 316b24868, e4bb74517 and 5f993c537 if the
            // loop ever needs bisecting again. The stage_ 0..4 gates inside dot_row STAY --
            // they gate the vector chain, are scored against the oracle, and are the
            // instrument a correctness question would use.
            __gm__ uint8_t* gp = (__gm__ uint8_t*)(uintptr_t)pT.GetValue(e);
            GlobalTensor<uint8_t> gT;
            gT.SetGlobalBuffer(gp, out_ * (k_ / 256) * 84);
            __gm__ uint8_t* upGM = dual_ ? (__gm__ uint8_t*)(uintptr_t)pT.GetValue(n + e) : gp;
            GlobalTensor<uint8_t> uT;
            uT.SetGlobalBuffer(upGM, out_ * (k_ / 256) * 84);

            // Results are staged in UB and copied out: scalar GlobalTensor::SetValue stores are
            // not DCCI-maintained in this build (cce-aicore-dcci-insert-for-scalar=false), which
            // left holes in the output (a row that computed 1.069 came back as 0.0).
            auto you = tb_you.Get<float>();
            auto yup = tb_yup.Get<float>();
            int32_t idx = 0;
            for (int32_t r = r0; r < r1 && r < limit; ++r) {
                you.SetValue(idx, vec
                    ? (wide ? dot_row_wide(gT, xv, r, 0)
                            : dot_row(gT, w, xv, yy, acc, sc, qa, qb, fa, fb, dlv, mlv, msk, hb, r))
                    : dot_row_scalar(gT, w, xv, sc, r));
                if (dual_) {
                    yup.SetValue(idx, vec
                        ? (wide ? dot_row_wide(uT, xv, r, 1)
                                : dot_row(uT, w, xv, yy, acc, sc, qa, qb, fa, fb, dlv, mlv, msk, hb, r))
                        : dot_row_scalar(uT, w, xv, sc, r));
                }
                ++idx;
            }
            PipeBarrier<PIPE_ALL>();
            // A probe arm with limit=0 computes no row, and a zero-length DataCopyPad is not a
            // no-op on this part: blockLen 0 is outside the API's contract. Guarding it is
            // correct regardless, and round 393 measured that it is NOT the 507015: limit=0
            // still faults with the guard in place, at both vec=0 and vec=1.
            if (idx > 0) {
                // Round 396 measured that round 389's store-band invariant (a DataCopy band
                // must be a whole number of 32-byte blocks) does NOT extend to DataCopyPad:
                // a band rounded up to 32 bytes faulted identically to the exact band, at the
                // bit-identical PC offset, twice on each entry point. The exact band is right.
                AscendC::DataCopyExtParams sp{1, (uint32_t)(idx * 4), 0, 0, 0};
                AscendC::DataCopyPad(yT[e * out_ + r0], you, sp);
                if (dual_) {
                    AscendC::DataCopyPad(yT[(n + e) * out_ + r0], yup, sp);
                }
            }
        }
    }

private:
    // CORRECTNESS-FIRST reference dot (round 358). The 32-lane chain measured 1e34 with random
    // signs (DS4_VERIFY_Q2K), so the batched launch uses this scalar decode until the vector
    // decode passes the same gate.
    __aicore__ inline float dot_row_scalar(GlobalTensor<uint8_t>& wT, LocalTensor<uint8_t>& w,
                                           LocalTensor<float>& xv, LocalTensor<float>& sc,
                                           int32_t r) {
        DataCopy(w, wT[r * (k_ / 256) * 84], (k_ / 256) * 84);
        PipeBarrier<PIPE_ALL>();
        const int32_t nb = k_ / 256;
        float total = (float)(int32_t)0;
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t base = b * 84;
            // Scales are read straight from the row bytes: routing them through a UB scratch
            // buffer and reading it back with GetValue measured mae 0.67 (stale reads).
            const int32_t sc_base = base;
            const float d = f16_bits_to_f32((uint16_t)w.GetValue(base + 80) |
                                            ((uint16_t)w.GetValue(base + 81) << 8));
            const float dmin = f16_bits_to_f32((uint16_t)w.GetValue(base + 82) |
                                               ((uint16_t)w.GetValue(base + 83) << 8));
            for (int32_t p = 0; p < 4; ++p) {
                for (int32_t g = 0; g < 2; ++g) {
                    const int32_t s0 = 2 * p + 8 * g;
                    const uint8_t sb0 = w.GetValue(sc_base + s0);
                    const uint8_t sb1 = w.GetValue(sc_base + s0 + 1);
                    const float dl0 = d * (float)(int32_t)(sb0 & 0x0F);
                    const float ml0 = dmin * (float)(int32_t)(sb0 >> 4);
                    const float dl1 = d * (float)(int32_t)(sb1 & 0x0F);
                    const float ml1 = dmin * (float)(int32_t)(sb1 >> 4);
                    const int32_t xo = 32 * p + 128 * g;
                    for (int32_t i = 0; i < 16; ++i) {
                        const uint8_t q0 = (uint8_t)((w.GetValue(base + 16 + 32 * g + i) >> (2 * p)) & 0x03);
                        total += (dl0 * (float)(int32_t)q0 - ml0) * xv.GetValue(b * 256 + xo + i);
                    }
                    for (int32_t i = 0; i < 16; ++i) {
                        const uint8_t q1 = (uint8_t)((w.GetValue(base + 32 + 32 * g + i) >> (2 * p)) & 0x03);
                        total += (dl1 * (float)(int32_t)q1 - ml1) * xv.GetValue(b * 256 + xo + 16 + i);
                    }
                }
            }
        }
        return total;
    }

    // 256-LANE decode of one row (round 398). The 32-lane `dot_row` below covers the same
    // arithmetic eight chunks at a time; this one covers a whole 256-element super-block per
    // vector instruction, which is the form the PER-EXPERT kernel measured at 15.328 GMAC/s
    // (round 390) against this kernel's 8.5636 (round 397). Both are kept and selected from
    // meta, so the A/B is one build.
    //
    // Why the width is expected to matter: a vector op on dav-2201 processes 64 f32 per
    // repeat, so a 32-lane op uses HALF a repeat and still costs a whole instruction issue.
    // Covering 256 elements takes eight 32-lane instructions (eight issues, eight
    // half-used repeats) against one 256-lane instruction (one issue, four full repeats) --
    // 8x the issues and 2x the repeats for the same elements.
    //
    // THE LANE MAP, which is the whole trick. One super-block = 256 weights = 256 CONTIGUOUS
    // activations, and the (plane, group, element) triple the 32-lane form loops over
    // FLATTENS into a single lane index. With j the byte index inside a group's 32 bytes:
    //
    //     lane = 128*g + 32*p + j        x index = b*256 + lane
    //     byte = qs[32*g + j]            sub-block s = 2*p + 8*g + (j >= 16) = lane / 16
    //
    // which is the SAME mapping `dot_row_scalar` verified elementwise against the f64 oracle
    // -- qs[32g+e] with x at 32p+128g for the first sub-block of a pair, qs[16+32g+e] with x
    // at 32p+128g+16 for the second -- read with e folded into j. So a group's 32 bytes feed
    // FOUR planes covering 128 contiguous activations, the super-block's 64 bytes cover all
    // 256, and both DL and ML become 16 flat runs of 16 lanes because s is exactly lane/16.
    // Do not "simplify" it.
    //
    // Two reads differ from the 32-lane path on purpose:
    //   * there is NO full-row DataCopy into `w`. One strided DataCopyPad per row stages
    //     every qs byte, and the 20 bytes of scales/d/dmin per block are read as scalars
    //     straight from GM -- so the row's 84*nsb bytes cross the bus once, not twice.
    //   * d and dmin are read AS halves rather than assembled from single bytes, which the
    //     32-lane path cannot do because it reads them out of a UB uint8_t tile.
    __aicore__ inline float dot_row_wide(GlobalTensor<uint8_t>& wT, LocalTensor<float>& xv,
                                         int32_t r, int32_t slot) {
        auto qs = tb_qs.Get<int8_t>();
        auto qh = tb_qh.Get<half>();
        auto qf = tb_qf.Get<float>();
        auto qi = tb_qi.Get<int32_t>();
        auto ish = tb_ish.Get<int32_t>();
        auto ico = tb_ico.Get<int32_t>();
        auto cv = tb_y.Get<float>();
        auto dl = tb_dl2.Get<float>();
        auto ml = tb_ml2.Get<float>();
        auto acc = tb_acc.Get<float>();
        auto tv = tb_tv.Get<float>();
        auto c3 = tb_c3.Get<int32_t>();
        // ROUND 404: the factorised form's tiles.
        auto sc8 = tb_sc8.Get<int8_t>();
        auto sch = tb_sch.Get<half>();
        auto scf = tb_scf.Get<float>();
        auto sci = tb_sci.Get<int32_t>();
        auto loi = tb_loi.Get<int32_t>();
        auto hii = tb_hii.Get<int32_t>();
        // ROUND 408: lo and a16 are the row-wide two-region tiles described in Init. There are
        // no separate hi and b16 names any more -- HI is lo[16*nsb] and B is a16[16*nsb]. t16
        // holds the row's 32*nsb products and u16 the 2*nsb per-super-block sums P and Q.
        auto lo = tb_lo.Get<float>();
        auto c15 = tb_c15.Get<int32_t>();
        auto a16 = tb_a16.Get<float>();
        auto t16 = tb_t16.Get<float>();
        auto u16 = tb_u16.Get<float>();
        // ROUND 414: the staged scales, the single-cell reduce, and the junk-lane bit mask.
        auto sdh = tb_sd8.Get<half>();
        auto sdf = tb_sdf.Get<float>();
        auto sdi = tb_sdf.Get<int16_t>();
        auto mki = tb_mk.Get<int16_t>();
        auto cell = tb_cell.Get<float>();
        auto wsr = tb_ws.Get<float>();
        if (!mk_ready_) {
            // 0xFFFF on int16 lanes 28..31 of each 32-lane group -- the four bytes that are
            // floats 14 and 15 after the Cast. Everything else is zeroed BITWISE, which is
            // exactly +0.0 and can never be NaN. Round 413 returned NaN because it zeroed the
            // MULTIPLYING lane instead, and 0 * NaN = NaN.
            for (int32_t b = 0; b < NB; ++b) {
                for (int32_t i = 0; i < 32; ++i) {
                    mki.SetValue(b * 32 + i, i >= 28 ? (int16_t)-1 : (int16_t)0);
                }
            }
            PipeBarrier<PIPE_ALL>();
            mk_ready_ = true;
        }
        const int32_t nsb = k_ / 256;
        // The int8 view of the same GM bytes. Typing the GM side is what makes the index a
        // BYTE index and gives DataCopyPad(LocalTensor<int8_t>, GlobalTensor<int8_t>, ...) an
        // overload; the scalar reads below go through GetPhyAddr and are unaffected by it.
        GlobalTensor<int8_t> w8;
        w8.SetGlobalBuffer((__gm__ int8_t*)wT.GetPhyAddr(), out_ * nsb * 84);
        // ONE strided DMA per ROW stages every qs byte: nsb blocks of 64 bytes, stepping over
        // the 20 bytes of scales/d/dmin between them. It must be a DataCopyPad, not a
        // DataCopy: the GM source of block b is at 84*b + 16, which is not 32-byte aligned
        // (b=0 -> 16, b=1 -> 100, 100 mod 32 = 4), while the DESTINATION is contiguous
        // [nsb][64] -- so every 64-byte chunk the vector ops read starts on a 32-byte
        // boundary, the invariant whose breach faults the vector core with 507035 (round
        // 389/392). blockLen 64 is two whole 32-byte blocks, so the pad's sub-block defect
        // (it replicates element 0 across the destination block) cannot apply.
        AscendC::DataCopyExtParams ext{(uint16_t)nsb, 64, 20, 0, 0};
        AscendC::DataCopyPadExtParams<int8_t> pad{false, 0, 0, 0};
        // PROBE stage 6 (compute-only, round 399): the strided DMA runs ONCE per core and
        // every later row decodes whatever is already staged. The values are wrong by
        // construction and the driver refuses to score stage 5 and 6; what is preserved
        // exactly is the VECTOR work, so this arm's per-row time is the decode alone.
        // ROUND 404: a SECOND strided DMA stages the 16 scale bytes of every block. blockLen is
        // 32, not 16, on purpose: 32 bytes is a whole 32-byte block, so DataCopyPad's sub-block
        // defect (replicating element 0 across the destination block) cannot apply, and the 16
        // bytes we want are the low half of block b at sc8[32*b]. The 16 bytes past them are
        // qs[0..16) of the same block, read again here and simply not used.
        // ROUND 406: the scale DMA is HOISTED out of the row loop. The scales a core needs for
        // a run of rows are ONE uniform stride-84 walk, because the row boundary in GM is also
        // just 84 bytes on -- so RW rows are rw*nsb blocks of blockLen 32 with srcStride 52, the
        // same descriptor shape the per-row copy used, only longer. The window is clamped to the
        // rows that exist: an out-of-extent GM read faults with rc 507035 (round 401).
        //
        // TWO slots, chosen by the caller: the gu entry point is dual and alternates the gate and
        // up tensors every row, so a single-slot cache would miss on every call and stage MORE
        // often than the per-row copy it replaces. dn is not dual and uses slot 0 only.
        const int32_t win = r / RW;
        const int32_t rows_left = out_ - win * RW;
        const int32_t rw = rows_left < RW ? rows_left : RW;
        const int32_t sbase = (slot * RW + (r - win * RW)) * nsb * 32;
        if (stage_ != 6 || !wide_warm_) {
            AscendC::DataCopyPad(qs, w8[(int64_t)r * nsb * 84 + 16], ext, pad);
            if (sc_win_[slot] != win) {
                AscendC::DataCopyExtParams wext{(uint16_t)(rw * nsb), 32, 52, 0, 0};
                AscendC::DataCopyPad(sc8[slot * RW * NB * 32],
                                     w8[(int64_t)win * RW * nsb * 84], wext, pad);
                // ROUND 412: the same window, offset 52 into each block, so the staged 32 bytes
                // are bytes 52..84 and d and dmin are their LAST FOUR -- wholly inside block b,
                // blockLen still 32 so round 399's sub-block defect cannot apply. Reached only
                // from probe stages 14-17; the scored path does not read sd8.
                AscendC::DataCopyPad(tb_sd8.Get<int8_t>()[slot * RW * NB * 32],
                                     w8[(int64_t)win * RW * nsb * 84 + 52], wext, pad);
                sc_win_[slot] = win;
            }
            wide_warm_ = true;
        }
        // ROUND 412, THE INSTRUMENT. Four extraction candidates, one per stage, each writing
        // the scales it extracted into tr_d_ / tr_dmin_. In TRACE mode those land in y[16] and
        // y[17], which the host already grades against the fixture's own f16 decode -- so the
        // harness says "faulted" or "wrong value" per candidate, in ONE build.
        //
        // WHY THIS EXISTS: round 411 spent eight device builds bisecting rc 507015 by rebuild.
        // 507015 came back from an unbacked TBuf, from a mask-1 WholeReduceSum and from the
        // stride-8 replacement alike, so the code carries no information about which construct
        // is illegal. The correct scalar path below is LEFT INTACT: a fault here costs a probe
        // run, not the kernel.
        // ROUND 413 PLACEMENT PROBE (stage 18), kept as a control: a source of all 1.0 makes
        // every 16-lane group sum to 16.0 and the destination is zeroed first, so if
        // dstRepStride is in ELEMENTS at 16 then repeat 0 writes [14] and repeat 1 writes [30].
        // It read 16.0 at both. For this stage the host's `want` column is NOT the reference.
        if (stage_ == 18) {
            PipeBarrier<PIPE_ALL>();
            auto src = tb_sdf.Get<float>();
            Duplicate(src, (float)1, 16 * nsb);
            Duplicate(u16, (float)0, 16 * nsb);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(u16[14], src, 16, nsb, 16, 1, 2);
            WholeReduceSum(u16[15], src, 16, nsb, 16, 1, 2);
            PipeBarrier<PIPE_ALL>();
            tr_d_ = u16.GetValue(14);
            tr_dmin_ = u16.GetValue(30);
        }
        // ROUND 414 MASK PROBE (stage 19). Slot one must be d to all nine digits; slot two is a
        // JUNK lane and must be exactly +0.0. Slot two is built to DISAGREE with the host's dmin
        // column -- round 412 recorded that four-for-four agreement with the reference was the
        // symptom of an inert instrument, so every probe set now carries a construct whose
        // correct behaviour is to disagree.
        if (stage_ == 19) {
            PipeBarrier<PIPE_ALL>();
            Cast(sdf, sdh[sbase / 2], RoundMode::CAST_NONE, 16 * nsb);
            PipeBarrier<PIPE_V>();
            And(sdi, sdi, mki, 32 * nsb);
            PipeBarrier<PIPE_ALL>();
            tr_d_ = sdf.GetValue(14);
            tr_dmin_ = sdf.GetValue(0);
        }
        if (stage_ >= 14 && stage_ <= 17) {
            // MTE -> V. The staging DMA above is the producer and the Cast below the consumer,
            // and nothing between them orders the two pipes. Round 404 already paid for this
            // once: a "GetValue is imprecise" finding that was a missing barrier.
            PipeBarrier<PIPE_ALL>();
            auto sdh = tb_sd8.Get<half>();
            auto sdf = tb_sdf.Get<float>();
            auto dvp = tb_dv.Get<float>();
            if (stage_ == 14) {
                // Level-0 Cast: mask 2 takes halves 14 and 15 of each staged block (d, dmin),
                // repeatTime nsb walks the blocks at srcRepStride 1 block = 16 halves, and
                // dstRepStride 1 block = 8 floats -- the minimum a float destination can step.
                Cast(dvp, sdh[sbase / 2 + 14], RoundMode::CAST_NONE, 2, nsb,
                     AscendC::UnaryRepeatParams(1, 1, 1, 1));
                PipeBarrier<PIPE_ALL>();
                tr_d_ = dvp.GetValue(0);
                tr_dmin_ = dvp.GetValue(1);
            } else {
                // Every remaining candidate starts from the same plain full-width Cast, so s15
                // is the control that says whether the staged BYTES are where we think.
                Cast(sdf, sdh[sbase / 2], RoundMode::CAST_NONE, 16 * nsb);
                PipeBarrier<PIPE_ALL>();
                if (stage_ == 15) {
                    tr_d_ = sdf.GetValue(14);
                    tr_dmin_ = sdf.GetValue(15);
                } else if (stage_ == 16) {
                    // The mask-1 gather round 411 blamed. Expected to fault.
                    WholeReduceSum(dvp, sdf[14], 1, nsb, 1, 1, 2);
                    PipeBarrier<PIPE_ALL>();
                    tr_d_ = dvp.GetValue(0);
                    tr_dmin_ = dvp.GetValue(1);
                } else {
                    // s17: dstRepStride 8 with a LEGAL mask of 16, to test the stride units
                    // alone. Repeat 0 reduces sdf[0..16) and repeat 1 sdf[16..32); if the
                    // stride is in ELEMENTS they land at dvp[0] and dvp[8].
                    WholeReduceSum(dvp, sdf, 16, nsb, 8, 1, 2);
                    PipeBarrier<PIPE_ALL>();
                    tr_d_ = dvp.GetValue(0);
                    tr_dmin_ = dvp.GetValue(8);
                }
            }
        }
        // PROBE stage 5 (DMA-only, round 399): the staging DMA and nothing else. One scalar
        // UB read per block keeps the copy from being eliminated -- without a reader the
        // compiler is free to drop it and the arm would measure an empty loop.
        if (stage_ == 5) {
            PipeBarrier<PIPE_ALL>();
            float probe = (float)(int32_t)0;
            for (int32_t b = 0; b < nsb; ++b) {
                probe += (float)(int32_t)qs.GetValue(b * 64);
            }
            return probe;
        }
        // ROUND 408: there is NO per-row vector accumulator. Every (super-block, sub-block)
        // term has its own lane in the row-wide tiles, so the row is contracted once, after the
        // group loop, by one Mul and one WholeReduceSum followed by a scalar tail.
        //
        // The barrier STAYS and is not an artefact of the Duplicate that used to precede it:
        // it is the MTE -> V sync that makes the qs and scale bytes the DataCopyPads above
        // staged visible to the vector unit.
        PipeBarrier<PIPE_ALL>();
        // B[s] = sum of x over sub-block s, per super-block. It depends on the ACTIVATION and
        // the super-block only -- never on the weight row -- and x is loaded once per launch
        // and shared by every expert, so this runs ONCE per core. repeatTime is capped at 255
        // by the hardware and 16*nsb would be 256 on gu, hence the per-super-block loop.
        if (!bx_ready_) {
            for (int32_t b = 0; b < nsb; ++b) {
                WholeReduceSum(a16[16 * nsb + 16 * b], xv[256 * b], 16, 16, 1, 1, 2);
            }
            PipeBarrier<PIPE_ALL>();
            bx_ready_ = true;
        }
        // ROUND 414: the row base pointer and the dsc/dmsc scalar arrays are GONE with the GM
        // scalar loads they fed. PROBE STAGE 13 IS RETIRED with them -- it fed the scales from
        // constants to price those loads (round 410: 0.2480 ms on gu, 2*nsb scalar accesses at
        // about 1.96 ns each) and there are no loads left to price. Stage 12 still means
        // something and now prices the VECTOR tail.;
        // ROUND 403: the ladder and the four code planes now run over GW super-blocks at once.
        // Round 402 measured a = 9.93 ns per VECTOR OP per AIV against b = 1.84 ns per 256-byte
        // repeat and c = 0.23 ns per PipeBarrier -- an op is 5.4 repeats and 44 barriers -- so
        // 19 ops per super-block at 64 lanes or fewer was paying FULL op cost for a fraction of
        // a repeat's work. Batching carries the same arithmetic in 15 ops per GW super-blocks.
        // Every lane's value and every summation order is untouched (the decode is elementwise
        // up to the code plane), so this is a pure op-count change and the output must be
        // BIT-IDENTICAL to the pre-403 kernel -- which is how the change is verified.
        //
        // GW is bounded by the staging buffers it widens (GW*64 lanes on the ladder, GW*256 on
        // the code plane) and by the Level-0 Cast's repeatTime, a uint8_t: the scatter issues
        // 2*GW repeats.
        for (int32_t bb = 0; bb < nsb; bb += GW) {
            // A ragged tail shrinks the group rather than taking a second code path: every
            // count below is derived from gw. gu's nsb is 16 and dn's is 8, so both entry
            // points today have no tail -- the branch exists so a future k cannot silently
            // read past the staged bytes.
            const int32_t gw = (nsb - bb) < GW ? (nsb - bb) : GW;
            // CUMULATIVE PROBE STAGES 7..10 (round 402), each adding one op group so that a
            // consecutive difference prices that group. They go through the same stage field as
            // 5 and 6 and are equally unscored:
            //   7  the skeleton: the strided DMAs, and (round 408) the row-wide Mul and the
            //      WholeReduceSum of P and Q, which sit AFTER this loop and outside every gate
            //   8  + the int8 -> half -> float -> int32 ladder
            //   9  + the four ShiftRight/And/Cast code planes
            //  10  + the batched scale decode (round 404's gather Cast, ladder and nibble
            //      masks), which is what replaced the 32 Duplicate(16) this line used to name
            //   4  + the arithmetic: the 256*gw Mul, the a16 WholeReduceSum, the d/dmin scalar
            //      reads and the scalar tail
            //  11  everything except the a16 WholeReduceSum
            if (stage_ == 7) {
                continue;
            }
            // The qs bytes -> integer lanes. int8 reads a byte >= 128 as v = u - 256 and NO
            // unsigned fix is needed: ShiftRight on a signed lane is an ARITHMETIC shift, which
            // alters only bits above 2p+1, so (v >> 2p) & 3 is bit-for-bit (u >> 2p) & 3 for
            // p = 0..3. dav-2201 has no float <- int8 cast, so the ladder int8 -> half -> float
            // -> int32 is not optional; the int32 hop is what lets the 2-bit fields come out
            // with ShiftRight/And instead of a float floor chain.
            Cast(qh, qs[bb * 64], RoundMode::CAST_NONE, 64 * gw);
            PipeBarrier<PIPE_V>();
            Cast(qf, qh, RoundMode::CAST_NONE, 64 * gw);
            PipeBarrier<PIPE_V>();
            Cast(qi, qf, RoundMode::CAST_RINT, 64 * gw);
            PipeBarrier<PIPE_V>();
            if (stage_ == 8) {
                continue;
            }
            for (int32_t p = 0; p < 4; ++p) {
                ShiftRight(ish, qi, (int32_t)(2 * p), 64 * gw);
                PipeBarrier<PIPE_V>();
                // COUNT is TWICE the int32 lane count: And's count is a 16-BIT LANE count on
                // dav-2201 at every operand dtype (measured bytes_written = count*2 for
                // uint8_t, int16_t and int32_t on ops chip 0, 2026-12-05). A bitwise AND is
                // lane-width agnostic and the mask's high half is zero, so masking gw*64 int32
                // lanes as gw*128 int16 lanes is EXACT.
                And(ico, ish, c3, 128 * gw);
                PipeBarrier<PIPE_V>();
                // ONE Level-0 Cast scatters plane p for ALL gw super-blocks, replacing the
                // 2*gw separate 32-lane Casts this used to take. It works because the layout is
                // uniform in the unit index u = 2*s + g, with s the super-block inside the
                // group and g the 32-byte half: unit u is read at element 32u (the source is
                // compacted [gw][64]) and written at element 128u (the destination is gw planes
                // of 256 lanes, and within a plane group g sits at lane 128g). With mask = 32
                // elements per repeat both strides are therefore constant:
                //   srcRepStride = 32 elements = 4 blocks   (a block is 32 B = 8 int32/float)
                //   dstRepStride = 128 elements = 16 blocks
                // UnaryRepeatParams takes (dstBlkStride, srcBlkStride, dstRepStride,
                // srcRepStride) in that order with the strides in 32-BYTE BLOCKS -- fixed by
                // the toolkit's own fp16<->fp32 helpers, which pass DEFAULT_REPEAT_STRIDE = 8
                // for one full 256-byte repeat.
                Cast(cv[32 * p], ico, RoundMode::CAST_NONE, (uint64_t)32, (uint8_t)(2 * gw),
                     AscendC::UnaryRepeatParams(1, 1, 16, 4));
                PipeBarrier<PIPE_V>();
            }
            // ROUND 404: the 16 scale bytes of each of the gw blocks, decoded in one batch.
            // Round 403 batched the CODES; this is the same shape applied to the SCALES, and it
            // is what replaces the 32 Duplicate(16) that used to broadcast them into 256-lane
            // planes. The gather Cast reads 16 elements per repeat with both strides one
            // 32-byte block: the source blocks are 32 bytes apart (sc8 is [nsb][32]) and 16
            // halves are exactly 32 bytes.
            if (stage_ == 9) {
                continue;
            }
            Cast(sch, sc8[sbase + bb * 32], RoundMode::CAST_NONE, (uint64_t)16, (uint8_t)gw,
                 AscendC::UnaryRepeatParams(1, 1, 1, 1));
            PipeBarrier<PIPE_V>();
            Cast(scf, sch, RoundMode::CAST_NONE, 16 * gw);
            PipeBarrier<PIPE_V>();
            Cast(sci, scf, RoundMode::CAST_RINT, 16 * gw);
            PipeBarrier<PIPE_V>();
            // lo = u & 0x0F, hi = u >> 4, for the UNSIGNED scale byte u. The ladder sign-extends
            // (u >= 128 arrives as u - 256), which leaves the low nibble alone but makes the
            // arithmetic >> 4 give (u >> 4) - 16 -- so hi is masked with 0x0F to recover it,
            // which is exact because u >> 4 <= 15. And's count is a 16-BIT LANE count at every
            // dtype on dav-2201 (round 392), hence 32*gw for 16*gw int32 lanes.
            And(loi, sci, c15, 32 * gw);
            PipeBarrier<PIPE_V>();
            ShiftRight(hii, sci, (int32_t)4, 16 * gw);
            PipeBarrier<PIPE_V>();
            And(hii, hii, c15, 32 * gw);
            PipeBarrier<PIPE_V>();
            // ROUND 408: the group's 16*gw decoded nibbles go to their ROW-WIDE home, LO at
            // lane 16*bb and HI at lane 16*nsb + 16*bb, so the next group cannot overwrite them
            // and the row's contraction can be done once, at the end, over every lane at once.
            Cast(lo[16 * bb], loi, RoundMode::CAST_NONE, 16 * gw);
            PipeBarrier<PIPE_V>();
            Cast(lo[16 * nsb + 16 * bb], hii, RoundMode::CAST_NONE, 16 * gw);
            PipeBarrier<PIPE_V>();
            if (stage_ == 10) {
                continue;
            }
            // ROUND 405: the products and the group sums for ALL gw super-blocks in TWO ops.
            // The code plane is gw contiguous planes of 256 lanes and the activation slice for
            // the group is equally contiguous, so one Mul covers 256*gw lanes; and because each
            // repeat of WholeReduceSum reduces its OWN 16 masked elements, one call with
            // repeatTime = 16*gw produces exactly the 16*gw group sums four separate calls
            // produced -- the output must be BIT-IDENTICAL to round 404.
            //
            // The repeat count is UNCHANGED either way (16 for the Mul, 16*gw for the
            // reduction), so the whole saving is 3 fixed Mul costs plus 3 fixed reduction
            // costs. The Mul side is known from round 403 (3a), which makes the leftover a
            // direct measurement of the reduction's FIXED cost -- the one number round 404
            // could not separate from its per-repeat cost.
            Mul(tv, cv, xv[bb * 256], 256 * gw);
            PipeBarrier<PIPE_V>();
            // PROBE STAGE 11 (round 404, re-aimed): everything EXCEPT the reduction. The later
            // ops then read a stale a16 and the values are wrong by construction -- the driver
            // refuses to score any stage above 4 -- but the time difference against stage 4
            // prices the batched reduction, which the cost model cannot do.
            // ROUND 421. Round 420 measured this reduce at 0.73923 ms, 26.3% of the kernel --
            // 8.8x the Mul above it over the SAME 4096 lanes per row. The open question is
            // whether its cost is per-LANE or per-REPEAT, which nobody has tested by holding
            // repeats fixed and halving the mask. s31 does exactly that; s30 removes the reduce
            // entirely; s32 prices BlockReduceSum. All three price DESTINATIONS on possibly
            // wrong data, per round 419 -- building the journey first cost round 408 four rounds.
            if (stage_ == 30) {
                // Four-level pairwise tree, 16 -> 1, no reduce op. Masks 2 and 1 are at or past
                // the limit round 411 measured (a mask-1 WholeReduceSum and a mask-2 level-0
                // Cast both FAULT rc 507015), so a fault here is the answer, not a failure.
                Add(tv, tv, tv[8], 8, (uint8_t)(16 * gw),
                    AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2));
                PipeBarrier<PIPE_V>();
                Add(tv, tv, tv[4], 4, (uint8_t)(16 * gw),
                    AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2));
                PipeBarrier<PIPE_V>();
                Add(tv, tv, tv[2], 2, (uint8_t)(16 * gw),
                    AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2));
                PipeBarrier<PIPE_V>();
                Add(a16[16 * bb], tv, tv[1], 1, (uint8_t)(16 * gw),
                    AscendC::BinaryRepeatParams(1, 1, 1, 1, 2, 2));
                PipeBarrier<PIPE_V>();
            } else if (stage_ == 31) {
                // One Add folds lanes 8..15 onto 0..7 inside each 16-float group, then the same
                // reduce runs at mask 8 with repeats UNCHANGED at 16*gw. Every mask stays >= 8.
                Add(tv, tv, tv[8], 8, (uint8_t)(16 * gw),
                    AscendC::BinaryRepeatParams(1, 1, 1, 2, 2, 2));
                PipeBarrier<PIPE_V>();
                WholeReduceSum(a16[16 * bb], tv, 8, 16 * gw, 1, 1, 2);
                PipeBarrier<PIPE_V>();
            } else if (stage_ == 35) {
                // REVERSED order, proved exact by the host index model: PairReduceSum folds
                // adjacent tv elements (1024 -> 512, 16 repeats), then BlockReduceSum folds
                // eight of those (512 -> 64, 8 repeats), so each output covers 16 original
                // elements. 24 repeats against the current shape's 64 -- a 2.7x reduction,
                // against the forward order's 18 and 3.6x. Kept as the hedge: both orders rest
                // on PairReduceSum pairing ADJACENT elements, which stage 36 tests directly.
                PairReduceSum(t16, tv, (uint8_t)(4 * gw), 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(a16[16 * bb], t16, (uint8_t)(2 * gw), 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
            } else if (stage_ == 36) {
                // ORIENTATION PROBE. Both candidates assume PairReduceSum sums ADJACENT
                // elements; if it instead pairs elements 32 apart, both are wrong and no stride
                // fixes them. Three marked lanes make the answer unambiguous: adjacent gives
                // 1+2 = 3, a 32-apart pairing gives 1+100 = 101. tv is corrupted on purpose,
                // so the row dot is meaningless here -- only y[16] is being read.
                tv.SetValue(0, (float)1);
                tv.SetValue(1, (float)2);
                tv.SetValue(32, (float)100);
                PipeBarrier<PIPE_ALL>();
                PairReduceSum(t16, tv, (uint8_t)1, 64, 1, 1, 8);
                PipeBarrier<PIPE_ALL>();
                tr_d_ = t16.GetValue(0);
                tr_dmin_ = t16.GetValue(16);
                WholeReduceSum(a16[16 * bb], tv, 16, 16 * gw, 1, 1, 2);
                PipeBarrier<PIPE_V>();
            } else if (stage_ >= 33 && stage_ <= 34) {
                // ROUND 422. Round 421 proved this reduce is PER-REPEAT, so the lever is outputs
                // per repeat. BlockReduceSum collapses each 32-byte block to one value, so at a
                // full 64-lane mask each repeat emits EIGHT outputs: 16 repeats over tv's 1024
                // floats instead of the 64 the current shape needs. per8 lands in t16 (32*NB =
                // 512 floats, unused inside this loop). Strides and primitives are UNVERIFIED on
                // purpose -- round 411 cost eight builds in one round to assuming an API.
                                // ROUND 424, from the vendor API doc (asc-devkit 9.0.0-beta.2): dstRepStride on
                // these two reduces is counted in units of ONE REPEAT'S REDUCED OUTPUT LENGTH,
                // not elements and not 32-byte blocks -- the doc states the unit is "the length
                // of one repeat after reduction", which for PairReduce is 128 bytes since a
                // repeat's length halves. Both docs' examples pass 1 for "no gap between
                // repeats". So contiguous output
                // is 1 here, whatever the mask. Round 422 had this right; round 423 "fixed" it
                // to 8 from a host model that was given the unit rather than deriving it.
                BlockReduceSum(t16, tv, (uint8_t)(4 * gw), 64, 1, 1, 8);
                PipeBarrier<PIPE_V>();
                if (stage_ == 34) {
                    // 128 per-8 sums -> 64 per-16 sums, 2 repeats at mask 64.
                                        // 1, not 4 (round 422) and not 32 (round 423): one repeat emits 32 floats =
                    // 128 bytes, and that length IS the unit. Round 422's 4 made consecutive
                    // repeats overlap by 28 of 32 outputs, corrupting about half of a16 -- which
                    // is exactly the 5.14e-01 relative error s34 graded.
                    PairReduceSum(a16[16 * bb], t16, (uint8_t)(gw / 2), 64, 1, 1, 8);
                    PipeBarrier<PIPE_V>();
                }
                // ROUND 423 REMOVED the Add fallback that stood here. It was not a stride typo
                // but STRUCTURALLY wrong, and a host-side index model proved it with no device:
                // BinaryRepeatParams blkStride counts 8-element blocks, so the Add computed
                // per8[16*blk + j] + per8[16*blk + 8 + j] -- per-8 sums EIGHT apart -- reading
                // 584 where the truth is 136. Adjacent-element pairing is not expressible with a
                // block stride at any value. s35 is now the REVERSED order instead (below),
                // which the same model proves exact.
            } else if (stage_ == 32) {
                // Prices the primitive and establishes whether it exists here. Each 32-byte
                // block of 8 floats collapses to one, so this alone does NOT compute the right
                // thing -- it is a cost probe, not a candidate.
                BlockReduceSum(a16[16 * bb], tv, (uint8_t)(16 * gw), 8, 1, 1, 2);
                PipeBarrier<PIPE_V>();
            } else if (stage_ != 11) {
                WholeReduceSum(a16[16 * bb], tv, 16, 16 * gw, 1, 1, 2);
                PipeBarrier<PIPE_V>();
            }
            // ROUND 408: nothing of the contraction happens inside the group loop any more.
            // What is left here is the capture of this super-block's d and dmin.
            // ROUND 414: the group loop's per-super-block body is now EMPTY and gone. Round 408
            // moved the contraction out of it, leaving only the capture of this super-block's d
            // and dmin, and this round removed those too -- the scales arrive as staged lanes
            // from the offset-52 window DMA and are consumed as a vector after the loop.
            //
            // The history is worth keeping because it has been re-read three times. Round 404
            // routed d and dmin through a UB scratch, measured mae 0.67 and recorded it as a
            // GetValue hazard. Round 408 corrected that: the same GetValue on a tile the vector
            // unit had just written, after one PipeBarrier<PIPE_ALL>, was exact to mae
            // 7.363038e-07. Round 412 met it a third time -- a plain Cast over freshly staged UB
            // returned -883.0 until a PipeBarrier<PIPE_ALL> was put between the DMA and the Cast.
            // A wrong VALUE out of a just-written region is a pipe-ordering question before it is
            // anything else.
        }
        // ROUND 408: THE ROW'S WHOLE CONTRACTION, in two vector ops and a scalar tail.
        //
        //   row = sum_b [ d_b * sum_s lo[b,s]*A[b,s]  -  dmin_b * sum_s hi[b,s]*B[b,s] ]
        //
        // Rounds 403-407 batched this chain over GW = 4 super-blocks and bottomed out at 3.0
        // vector ops per super-block visit, because the accumulation was organised per GROUP:
        // every partial result had to be folded into a 64-lane accumulator before the next
        // group overwrote lo, hi and a16. Making those three tiles ROW-WIDE removes that
        // constraint, and then [LO | HI] and [A | B] are each 32*nsb contiguous lanes, so the
        // elementwise product is ONE op for the whole row.
        //
        // The per-16 group sums come from the WholeReduceSum shape rounds 404 and 405 validated
        // against the f64 oracle: mask 16, dstRepStride in ELEMENTS, srcRepStride in 32-byte
        // blocks, so repeat i reduces t16[16i .. 16i+16) into u16[i]. repeatTime is 2*nsb -- 32
        // at gu, 16 at dn -- well inside the hardware cap of 255. Hence u16[b] = P[b] and
        // u16[nsb + b] = Q[b].
        //
        // d and dmin are then applied in SCALAR, where they already lived: factoring them out
        // of the inner sum is exact, and costs two UB loads and one fused multiply-add per
        // super-block against the two 16-lane Muls, the 64-lane Sub, the 64-lane Add and the
        // per-row 64-lane fold it replaces. Broadcasting them back into 32*nsb lanes with Brcb
        // and keeping the tail vector is the alternative, and is NOT taken: it needs either a
        // fourth strided DataCopyPad, which round 406's c_blk = 0.01799 ms per block per row
        // visit prices at 16*c_blk + c_call/RW = 0.310 ms -- above the 0.256 ms the removed ops
        // are worth -- or 32 scalar UB stores per row, which is the same scalar traffic this
        // tail pays without removing the two extra vector ops.
        //
        // ROUND 409 BUILT THE VECTOR TAIL AND MEASURED IT LOSING. Brcb is not involved: u16
        // holds ONE lane per super-block per half, so the tail is a 2*nsb-lane dot product and
        // needs no broadcast -- 2*nsb SetValue to lay out [d | -dmin], one Mul, one ReduceSum,
        // one GetValue, against the 2*nsb GetValue and 2*nsb scalar multiply-adds below.
        // Measured at hash 29526d5271f33e91 + that change, ops chip 12:
        //
        //   gu  tail 0.2458 -> 0.2238 ms (-8.9%)   total 2.8244960 -> 2.8247119 (unchanged)
        //   dn  tail 0.1346 -> 0.1491 ms (+10.8%)  total 1.6945880 -> 1.7375040 (+2.5% WORSE)
        //   the projection pair 4.5191 -> 4.5622 ms, 1.0% WORSE
        //
        // So an S -> V store is NOT cheaper than a V -> S read here, and the asymmetry argument
        // (a scalar store need not wait for the vector pipe to drain) does not survive 2*nsb
        // serialised scalar-unit accesses. The split by entry point says why: dn has half the
        // vector work per row to hide the stores behind, so they are exposed there and partly
        // covered on gu. DO NOT RETRY THIS without first changing what the stores hide behind.
        Mul(t16, lo, a16, 32 * nsb);
        PipeBarrier<PIPE_V>();
        // ROUND 414, THE REVERSED LAYOUT. Round 412 killed both ways of gathering the scales to
        // the reduced lanes -- a mask-1 WholeReduceSum and a level-0 Cast at mask 2 both fault
        // rc 507015 -- so the reduced lanes move to meet the SCALES instead.
        //
        // Negate the HI half contiguously, so the tail is ONE reduction of P*d + Q*(-dmin).
        // OMIT-ONE PROBES, stages 22-27 (round 418). Each omits exactly ONE op and nothing
        // else, so s4 minus sN is that op's marginal cost in ONE build. Round 416 established
        // why the shape matters: its predecessor probe sat OUTSIDE the tail's own gate, so the
        // subtraction measured the tail's absence rather than any op, and read faster while
        // carrying opposite variants. Every probe here lives inside the gate of the code it
        // prices, and stamps a sentinel into the result (below) so an out-of-scope arm shows up
        // as a MISSING SENTINEL instead of a plausible number.
        if (stage_ != 22) {
            Muls(t16[16 * nsb], t16[16 * nsb], (float)-1, 16 * nsb);
            PipeBarrier<PIPE_V>();
        }
        if (stage_ != 23) {
            Duplicate(u16, (float)0, 16 * nsb);
            PipeBarrier<PIPE_V>();
        }
        // dstRepStride is in ELEMENTS -- verified at 1 (round 404), 8 (round 412) and 16 by
        // round 413's stage-18 placement probe, which read 16.0 at both [14] and [30]. So
        // repeat b writes u16[16b+14] and u16[16b+15], exactly where the cast staged region has
        // d_b and dmin_b.
        WholeReduceSum(u16[14], t16, 16, nsb, 16, 1, 2);
        WholeReduceSum(u16[15], t16[16 * nsb], 16, nsb, 16, 1, 2);
        // PIPE_ALL, not PIPE_V: the GetValue below is a SCALAR read of a tile the vector unit
        // has just written -- the V -> S direction. The per-row fold this replaces ended with
        // exactly this pair (ReduceSum, PipeBarrier<PIPE_ALL>, cell.GetValue(0)), which is the
        // in-tree evidence that PIPE_ALL is the sufficient barrier for that hazard here.
        PipeBarrier<PIPE_ALL>();
        float row = (float)(int32_t)0;
        // The probe stages 7..10 `continue` out of the group loop above, so dsc and dmsc are
        // never filled for them; the tail is therefore gated to the stages that reach it. That
        // also keeps the probe decomposition interpretable: the two vector ops above run in
        // EVERY stage and so MIGRATE into the skeleton group, while the scalar tail stays with
        // the arithmetic group the removed chain belonged to.
        if (stage_ <= 4 || stage_ == 11 || stage_ == 21 || (stage_ >= 22 && stage_ <= 36)) {
            // MTE -> V before reading freshly staged UB. Rounds 404, 408 and 412 each met this:
            // a wrong VALUE out of a just-written or just-copied region is a pipe-ordering
            // question before it is anything else.
            PipeBarrier<PIPE_ALL>();
            // Round 412 verified this Cast to all nine printed digits on four rows across two
            // windows and both entry points: d_b lands at sdf[16b+14], dmin_b at sdf[16b+15].
            // ROUND 419: stages 28 and 29 price the tail in its COMPACTED shape -- the widths a
            // correct compaction would use -- on uncompacted data. Wrong values, right op
            // widths: the point is to bound what the journey can win before designing it,
            // because round 408 rejected the second window DMA on a modelled 0.310 ms that
            // measured 0.0300 when finally built. Only 2*nsb of the 16*nsb lanes carry signal;
            // the reduce results sit at dstRepStride 16 to land where the scales already are.
            const int32_t tail_w = (stage_ == 28 || stage_ == 29) ? 2 * nsb : 16 * nsb;
            if (stage_ != 24) {
                // s28 narrows the Cast too; s29 keeps it wide, for the case where the scales
                // cannot be gathered into adjacent lanes cheaply.
                Cast(sdf, sdh[sbase / 2], RoundMode::CAST_NONE,
                     stage_ == 28 ? 2 * nsb : 16 * nsb);
                PipeBarrier<PIPE_V>();
            }
            // ROUND 414: zero the junk lanes BITWISE. The other fourteen floats per block are
            // qs bytes reinterpreted as halves, and some of those bit patterns are NaN; round
            // 413 zeroed the multiplying lane instead and 0 * NaN = NaN carried to every row.
            // In place is safe here -- sdf is per-row scratch, unlike the staged window, which
            // RW=8 rows share. And's count is a 16-bit lane count at every dtype, so 32 lanes
            // per 16-float block.
            // Compaction removes the junk lanes outright, so s28 drops the And entirely. Its
            // VALUES then go non-finite exactly as stage 25 did -- expected, and it does not
            // void the timing, only the values.
            if (stage_ != 25 && stage_ != 28) {
                And(sdi, sdi, mki, 32 * nsb);
                PipeBarrier<PIPE_V>();
            }
            // t16 is free: the two reduces above consumed it.
            if (stage_ != 26) {
                Mul(t16, u16, sdf, tail_w);
                PipeBarrier<PIPE_V>();
            }
            if (stage_ != 27) {
                ReduceSum(cell, t16, wsr, tail_w);
            }
            // V -> S, the ONE scalar access this row still makes, down from 2*nsb GM loads plus
            // 2*nsb GetValue.
            PipeBarrier<PIPE_ALL>();
            row = cell.GetValue(0);
        }
        // ORACLE SELF-TEST, stage 21. Injects a quiet NaN so the host's non-finite check MUST
        // fail this arm. Its correct outcome is FAIL -- it is the positive control for the
        // round-416 oracle fix, kept in the tree so the check can be re-verified rather than
        // trusted. Round 413 shipped a kernel whose every output was NaN and the oracle
        // reported PASS, because `if (e > worst)` is false for NaN: the max stayed 0, norm
        // stayed 0, and `norm > 1e-5` never fired. Without this stage the fix is only known not
        // to FALSE-fail; with it, the fix is known to catch what it was written for.
        // SENTINEL for the omit-one probes: a stage that never entered the gate above cannot
        // stamp it, so a missing sentinel in the host's V RAW print VOIDS the arm.
        if (stage_ >= 22 && stage_ <= 36 && !trace_) {
            row += (float)stage_ * (float)1000000;
        }
        if (stage_ == 21) {
            const uint32_t qnan_bits = 0x7FC00000u;
            float qnan;
            __builtin_memcpy(&qnan, &qnan_bits, 4);
            row = qnan;
        }
        return row;
    }

    // Dot of one row with x. Decodes each 256-block into `yy`, multiplies by x and accumulates
    // into `acc`, then reduces ONCE per row (the old kernel reduced 16 times).
    __aicore__ inline float dot_row(GlobalTensor<uint8_t>& wT, LocalTensor<uint8_t>& w,
                                    LocalTensor<float>& xv, LocalTensor<float>& yy,
                                    LocalTensor<float>& acc, LocalTensor<float>& sc,
                                    LocalTensor<uint8_t>& qa, LocalTensor<uint8_t>& qb,
                                    LocalTensor<float>& fa, LocalTensor<float>& fb,
                                    LocalTensor<float>& dlv, LocalTensor<float>& mlv,
                                    LocalTensor<uint8_t>& msk, LocalTensor<half>& hb,
                                    int32_t r) {
        DataCopy(w, wT[r * (k_ / 256) * 84], (k_ / 256) * 84);
        PipeBarrier<PIPE_ALL>();
        // One flat 32-lane accumulator for the whole row: no sub-tensor writes, and the final
        // reduction is 32 lanes instead of 256.
        Duplicate(acc, (float)(int32_t)0, 32);
        const int32_t nb = k_ / 256;
        for (int32_t b = 0; b < nb; ++b) {
            const int32_t base = b * 84;
            // scales[0..16] -> f32 (u8 loads are cheap scalars, 16 per block)
            for (int32_t i = 0; i < 16; ++i) {
                const uint8_t s = w.GetValue(base + i);
                sc.SetValue(i, (float)(int32_t)(s & 0x0F));
                sc.SetValue(16 + i, (float)(int32_t)(s >> 4));
            }
            const float d = f16_bits_to_f32((uint16_t)w.GetValue(base + 80) |
                                            ((uint16_t)w.GetValue(base + 81) << 8));
            const float dmin = f16_bits_to_f32((uint16_t)w.GetValue(base + 82) |
                                               ((uint16_t)w.GetValue(base + 83) << 8));
            // Copy this 256-block's 64 qs bytes ONCE into an aligned buffer: a per-chunk copy
            // was 128 local DMAs per row and put the kernel on the vector-core watchdog.
            //
            // The copy comes from GM, NOT from the staged `w`: a UB -> UB DataCopy SOURCE must
            // be 32-byte aligned on dav-2201, and 84*b + 16 never is (b=0 -> 16, b=1 -> 100,
            // 100 mod 32 = 4, b=2 -> 184, 184 mod 32 = 24). That is the rc=507035 that blocked
            // this arm from round 354 to round 392 -- "The UB address accessed by the VEC
            // instruction is not aligned" -- and dot_row_scalar was unaffected only because
            // GetValue has no alignment requirement, which is why the scalar fallback worked.
            // Measured on ops chip 0 (910B2C) 2026-12-05 in a probe replicating this kernel's
            // InitBuffer order and sizes, so the UB offsets matched: source w[0] rc=0 with
            // 64/64 bytes correct, w[16] and w[100] rc=507035 both, and DataCopyPad from GM at
            // both of those byte offsets rc=0 with 64/64 correct. DataCopyPad has no 32-byte
            // source requirement, and the GM read costs nothing extra: these bytes were just
            // fetched into `w` from the same addresses.
            AscendC::DataCopyExtParams qp{1, 64, 0, 0, 0};
            AscendC::DataCopyPadExtParams<uint8_t> qpad{false, 0, 0, 0};
            AscendC::DataCopyPad(qa, wT[r * (k_ / 256) * 84 + base + 16], qp, qpad);
            PipeBarrier<PIPE_ALL>();
            // dl/ml per plane into 64-lane vectors: [sb0(16), sb1(16)] of this group.
            for (int32_t p = 0; p < 4; ++p) {
                for (int32_t g = 0; g < 2; ++g) {
                    const int32_t s0 = 2 * p + 0 + 8 * g;
                    const int32_t s1 = 2 * p + 1 + 8 * g;
                    // The mask leaves the 2-bit code shifted left by 2p, so fold 1/2^(2p) into the
                    // per-sub-block scale instead of a per-lane shift/divide.
                    // The mask leaves the 2-bit code multiplied by 4^p, so 1/4^p folds into
                    // the SCALE and saves a per-lane shift. It must NOT be folded into the
                    // MINIMUM: the decode is dl*q - ml, and only the q term carries the 4^p.
                    // Dividing ml by 4^p too made every p>0 sub-block wrong by a constant,
                    // which the TRACE arm could not see because its sub-block 0 is p=0,
                    // where inv == 1.
                    const float inv = (float)(int32_t)(1u << (2 * p));
                    const float dl0 = d * sc.GetValue(s0) / inv;
                    const float ml0 = dmin * sc.GetValue(16 + s0);
                    const float dl1 = d * sc.GetValue(s1) / inv;
                    const float ml1 = dmin * sc.GetValue(16 + s1);
                    Duplicate(dlv, dl0, 16);
                    Duplicate(dlv[16], dl1, 16);
                    Duplicate(mlv, ml0, 16);
                    Duplicate(mlv[16], ml1, 16);

                    // And's count is in 16-BIT LANES on dav-2201 regardless of operand
                    // dtype, so 16 is what covers these 32 uint8_t bytes. Measured on ops
                    // chip 0 (910B2C) 2026-12-05 with a poisoned destination: count 32
                    // wrote 64 BYTES -- 32 of them past this 32-byte qb and into tb_fa --
                    // and count 16 writes exactly 32, all matching a scalar byte-wise
                    // reference for both g. uint8_t, int16_t and int32_t all measured
                    // bytes_written = count * 2, so the rule is dtype-independent.
                    And(qb, qa[32 * g], msk[p * 32], 16);
                    Cast(hb, qb, RoundMode::CAST_NONE, 32);
                    Cast(fa, hb, RoundMode::CAST_NONE, 32);
                    if (stage_ >= 1) {
                        Mul(fa, fa, dlv, 32);
                    }
                    if (stage_ >= 2) {
                        Sub(fa, fa, mlv, 32);
                    }
                    // x run for this chunk-plane: 16*(2p+8g) .. +32
                    const int32_t xo = 32 * p + 128 * g;
                    if (stage_ >= 3) {
                        Mul(fa, fa, xv[b * 256 + xo], 32);
                    }
                    Add(acc, acc, fa, 32);
                }
            }
        }
        auto ws = tb_ws.Get<float>();
        ReduceSum(acc, acc, ws, 32);
        PipeBarrier<PIPE_ALL>();
        return acc.GetValue(0);
    }

    __aicore__ inline GlobalTensor<uint8_t> gT_first_row() {
        __gm__ uint8_t* p = (__gm__ uint8_t*)(uintptr_t)pT.GetValue(0);
        GlobalTensor<uint8_t> t;
        t.SetGlobalBuffer(p, out_ * (k_ / 256) * 84);
        return t;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb_w, tb_x, tb_y, tb_acc, tb_s, tb_qa, tb_qb, tb_fa, tb_fb, tb_dl, tb_ml,
        tb_msk, tb_hb, tb_you, tb_yup, tb_ws;
    // The 256-lane decode's buffers. tb_acc (256 f32) is the accumulator, tb_y (256 f32) the
    // code plane and tb_ws (256 f32) the ReduceSum workspace -- all three already existed at
    // the right shape, so only these eleven are new.
    // ROUND 404: the factorised form's buffers. The scale bytes get their own staging tile and
// their own batched ladder, and the per-row accumulator shrinks from 256 lanes to 16 --
// one lane per sub-block instead of one per element.
    TBuf<TPosition::VECCALC> tb_sc8, tb_sch, tb_scf, tb_sci, tb_loi, tb_hii, tb_lo,
        tb_c15, tb_a16, tb_t16, tb_u16;
    TBuf<TPosition::VECCALC> tb_qs, tb_qh, tb_qf, tb_qi, tb_ish, tb_ico, tb_dl2, tb_ml2, tb_tv,
        tb_c3, tb_cell;
    GlobalTensor<uint64_t> pT;
    GlobalTensor<float> xT;
    GlobalTensor<float> yT;
    GlobalTensor<uint32_t> metaT;
    int32_t k_ = 0;
    int32_t out_ = 0;
    bool dual_ = false;
    // 0..4: how many vector primitives dot_row may execute. The 5..16 probe stops inside the
    // rows-mode expert loop are RETIRED (round 397); recover them from 316b24868, e4bb74517
    // or 5f993c537 if the loop needs bisecting again.
    int32_t stage_ = 4;
    // Stage 6 only (compute-only probe): set once the staging DMA has run on this core, so
    // the later rows reuse the staged bytes. Never read outside stage 6.
    bool wide_warm_ = false;
    // ROUND 404: B[s] = sum of x over sub-block s of super-block b depends on the ACTIVATION
    // and the super-block only, never on the weight row -- and x is loaded once per launch,
    // shared by every expert (a single-token decode). So it is computed once per core and
    // amortised over every row every expert, about 43*8 rows on gu at cores=48.
    bool bx_ready_ = false;
    // ROUND 406: which RW-row window each slot currently holds; -1 = nothing staged.
    int32_t sc_win_[2] = {-1, -1};
    bool mk_ready_ = false;
    // Set per launch; gates the omit-one sentinel out of the trace oracle's graded value.
    bool trace_ = false;
    TBuf<TPosition::VECCALC> tb_mk;
    // ROUND 412: what the extraction probe found, surfaced through TRACE y[16] / y[17].
    float tr_d_ = 0.0f;
    float tr_dmin_ = 0.0f;
    TBuf<TPosition::VECCALC> tb_sd8, tb_sdf, tb_dv;
};

}  // namespace

extern "C" __global__ __aicore__ void proj_q2k_gu_engine_1x2048_k4096_mc(GM_ADDR ptrs, GM_ADDR x,
                                                                         GM_ADDR y, GM_ADDR meta) {
    Q2KBatched op;
    op.Init(ptrs, x, y, meta, HIDDEN, INTER, true);
    op.Process();
}

extern "C" __global__ __aicore__ void proj_q2k_dn_engine_1x4096_k2048_mc(GM_ADDR ptrs, GM_ADDR x,
                                                                         GM_ADDR y, GM_ADDR meta) {
    Q2KBatched op;
    op.Init(ptrs, x, y, meta, INTER, HIDDEN, false);
    op.Process();
}

extern "C" void proj_q2k_gu_engine_1x2048_k4096_mc_do(uint32_t blockDim, void* stream, uint8_t* ptrs,
                                                       uint8_t* x, uint8_t* y, uint8_t* meta) {
    proj_q2k_gu_engine_1x2048_k4096_mc<<<blockDim, nullptr, stream>>>(ptrs, x, y, meta);
}

extern "C" void proj_q2k_dn_engine_1x4096_k2048_mc_do(uint32_t blockDim, void* stream, uint8_t* ptrs,
                                                       uint8_t* x, uint8_t* y, uint8_t* meta) {
    proj_q2k_dn_engine_1x4096_k2048_mc<<<blockDim, nullptr, stream>>>(ptrs, x, y, meta);
}