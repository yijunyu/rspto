// MICRO-PROBE for the batched Q2_K vector dot chain, dav-2201 (Atlas A2 / 910B2C), ops.
//
// Round 392. The batched kernel's vector dot_row faults with rc=507015
// (ACL_ERROR_RT_AICORE_EXCEPTION) and the device error string is
//   "The UB address accessed by the VEC instruction is not aligned."
// That is an ADDRESS fault, so the probe must reproduce the kernel's UB ADDRESSES, not
// just its op sequence: InitBuffer is called below in the SAME ORDER with the SAME SIZES
// as Q2KBatched::Init (k=4096, out=2048), so every buffer lands at the same offset.
//
// One mode per launch, cumulative, so the first faulting mode names the op:
//   0  And(qb, qa[32g], msk[32p], 16)                       -- round 391's control, rc=0
//   1  + Cast(hb, qb, CAST_NONE, 32)      qb as uint8_t      -- ranked suspect #1
//   2  + Cast(hb, qb_i8, CAST_NONE, 32)   same bytes, int8   -- the signed comparison
//   3  + Cast(fa, hb, CAST_NONE, 32)
//   4  + Add(acc, acc, fa, 32)
//   5  + the Duplicates and Mul/Sub/Mul: the whole stage-4 chain
//   6  ReduceSum(acc, acc, ws, 32)        src == dst         -- ranked suspect #2
//   7  ReduceSum(fb, acc, ws, 32)         distinct dst
//   8  the tb_s OVERRUN witness alone: sc.SetValue(0..32) on a 16-float buffer, then dump
//      tb_qa, which is the buffer those 16 extra floats land in. Scalar stores only.
//
// Every destination is poisoned through an int16_t view before the op under test (for
// int16_t the element count and the 16-bit lane count coincide, so the poisoning op is not
// itself subject to the count ambiguity round 391 measured), and dumped afterwards.

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int16_t POISON16 = static_cast<int16_t>(0xCDCDu);
constexpr int32_t K_ = 4096;
constexpr int32_t OUT_ = 2048;
constexpr int32_t ROWB_ = 16 * 84;
}  // namespace

class Kernel_q2k_dotchain_probe {
public:
    __aicore__ inline void Init(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2) {
        g0.SetGlobalBuffer((__gm__ uint8_t *)gm0, 32768);
        // x is read through its own f32 view: DataCopy requires matching element types, and
        // gm0 + 2048 keeps the float base 32-byte aligned past the 1344-byte row.
        gx.SetGlobalBuffer((__gm__ float *)(gm0 + 2048), K_);
        g1.SetGlobalBuffer((__gm__ int32_t *)gm1, 8);
        g2.SetGlobalBuffer((__gm__ uint8_t *)gm2, 8192);
        gyf.SetGlobalBuffer((__gm__ float *)(gm2 + 2048), 256);
        // The rows-mode epilogue replica needs yT declared exactly as the kernel declares it
        // (32 * out floats) and a destination far enough out to hold the second pad.
        gyw.SetGlobalBuffer((__gm__ float *)(gm2 + 8192), 32 * OUT_);
        // EXACTLY Q2KBatched::Init's sequence and sizes -- do not reorder or resize.
        pipe.InitBuffer(tb_w, ROWB_);
        pipe.InitBuffer(tb_x, K_ * 4);
        pipe.InitBuffer(tb_y, 256 * 4);
        pipe.InitBuffer(tb_acc, 256 * 4);
        pipe.InitBuffer(tb_s, 64);
        pipe.InitBuffer(tb_qa, 64);
        pipe.InitBuffer(tb_qb, 32);
        pipe.InitBuffer(tb_fa, 32 * 4);
        pipe.InitBuffer(tb_fb, 32 * 4);
        pipe.InitBuffer(tb_dl, 64 * 4);
        pipe.InitBuffer(tb_ml, 64 * 4);
        pipe.InitBuffer(tb_msk, 128);
        pipe.InitBuffer(tb_ws, 1024);
        pipe.InitBuffer(tb_you, OUT_ * 4);
        pipe.InitBuffer(tb_yup, OUT_ * 4);
        pipe.InitBuffer(tb_hb, 64);
    }

    __aicore__ inline void Process() {
        if ((int32_t)GetBlockIdx() != 0) return;
        const int32_t mode = g1.GetValue(0);
        LocalTensor<uint8_t> qb = tb_qb.Get<uint8_t>();
        LocalTensor<uint8_t> qa = tb_qa.Get<uint8_t>();
        LocalTensor<uint8_t> msk = tb_msk.Get<uint8_t>();
        LocalTensor<half> hb = tb_hb.Get<half>();
        LocalTensor<float> fa = tb_fa.Get<float>();
        LocalTensor<float> fb = tb_fb.Get<float>();
        LocalTensor<float> acc = tb_acc.Get<float>();
        LocalTensor<float> sc = tb_s.Get<float>();
        LocalTensor<float> dlv = tb_dl.Get<float>();
        LocalTensor<float> mlv = tb_ml.Get<float>();
        LocalTensor<float> ws = tb_ws.Get<float>();
        LocalTensor<float> xv = tb_x.Get<float>();
        LocalTensor<uint8_t> w = tb_w.Get<uint8_t>();

        // Report the UB byte addresses this build gave the buffers, so an alignment claim
        // can be CHECKED rather than assumed: GetPhyAddr is what the VEC instruction carries.
        g2addr.SetValue(0, (int32_t)(int64_t)(uintptr_t)qa.GetPhyAddr());
        g2addr.SetValue(1, (int32_t)(int64_t)(uintptr_t)qb.GetPhyAddr());
        g2addr.SetValue(2, (int32_t)(int64_t)(uintptr_t)hb.GetPhyAddr());
        g2addr.SetValue(3, (int32_t)(int64_t)(uintptr_t)fa.GetPhyAddr());
        g2addr.SetValue(4, (int32_t)(int64_t)(uintptr_t)acc.GetPhyAddr());
        g2addr.SetValue(5, (int32_t)(int64_t)(uintptr_t)sc.GetPhyAddr());
        g2addr.SetValue(6, (int32_t)(int64_t)(uintptr_t)msk.GetPhyAddr());
        g2addr.SetValue(7, (int32_t)(int64_t)(uintptr_t)ws.GetPhyAddr());
        g2addr.SetValue(8, (int32_t)(int64_t)(uintptr_t)xv.GetPhyAddr());
        g2addr.SetValue(9, (int32_t)(int64_t)(uintptr_t)dlv.GetPhyAddr());

        // The kernel's plane masks, filled the same way.
        for (int32_t p = 0; p < 4; ++p)
            for (int32_t i = 0; i < 32; ++i) msk.SetValue(p * 32 + i, (uint8_t)(3u << (2 * p)));
        PipeBarrier<PIPE_ALL>();
        DataCopy(w, g0[0], ROWB_);
        DataCopy(xv, gx, K_);
        PipeBarrier<PIPE_ALL>();

        if (mode == 8) {
            // The tb_s overrun, alone. tb_s is InitBuffer(64) = 16 floats, and dot_row
            // writes sc[0..32): the upper 16 floats land in the NEXT buffer, tb_qa, whose
            // 64 bytes are the block's qs data. Pure scalar stores, so this is expected to
            // return rc=0 and to be visible only as corruption.
            Poison16(tb_qa, 64);
            PipeBarrier<PIPE_ALL>();
            for (int32_t i = 0; i < 16; ++i) {
                sc.SetValue(i, (float)(int32_t)(i + 1));
                sc.SetValue(16 + i, (float)(int32_t)(100 + i));
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(g2[0], qa, 64);
            DataCopy(g2[64], tb_s.Get<uint8_t>(), 64);
            return;
        }

        // ALIGNMENT SWEEP (modes 10..13). dot_row copies the block's 64 qs bytes out of the
        // row buffer with DataCopy(qa, w[base + 16], 64), where base = 84 * b. The 84-byte
        // block stride and the +16 scales offset are BOTH non-multiples of 32, so this
        // UB -> UB source address is misaligned for every b: +16 at b=0 (mod 32 = 16) and
        // +100 at b=1 (mod 32 = 4). The destination qa is aligned; only the source is not.
        //   10  the prologue alone, no DataCopy       -- the control
        //   11  DataCopy(qa, w[0],   64)  aligned
        //   12  DataCopy(qa, w[16],  64)  the kernel's own b=0 source, mod 32 = 16
        //   13  DataCopy(qa, w[100], 64)  the kernel's own b=1 source, mod 32 = 4
        if (mode >= 10 && mode <= 13) {
            Poison16(tb_qb, 32);
            Poison16(tb_hb, 64);
            Poison16(tb_fa, 128);
            Poison16(tb_fb, 128);
            PipeBarrier<PIPE_ALL>();
            Duplicate(acc, (float)(int32_t)0, 32);
            Poison16(tb_qa, 64);
            PipeBarrier<PIPE_ALL>();
            if (mode == 11) DataCopy(qa, w[0], 64);
            if (mode == 12) DataCopy(qa, w[16], 64);
            if (mode == 13) DataCopy(qa, w[100], 64);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g2[0], qa, 64);
            DataCopy(g2[64], w, 128);
            return;
        }
        // EXACT rows-mode epilogue replica (16: blockLen 0, 17: blockLen 4). Two pads, the
        // second at yT[n * out_ + r0] = yT[2048], on a GlobalTensor declared 32 * out.
        if (mode == 16 || mode == 17) {
            LocalTensor<float> you = tb_you.Get<float>();
            LocalTensor<float> yup = tb_yup.Get<float>();
            you.SetValue(0, (float)(int32_t)3);
            yup.SetValue(0, (float)(int32_t)7);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams sp{1, (uint32_t)(mode == 16 ? 0 : 4), 0, 0, 0};
            DataCopyPad(gyw[0], you, sp);
            DataCopyPad(gyw[OUT_], yup, sp);
            return;
        }
        // THE CANDIDATE FIX (19, 20). dot_row's misaligned UB -> UB DataCopy has a legal
        // replacement: DataCopyPad exists for exactly the non-32-aligned, short transfer,
        // and it reads GM -> UB, so the qs bytes can come straight out of the weight row at
        // its true byte offset. 19 uses offset 16 (b=0), 20 uses 100 (b=1, mod 32 = 4) --
        // the two offsets modes 12 and 13 fault on.
        if (mode == 19 || mode == 20) {
            Poison16(tb_qa, 64);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cp{1, 64, 0, 0, 0};
            DataCopyPadExtParams<uint8_t> pp{false, 0, 0, 0};
            DataCopyPad(qa, g0[mode == 19 ? 16 : 100], cp, pp);
            PipeBarrier<PIPE_ALL>();
            DataCopy(g2[0], qa, 64);
            DataCopy(g2[64], w, 128);
            return;
        }
        // The rows-mode EPILOGUE, which faults even at limit=0 where dot_row never runs:
        // a UB -> GM DataCopyPad whose blockLen is 0 (no row computed) or 4 (one row).
        if (mode == 14 || mode == 15) {
            LocalTensor<float> you = tb_you.Get<float>();
            you.SetValue(0, (float)(int32_t)3);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams sp{1, (uint32_t)(mode == 14 ? 0 : 4), 0, 0, 0};
            DataCopyPad(gyf[0], you, sp);
            return;
        }

        const float d = 0.019393921f, dmin = 0.010581970f;  // the fixture row 0 values
        Poison16(tb_qb, 32);
        Poison16(tb_hb, 64);
        Poison16(tb_fa, 128);
        Poison16(tb_fb, 128);
        PipeBarrier<PIPE_ALL>();
        Duplicate(acc, (float)(int32_t)0, 32);
        PipeBarrier<PIPE_ALL>();
        DataCopy(qa, w[16], 64);
        PipeBarrier<PIPE_ALL>();

        if (mode == 6 || mode == 7) {
            // ReduceSum in isolation, on a defined 32-lane accumulator.
            for (int32_t i = 0; i < 32; ++i) acc.SetValue(i, (float)(int32_t)(i + 1));
            PipeBarrier<PIPE_ALL>();
            if (mode == 6) {
                ReduceSum(acc, acc, ws, 32);
            } else {
                ReduceSum(fb, acc, ws, 32);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(g2[0], tb_acc.Get<uint8_t>(), 128);
            DataCopy(g2[128], tb_fb.Get<uint8_t>(), 128);
            DataCopy(g2[256], tb_ws.Get<uint8_t>(), 256);
            return;
        }

        // The kernel's p/g loop over ONE block, with the chain truncated by the mode.
        for (int32_t p = 0; p < 4; ++p) {
            for (int32_t g = 0; g < 2; ++g) {
                And(qb, qa[32 * g], msk[p * 32], 16);
                if (mode >= 1) {
                    if (mode == 2) {
                        // The SIGNED comparison: the same 32 bytes seen as int8_t.
                        Cast(hb, tb_qb.Get<int8_t>(), RoundMode::CAST_NONE, 32);
                    } else {
                        Cast(hb, qb, RoundMode::CAST_NONE, 32);
                    }
                }
                if (mode >= 3) Cast(fa, hb, RoundMode::CAST_NONE, 32);
                if (mode >= 5) {
                    const float inv = (float)(int32_t)(1u << (2 * p));
                    const float dl0 = d * (float)(int32_t)(1 + p) / inv;
                    const float ml0 = dmin * (float)(int32_t)(2 + p) / inv;
                    Duplicate(dlv, dl0, 16);
                    Duplicate(dlv[16], dl0, 16);
                    Duplicate(mlv, ml0, 16);
                    Duplicate(mlv[16], ml0, 16);
                    Mul(fa, fa, dlv, 32);
                    Sub(fa, fa, mlv, 32);
                    Mul(fa, fa, xv[32 * p + 128 * g], 32);
                }
                if (mode >= 4) Add(acc, acc, fa, 32);
                PipeBarrier<PIPE_V>();
            }
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(g2[0], qb, 32);
        DataCopy(g2[32], tb_hb.Get<uint8_t>(), 64);
        DataCopy(g2[96], tb_fa.Get<uint8_t>(), 128);
        DataCopy(g2[224], tb_acc.Get<uint8_t>(), 128);
        DataCopy(g2[352], qa, 64);
        DataCopy(g2[416], msk, 128);
    }

    // Written before anything else runs, so a fault later still leaves the addresses
    // readable on the arms where the sync allows a readback.
    GlobalTensor<int32_t> g2addr;

private:
    template <class B>
    __aicore__ inline void Poison16(B &tb, int32_t bytes) {
        LocalTensor<int16_t> v = tb.template Get<int16_t>();
        Duplicate(v, POISON16, bytes / 2);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb_w, tb_x, tb_y, tb_acc, tb_s, tb_qa, tb_qb, tb_fa, tb_fb, tb_dl,
        tb_ml, tb_msk, tb_ws, tb_you, tb_yup, tb_hb;
    GlobalTensor<uint8_t> g0, g2;
    GlobalTensor<float> gx;
    GlobalTensor<float> gyf;
    GlobalTensor<float> gyw;
    GlobalTensor<int32_t> g1;
};

extern "C" __global__ __aicore__ void q2k_dotchain_probe(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2) {
    Kernel_q2k_dotchain_probe op;
    op.g2addr.SetGlobalBuffer((__gm__ int32_t *)(gm2 + 4096), 16);
    op.Init(gm0, gm1, gm2);
    op.Process();
}

extern "C" void q2k_dotchain_probe_do(uint32_t blockDim, void *stream, uint8_t *gm0, uint8_t *gm1,
                                      uint8_t *gm2) {
    q2k_dotchain_probe<<<blockDim, nullptr, stream>>>(gm0, gm1, gm2);
}
