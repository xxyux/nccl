// zc bfp: block fixed point, the third lossless packer for the fp32 partial sums of the ring reduce (SUM), format 3
// in the slot header (zc_pipe.h, mode bit 31; doc 21 section 8.29). Wire ratio on grad4tile, partial sums of 3 / 15 /
// 24 / 31 ranks: 0.54 / 0.66 / 0.69 / 0.71 (rdz2: 0.64 / 0.76 / 0.79 / 0.80; code/bench/brz/bfp_hdr.py).
//
// A block is 8 consecutive elements. Its lowest set bit L (absolute, over the block) and its top exponent E give
// q_i = |x_i| / 2^L, an exact integer of w = E - L + 1 bits; element i is sent as the field v_i = sign << w | q_i
// of W = w + 1 bits, the 8 fields packed from bit 0, so a block takes W bytes. A block of zeros (+0 / -0) is W = 1
// (the signs). A block with w > 23, L < -126 (a denormal), L > 103 or inf / nan is raw: W = 32, v_i = the bits.
// q is made with the FMA fma(|x|, 2^-L, 2^23) (exact: q < 2^23) and undone with fma(2^23 + q, 2^L, -2^(23+L)).
//
// A hunk is 8192 bytes (2048 elements), one warp: lane l has the blocks k = 0..7 at 1024 * k + 32 * l (two 16-byte
// pieces). Packed slot (the transport slot of the slice, `slot` bytes), NH = U / 8192 hunks:
//   [0, 512)      header (ZB_HDR), u64 word 0 = 3 | units << 32
//   [offH, offD)  320 bytes per hunk: lane l, 8 bytes at 8 * l (base E, base w, d0 .. d5), 2 bytes at 256 + 2 * l
//                 (d6, d7). d_k = the byte of block k: 0x80 zeros, 0x88 raw, else (E - bE) << 4 | (w - bw) & 15,
//                 signed nibbles, against the block before it that was neither (the first such block: the base)
//   [offD, offT)  u32 per hunk: where its variable part starts, in units of 16 bytes from offP; padded to 16
//   [offT, offP)  tail bytes (U % 8192), raw, padded to 16
//   [offP, ...)   variable parts, allocated in units of 16 bytes by an atomic counter (one add per hunk): the 8 runs
//                 of the hunk, run k = the W bytes of block k of lanes 0..31, in lane order, with no padding between
//                 runs; the part is padded to 16 bytes.
//
// Shared memory of a warp (ZF_WARP_SMEM): OUT, 8224 bytes, where a hunk is packed (red.shared.or into zeros) and
// copied out after the add; RUN0 / RUN1, 1056 bytes each, the runs of a packed input (run k in RUN(k & 1), from its
// first 16-byte chunk); X, 1024 bytes; 16 mbarriers; 2 phase words.
// Everything a warp reads from global memory in the hunks comes by bulk copies (cp.async.bulk) ahead of its use:
//   the 1 KB of src of step k of a hunk (the blocks k of the 32 lanes) goes to OUT at 1024 * k (packing: step 0 to X).
//   A step is read before its run is packed, and run k is packed into OUT below 1024 * (k + 1), so the src of a step
//   still to come is never written over. Packing: the next hunk's step 0 during step 6 (mbarrier 0), its step 1
//   (mbarrier 1) and steps 2..7 (mbarrier 2) after the copy out. Raw out: steps 0..3 (mbarrier 0) of the next hunk
//   after step 3 is read, steps 4, 5 (mbarrier 1) and 6, 7 (mbarrier 2) after step 7.
//   Run k + 1 of the packed input during step k (run 0 of the next hunk during step 7): a window of 1040 bytes from
//   its first chunk, so it is issued before its lane offsets are known (they come with the scan of step k).
//   Every bulk copy into a buffer that generic loads or stores used before comes after __syncwarp and a proxy fence.
// mbarriers 0..2 (src) and 8 + k (run k) complete once a hunk; the phase words count the hunks of a warp (with a
// packed input for the second), so a warp may mix packing and raw slices.
#pragma once
#include "zc_rdz2.h"

#define ZF_MODE (1u << 31)
#define ZF_OUTB 8224
#define ZF_RUNB 1056
#define ZF_XB 1024
#define ZF_WARP_SMEM (ZF_OUTB + 2 * ZF_RUNB + ZF_XB + 128 + 16)

struct ZfLay {
  int NH, tail, offH, offD, offT, offP;
};
ZBF ZfLay zfLay(int U) {
  ZfLay l;
  l.NH = U >> 13;
  l.tail = U & 8191;
  l.offH = ZB_HDR;
  l.offD = l.offH + 320 * l.NH;
  l.offT = l.offD + ((4 * l.NH + 15) & ~15);
  l.offP = l.offT + ((l.tail + 15) & ~15);
  return l;
}
// as zr2Cap: not longer than the raw bytes, 64 bytes of the slot free behind
ZBF int zfCap(const ZfLay& l, int U, int slot) {
  int a = (U - l.offP) >> 4, b = (slot - l.offP - 64) >> 4;
  a = a < b ? a : b;
  return a < 0 ? 0 : a;
}
ZBF int zfWire(const ZfLay& l, int units) { return l.offP + 16 * units; }

#if defined(__CUDACC__)
ZBF uint32_t zfSh(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
ZBF uint32_t zfLds(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
ZBF void zfLds2(uint32_t a, uint32_t& lo, uint32_t& hi) {
  asm volatile("ld.shared.u32 %0, [%2];\n\tld.shared.u32 %1, [%2+4];" : "=r"(lo), "=r"(hi) : "r"(a) : "memory");
}
ZBF void zfSts(uint32_t a, uint32_t v) { asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
ZBF void zfLds4(uint32_t a, uint32_t* v) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(a) : "memory");
}
ZBF void zfZero4(uint32_t a) { asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};" ::"r"(a), "r"(0) : "memory"); }
ZBF void zfOr(uint32_t a, uint32_t v) { asm volatile("red.shared.or.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
ZBF void zfOrIf(uint32_t a, uint32_t v, int c) {
  asm volatile("{ .reg .pred p; setp.ne.s32 p, %2, 0; @p red.shared.or.b32 [%0], %1; }" ::"r"(a), "r"(v), "r"(c)
               : "memory");
}
// exclusive prefix sum over the 32 lanes of the warp, tot = the sum
ZBF uint32_t zfScan(uint32_t v, uint32_t& tot) {
  uint32_t s = v;
  asm("{ .reg .pred p; .reg .u32 t;\n\t"
      "shfl.sync.up.b32 t|p, %0, 1, 0, -1;\n\t@p add.u32 %0, %0, t;\n\t"
      "shfl.sync.up.b32 t|p, %0, 2, 0, -1;\n\t@p add.u32 %0, %0, t;\n\t"
      "shfl.sync.up.b32 t|p, %0, 4, 0, -1;\n\t@p add.u32 %0, %0, t;\n\t"
      "shfl.sync.up.b32 t|p, %0, 8, 0, -1;\n\t@p add.u32 %0, %0, t;\n\t"
      "shfl.sync.up.b32 t|p, %0, 16, 0, -1;\n\t@p add.u32 %0, %0, t; }"
      : "+r"(s));
  tot = __shfl_sync(0xffffffffu, s, 31);
  return s - v;
}

// After a warp has issued the first copies of a slice (they are in flight while it waits): whatever the caller's
// context still owes for the previous slice (ZpCx: the release of the warp's share, zc_pipe.h). Here: nothing.
template <typename Cx> ZBF void zfPending(Cx&) {}
// The start (16-byte units from offP) of `units` units of the variable parts of the slice, by the counter of cx. The
// caller's context may place them otherwise (ZpCx: from the top of the slot down, zc_pipe.h); a start below 0 or past
// cap - units does not fit.
template <typename Cx> ZBF int zfAlloc(Cx& cx, int units, int cap) { return cx.alloc(units); }
ZBF void zfProxyFence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
ZBF void zfExpect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
ZBF void zfBulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(__cvta_generic_to_global(src)), "r"(bytes), "r"(bar) : "memory");
}
ZBF void zfBarWait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}
// one bulk copy by lane 0, after the fence; the mbarrier gets the bytes
ZBF void zfCopy(int lane, uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  if (lane == 0) {
    zfProxyFence();
    zfExpect(bar, bytes);
    zfBulk(dst, src, bytes, bar);
  }
}
// once a kernel, every warp that runs zfSlice, before its first slice: OUT all zero, the mbarriers, the phases
ZBF void zfInit(char* wsm, int lane) {
  const uint32_t s = zfSh(wsm), bar = s + ZF_OUTB + 2 * ZF_RUNB + ZF_XB;
  for (int c = lane; c < ZF_OUTB / 16; c += 32) zfZero4(s + 16 * c);
  if (lane < 16) asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(bar + 8 * lane) : "memory");
  if (lane < 2) zfSts(bar + 128 + 4 * lane, 0);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncwarp();
}

// Block of a packed input from its byte d; (bE, bw) the base (biased E, w), updated. W the field bits, w the bits of
// q (32: raw), Lb the biased exponent of the unit (127 for zeros and raw blocks).
ZBF void zfDec(uint32_t d, int& bE, int& bw, int& W, int& w, int& Lb) {
  const bool z = d == 0x80, r = d == 0x88, n = !z && !r;
  const int nE = bE + (((int)(d << 24)) >> 28), nw = bw + (((int)(d << 28)) >> 28);
  bE = n ? nE : bE;
  bw = n ? nw : bw;
  W = z ? 1 : r ? 32 : nw + 1;
  w = z ? 0 : r ? 32 : nw;
  Lb = n ? nE - nw + 1 : 127;
}
// Block u[8] to pack: W, w, Lb as zfDec, its byte d; updates the base; b0 = the base bytes (the first block that
// is neither zeros nor raw), 0 while there is none.
ZBF void zfEnc(const uint32_t* u, int& bE, int& bw, uint32_t& b0, uint32_t& d, int& W, int& w, int& Lb) {
  uint32_t m2 = 0, rmin = ~0u;
  ZB_UNROLL
  for (int i = 0; i < 8; i++) {
    m2 = max(m2, u[i] << 1);
    // the value of the lowest set bit (or less, when it is the hidden bit), exact: no denormal is flushed
    const float r = __fsub_rn(fabsf(__uint_as_float(u[i])), fabsf(__uint_as_float(u[i] & (u[i] - 1))));
    rmin = min(rmin, __float_as_uint(r) - 1);  // zeros: 0 - 1 is the largest
  }
  const uint32_t amax = m2 >> 1;
  const int Eb = (int)(amax >> 23), lb = (int)((rmin + 1) >> 23), ww = Eb - lb + 1;
  const bool z = amax == 0;
  const bool ok = !z && amax < 0x7f800000u && lb >= 1 && lb <= 230 && ww <= 23;
  const bool first = ok && !b0;
  bE = first ? Eb : bE;
  bw = first ? ww : bw;
  b0 = first ? (uint32_t)Eb | ((uint32_t)ww << 8) : b0;
  const int dE = Eb - bE, dw = ww - bw;
  const bool n = ok && dE >= -7 && dE <= 7 && dw >= -8 && dw <= 7;
  bE = n ? Eb : bE;
  bw = n ? ww : bw;
  d = z ? 0x80u : n ? (uint32_t)(((dE & 15) << 4) | (dw & 15)) : 0x88u;
  W = z ? 1 : n ? ww + 1 : 32;
  w = z ? 0 : n ? ww : 32;
  Lb = n ? lb : 127;
}

// One slice of U bytes (U % 4 == 0, src / in / out 16-byte aligned), the hunks h = warp, warp + warps, .. of the pool
// (cx.tid, cx.nworkers, cx.scan, cx.alloc as zr2Slice), and the tail.
//   In:  0 = no input; 1 = `in` is raw (the payload, past the slot header); 2 = `in` is a packed slot (format 3)
//   Out: 1 = pack into the slot `out` (the counter of cx gets the units; more than zfCap: nothing of the variable
//        part was written, redo raw); 0 = raw to `out` (the payload or the user output)
// wsm: the ZF_WARP_SMEM bytes of shared memory of the calling warp (zfInit). The data of `in` and `src` must be
// visible to the calling threads (it is read by bulk copies after a proxy fence).
template <int In, int Out, typename Cx>
ZBF void zfSlice(Cx& cx, const char* in, const char* src, char* out, int U, int slot, char* wsm,
                 uint64_t ih = ~0ull) {
  const ZfLay l = zfLay(U);
  const int cap = Out ? zfCap(l, U, slot) : 0;
  const int lane = cx.tid & 31, nw = cx.nworkers >> 5;
  const uint32_t stS = zfSh(wsm), runS = stS + ZF_OUTB, xS = runS + 2 * ZF_RUNB, barS = xS + ZF_XB;
  const uint32_t phS = barS + 128;
  int h = cx.tid >> 5;
  if (h < l.NH) {
    const uint32_t sPh = zfLds(phS), rPh = zfLds(phS + 4);
    // global data acquired by generic loads (the slot of the slice) is next read by bulk copies
    asm volatile("fence.proxy.async;" ::: "memory");
    __syncwarp();
    // steps [k, k + n) of the src of hunk hh, one copy, to mbarrier b; packing: step 0 to X
    auto issueSrc = [&](int hh, int k, int n, int b) {
      zfCopy(lane, Out && k == 0 ? xS : stS + 1024 * k, src + (size_t)hh * 8192 + 1024 * k, 1024 * n, barS + 8 * b);
    };
    // run k of the variable part v, from byte G: 1040 bytes from its first chunk (any run fits) to RUN(k & 1), but
    // not past the end of the input's variable parts
    // ih: bytes 0..7 of the input if the caller has them already
    const char* vEnd =
        In == 2 ? in + l.offP + 16 * (size_t)(ih != ~0ull ? (uint32_t)(ih >> 32) : ZB_LD32(in + 4)) : nullptr;
    auto issueRun = [&](int k, const char* v, int G) {
      const char* a = v + 16 * (G >> 4);
      const int n = (int)min((long long)(ZF_RUNB - 16), (long long)(vEnd - a));
      zfCopy(lane, runS + ZF_RUNB * (k & 1), a, n, barS + 64 + 8 * k);
    };
    if (Out) {
      issueSrc(h, 0, 1, 0);
      issueSrc(h, 1, 1, 1);
      issueSrc(h, 2, 6, 2);
    } else {
      issueSrc(h, 0, 4, 0);
      issueSrc(h, 4, 2, 1);
      issueSrc(h, 6, 2, 2);
    }
    // the packed input: header of the hunk (hd: bytes 0..7 of the lane, ih2: bytes 8, 9), base; run k: field bits
    // iW, q bits iw, unit iLb, lane offset io, start iG, bytes iR (all in bytes)
    uint64_t hd = 0;
    uint32_t ih2 = 0;
    const char* iv = nullptr;
    int ibE = 0, ibw = 0, iW = 0, iw = 0, iLb = 127, io = 0, iG = 0, iR = 0;
    auto hdr = [&](int hh, uint64_t& a, uint32_t& c, const char*& v) {
      const char* ih = in + l.offH + 320 * hh;
      a = (uint64_t)ZB_LD32(ih + 8 * lane) | ((uint64_t)ZB_LD32(ih + 8 * lane + 4) << 32);
      c = (ZB_LD32(ih + 256 + 4 * (lane >> 1)) >> (16 * (lane & 1))) & 0xffff;
      v = in + l.offP + 16 * (size_t)ZB_LD32(in + l.offD + 4 * hh);
    };
    // run 0 of a hunk from its header: the base, then the block
    auto run0 = [&](uint64_t a, int& bE, int& bw, int& W, int& w, int& Lb, int& o, int& R) {
      bE = (int)(a & 255);
      bw = (int)((a >> 8) & 255);
      zfDec((uint32_t)(a >> 16) & 255, bE, bw, W, w, Lb);
      uint32_t tot;
      o = (int)zfScan((uint32_t)W, tot);
      R = (int)tot;
    };
    if (In == 2) {
      hdr(h, hd, ih2, iv);
      run0(hd, ibE, ibw, iW, iw, iLb, io, iR);
      issueRun(0, iv, 0);
    }
    zfPending(cx);
    int j = 0;
#pragma unroll 1
    for (; h < l.NH; h += nw, j++) {
      const int hn = h + nw;
      const bool more = hn < l.NH;
      const uint32_t sp = (sPh + j) & 1, rp = (rPh + j) & 1;
      uint64_t nhd = 0;
      uint32_t nh2 = 0;
      const char* nv = nullptr;
      int nbE = 0, nbw = 0;
      if (In == 2 && more) hdr(hn, nhd, nh2, nv);
      const size_t hb = (size_t)h * 8192 + 32 * lane;
      int obE = 0, obw = 0, oG = 0;
      uint32_t ob0 = 0;
      uint64_t od = 0, idq = In == 2 ? (hd >> 24) | ((uint64_t)ih2 << 40) : 0;  // d of the steps (out: shifted in)
#pragma unroll 1
      for (int k = 0; k < 8; k++) {
        if (Out && k == 6 && more) issueSrc(hn, 0, 1, 0);
        uint32_t w[8];
        zfBarWait(barS + 8 * (Out ? (k < 2 ? k : 2) : k < 4 ? 0 : k < 6 ? 1 : 2), sp);
        const uint32_t sa = (Out && k == 0 ? xS : stS + 1024 * k) + 32 * lane;
        zfLds4(sa, w);
        zfLds4(sa + 16, w + 4);
        if (Out && k > 0) {
          zfZero4(sa);
          zfZero4(sa + 16);
        }
        if (!Out && more && k == 3) {
          __syncwarp();
          issueSrc(hn, 0, 4, 0);
        }
        if (In == 1) {
          uint32_t r[8];
          ZB_LD4(in + hb + 1024 * k, r);
          ZB_LD4(in + hb + 1024 * k + 16, r + 4);
          ZB_UNROLL
          for (int i = 0; i < 8; i++) w[i] = ZR_ADD(w[i], r[i]);
        }
        // the block of run k + 1 (or run 0 of the next hunk) of the input, its lane offsets by the scan of the step
        int nW = 0, nw2 = 0, nLb = 127, nG = 0;
        if (In == 2) {
          if (k < 7) {
            nG = iG + iR;
            issueRun(k + 1, iv, nG);
          } else if (more) {
            issueRun(0, nv, 0);
          }
          zfBarWait(barS + 64 + 8 * k, rp);
          // raw: f = 0 * q + 0 = +0 and the whole field is taken (cm), so x = u
          const bool raw = iw == 32;
          const uint32_t qm = (1u << (iw & 31)) - 1, sh = raw ? 0u : (uint32_t)(31 - iw);
          const uint32_t cm = raw ? ~0u : 0x80000000u;
          const float sL = __uint_as_float(raw ? 0u : (uint32_t)iLb << 23);
          const float nB = __uint_as_float(raw ? 0u : 0x80000000u | ((uint32_t)(iLb + 23) << 23));
          const uint32_t rbS = runS + ZF_RUNB * (k & 1);
          int b = 8 * ((iG & 15) + io);
          ZB_UNROLL
          for (int i = 0; i < 8; i += 2, b += 2 * iW) {
            // the fields i, i + 1: 2 * iW <= 64 bits from bit b & 31 of 3 words
            const uint32_t a = rbS + ((b >> 5) << 2);
            const uint32_t w0 = zfLds(a), w1 = zfLds(a + 4), w2 = zfLds(a + 8);
            const uint32_t lo = __funnelshift_r(w0, w1, b), hi = __funnelshift_r(w1, w2, b);
            const uint32_t u2[2] = {lo, __funnelshift_rc(lo, hi, iW)};
            ZB_UNROLL
            for (int e = 0; e < 2; e++) {
              const uint32_t u = u2[e];
              uint32_t q;
              asm("lop3.b32 %0, %1, %2, %3, 0xEC;" : "=r"(q) : "r"(u), "n"(0x4B000000), "r"(qm));
              const float f = __fmaf_rn(__uint_as_float(q), sL, nB);
              uint32_t x;
              asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(x) : "r"(__float_as_uint(f)), "r"(u << sh), "r"(cm));
              w[i + e] = ZR_ADD(w[i + e], x);
            }
          }
          if (k < 7) {
            const uint32_t d = (uint32_t)idq & 255;
            idq >>= 8;
            zfDec(d, ibE, ibw, nW, nw2, nLb);
          } else if (more) {
            nbE = (int)(nhd & 255);
            nbw = (int)((nhd >> 8) & 255);
            zfDec((uint32_t)(nhd >> 16) & 255, nbE, nbw, nW, nw2, nLb);
          }
        }
        // the input's next run: lane offset, bytes
        auto nextRun = [&](uint32_t o, uint32_t tot) {
          iW = nW; iw = nw2; iLb = nLb; io = (int)o; iG = nG; iR = (int)tot;
        };
        if (Out) {
          __syncwarp();
          uint32_t d;
          int W, ww, Lb;
          zfEnc(w, obE, obw, ob0, d, W, ww, Lb);
          od = (od >> 8) | ((uint64_t)d << 56);
          uint32_t tot;
          const uint32_t o2 = zfScan((uint32_t)W | ((uint32_t)nW << 16), tot);
          const int o = (int)(o2 & 0xffff);
          if (In == 2) nextRun(o2 >> 16, tot >> 16);
          tot &= 0xffff;
          const bool raw = ww == 32;
          const float sc = __uint_as_float((uint32_t)(254 - Lb) << 23);
          const uint32_t m = (1u << (ww & 31)) - 1, sh = raw ? 0u : (uint32_t)(31 - ww);
          uint32_t v[8];
          ZB_UNROLL
          for (int i = 0; i < 8; i++) {
            const uint32_t t = __float_as_uint(__fmaf_rn(fabsf(__uint_as_float(w[i])), sc, 8388608.0f));
            v[i] = (t & m) | ((w[i] >> sh) & ~m);
          }
          int b = 8 * (oG + o);
          ZB_UNROLL
          for (int i = 0; i < 8; i += 2, b += 2 * W) {
            const uint32_t plo = v[i] | __funnelshift_lc(0u, v[i + 1], W), phi = __funnelshift_lc(v[i + 1], 0u, W);
            const uint32_t a = stS + ((b >> 5) << 2);
            const int s = b & 31;
            // a word past the pair gets 0: to word a, as a + 4 / a + 8 may hold src still to come
            const int e = s + 2 * W;
            zfOr(a, plo << s);
            zfOr(e > 32 ? a + 4 : a, __funnelshift_l(plo, phi, s));
            zfOr(e > 64 ? a + 8 : a, __funnelshift_l(phi, 0u, s));
          }
          oG += (int)tot;
        } else {
          ZB_ST4(out + hb + 1024 * k, w[0], w[1], w[2], w[3]);
          ZB_ST4(out + hb + 1024 * k + 16, w[4], w[5], w[6], w[7]);
          if (In == 2) {
            uint32_t tot;
            const uint32_t o = zfScan((uint32_t)nW, tot);
            nextRun(o, tot);
          }
        }
        if (In == 2) __syncwarp();
      }
      if (Out) {
        const int units = (oG + 15) >> 4;
        const int start = zfAlloc(cx, units, cap);
        __syncwarp();
        const bool fit = start >= 0 && start + units <= cap;
        char* ov = out + l.offP + 16 * (size_t)start;
        for (int c = lane; c < units; c += 32) {
          uint32_t x[4];
          zfLds4(stS + 16 * c, x);
          zfZero4(stS + 16 * c);
          if (fit) ZB_ST4(ov + 16 * c, x[0], x[1], x[2], x[3]);
        }
        if (fit) {
          char* oh = out + l.offH + 320 * h;
          const uint64_t hv = (od << 16) | ob0;
          *(uint2*)(oh + 8 * lane) = make_uint2((uint32_t)hv, (uint32_t)(hv >> 32));
          *(uint16_t*)(oh + 256 + 2 * lane) = (uint16_t)(od >> 48);
          if (lane == 0) *(uint32_t*)(out + l.offD + 4 * h) = (uint32_t)start;
        }
        zfProxyFence();
        __syncwarp();
        if (more) {
          issueSrc(hn, 1, 1, 1);
          issueSrc(hn, 2, 6, 2);
        }
      }
      if (!Out && more) {
        __syncwarp();
        issueSrc(hn, 4, 2, 1);
        issueSrc(hn, 6, 2, 2);
      }
      if (In == 2 && more) {
        hd = nhd; ih2 = nh2; iv = nv;
        ibE = nbE; ibw = nbw;
      }
    }
    __syncwarp();
    if (!Out)
      for (int c = lane; c < 512; c += 32) zfZero4(stS + 16 * c);
    if (lane == 0) {
      zfSts(phS, sPh + j);
      if (In == 2) zfSts(phS + 4, rPh + j);
    }
    __syncwarp();
  }
  zfPending(cx);
  // the tail, raw: 16-byte pieces, then single elements
  const size_t t0 = (size_t)l.NH * 8192;
  const char* st = src + t0;
  const char* it = In == 2 ? in + l.offT : in + t0;
  char* ot = Out ? out + l.offT : out + t0;
  const int tp = l.tail >> 4;
  for (int i = cx.tid; i < tp; i += cx.nworkers) {
    uint32_t w[4];
    ZB_LD4(st + 16 * i, w);
    if (In) {
      uint32_t r[4];
      ZB_LD4(it + 16 * i, r);
      ZB_UNROLL
      for (int k = 0; k < 4; k++) w[k] = ZR_ADD(w[k], r[k]);
    }
    ZB_ST4(ot + 16 * i, w[0], w[1], w[2], w[3]);
  }
  for (int i = 4 * tp + cx.tid; i < (l.tail >> 2); i += cx.nworkers) {
    uint32_t w = ZB_LD32(st + 4 * i);
    if (In) w = ZR_ADD(w, ZB_LD32(it + 4 * i));
    *(uint32_t*)(ot + 4 * i) = w;
  }
}
#endif
