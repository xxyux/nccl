// zc brz over LL128 v3 (doc/32): compress right in the LL128 wire slices, lane-local, no shared-memory staging.
// Same packer as zc_brz.h (16-bit elements -> 8 low bits L + 4-bit codes + per-lane Bm + escape patches).
//
// Wire slice (256 uint64 words = 2048 bytes = 32 lanes x 4 slots x 16 B): lane wid, slot g is at words
// 64*g + 2*wid (lo, hi). Flag lanes (wid % 8 == 7, f = wid >> 3 in 0..3) carry the flag in hi; non-flag lanes
// (a = wid - (wid >> 3) in 0..27) carry data only.
//
// Packed slice: Z3_PACK (2240) user bytes = 28 lanes x 5 pieces x 16 B (piece j of lane a at 448*j + 16*a).
//   non-flag lane, 4 slots = 20 u32: L[0..9] (2 u32 per piece), C[0..4] (1 u32 per piece), Bm (u32, low byte):
//     slot 0 = L[0..3], slot 1 = L[4..7], slot 2 = L[8],L[9],C[0],C[1], slot 3 = C[2],C[3],C[4],Bm
//   flag lane: the 4 lo words are the patch pool: u32 q = 8*f + 2*g (and q+1): pool[0] = patch count np <= 31,
//     pool[1..np] = patches u32 = user byte offset << 8 | H byte; the hi words are flag | Z3_MODEBIT.
// A chunk that cannot be packed is sent raw through the stock LL128 GenericOp path (not here).
// Both layouts cover every user byte of the slice exactly once, so the root writes dst while packing.
// Single speculative pass, slice-level pipelining (v8): the root packs every slice of the chunk and writes the
// packed flag (flag | Z3_MODEBIT) inline in the flag lane's 128-bit store of that slice, so a receiver / middle hop
// can consume slice s as soon as the root produced it (like stock LL128's flag-embedded-in-data store). If any warp
// hits a slice with > Z3_NP escapes its loops stop before writing the slice and the barrier aggregates the failure:
// the chunk then falls back to the raw GenericOp, which rewrites every slice with the plain flag (bit 63 clear).
// A receiver polling a slice sees packed once all 16 flag hi words equal rflag | Z3_MODEBIT, and raw/abort as soon
// as any flag hi equals rflag (bit 63 clear): it then drops what it forwarded so far and runs the raw GenericOp
// for the whole chunk, which re-writes dst (and the forward buffer) completely. Middle hops forward the packed
// flag in their own store128, so an abort propagates hop by hop the same way.
//
// Hot path: 16 B aligned full slices (Us == stride) of aligned user buffers go through the "*Full" functions, which
// use unconditional 128 bit ld/st. Partial tail slices and unaligned buffers go through the noinline generic
// functions (kept small so the kernel does not spill / blow up the instruction cache).
#ifndef NCCL_ZC_BRZ_LL128_H_
#define NCCL_ZC_BRZ_LL128_H_

#include <stdio.h>
#include "zc_brz.h"

#if defined(__CUDACC__)
#define Z3F __device__ __forceinline__
#define Z3N static __device__ __noinline__

// diag (ZC_BRZ=6, ZC_DBG=1): print throttle counter, read by prims_ll128.h
static __device__ unsigned int z3DbgPrintN = 0;

#define Z3_PACK 2240
#define Z3_RAW 1920
#define Z3_PIECE 448
#define Z3_NP 31
#define Z3_MINBYTES 4096
#define Z3_WIRE 256  // uint64 words per wire slice
#define Z3_MODEBIT (1ull << 63)
#define Z3_WMASK 0xffffffffu

Z3F void z3StS32(uint32_t a, uint32_t v) {
  asm volatile("st.volatile.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
Z3F uint32_t z3LdS32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.volatile.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}

Z3F uint32_t z3RedMax(uint32_t v) {
#if __CUDA_ARCH__ >= 800
  return __reduce_max_sync(Z3_WMASK, v);
#else
  ZB_UNROLL
  for (int o = 16; o > 0; o >>= 1) {
    const uint32_t t = __shfl_xor_sync(Z3_WMASK, v, o);
    v = v > t ? v : t;
  }
  return v;
#endif
}
Z3F uint32_t z3RedAdd(uint32_t v) {
#if __CUDA_ARCH__ >= 800
  return __reduce_add_sync(Z3_WMASK, v);
#else
  ZB_UNROLL
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(Z3_WMASK, v, o);
  return v;
#endif
}

Z3F uint32_t z3Vmask(int c) { return c >= 4 ? 0xFFFFFFFFu : (c <= 0 ? 0u : ((1u << (8 * c)) - 1u)); }

// 16 bytes at p, the first nv bytes valid (rest zero); 16 B vector load when nv >= 16 and p is 16 B aligned
Z3F void z3Ld16(const char* p, int nv, uint64_t& lo, uint64_t& hi) {
  if (nv <= 0) {
    lo = 0;
    hi = 0;
    return;
  }
  if (nv >= 16 && (((uintptr_t)p & 15) == 0)) {
    BytePack<16> b = ld_global<16>(cvta_to_global(p));
    lo = b.u64[0];
    hi = b.u64[1];
    return;
  }
  const int n = nv < 16 ? nv : 16;
  uint64_t l = 0, h = 0;
#pragma unroll 1
  for (int k = 0; k < n; k++) {
    const uint64_t c = (uint64_t)(uint8_t)p[k];
    if (k < 8) l |= c << (8 * k);
    else h |= c << (8 * (k - 8));
  }
  lo = l;
  hi = h;
}
// writes the first nv bytes (rest dropped) of (lo, hi) at p; 16 B vector store when nv >= 16 and al (p 16 B aligned)
Z3F void z3St16(char* p, int nv, bool al, uint64_t lo, uint64_t hi) {
  if (nv <= 0) return;
  if (nv >= 16 && al) {
    BytePack<16> b;
    b.u64[0] = lo;
    b.u64[1] = hi;
    st_global<16>(cvta_to_global(p), b);
    return;
  }
  const int n = nv < 16 ? nv : 16;
#pragma unroll 1
  for (int k = 0; k < n; k++) p[k] = (char)(uint8_t)((k < 8 ? lo : hi) >> (8 * (k & 7)));
}
// 8 bytes at p, nv bytes valid; 8 B vector load when nv >= 8 and p is 8 B aligned
Z3F void z3Ld8(const char* p, int nv, uint64_t& lo) {
  if (nv <= 0) {
    lo = 0;
    return;
  }
  if (nv >= 8 && (((uintptr_t)p & 7) == 0)) {
    BytePack<8> b = ld_global<8>(cvta_to_global(p));
    lo = b.u64[0];
    return;
  }
  const int n = nv < 8 ? nv : 8;
  uint64_t l = 0;
#pragma unroll 1
  for (int k = 0; k < n; k++) l |= (uint64_t)(uint8_t)p[k] << (8 * k);
  lo = l;
}
Z3F void z3St8(char* p, int nv, bool al, uint64_t lo) {
  if (nv <= 0) return;
  if (nv >= 8 && al) {
    BytePack<8> b;
    b.u64[0] = lo;
    st_global<8>(cvta_to_global(p), b);
    return;
  }
  const int n = nv < 8 ? nv : 8;
#pragma unroll 1
  for (int k = 0; k < n; k++) p[k] = (char)(uint8_t)(lo >> (8 * k));
}

// number of escaped elements in a masked escape word
Z3F uint32_t z3EscCnt(uint32_t e) {
  return ZB_POPC((e | (e >> 1) | (e >> 2) | (e >> 3) | (e >> 4)) & ZB_K(0x08));
}

// packed 16 u32 (L, C, Bm) of a non-flag lane -> 4 slots (lo/hi pairs), register only
Z3F void z3PackRegs(const uint32_t (&L)[10], const uint32_t (&C)[5], uint32_t Bm, uint64_t (&lo)[4], uint64_t (&hi)[4]) {
  lo[0] = (uint64_t)L[0] | ((uint64_t)L[1] << 32);
  hi[0] = (uint64_t)L[2] | ((uint64_t)L[3] << 32);
  lo[1] = (uint64_t)L[4] | ((uint64_t)L[5] << 32);
  hi[1] = (uint64_t)L[6] | ((uint64_t)L[7] << 32);
  lo[2] = (uint64_t)L[8] | ((uint64_t)L[9] << 32);
  hi[2] = (uint64_t)C[0] | ((uint64_t)C[1] << 32);
  lo[3] = (uint64_t)C[2] | ((uint64_t)C[3] << 32);
  hi[3] = (uint64_t)C[4] | ((uint64_t)Bm << 32);
}

// Pass 2 (root), full aligned slice WITH escapes (cold path, noinline): re-reads srcS, writes the wire slice
// including the patch pool. The flag lane writes flag | Z3_MODEBIT in its 128-bit store.
// Returns false (uniformly across the warp) when the slice has more than Z3_NP escapes.
Z3N bool z3PackPoolFull(uint64_t* slice, const char* srcS, bool flagThread, int wid, uint32_t sha, uint64_t flag) {
  uint32_t L[10], H[10];
  uint32_t m = 0;
  const int a = wid - (wid >> 3);
  if (!flagThread) {
    ZB_UNROLL
    for (int j = 0; j < 5; j++) {
      BytePack<16> b = ld_global<16>(cvta_to_global(srcS + Z3_PIECE * j + 16 * a));
      const uint32_t w0 = (uint32_t)b.u64[0], w1 = (uint32_t)(b.u64[0] >> 32);
      const uint32_t w2 = (uint32_t)b.u64[1], w3 = (uint32_t)(b.u64[1] >> 32);
      L[2 * j] = ZB_PERM(w0, w1, 0x6420);
      H[2 * j] = ZB_PERM(w0, w1, 0x7531);
      L[2 * j + 1] = ZB_PERM(w2, w3, 0x6420);
      H[2 * j + 1] = ZB_PERM(w2, w3, 0x7531);
      const uint32_t ka = H[2 * j] & ZB_K(0x7F), kb = H[2 * j + 1] & ZB_K(0x7F);
      m = m > ka ? m : ka;
      m = m > kb ? m : kb;
    }
  }
  const uint32_t mm = z3RedMax(m);
  uint32_t B = (mm >> 24) + 1;
  B = B > 0x7F ? 0x7F : (B < 7 ? 7 : B);
  const uint32_t Bm = B - 7;
  const uint32_t Kc = ZB_K(0x7F - B);
  uint32_t C[5];
  uint32_t cnt = 0;
  if (!flagThread) {
    ZB_UNROLL
    for (int j = 0; j < 5; j++) {
      const uint32_t Ha = H[2 * j], Hb = H[2 * j + 1];
      const uint32_t va = (Ha & ZB_K(0x7F)) + Kc, vb = (Hb & ZB_K(0x7F)) + Kc;
      const uint32_t ea = (va ^ ZB_K(0x78)) & ZB_K(0xF8);
      const uint32_t eb = (vb ^ ZB_K(0x78)) & ZB_K(0xF8);
      C[j] = (va & ZB_K(0x07)) | (Ha & ZB_K(0x80)) | ((vb & ZB_K(0x07)) << 4) | ((Hb >> 4) & ZB_K(0x08));
      cnt += z3EscCnt(ea) + z3EscCnt(eb);
    }
  }
  uint32_t pref = cnt;
  ZB_UNROLL
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t t = __shfl_up_sync(Z3_WMASK, pref, o);
    if (wid >= o) pref += t;
  }
  const uint32_t total = __shfl_sync(Z3_WMASK, pref, 31);
  if (total > Z3_NP) return false;
  const uint32_t base = pref - cnt;
  if (!flagThread && cnt > 0) {
    uint32_t pos = 0;
    ZB_UNROLL
    for (int j = 0; j < 5; j++) {
      const int po = Z3_PIECE * j + 16 * a;
      const uint32_t Ha = H[2 * j], Hb = H[2 * j + 1];
      const uint32_t va = (Ha & ZB_K(0x7F)) + Kc, vb = (Hb & ZB_K(0x7F)) + Kc;
      const uint32_t ea = (va ^ ZB_K(0x78)) & ZB_K(0xF8);
      const uint32_t eb = (vb ^ ZB_K(0x78)) & ZB_K(0xF8);
      ZB_UNROLL
      for (int k = 0; k < 4; k++)
        if ((ea >> (8 * k)) & 0xFF)
          z3StS32(sha + 4 * (1 + base + pos++), ((uint32_t)(po + 1 + 2 * k) << 8) | ((Ha >> (8 * k)) & 0xFF));
      ZB_UNROLL
      for (int k = 0; k < 4; k++)
        if ((eb >> (8 * k)) & 0xFF)
          z3StS32(sha + 4 * (1 + base + pos++), ((uint32_t)(po + 9 + 2 * k) << 8) | ((Hb >> (8 * k)) & 0xFF));
    }
  }
  if (wid == 0) z3StS32(sha, total);
  __threadfence_block();
  __syncwarp();
  uint64_t slo[4], shi[4];
  if (!flagThread) {
    z3PackRegs(L, C, Bm, slo, shi);
  } else {
    const int f = wid >> 3;
    const uint64_t fv = flag | Z3_MODEBIT;
    ZB_UNROLL
    for (int g = 0; g < 4; g++) {
      const int q = 8 * f + 2 * g;
      slo[g] = (uint64_t)z3LdS32(sha + 4 * q) | ((uint64_t)z3LdS32(sha + 4 * (q + 1)) << 32);
      shi[g] = fv;
    }
  }
  ZB_UNROLL
  for (int g = 0; g < 4; g++) store128(slice + 64 * g + 2 * wid, slo[g], shi[g]);
  __syncwarp();
  return true;
}

// Pass 2 (root), full aligned slice, 0 escapes (hot path): carries the data slots in registers across the
// warp max, copies src -> dst and writes the wire slice with inline flags. On escapes calls z3PackPoolFull.
// Returns false (uniformly across the warp) when the slice cannot be packed.
Z3F bool z3PackSendFull(uint64_t* slice, const char* srcS, char* dstS, bool flagThread, int wid, uint32_t sha,
                        uint64_t flag) {
  const int a = wid - (wid >> 3);
  const char* srcP = srcS + 16 * a;
  char* dstP = dstS + 16 * a;
  BytePack<16> b[5];
  uint32_t H[10], L[10];
  uint32_t m = 0;
  if (!flagThread) {
    // all loads first, then all stores: asm volatile + memory clobber forbids reordering a load past a store,
    // so interleaving them would serialize 5 DRAM round trips per slice (see zc_brz.h).
    ZB_UNROLL
    for (int j = 0; j < 5; j++) b[j] = ld_global<16>(cvta_to_global(srcP + Z3_PIECE * j));
    if (dstS) {
      ZB_UNROLL
      for (int j = 0; j < 5; j++) st_global<16>(cvta_to_global(dstP + Z3_PIECE * j), b[j]);
    }
    ZB_UNROLL
    for (int j = 0; j < 5; j++) {
      const uint32_t w0 = (uint32_t)b[j].u64[0], w1 = (uint32_t)(b[j].u64[0] >> 32);
      const uint32_t w2 = (uint32_t)b[j].u64[1], w3 = (uint32_t)(b[j].u64[1] >> 32);
      const uint32_t ha = ZB_PERM(w0, w1, 0x7531), hb = ZB_PERM(w2, w3, 0x7531);
      H[2 * j] = ha;
      H[2 * j + 1] = hb;
      L[2 * j] = ZB_PERM(w0, w1, 0x6420);
      L[2 * j + 1] = ZB_PERM(w2, w3, 0x6420);
      const uint32_t ka = ha & ZB_K(0x7F), kb = hb & ZB_K(0x7F);
      m = m > ka ? m : ka;
      m = m > kb ? m : kb;
    }
  }
  const uint32_t mm = z3RedMax(m);
  uint32_t B = (mm >> 24) + 1;
  B = B > 0x7F ? 0x7F : (B < 7 ? 7 : B);
  const uint32_t Bm = B - 7;
  const uint32_t Kc = ZB_K(0x7F - B);
  uint64_t slo[4], shi[4];
  uint32_t esc = 0;
  if (!flagThread) {
    uint32_t C[5];
    ZB_UNROLL
    for (int j = 0; j < 5; j++) {
      const uint32_t Ha = H[2 * j], Hb = H[2 * j + 1];
      const uint32_t va = (Ha & ZB_K(0x7F)) + Kc, vb = (Hb & ZB_K(0x7F)) + Kc;
      esc |= ((va ^ ZB_K(0x78)) & ZB_K(0xF8)) | ((vb ^ ZB_K(0x78)) & ZB_K(0xF8));
      C[j] = (va & ZB_K(0x07)) | (Ha & ZB_K(0x80)) | ((vb & ZB_K(0x07)) << 4) | ((Hb >> 4) & ZB_K(0x08));
    }
    z3PackRegs(L, C, Bm, slo, shi);
  } else {
    const uint64_t fv = flag | Z3_MODEBIT;
    ZB_UNROLL
    for (int g = 0; g < 4; g++) {
      slo[g] = 0ull;
      shi[g] = fv;
    }
  }
  if (__ballot_sync(Z3_WMASK, esc != 0)) return z3PackPoolFull(slice, srcS, flagThread, wid, sha, flag);
  ZB_UNROLL
  for (int g = 0; g < 4; g++) store128(slice + 64 * g + 2 * wid, slo[g], shi[g]);
  return true;
}

// Pass 2 (root), partial or unaligned slice (cold path). The flag lane writes flag | Z3_MODEBIT inline.
// Returns false (uniformly across the warp) when the slice has > Z3_NP escapes.
Z3N bool z3PackSlice(uint64_t* slice, const char* srcS, char* dstS, bool al, int Us, bool flagThread, int wid,
                     uint32_t sha, uint64_t flag) {
  uint32_t L[10], H[10], m = 0;
  if (!flagThread) {
    const int a = wid - (wid >> 3);
    ZB_UNROLL
    for (int j = 0; j < 5; j++) {
      const int po = Z3_PIECE * j + 16 * a;
      uint64_t lo, hi;
      z3Ld16(srcS + po, Us - po, lo, hi);
      if (dstS) z3St16(dstS + po, Us - po, al, lo, hi);
      const uint32_t w0 = (uint32_t)lo, w1 = (uint32_t)(lo >> 32);
      const uint32_t w2 = (uint32_t)hi, w3 = (uint32_t)(hi >> 32);
      L[2 * j] = ZB_PERM(w0, w1, 0x6420);
      H[2 * j] = ZB_PERM(w0, w1, 0x7531);
      L[2 * j + 1] = ZB_PERM(w2, w3, 0x6420);
      H[2 * j + 1] = ZB_PERM(w2, w3, 0x7531);
      const uint32_t ka = H[2 * j] & ZB_K(0x7F), kb = H[2 * j + 1] & ZB_K(0x7F);
      m = m > ka ? m : ka;
      m = m > kb ? m : kb;
    }
  }
  const uint32_t mm = z3RedMax(m);
  uint32_t B = (mm >> 24) + 1;
  B = B > 0x7F ? 0x7F : (B < 7 ? 7 : B);
  const uint32_t Bm = B - 7;
  const uint32_t Kc = ZB_K(0x7F - B);
  uint32_t C[5];
  uint32_t cnt = 0;
  if (!flagThread) {
    const int a = wid - (wid >> 3);
    ZB_UNROLL
    for (int j = 0; j < 5; j++) {
      const int po = Z3_PIECE * j + 16 * a;
      const uint32_t Ha = H[2 * j], Hb = H[2 * j + 1];
      const uint32_t va = (Ha & ZB_K(0x7F)) + Kc, vb = (Hb & ZB_K(0x7F)) + Kc;
      uint32_t ea = (va ^ ZB_K(0x78)) & ZB_K(0xF8);
      uint32_t eb = (vb ^ ZB_K(0x78)) & ZB_K(0xF8);
      C[j] = (va & ZB_K(0x07)) | (Ha & ZB_K(0x80)) | ((vb & ZB_K(0x07)) << 4) | ((Hb >> 4) & ZB_K(0x08));
      int nv = Us - po;
      nv = nv <= 0 ? 0 : (nv >= 16 ? 8 : (nv >> 1));
      ea &= z3Vmask(nv);
      eb &= z3Vmask(nv - 4);
      cnt += z3EscCnt(ea) + z3EscCnt(eb);
    }
  }
  const uint32_t bal = __ballot_sync(Z3_WMASK, cnt != 0);
  uint64_t slo[4], shi[4];
  if (bal == 0) {
    if (!flagThread) {
      z3PackRegs(L, C, Bm, slo, shi);
    } else {
      const uint64_t fv = flag | Z3_MODEBIT;
      ZB_UNROLL
      for (int g = 0; g < 4; g++) {
        slo[g] = 0ull;
        shi[g] = fv;
      }
    }
    ZB_UNROLL
    for (int g = 0; g < 4; g++) store128(slice + 64 * g + 2 * wid, slo[g], shi[g]);
    return true;
  }
  uint32_t pref = cnt;
  ZB_UNROLL
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t t = __shfl_up_sync(Z3_WMASK, pref, o);
    if (wid >= o) pref += t;
  }
  const uint32_t total = __shfl_sync(Z3_WMASK, pref, 31);
  if (total > Z3_NP) return false;
  const uint32_t base = pref - cnt;
  if (!flagThread) {
    z3PackRegs(L, C, Bm, slo, shi);
    if (cnt > 0) {
      const int a = wid - (wid >> 3);
      uint32_t pos = 0;
      ZB_UNROLL
      for (int j = 0; j < 5; j++) {
        const int po = Z3_PIECE * j + 16 * a;
        const uint32_t Ha = H[2 * j], Hb = H[2 * j + 1];
        const uint32_t va = (Ha & ZB_K(0x7F)) + Kc, vb = (Hb & ZB_K(0x7F)) + Kc;
        uint32_t ea = (va ^ ZB_K(0x78)) & ZB_K(0xF8);
        uint32_t eb = (vb ^ ZB_K(0x78)) & ZB_K(0xF8);
        int nv = Us - po;
        nv = nv <= 0 ? 0 : (nv >= 16 ? 8 : (nv >> 1));
        ea &= z3Vmask(nv);
        eb &= z3Vmask(nv - 4);
        ZB_UNROLL
        for (int k = 0; k < 4; k++)
          if ((ea >> (8 * k)) & 0xFF)
            z3StS32(sha + 4 * (1 + base + pos++), ((uint32_t)(po + 1 + 2 * k) << 8) | ((Ha >> (8 * k)) & 0xFF));
        ZB_UNROLL
        for (int k = 0; k < 4; k++)
          if ((eb >> (8 * k)) & 0xFF)
            z3StS32(sha + 4 * (1 + base + pos++), ((uint32_t)(po + 9 + 2 * k) << 8) | ((Hb >> (8 * k)) & 0xFF));
      }
    }
  }
  if (wid == 0) z3StS32(sha, total);
  __threadfence_block();
  __syncwarp();
  if (flagThread) {
    const int f = wid >> 3;
    const uint64_t fv = flag | Z3_MODEBIT;
    ZB_UNROLL
    for (int g = 0; g < 4; g++) {
      const int q = 8 * f + 2 * g;
      slo[g] = (uint64_t)z3LdS32(sha + 4 * q) | ((uint64_t)z3LdS32(sha + 4 * (q + 1)) << 32);
      shi[g] = fv;
    }
  }
  ZB_UNROLL
  for (int g = 0; g < 4; g++) store128(slice + 64 * g + 2 * wid, slo[g], shi[g]);
  __syncwarp();
  return true;
}

// apply the escape pool patches (np > 0) of a packed wire slice to dstS
Z3F void z3PoolApply(uint32_t np, const uint64_t (&d)[8], char* dstS, int Us, bool flagThread, int wid,
                     uint32_t sha) {
  if (np > (uint32_t)Z3_NP) np = 0;  // defensive: pool indices live in the 128 B scratch prefix
  if (flagThread) {
    const int f = wid >> 3;
    ZB_UNROLL
    for (int g = 0; g < 4; g++) {
      const int q = 8 * f + 2 * g;
      z3StS32(sha + 4 * q, (uint32_t)d[2 * g]);
      z3StS32(sha + 4 * (q + 1), (uint32_t)(d[2 * g] >> 32));
    }
  }
  __threadfence_block();
  __syncwarp();
  for (int q = 1 + wid; q <= (int)np; q += 32) {
    const uint32_t e = z3LdS32(sha + 4 * q);
    const int off = (int)(e >> 8);
    if (off < Us) dstS[off] = (char)(uint8_t)e;
  }
  __syncwarp();
}

// Receiver: unpacks a packed full aligned wire slice into dstS (hot path), then applies the pool if np > 0.
Z3F void z3UnpackFull(const uint64_t (&d)[8], char* dstS, bool flagThread, int wid, uint32_t sha) {
  const uint32_t np = __shfl_sync(Z3_WMASK, (uint32_t)d[0], 7);
  if (!flagThread) {
    const int a = wid - (wid >> 3);
    char* dstP = dstS + 16 * a;
    const uint32_t L[10] = {(uint32_t)d[0], (uint32_t)(d[0] >> 32), (uint32_t)d[1], (uint32_t)(d[1] >> 32),
                            (uint32_t)d[2], (uint32_t)(d[2] >> 32), (uint32_t)d[3], (uint32_t)(d[3] >> 32),
                            (uint32_t)d[4], (uint32_t)(d[4] >> 32)};
    const uint32_t C[5] = {(uint32_t)d[5],  (uint32_t)(d[5] >> 32), (uint32_t)d[6],
                           (uint32_t)(d[6] >> 32), (uint32_t)d[7]};
    const uint32_t Bm = (uint32_t)(d[7] >> 32) & 0xFFu;
    const uint32_t Kb = ZB_K(Bm);
    ZB_UNROLL
    for (int j = 0; j < 5; j++) {
      const uint32_t c = C[j];
      const uint32_t Ha = Kb + (c & ZB_K(0x87));
      const uint32_t Hb = Kb + (((c >> 4) & ZB_K(0x07)) | ((c << 4) & ZB_K(0x80)));
      const uint32_t La = L[2 * j], Lb = L[2 * j + 1];
      BytePack<16> b;
      b.u64[0] = (uint64_t)ZB_PERM(La, Ha, 0x5140) | ((uint64_t)ZB_PERM(La, Ha, 0x7362) << 32);
      b.u64[1] = (uint64_t)ZB_PERM(Lb, Hb, 0x5140) | ((uint64_t)ZB_PERM(Lb, Hb, 0x7362) << 32);
      st_global<16>(cvta_to_global(dstP + Z3_PIECE * j), b);
    }
  }
  if (np > 0) z3PoolApply(np, d, dstS, Z3_PACK, flagThread, wid, sha);
}

// Receiver: unpacks a packed partial or unaligned wire slice (cold path); d is re-read from rp.
Z3N void z3UnpackSlice(const uint64_t* rp, char* dstS, int Us, bool al, bool flagThread, int wid, uint32_t sha) {
  uint64_t d[8];
  ZB_UNROLL
  for (int u = 0; u < 8; u += 2) load128(rp + u * WARP_SIZE, d[u], d[u + 1]);
  const uint32_t np = __shfl_sync(Z3_WMASK, (uint32_t)d[0], 7);
  if (!flagThread) {
    const int a = wid - (wid >> 3);
    const uint32_t L[10] = {(uint32_t)d[0], (uint32_t)(d[0] >> 32), (uint32_t)d[1], (uint32_t)(d[1] >> 32),
                            (uint32_t)d[2], (uint32_t)(d[2] >> 32), (uint32_t)d[3], (uint32_t)(d[3] >> 32),
                            (uint32_t)d[4], (uint32_t)(d[4] >> 32)};
    const uint32_t C[5] = {(uint32_t)d[5],  (uint32_t)(d[5] >> 32), (uint32_t)d[6],
                           (uint32_t)(d[6] >> 32), (uint32_t)d[7]};
    const uint32_t Bm = (uint32_t)(d[7] >> 32) & 0xFFu;
    const uint32_t Kb = ZB_K(Bm);
    ZB_UNROLL
    for (int j = 0; j < 5; j++) {
      const uint32_t c = C[j];
      const uint32_t Ha = Kb + (c & ZB_K(0x87));
      const uint32_t Hb = Kb + (((c >> 4) & ZB_K(0x07)) | ((c << 4) & ZB_K(0x80)));
      const uint32_t La = L[2 * j], Lb = L[2 * j + 1];
      const uint64_t lo = (uint64_t)ZB_PERM(La, Ha, 0x5140) | ((uint64_t)ZB_PERM(La, Ha, 0x7362) << 32);
      const uint64_t hi = (uint64_t)ZB_PERM(Lb, Hb, 0x5140) | ((uint64_t)ZB_PERM(Lb, Hb, 0x7362) << 32);
      const int po = Z3_PIECE * j + 16 * a;
      z3St16(dstS + po, Us - po, al, lo, hi);
    }
  }
  if (np > 0) z3PoolApply(np, d, dstS, Us, flagThread, wid, sha);
}

// ---- chunk-level noinline loops (v4) ------------------------------------------------------------
// Each loop is its own noinline function so ptxas gives it a fresh register budget: the hot per-slice
// loops keep their 8 wire u64 in registers, the Primitives object is never passed (threadIdx.x gives
// wid / warp / flagThread), and the rare partial-tail slices are a separate call outside the hot loop.

// (v13: z3RecvMode / the slice-0 mode probe was removed; raw is detected per slice inside Z3_POLL_SLICE,
// where any flag hi == rflag (bit 63 clear) returns false.)

template <int DST>
Z3N bool z3SendPackedLoop(uint64_t* wire, const char* src, char* dst, int Sfull, int nwarps, uint32_t sha,
                          uint64_t flag) {
  const int wid = (int)(threadIdx.x & 31u), warp = (int)(threadIdx.x >> 5);
  const bool ft = (threadIdx.x & 7u) == 7u;
  uint64_t* w = wire + Z3_WIRE * warp;
  const char* sp = src + Z3_PACK * warp;
  char* dp = DST ? dst + Z3_PACK * warp : nullptr;
  for (int s = warp; s < Sfull; s += nwarps) {
    if (!z3PackSendFull(w, sp, dp, ft, wid, sha, flag)) return false;
    w += Z3_WIRE * nwarps;
    sp += Z3_PACK * nwarps;
    if (DST) dp += Z3_PACK * nwarps;
  }
  return true;
}

template <int DST>
Z3N bool z3SendPackedSliceLoop(uint64_t* wire, const char* src, char* dst, int s0, int S, int nwarps, int U, bool al,
                               uint32_t sha, uint64_t flag) {
  const int wid = (int)(threadIdx.x & 31u), warp = (int)(threadIdx.x >> 5);
  const bool ft = (threadIdx.x & 7u) == 7u;
  for (int s = s0 + warp; s < S; s += nwarps) {
    const int off = Z3_PACK * s;
    const int Us = U - off < Z3_PACK ? U - off : Z3_PACK;
    if (!z3PackSlice(wire + Z3_WIRE * s, src + off, DST ? dst + off : nullptr, al, Us, ft, wid, sha, flag))
      return false;
  }
  return true;
}

// Slice-level poll: returns false (uniformly across the warp) if the slice is raw / the upstream chunk aborted,
// i.e. any flag hi word equals rflag (bit 63 clear) instead of rflag | Z3_MODEBIT.
// v13 hybrid: the first look is done by all lanes (so a slice that is already ready costs no extra
// poll load), and only if it is not ready do subsequent spins fall back to the 4 flag lanes (512 B/spin).
// v14: after the flags are seen every lane reloads the whole slice (same rule as stock
// recvReduceSendCopy: the flag word can become visible before the rest of the slice, so data read in
// the spin iteration is not trusted; v12 skipped the reload on first look and could unpack a torn
// slice / read a stale patch count np -> shared OOB).
#define Z3_POLL_SLICE()                                                                                    \
  {                                                                                                        \
    bool first = true;                                                                                     \
    for (;;) {                                                                                             \
      bool raw = false, notReady = false;                                                                  \
      if (ft || first) {                                                                                   \
        ZB_UNROLL                                                                                          \
        for (int u = 0; u < 8; u += 2) {                                                                   \
          load128(rp + u * WARP_SIZE, d[u], d[u + 1]);                                                     \
          if (ft) {                                                                                        \
            const uint64_t v = d[u + 1];                                                                   \
            if (v == rflag) raw = true;                                                                    \
            else if (v != pflag) notReady = true;                                                          \
          }                                                                                                \
        }                                                                                                  \
      }                                                                                                    \
      if (__any_sync(Z3_WMASK, raw)) return false;                                                         \
      if (!__any_sync(Z3_WMASK, notReady)) break;                                                          \
      first = false;                                                                                       \
      if (checkAbort(abortCache, 1, spins)) return false;                                                  \
    }                                                                                                      \
    ZB_UNROLL                                                                                              \
    for (int u = 0; u < 8; u += 2) load128(rp + u * WARP_SIZE, d[u], d[u + 1]);                            \
  }

template <int SEND, int DST>
Z3N bool z3RecvFullLoop(uint64_t* rp0, char* dst, int Sfull, int nwarps, uint64_t rflag, uint64_t* sp0,
                        uint64_t sflag, uint32_t sha) {
  const int wid = (int)(threadIdx.x & 31u), warp = (int)(threadIdx.x >> 5);
  const bool ft = (threadIdx.x & 7u) == 7u;
  const uint64_t pflag = rflag | Z3_MODEBIT;
  uint64_t* rp = rp0 + Z3_WIRE * warp + 2 * wid;
  uint64_t* sp = SEND ? sp0 + Z3_WIRE * warp + 2 * wid : nullptr;
  char* dstS = DST ? dst + Z3_PACK * warp : nullptr;
  for (int s = warp; s < Sfull; s += nwarps) {
    uint64_t d[8];
    int abortCache = 0, spins = 0;
    Z3_POLL_SLICE();  // on exit d[] holds the ready slice: no reload (v9)
    if (SEND) {
      ZB_UNROLL
      for (int g = 0; g < 4; g++) store128(sp + 64 * g, d[2 * g], ft ? sflag : d[2 * g + 1]);
    }
    if (DST) z3UnpackFull(d, dstS, ft, wid, sha);
    rp += Z3_WIRE * nwarps;
    if (SEND) sp += Z3_WIRE * nwarps;
    if (DST) dstS += Z3_PACK * nwarps;
  }
  return true;
}

template <int SEND, int DST>
Z3N bool z3RecvSliceLoop(uint64_t* rp0, char* dst, int s0, int S, int nwarps, int U, bool al, uint64_t rflag,
                         uint64_t* sp0, uint64_t sflag, uint32_t sha) {
  const int wid = (int)(threadIdx.x & 31u), warp = (int)(threadIdx.x >> 5);
  const bool ft = (threadIdx.x & 7u) == 7u;
  const uint64_t pflag = rflag | Z3_MODEBIT;
  for (int s = s0 + warp; s < S; s += nwarps) {
    uint64_t* rp = rp0 + Z3_WIRE * s + 2 * wid;
    uint64_t d[8];
    int abortCache = 0, spins = 0;
    Z3_POLL_SLICE();  // on exit d[] holds the ready slice: no reload (v9)
    if (SEND) {
      uint64_t* sp = sp0 + Z3_WIRE * s + 2 * wid;
      ZB_UNROLL
      for (int g = 0; g < 4; g++) store128(sp + 64 * g, d[2 * g], ft ? sflag : d[2 * g + 1]);
    }
    if (DST) {
      char* dstS = dst + Z3_PACK * s;
      const int Us = U - Z3_PACK * s < Z3_PACK ? U - Z3_PACK * s : Z3_PACK;
      if (al && Us == Z3_PACK)
        z3UnpackFull(d, dstS, ft, wid, sha);
      else
        z3UnpackSlice(rp, dstS, Us, al, ft, wid, sha);
    }
  }
  return true;
}

#undef Z3_POLL_SLICE

#endif
#endif
