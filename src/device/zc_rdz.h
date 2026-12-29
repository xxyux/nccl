// zc rdz: lossless fixed-rate packer for the fp32 partial sums of a ring reduce (SUM), used inside the ring reduce
// kernel (prims_simple.h). Same style as zc_brz.h: plain 32-bit arithmetic, compiles on the host for the unit test
// (code/bench/brz/rdz_test.cc).
//
// A slice of U bytes (U % 4 == 0) is cut in hunks of 8192 bytes, NH = U / 8192; the remaining U % 8192 bytes are
// the tail. A hunk holds 32 groups of 64 elements: group i of a hunk is the 16 16-byte pieces at 512 * j + 16 * i,
// j = 0..15 (the 32 threads of a warp, one group each, touch 512 contiguous bytes with every instruction). A group
// is worked on as 4 blocks of 16 elements (pieces 4t .. 4t+3), the amount reduceCopy handles per iteration: loads,
// then stores.
// Every element is split in its 3 low bytes (kept as they are) and its top byte H = sign + the 7 upper exponent
// bits, h = H & 0x7f. Per block one byte Bs = max(hm, 6) - 6, hm = the largest h < 0x7f of the block (exact; inf and
// nan, h = 0x7f, are left out so that one of them does not push the other 15 elements out of the window). An element
// is coded in 4 bits: sign and c = h - Bs when 0 <= c <= 6; c = 7 with sign 0 stands for H = 0x00 (+0 among
// larger values); c = 7 with sign 1 is an escape, its H goes to a patch. The receiver sees the escapes in the
// codes and looks their H up in the patch list (no second pass, no barrier).
// A slice with more escapes than 1/1024 of its elements is sent raw.
// Packed slot (the transport slot of the slice, `slot` bytes), G = 32 * NH groups:
//   [0, 512)      header (ZB_HDR), u64 word 0 = mode (1 packed, 0 raw) | patches << 32
//   [512, offL)   Bs, 4 bytes per group (block t in byte t), padded to 512 bytes
//   [offL, offC)  low bytes, 6144 per hunk: group i has the 12 pieces at 512 * u + 16 * i; pieces 3t .. 3t+2 = the
//                 48 low bytes of block t, in element order
//   [offC, offT)  codes, 1024 per hunk: group i has the 2 pieces at 512 * u + 16 * i, 8 bytes per block: byte
//                 4q + k of a block = the code of element 8q + k (bit 7 sign, bits 0..2 c) and of element 8q + 4 + k
//                 (bit 3 sign, bits 4..6 c)
//   [offT, offP)  tail bytes, raw, padded to 8
//   [offP, ...)   patches, u32 = element index in the slice << 8 | H
// A raw slot is the header followed by the U bytes. The slice must leave room for the header: U <= slot - 512.
// Wire: 0.892 of the raw bytes. Lossless for any data: a slice with too many escapes is sent raw.
//
// Roles on the ring (reduce to the root): the first rank packs its input; every other rank adds its input to the
// partial sum it receives (local + received, the operand order of the plain reduce) and packs the new sum; the
// root adds and writes the result.
#ifndef NCCL_ZC_RDZ_H_
#define NCCL_ZC_RDZ_H_

#include "zc_brz.h"

#if defined(__CUDACC__)
#define ZR_ADD(a, b) __float_as_uint(__uint_as_float(a) + __uint_as_float(b))
#else
#include <string.h>
// Keep the host oracle and the simulated workers on the same add instruction.
// Inlining can swap x86 add operands between call sites, selecting a different
// payload for NaN + NaN. Do not mask NaN bits in the round-trip comparison.
static __attribute__((noinline)) uint32_t zrAddHost(uint32_t a, uint32_t b) {
  float x, y;
  memcpy(&x, &a, 4);
  memcpy(&y, &b, 4);
  x = x + y;
  uint32_t r;
  memcpy(&r, &x, 4);
  return r;
}
#define ZR_ADD(a, b) zrAddHost(a, b)
static __attribute__((noinline)) uint32_t zrMulHost(uint32_t a, float m) {
  float x;
  memcpy(&x, &a, 4);
  x = x * m;
  uint32_t r;
  memcpy(&r, &x, 4);
  return r;
}
#define ZR_MUL(a, m) zrMulHost(a, m)
#endif
#if defined(__CUDACC__)
#define ZR_MUL(a, m) __float_as_uint(__uint_as_float(a) * (m))
#endif

#define ZR_MINBYTES 8192

struct ZrLay {
  int G, tail;
  int offL, offC, offT, offP;
};

ZBF ZrLay zrLay(int U) {
  ZrLay l;
  l.G = (U >> 13) << 5;
  l.tail = U & 8191;
  l.offL = ZB_HDR + ((4 * l.G + ZB_BPAD - 1) & ~(ZB_BPAD - 1));
  l.offC = l.offL + 192 * l.G;
  l.offT = l.offC + 32 * l.G;
  l.offP = l.offT + ((l.tail + 7) & ~7);
  return l;
}
// Most patches a packed slice may carry: 1/1024 of the elements, and they must fit the slot. A receiving thread
// reads the whole list for every group that has an escape.
ZBF int zrCap(const ZrLay& l, int U, int slot) {
  int a = U >> 12, b = (slot - l.offP) >> 2;
  return b < 0 ? 0 : (a < b ? a : b);
}
ZBF int zrWire(const ZrLay& l, int np) { return l.offP + 4 * np; }
ZBF size_t zrOffD(int g) { return (size_t)(g >> 5) * 8192 + (g & 31) * 16; }
ZBF size_t zrOffL(const ZrLay& l, int g) { return l.offL + (size_t)(g >> 5) * 6144 + (g & 31) * 16; }
ZBF size_t zrOffC(const ZrLay& l, int g) { return l.offC + (size_t)(g >> 5) * 1024 + (g & 31) * 16; }
// -1: the slot is raw; else the number of patches of the packed slot
ZBF int zrHdr(const void* pk) {
  const uint64_t h = ZB_LD64(pk);
  return (h & 0xFF) == 1 ? (int)(h >> 32) : -1;
}

// Al=1: 16-byte vector, Al=4: word aligned only, Al=0: arbitrary byte address.
template <int Al>
ZBF void zrGet(const void* p, uint32_t* w) {
  if (Al == 4) {
    ZB_UNROLL
    for (int k = 0; k < 4; k++) w[k] = ZB_LD32((const char*)p + 4*k);
  } else if (Al) {
    ZB_LD4(p, w);
  } else {
    const uint8_t* b = (const uint8_t*)p;
    ZB_UNROLL
    for (int k = 0; k < 4; k++)
      w[k] = ZB_LD8(b + 4 * k) | (ZB_LD8(b + 4 * k + 1) << 8) | (ZB_LD8(b + 4 * k + 2) << 16) |
             (ZB_LD8(b + 4 * k + 3) << 24);
  }
}
template <int Al>
ZBF uint32_t zrGetW(const void* p) {
  if (Al) return ZB_LD32(p);
  const uint8_t* b = (const uint8_t*)p;
  return ZB_LD8(b) | (ZB_LD8(b + 1) << 8) | (ZB_LD8(b + 2) << 16) | (ZB_LD8(b + 3) << 24);
}
template <int Al>
ZBF void zrPutW(void* p, uint32_t w) {
  if (Al) {
    *(uint32_t*)p = w;
  } else {
    uint8_t* b = (uint8_t*)p;
    ZB_UNROLL
    for (int k = 0; k < 4; k++) b[k] = (uint8_t)(w >> (8 * k));
  }
}

// The escapes among 4 elements, x = slice index of the first: bit 7 of byte k of e is set when element x + k is
// one, byte k of H is its top byte. Same protocol as zbEsc.
template <typename Cx>
ZBF void zrEsc(Cx& cx, uint32_t* pP, int cap, uint32_t x, uint32_t e, uint32_t H, bool& dead) {
  if (dead) return;
  const int n = ZB_POPC(e);
  int p = cx.add(n);
  if (p + n > cap) {
    dead = true;
    return;
  }
  for (int k = 0; k < 4; k++)
    if ((e >> (8 * k + 7)) & 1) pP[p++] = ((x + k) << 8) | ((H >> (8 * k)) & 0xFF);
}

// Packs a block: w = its 16 elements; L = the 12 words of low bytes, C = the 2 words of codes, Bs = its base.
// x = slice index of w[0] (piece a of the block starts at x + 128 * a).
template <typename Cx>
ZBF void zrPackBlock(Cx& cx, const uint32_t* w, uint32_t* L, uint32_t* C, uint32_t& Bs, uint32_t* pP, int cap,
                     uint32_t x, bool& dead) {
  uint32_t m = 0;
  ZB_UNROLL
  for (int i = 0; i < 16; i++) {
    // inf / nan (h = 0x7f) do not move the window: they are escapes, the other elements of the block still fit
    uint32_t a = w[i] & 0x7FFFFFFFu;
    a = a < 0x7F000000u ? a : 0;
    m = m > a ? m : a;
  }
  uint32_t hm = m >> 24;
  hm = hm < 6 ? 6 : hm;  // 6 .. 0x7e
  Bs = hm - 6;
  // v = h - hm + 0x7e (0 .. 0xf7, no carry between the bytes): 0x78 + c, c = 0 .. 6, for the elements that fit
  const uint32_t Kc = ZB_K(0x7E - hm);
  uint32_t Hc[4], E[4], Hs[4];
  ZB_UNROLL
  for (int a = 0; a < 4; a++) {
    const uint32_t* p = w + 4 * a;
    L[3 * a] = (p[0] & 0xFFFFFFu) | (p[1] << 24);
    L[3 * a + 1] = ((p[1] >> 8) & 0xFFFFu) | (p[2] << 16);
    L[3 * a + 2] = ((p[2] >> 16) & 0xFFu) | (p[3] << 8);
    const uint32_t H = (p[0] >> 24) | ((p[1] >> 24) << 8) | ((p[2] >> 24) << 16) | (p[3] & 0xFF000000u);
    const uint32_t v = (H & ZB_K(0x7F)) + Kc;
    const uint32_t tv = (v + ZB_K(0x08)) & ~(v + ZB_K(0x01)) & ZB_K(0x80);   // 0x80: fits, 0x78 <= v <= 0x7e
    const uint32_t vm = tv | (tv - (tv >> 7));                               // 0xff: fits
    const uint32_t nz = (((H & ZB_K(0x7F)) + ZB_K(0x7F)) | H) & ZB_K(0x80);  // 0x80: H != 0
    Hc[a] = (v & ZB_K(0x07) & vm) | (ZB_K(0x07) & ~vm) | (((H & vm) | (nz & ~vm)) & ZB_K(0x80));
    E[a] = nz & ~vm;
    Hs[a] = H;
  }
  C[0] = (Hc[0] & ZB_K(0x87)) | ((Hc[1] & ZB_K(0x07)) << 4) | ((Hc[1] >> 4) & ZB_K(0x08));
  C[1] = (Hc[2] & ZB_K(0x87)) | ((Hc[3] & ZB_K(0x07)) << 4) | ((Hc[3] >> 4) & ZB_K(0x08));
  if (E[0] | E[1] | E[2] | E[3]) {
    ZB_UNROLL
    for (int a = 0; a < 4; a++)
      if (E[a]) zrEsc(cx, pP, cap, x + 128 * a, E[a], Hs[a], dead);
  }
}

// 4 codes (c: bits 0..2 of every byte, s: bit 7) -> 4 top bytes; esc collects the escapes (bit 7 of their byte)
ZBF uint32_t zrCodeH(uint32_t c, uint32_t s, uint32_t Kb, uint32_t& esc) {
  const uint32_t t = ((c + ZB_K(0x01)) & ZB_K(0x08)) << 4;  // 0x80: c == 7
  const uint32_t im = t | (t - (t >> 7));                   // 0xff: c == 7
  esc |= s & im;
  return ((Kb + c) | s) & ~im;
}
// The top bytes of a group, 16 words (piece a in word a), from its codes C (8 words) and bases B4.
// Returns non zero when the group has escapes: their bytes are 0 in H.
ZBF uint32_t zrGroupH(const uint32_t* C, uint32_t B4, uint32_t* H) {
  uint32_t esc = 0;
  ZB_UNROLL
  for (int q = 0; q < 8; q++) {
    const uint32_t Kb = ZB_K((B4 >> (8 * (q >> 1))) & 0xFF);
    const uint32_t c = C[q];
    H[2 * q] = zrCodeH(c & ZB_K(0x07), c & ZB_K(0x80), Kb, esc);
    H[2 * q + 1] = zrCodeH((c >> 4) & ZB_K(0x07), (c << 4) & ZB_K(0x80), Kb, esc);
  }
  return esc;
}
// Puts the top bytes of the escapes of group g into H: reads the np patches of the slot pk, 8 loads at a time and
// no branch between them. (One load and a branch on it per patch made every thread that has an escape wait for np
// loads one after the other, and its warp and the slice with it: 59 us per slice on the ranks that add and pack,
// runs/rdznccl_r2; 45 us with the batches, runs/rdznccl_q3.)
ZBF void zrFix(const void* pk, const ZrLay& l, int g, int np, uint32_t* H) {
  const uint32_t* pP = (const uint32_t*)((const char*)pk + l.offP);
  for (int i = 0; i < np; i += 8) {
    uint32_t e[8];
    ZB_UNROLL
    for (int k = 0; k < 8; k++) e[k] = ZB_LD32(pP + (i + k < np ? i + k : np - 1));
    ZB_UNROLL
    for (int k = 0; k < 8; k++) {
      const uint32_t b = (e[k] >> 8) << 2;  // byte offset of the element in the slice
      if ((int)(((b >> 13) << 5) | ((b & 511) >> 4)) != g) continue;
      const uint32_t a = (b & 8191) >> 9, sh = 2 * (b & 12);
      const uint32_t mk = 0xFFu << sh, val = (e[k] & 0xFF) << sh;
      ZB_UNROLL
      for (uint32_t j = 0; j < 16; j++) H[j] = j == a ? (H[j] & ~mk) | val : H[j];
    }
  }
}
// The 16 elements of a block from its 12 words of low bytes and its 4 words of top bytes
ZBF void zrWords(const uint32_t* L, const uint32_t* H, uint32_t* w) {
  ZB_UNROLL
  for (int a = 0; a < 4; a++) {
    const uint32_t l0 = L[3 * a], l1 = L[3 * a + 1], l2 = L[3 * a + 2], h = H[a];
    w[4 * a] = (l0 & 0xFFFFFFu) | (h << 24);
    w[4 * a + 1] = (l0 >> 24) | ((l1 & 0xFFFFu) << 8) | ((h & 0xFF00u) << 16);
    w[4 * a + 2] = (l1 >> 16) | ((l2 & 0xFFu) << 16) | ((h & 0xFF0000u) << 8);
    w[4 * a + 3] = (l2 >> 8) | (h & 0xFF000000u);
  }
}

// One slice of U bytes on one rank. Cx as in zc_brz.h (the shared counter must be 0 on entry when Out).
//   In:  1 = `in` is a packed slot with npIn patches (the partial sum of the ranks before); 0 = no input (the first
//        rank of the ring)
//   Out: 1 = pack the result into the slot `out`; returns the number of patches, or -1 when the escapes do not fit
//        (`out` then holds garbage: redo the slice with Out = 0 to out + ZB_HDR).
//        0 = write the result raw to `out` (the user output on the root); returns 0.
//   src: the slice of the local input, added to the input slot. Al: src (and out when !Out) are 16-byte aligned.
// Pre = 1: PreMulSum (reduce AVG), the local input `src` is scaled by `mul` before it is added (as the
// pre-op of FuncPreMulSum does for the first source); Pre = 0 (Sum): `mul` is unused.
template <int In, int Out, int Al, int Pre = 0, typename Cx>
ZBF int zrSlice(Cx& cx, const void* in, int npIn, const void* src, void* out, int U, int slot, float mul = 1.0f) {
  const ZrLay l = zrLay(U);
  const int cap = Out ? zrCap(l, U, slot) : 0;
  const int W = cx.nworkers;
  const char* ib = (const char*)in;
  char* ob = (char*)out;
  uint32_t* pP = (uint32_t*)(ob + l.offP);
  bool dead = false;
  for (int g = cx.tid; g < l.G; g += W) {
    if (Out && (dead || cx.count() > cap)) break;
    uint32_t H[16];
    if (In) {
      uint32_t C[8];
      const char* pC = ib + zrOffC(l, g);
      ZB_LD4(pC, C);
      ZB_LD4(pC + 512, C + 4);
      const uint32_t B4 = ZB_LD32(ib + ZB_HDR + 4 * g);
      if (zrGroupH(C, B4, H)) zrFix(in, l, g, npIn, H);
    }
    const char* s = (const char*)src + zrOffD(g);
    const char* pLi = ib + zrOffL(l, g);
    char* pLo = ob + zrOffL(l, g);
    char* d = ob + zrOffD(g);
    uint32_t Co[8], Bo = 0;
    ZB_UNROLL
    for (int t = 0; t < 4; t++) {
      uint32_t w[16];
      ZB_UNROLL
      for (int a = 0; a < 4; a++) zrGet<Al>(s + 512 * (4 * t + a), w + 4 * a);
      if (Pre) {
        ZB_UNROLL
        for (int i = 0; i < 16; i++) w[i] = ZR_MUL(w[i], mul);
      }
      if (In) {
        uint32_t Li[12], r[16];
        ZB_UNROLL
        for (int u = 0; u < 3; u++) ZB_LD4(pLi + 512 * (3 * t + u), Li + 4 * u);
        zrWords(Li, H + 4 * t, r);
        ZB_UNROLL
        for (int i = 0; i < 16; i++) w[i] = ZR_ADD(w[i], r[i]);
      }
      if (Out) {
        uint32_t Lo[12], b;
        zrPackBlock(cx, w, Lo, Co + 2 * t, b, pP, cap, (uint32_t)(zrOffD(g) >> 2) + 512 * t, dead);
        Bo |= b << (8 * t);
        ZB_UNROLL
        for (int u = 0; u < 3; u++)
          ZB_ST4(pLo + 512 * (3 * t + u), Lo[4 * u], Lo[4 * u + 1], Lo[4 * u + 2], Lo[4 * u + 3]);
      } else {
        ZB_UNROLL
        for (int a = 0; a < 4; a++)
          zbPut<Al>(d + 512 * (4 * t + a), w[4 * a], w[4 * a + 1], w[4 * a + 2], w[4 * a + 3]);
      }
    }
    if (Out) {
      char* pC = ob + zrOffC(l, g);
      ZB_ST4(pC, Co[0], Co[1], Co[2], Co[3]);
      ZB_ST4(pC + 512, Co[4], Co[5], Co[6], Co[7]);
      *(uint32_t*)(ob + ZB_HDR + 4 * g) = Bo;
    }
  }
  // the tail, raw: 16-byte pieces, then single elements
  const size_t t0 = (size_t)(l.G >> 5) * 8192;
  const char* st = (const char*)src + t0;
  const char* it = ib + l.offT;
  char* ot = Out ? ob + l.offT : ob + t0;
  const int tp = l.tail >> 4;
  for (int i = cx.tid; i < tp; i += W) {
    uint32_t w[4];
    zrGet<Al>(st + 16 * i, w);
    if (Pre) {
      ZB_UNROLL
      for (int k = 0; k < 4; k++) w[k] = ZR_MUL(w[k], mul);
    }
    if (In) {
      uint32_t r[4];
      ZB_LD4(it + 16 * i, r);
      ZB_UNROLL
      for (int k = 0; k < 4; k++) w[k] = ZR_ADD(w[k], r[k]);
    }
    if (Out) {
      ZB_ST4(ot + 16 * i, w[0], w[1], w[2], w[3]);
    } else {
      zbPut<Al>(ot + 16 * i, w[0], w[1], w[2], w[3]);
    }
  }
  for (int i = 4 * tp + cx.tid; i < (l.tail >> 2); i += W) {
    uint32_t w = zrGetW<Al>(st + 4 * i);
    if (Pre) w = ZR_MUL(w, mul);
    if (In) w = ZR_ADD(w, ZB_LD32(it + 4 * i));
    if (Out) {
      *(uint32_t*)(ot + 4 * i) = w;
    } else {
      zrPutW<Al>(ot + 4 * i, w);
    }
  }
  if (!Out) return 0;
  cx.sync();
  const int c = cx.count();
  if (c > cap) return -1;
  if (cx.tid == 0) *(uint64_t*)out = 1ull | ((uint64_t)(uint32_t)c << 32);
  return c;
}

#endif
