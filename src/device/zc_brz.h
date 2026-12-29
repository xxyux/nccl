// zc brz: lossless fixed-rate packer for 16-bit elements (bf16 / fp16 / any 16-bit data), used inside the ring
// broadcast kernel (prims_simple.h). Plain 32-bit arithmetic and byte permutes only, so the same code compiles on
// the host for the unit test (code/bench/brz/brz_test.cc).
//
// A slice of U bytes is cut in hunks of 4096 bytes, NH = U / 4096; the remaining U % 4096 bytes are the tail.
// A hunk holds 32 groups of 64 elements: group i of a hunk is the 8 16-byte pieces at 512 * j + 16 * i, j = 0..7,
// so that the 32 threads of a warp, one group each, read or write 512 contiguous bytes with every instruction
// (the access pattern of reduceCopy). Every element is split in its low byte L and its high byte H (for bf16:
// sign + the 7 upper exponent bits, h = H & 0x7f). Per group one byte Bm; an element is coded in 4 bits, the sign
// and e = h - Bm, when 0 <= e <= 7; the others are escapes, their H byte goes to a patch (their code is garbage).
// Bm is picked from a sample of the group (the largest h of 16 elements, plus one, minus 7; at least 0).
// A slice with more escapes than 1/256 of its elements is sent raw.
// Packed slot (the transport slot of the slice, `slot` bytes), G = 32 * NH groups:
//   [0, 512)      header (ZB_HDR), u64 word 0 = mode (1 packed, 0 raw) | patches << 32
//   [512, offL)   Bm, one byte per group, padded to 512 bytes
//   [offL, offC)  L bytes, 2048 per hunk: group i has the 4 pieces at 512 * u + 16 * i, piece u = the L bytes of
//                 elements 16u..16u+15 of the group, in order
//   [offC, offT)  codes, 1024 per hunk: group i has the 2 pieces at 512 * u + 16 * i, piece u = the codes of elements
//                 32u..32u+31: byte 4q + k = s | e of element 8q + k (bit 7, bits 0..2) and of element 8q + 4 + k
//                 (bit 3, bits 4..6)
//   [offT, offP)  tail bytes, raw, padded to 8
//   [offP, ...)   patches, u32 = element index in the slice << 8 | H
// A raw slot is the header followed by the U bytes. The slice must leave room for the header: U <= slot - 512.
// Lossless for any data: a slice with too many escapes is sent raw.
#ifndef NCCL_ZC_BRZ_H_
#define NCCL_ZC_BRZ_H_

#include <stdint.h>
#include <stddef.h>

#if defined(__CUDACC__)
#define ZBF __device__ __forceinline__
#define ZB_UNROLL _Pragma("unroll")
// 16-byte accesses like reduceCopy; volatile loads because the transport buffers are written by other devices
#define ZB_LD4(p, w) \
  { \
    BytePack<16> zbt_ = ld_volatile_global<16>(cvta_to_global(p)); \
    (w)[0] = (uint32_t)zbt_.u64[0]; \
    (w)[1] = (uint32_t)(zbt_.u64[0] >> 32); \
    (w)[2] = (uint32_t)zbt_.u64[1]; \
    (w)[3] = (uint32_t)(zbt_.u64[1] >> 32); \
  }
#define ZB_ST4(p, w0, w1, w2, w3) \
  { \
    BytePack<16> zbt_; \
    zbt_.u64[0] = (uint64_t)(w0) | ((uint64_t)(w1) << 32); \
    zbt_.u64[1] = (uint64_t)(w2) | ((uint64_t)(w3) << 32); \
    st_global<16>(cvta_to_global(p), zbt_); \
  }
#define ZB_LD8(p) ((uint32_t)ld_volatile_global<1>(cvta_to_global(p)).native)
#define ZB_LD32(p) ((uint32_t)ld_volatile_global<4>(cvta_to_global(p)).native)
#define ZB_LD64(p) (ld_volatile_global((uint64_t*)(p)))
// 4 of the 8 bytes of x (0..3) and y (4..7): nibble i of s picks output byte i
#define ZB_PERM(x, y, s) __byte_perm(x, y, s)
#define ZB_POPC(x) __popc(x)
#else
#define ZBF static inline
#define ZB_UNROLL
#define ZB_LD4(p, w) \
  { \
    for (int zbi_ = 0; zbi_ < 4; zbi_++) (w)[zbi_] = ((const uint32_t*)(p))[zbi_]; \
  }
#define ZB_ST4(p, w0, w1, w2, w3) \
  { \
    ((uint32_t*)(p))[0] = w0; \
    ((uint32_t*)(p))[1] = w1; \
    ((uint32_t*)(p))[2] = w2; \
    ((uint32_t*)(p))[3] = w3; \
  }
#define ZB_LD8(p) ((uint32_t) * (const uint8_t*)(p))
#define ZB_LD32(p) (*(const uint32_t*)(p))
#define ZB_LD64(p) (*(const uint64_t*)(p))
static inline uint32_t zbPermHost(uint32_t x, uint32_t y, uint32_t s) {
  const uint64_t v = x | ((uint64_t)y << 32);
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) r |= (uint32_t)((v >> (8 * ((s >> (4 * i)) & 7))) & 0xFF) << (8 * i);
  return r;
}
#define ZB_PERM(x, y, s) zbPermHost(x, y, s)
#define ZB_POPC(x) __builtin_popcount(x)
#endif

// Header and padding of the per-group bytes: 512, so that every plane (and a raw payload) starts on a multiple of
// 512 bytes in the slot, the span of one access of a warp. With 64 the stores to the next rank's slot were slower
// (measured, runs/brznccl_h2: raw slices +6% at 64 channels against plain, packed ones 3 .. 5% slower than now).
#ifndef ZB_HDR
#define ZB_HDR 512
#endif
#ifndef ZB_BPAD
#define ZB_BPAD 512
#endif
#define ZB_MINBYTES 4096
#define ZB_K(b) (0x01010101u * (uint32_t)(b))

struct ZbLay {
  int G, tail;
  int offL, offC, offT, offP;
};

ZBF ZbLay zbLay(int U) {
  ZbLay l;
  l.G = (U >> 12) << 5;
  l.tail = U & 4095;
  l.offL = ZB_HDR + ((l.G + ZB_BPAD - 1) & ~(ZB_BPAD - 1));
  l.offC = l.offL + 64 * l.G;
  l.offT = l.offC + 32 * l.G;
  l.offP = l.offT + ((l.tail + 7) & ~7);
  return l;
}
// Most patches a packed slice may carry: 1/256 of the elements (1.6% more bytes), and they must fit the slot.
// A patch costs an atomic add where it is packed and a load and a store of its own on every hop; a slice with
// more of them is cheaper sent raw.
ZBF int zbCap(const ZbLay& l, int U, int slot) {
  int a = U >> 9, b = (slot - l.offP) >> 2;
  return b < 0 ? 0 : (a < b ? a : b);
}
ZBF int zbWire(const ZbLay& l, int np) { return l.offP + 4 * np; }
// byte offsets of the pieces of group g: raw data (8 pieces), L plane (4), code plane (2); the pieces are 512 apart
ZBF size_t zbOffD(int g) { return (size_t)(g >> 5) * 4096 + (g & 31) * 16; }
ZBF size_t zbOffL(const ZbLay& l, int g) { return l.offL + (size_t)(g >> 5) * 2048 + (g & 31) * 16; }
ZBF size_t zbOffC(const ZbLay& l, int g) { return l.offC + (size_t)(g >> 5) * 1024 + (g & 31) * 16; }

// The escapes among 4 elements, x = slice index of the first: byte k of e is non zero when element x + k is one,
// byte k of H is its high byte. They take their patch slots with one atomic add; when they do not fit below cap
// nothing is written, the shared counter ends above cap (the slice is given up) and dead is set: this thread stops
// counting.
template <typename Cx>
ZBF void zbEsc(Cx& cx, uint32_t* pP, int cap, uint32_t x, uint32_t e, uint32_t H, bool& dead) {
  if (dead) return;
  const int n = ZB_POPC((e | (e >> 1) | (e >> 2) | (e >> 3) | (e >> 4)) & ZB_K(0x08));
  int p = cx.add(n);
  if (p + n > cap) {
    dead = true;
    return;
  }
  for (int k = 0; k < 4; k++)
    if ((e >> (8 * k)) & 0xFF) pP[p++] = ((x + k) << 8) | ((H >> (8 * k)) & 0xFF);
}

// Packs group g of the slice src into the slot pk; out = optional second copy of the raw bytes.
template <typename Cx>
ZBF void zbPackGroup(Cx& cx, const void* src, void* out, void* pk, const ZbLay& l, int g, int cap, bool& dead) {
  const char* s = (const char*)src + zbOffD(g);
  char* o = out ? (char*)out + zbOffD(g) : nullptr;
  uint32_t W[32], L[16], H[16], m = 0;
  // all the loads before the first store: a load that follows a store cannot be issued early (the pointers may
  // alias), the thread would wait for every load in turn (measured: 42 instead of 13 us per slice with out != src)
  ZB_UNROLL
  for (int j = 0; j < 8; j++) ZB_LD4(s + 512 * j, W + 4 * j);
  if (o) {
    ZB_UNROLL
    for (int j = 0; j < 8; j++) ZB_ST4(o + 512 * j, W[4 * j], W[4 * j + 1], W[4 * j + 2], W[4 * j + 3]);
  }
  ZB_UNROLL
  for (int j = 0; j < 8; j++) {
    const uint32_t* w = W + 4 * j;
    L[2 * j] = ZB_PERM(w[0], w[1], 0x6420);
    H[2 * j] = ZB_PERM(w[0], w[1], 0x7531);
    L[2 * j + 1] = ZB_PERM(w[2], w[3], 0x6420);
    H[2 * j + 1] = ZB_PERM(w[2], w[3], 0x7531);
    // the sample: elements 3 and 7 of every piece (as integers the words compare by their top byte first)
    uint32_t a = H[2 * j] & ZB_K(0x7F), b = H[2 * j + 1] & ZB_K(0x7F);
    m = m > a ? m : a;
    m = m > b ? m : b;
  }
  char* pL = (char*)pk + zbOffL(l, g);
  ZB_UNROLL
  for (int u = 0; u < 4; u++) ZB_ST4(pL + 512 * u, L[4 * u], L[4 * u + 1], L[4 * u + 2], L[4 * u + 3]);
  uint32_t B = (m >> 24) + 1;
  B = B > 0x7F ? 0x7F : (B < 7 ? 7 : B);
  ((uint8_t*)pk)[ZB_HDR + g] = (uint8_t)(B - 7);
  // v = h + 0x7f - B: 0x78 + e for the elements that fit
  const uint32_t Kc = ZB_K(0x7F - B);
  uint32_t C[8];
  uint32_t* pP = (uint32_t*)((char*)pk + l.offP);
  // piece j holds elements e0 + 256 * j .. + 7 of the slice
  const uint32_t e0 = (uint32_t)(zbOffD(g) >> 1);
  ZB_UNROLL
  for (int j = 0; j < 8; j++) {
    const uint32_t Ha = H[2 * j], Hb = H[2 * j + 1];
    const uint32_t va = (Ha & ZB_K(0x7F)) + Kc, vb = (Hb & ZB_K(0x7F)) + Kc;
    const uint32_t ea = (va ^ ZB_K(0x78)) & ZB_K(0xF8), eb = (vb ^ ZB_K(0x78)) & ZB_K(0xF8);
    C[j] = (va & ZB_K(0x07)) | (Ha & ZB_K(0x80)) | ((vb & ZB_K(0x07)) << 4) | ((Hb >> 4) & ZB_K(0x08));
    if (ea | eb) {
      if (ea) zbEsc(cx, pP, cap, e0 + 256 * j, ea, Ha, dead);
      if (eb) zbEsc(cx, pP, cap, e0 + 256 * j + 4, eb, Hb, dead);
    }
  }
  char* pC = (char*)pk + zbOffC(l, g);
  ZB_ST4(pC, C[0], C[1], C[2], C[3]);
  ZB_ST4(pC + 512, C[4], C[5], C[6], C[7]);
}

template <int Al>
ZBF void zbPut(void* dst, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  if (Al == 4) {  // rdz2: word-aligned fp32 views, not necessarily vector aligned
    uint32_t* d = (uint32_t*)dst;
    d[0] = w0; d[1] = w1; d[2] = w2; d[3] = w3;
  } else if (Al) {
    ZB_ST4(dst, w0, w1, w2, w3);
  } else {
    uint8_t* d = (uint8_t*)dst;
    ZB_UNROLL
    for (int k = 0; k < 4; k++) {
      d[k] = (uint8_t)(w0 >> (8 * k));
      d[4 + k] = (uint8_t)(w1 >> (8 * k));
      d[8 + k] = (uint8_t)(w2 >> (8 * k));
      d[12 + k] = (uint8_t)(w3 >> (8 * k));
    }
  }
}

// The packed form of group g of the slot pk: only loads.
ZBF void zbLoadGroup(const void* pk, const ZbLay& l, int g, uint32_t* L, uint32_t* C, uint32_t& Bm) {
  Bm = ZB_LD8((const uint8_t*)pk + ZB_HDR + g);
  const char* pL = (const char*)pk + zbOffL(l, g);
  const char* pC = (const char*)pk + zbOffC(l, g);
  ZB_UNROLL
  for (int u = 0; u < 4; u++) ZB_LD4(pL + 512 * u, L + 4 * u);
  ZB_LD4(pC, C);
  ZB_LD4(pC + 512, C + 4);
}
// Writes group g, loaded by zbLoadGroup: unpacked to the slice dst (Al: dst is 16-byte aligned) and, with Fwd, as
// it came to the slot fw. Only stores.
template <int Fwd, int Al>
ZBF void zbEmitGroup(void* fw, void* dst, const ZbLay& l, int g, const uint32_t* L, const uint32_t* C, uint32_t Bm) {
  if (Fwd) {
    ((uint8_t*)fw)[ZB_HDR + g] = (uint8_t)Bm;
    char* fL = (char*)fw + zbOffL(l, g);
    char* fC = (char*)fw + zbOffC(l, g);
    ZB_UNROLL
    for (int u = 0; u < 4; u++) ZB_ST4(fL + 512 * u, L[4 * u], L[4 * u + 1], L[4 * u + 2], L[4 * u + 3]);
    ZB_ST4(fC, C[0], C[1], C[2], C[3]);
    ZB_ST4(fC + 512, C[4], C[5], C[6], C[7]);
  }
  const uint32_t Kb = ZB_K(Bm);
  char* d = (char*)dst + zbOffD(g);
  ZB_UNROLL
  for (int j = 0; j < 8; j++) {
    const uint32_t c = C[j];
    const uint32_t Ha = Kb + (c & ZB_K(0x87));
    const uint32_t Hb = Kb + (((c >> 4) & ZB_K(0x07)) | ((c << 4) & ZB_K(0x80)));
    const uint32_t La = L[2 * j], Lb = L[2 * j + 1];
    zbPut<Al>(d + 512 * j, ZB_PERM(La, Ha, 0x5140), ZB_PERM(La, Ha, 0x7362), ZB_PERM(Lb, Hb, 0x5140),
              ZB_PERM(Lb, Hb, 0x7362));
  }
}

// Cx: the calling thread among its co-workers. Members: tid, nworkers, count() (patch slots taken so far, shared),
// add(v) (atomic add to the shared counter, returns the old value), sync() (barrier of the workers).
// The shared counter must be 0 on entry.

// Packs the slice src[0, U) into the slot pk (and copies it to out when out != nullptr). src, out 16-byte aligned.
// Returns the number of patches, or -1 when the escapes do not fit: pk then holds garbage, send the slice raw.
template <typename Cx>
ZBF int zbPackSlice(Cx& cx, const void* src, void* out, void* pk, int U, int slot) {
  const ZbLay l = zbLay(U);
  const int cap = zbCap(l, U, slot);
  const int W = cx.nworkers;
  uint8_t* pb = (uint8_t*)pk;
  bool dead = false;
  for (int g = cx.tid; g < l.G; g += W) {
    if (dead || cx.count() > cap) break;
    zbPackGroup(cx, src, out, pk, l, g, cap, dead);
  }
  // the tail: 16-byte pieces, then single bytes
  const size_t t0 = (size_t)(l.G >> 5) * 4096;
  const int tp = l.tail >> 4;
  for (int i = cx.tid; i < tp; i += W) {
    uint32_t w[4];
    ZB_LD4((const char*)src + t0 + 16 * i, w);
    ZB_ST4(pb + l.offT + 16 * i, w[0], w[1], w[2], w[3]);
    if (out) ZB_ST4((char*)out + t0 + 16 * i, w[0], w[1], w[2], w[3]);
  }
  for (int i = 16 * tp + cx.tid; i < l.tail; i += W) {
    uint8_t v = (uint8_t)ZB_LD8((const uint8_t*)src + t0 + i);
    pb[l.offT + i] = v;
    if (out) ((uint8_t*)out)[t0 + i] = v;
  }
  cx.sync();
  const int c = cx.count();
  if (c > cap) return -1;
  if (cx.tid == 0) *(uint64_t*)pk = 1ull | ((uint64_t)(uint32_t)c << 32);
  return c;
}

// Reads the header of the slot pk. Raw: returns -1, nothing is written. Packed: unpacks it to dst[0, U), with Fwd
// copies the slot to fw, returns the number of patches.
template <int Fwd, typename Cx>
ZBF int zbUnpackSlice(Cx& cx, const void* pk, void* fw, void* dst, int U) {
  const ZbLay l = zbLay(U);
  const int W = cx.nworkers;
  const uint8_t* pb = (const uint8_t*)pk;
  uint8_t* fb = (uint8_t*)fw;
  const bool al = ((uintptr_t)dst & 15) == 0;
  int g = cx.tid;
  const uint64_t h = ZB_LD64(pk);
  if ((h & 0xFF) != 1) return -1;
  const int np = (int)(h >> 32);
  // Loads at the top of the loop. (With the loads of the next group at the bottom, to have the first ones go out
  // together with the header's, every receiver was 6 us per slice slower: measured, runs/redprof_brzvar1.)
  if (al) {
    for (; g < l.G; g += W) {
      uint32_t L[16], C[8], Bm;
      zbLoadGroup(pk, l, g, L, C, Bm);
      zbEmitGroup<Fwd, 1>(fw, dst, l, g, L, C, Bm);
    }
  } else {
    for (; g < l.G; g += W) {
      uint32_t L[16], C[8], Bm;
      zbLoadGroup(pk, l, g, L, C, Bm);
      zbEmitGroup<Fwd, 0>(fw, dst, l, g, L, C, Bm);
    }
  }
  const size_t t0 = (size_t)(l.G >> 5) * 4096;
  const int tp = l.tail >> 4;
  for (int i = cx.tid; i < tp; i += W) {
    uint32_t w[4];
    ZB_LD4(pb + l.offT + 16 * i, w);
    if (Fwd) ZB_ST4(fb + l.offT + 16 * i, w[0], w[1], w[2], w[3]);
    if (al) zbPut<1>((char*)dst + t0 + 16 * i, w[0], w[1], w[2], w[3]);
    else zbPut<0>((char*)dst + t0 + 16 * i, w[0], w[1], w[2], w[3]);
  }
  for (int i = 16 * tp + cx.tid; i < l.tail; i += W) {
    uint8_t v = (uint8_t)ZB_LD8(pb + l.offT + i);
    if (Fwd) fb[l.offT + i] = v;
    ((uint8_t*)dst)[t0 + i] = v;
  }
  if (Fwd && cx.tid == 0) *(uint64_t*)fw = h;
  if (np > 0) {
    const uint32_t* pP = (const uint32_t*)(pb + l.offP);
    cx.sync(); // the patched bytes were written (as garbage) by other threads
    for (int i = cx.tid; i < np; i += W) {
      uint32_t e = ZB_LD32(pP + i);
      if (Fwd) ((uint32_t*)(fb + l.offP))[i] = e;
      ((uint8_t*)dst)[2 * (size_t)(e >> 8) + 1] = (uint8_t)e;
    }
  }
  return np;
}

#endif
