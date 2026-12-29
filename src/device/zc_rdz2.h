// zc rdz2: second lossless packer for the fp32 partial sums of a ring reduce (SUM), used inside the ring reduce
// kernel (prims_simple.h, ZC_RDZ=2). Same roles, hunks and groups as zc_rdz.h; what is new:
//   - no patch list: a block whose top bytes do not fit the window sends them raw (an "escape block"), so a
//     receiving thread never scans a list;
//   - the low bits that are zero in a whole block are not sent. A partial sum of bf16-exact addends has few
//     significant bits (code/bench/brz/grad_fmt.py: 9 .. 16 of the 24 low bits are zero on average);
//   - a thread loads everything a block needs before it computes on it;
//   - every store or load instruction of a warp covers adjacent bytes: an instruction whose 32 accesses are spread
//     over many cache lines costs several times more, most of all when the slot is in the memory of the next
//     card (code/bench/brz/rdz2_kbench.cu, PATTERN).
//
// A slice of U bytes (U % 4 == 0) is cut in hunks of 8192 bytes, NH = U / 8192; the remaining U % 8192 bytes are
// the tail. A hunk holds 32 groups of 64 elements: group i of a hunk is the 16 16-byte pieces at 512 * j + 16 * i,
// j = 0..15. The 32 threads of a warp work on the 32 groups of one hunk at the same time (the number of workers
// must be a multiple of 32). A group is 4 blocks of 16 elements (pieces 4t .. 4t+3).
// An element is H (top byte: sign + the 7 upper exponent bits), M2 (byte 2) and its low 16 bits. Per block:
//   Bs  1 byte, the base of the window of H, as in zc_rdz.h: max(hm, 6) - 6, hm = the largest H & 0x7f (at most 0x7e)
//   T   1 byte: bits 0..3 = kp / 2, bit 7 = escape block. kp = 16 - te, te = the number of low bits that are zero
//       in all 16 elements, rounded down to an even number, at most 16 (0 in an escape block)
//   codes, 4 bits per element: sign and c = (H & 0x7f) - Bs when 0 <= c <= 6; c = 7 stands for H & 0x7f == 0.
//       A block with any other H is an escape block: its 16 H bytes are sent as they are (one 16-byte piece, the
//       two code words of the block hold the place of that piece)
//   M2, 16 bytes, always
//   the low 16 bits >> te, kp bits per element:
//       kp == 16:      two 16-byte pieces, the low bytes and the high bytes
//       8 <= kp < 16:  one piece (the low bytes) + R: the 16 fields of b = kp - 8 bits, b / 2 words
//       kp < 8:        R: 16 fields of b = kp bits, b / 2 words
// Packed slot (the transport slot of the slice, `slot` bytes), G = 32 * NH groups:
//   [0, 512)      header (ZB_HDR), u64 word 0 = mode (2 packed, 0 raw) | units << 32
//   [offM, offD)  u64 per group: Bs of its 4 blocks (bytes 0..3), T of its 4 blocks (bytes 4..7); padded to 512
//   [offD, offB)  u32 per hunk: where its variable part starts, in units of 16 bytes from offP; padded to 512
//   [offB, offC)  M2, 2048 per hunk: group i has the 4 pieces at 512 * t + 16 * i, t = block
//   [offC, offT)  codes, 1024 per hunk: group i has the 2 pieces at 512 * u + 16 * i, 8 bytes per block, as zc_rdz.h
//   [offT, offP)  tail bytes, raw, padded to 16
//   [offP, ...)   variable parts, allocated in units of 16 bytes by an atomic counter (one add per hunk, and one
//                 per escape block). The part of a hunk: first its R words, block by block (t = 0..3) and, in a
//                 block, group by group; padded to 16 bytes; then 8 runs of 16-byte pieces: the low-byte pieces of
//                 block 0 of the groups that have one, in group order, the high-byte pieces of block 0, the low-byte
//                 pieces of block 1, ... A thread finds its places with the other threads of its warp: a prefix
//                 sum of the word counts (Cx::scan) and, per run, the lanes that have a piece (Cx::ballot).
// A raw slot is the header followed by the U bytes. Lossless for any data: a slice whose packed form would be
// longer than the raw bytes is sent raw.
#ifndef NCCL_ZC_RDZ2_H_
#define NCCL_ZC_RDZ2_H_

#include "zc_rdz.h"

// The accesses of this file as ZB_LD4 etc. (volatile loads, compiler barriers), but on generic addresses: no
// generic-to-global conversion per access.
#if defined(__CUDA_ARCH__)
#define ZR2_LD4(p, w)                                                                                            \
  asm volatile("ld.volatile.v4.u32 {%0,%1,%2,%3}, [%4];"                                                       \
               : "=r"((w)[0]), "=r"((w)[1]), "=r"((w)[2]), "=r"((w)[3]) : "l"((const void*)(p)) : "memory")
#define ZR2_ST4(p, w0, w1, w2, w3)                                                                               \
  asm volatile("st.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"((void*)(p)), "r"(w0), "r"(w1), "r"(w2), "r"(w3) : "memory")
#define ZR2_LD32(p) zr2Ld32((const void*)(p))
#define ZR2_LD64(p) zr2Ld64((const void*)(p))
ZBF uint32_t zr2Ld32(const void* p) {
  uint32_t v;
  asm volatile("ld.volatile.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
ZBF uint64_t zr2Ld64(const void* p) {
  uint64_t v;
  asm volatile("ld.volatile.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
#else
#define ZR2_LD4 ZB_LD4
#define ZR2_ST4 ZB_ST4
#define ZR2_LD32 ZB_LD32
#define ZR2_LD64 ZB_LD64
#endif
template <int Al>
ZBF void zr2Put(void* dst, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  if (Al == 1) {
    ZR2_ST4(dst, w0, w1, w2, w3);
  } else {
    zbPut<Al>(dst, w0, w1, w2, w3);
  }
}

// Loading ahead (rdz2_kbench.cu, 16 blocks x 512 threads, 96 registers, microseconds per slice of gradients,
// pack / mid / root): none 20.4 / 37.4 / 19.4, one block ahead (ZR2_LOOK) 18.6 / 42.0 / 24.5, also block 0 of the
// thread's next group (ZR2_AHEAD) 19.8 / 48.4 / 36.0. A thread that also unpacks has no registers to spare: what
// is loaded ahead is spilled to the stack. So:
// ZR2_LOOK 1: a rank that only packs loads the local input of a block before the block before it is worked on
// ZR2_AHEAD 1 (not used): block 0 of the next group is loaded while the last block of the group is worked on
#ifndef ZR2_AHEAD
#define ZR2_AHEAD 0
#endif
#ifndef ZR2_LOOK
#define ZR2_LOOK 1
#endif

struct Zr2Lay {
  int G, NH, tail;
  int offM, offD, offB, offC, offT, offP;
};

ZBF Zr2Lay zr2Lay(int U) {
  Zr2Lay l;
  l.NH = U >> 13;
  l.G = l.NH << 5;
  l.tail = U & 8191;
  l.offM = ZB_HDR;
  l.offD = l.offM + ((8 * l.G + ZB_BPAD - 1) & ~(ZB_BPAD - 1));
  l.offB = l.offD + ((4 * l.NH + ZB_BPAD - 1) & ~(ZB_BPAD - 1));
  l.offC = l.offB + 64 * l.G;
  l.offT = l.offC + 32 * l.G;
  l.offP = l.offT + ((l.tail + 15) & ~15);
  return l;
}
// Most 16-byte units the variable parts of a packed slice may take: the packed slot is not longer than the raw
// bytes, and 64 bytes of the slot stay free behind them (some vector loads can read past a block).
ZBF int zr2Cap(const Zr2Lay& l, int U, int slot) {
  int a = (U - l.offP) >> 4, b = (slot - l.offP - 64) >> 4;
  a = a < b ? a : b;
  return a < 0 ? 0 : a;
}
ZBF int zr2Wire(const Zr2Lay& l, int units) { return l.offP + 16 * units; }
// -1: the slot is raw; else the number of units of the packed slot
ZBF int zr2Hdr(const void* pk) {
  const uint64_t h = ZR2_LD64(pk);
  return (h & 0xFF) == 2 ? (int)(h >> 32) : -1;
}

// The R words of the 4 blocks with the T bytes T4, in fields of 8 bits: kp / 2 & 3 (none when kp == 16)
ZBF uint32_t zr2NR(uint32_t T4) { return T4 & 0x03030303u; }
// The sum of 4 fields of 8 bits
ZBF uint32_t zr2Sum4(uint32_t x) {
  const uint32_t y = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  return (y + (y >> 16)) & 0xFFFFu;
}

// max(|a|, |b|, |c|) of three floats, a NaN input gives the canonical NaN
ZBF uint32_t zvMax3(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t d;
  asm("max.NaN.abs.f32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
// every byte: 0xff when its bit 7 is set, else 0
ZBF uint32_t zvSgn(uint32_t x) {
  uint32_t d;
  asm("prmt.b32 %0, %1, 0, 0xBA98;" : "=r"(d) : "r"(x));
  return d;
}

// Packs a block: w = its 16 elements. M2 = 4 words (byte 2 of every element), C = its 2 words of codes, Bs = its
// base, Hw = 4 words (the top bytes, for an escape block), V = 8 words: V[0..3] the low bytes of the kp bits,
// V[4..7] their high bytes (kp == 16) or V[4..6] the R words. Returns the T byte.
template <int Sched = 0>
ZBF uint32_t zr2PackBlock(const uint32_t* w, uint32_t* M2, uint32_t* C, uint32_t* V, uint32_t* Hw, uint32_t& Bs) {
  // max |w| as floats (NaN wins, as the largest pattern of the integer max), and at least 0x06000000: hm >= 6.
  // hm = 0x7f (inf, nan, or exponent >= 0xfe): an element does not fit any window, the block escapes.
  const uint32_t m0 = zvMax3(w[0], w[1], w[2]), m1 = zvMax3(w[3], w[4], w[5]), m2 = zvMax3(w[6], w[7], w[8]);
  const uint32_t m3 = zvMax3(w[9], w[10], w[11]), m4 = zvMax3(w[12], w[13], w[14]), m5 = zvMax3(w[15], 0x06000000u, m0);
  const uint32_t m = zvMax3(zvMax3(m1, m2, m3), m4, m5);
  uint32_t hm = m >> 24;
  const bool forced = hm > 0x7E;
  hm = forced ? 0x7E : hm;
  Bs = hm - 6;
  // v = h - hm + 0x7e (0 .. 0xf7, no carry between the bytes): 0x78 + c, c = 0 .. 6, for the elements that fit
  const uint32_t Kc = ZB_K(0x7E - hm);
  uint32_t A[4], B[4], Hc[4], o = 0, E = 0;
  ZB_UNROLL
  for (int a = 0; a < 4; a++) {
    const uint32_t* p = w + 4 * a;
    A[a] = ZB_PERM(p[0], p[1], 0x5410);  // the low 16 bits of elements 0, 1
    B[a] = ZB_PERM(p[2], p[3], 0x5410);  // of elements 2, 3
    o |= A[a] | B[a];
    const uint32_t X = ZB_PERM(p[0], p[1], 0x7632), Y = ZB_PERM(p[2], p[3], 0x7632);
    M2[a] = ZB_PERM(X, Y, 0x6420);
    const uint32_t H = ZB_PERM(X, Y, 0x7531);
    Hw[a] = H;
    const uint32_t h = H & ZB_K(0x7F);
    // unless forced, h <= hm <= 0x7e: x = h - hm + 0x86 (8 .. 0x86, no carry), bit 7 = fits, x & 7 = c
    const uint32_t x = h + Kc + ZB_K(0x08);
    const uint32_t vm = zvSgn(x);  // 0xff: fits
    Hc[a] = ((x | ~vm) & ZB_K(0x07)) | (H & ZB_K(0x80));
    E |= (h + ZB_K(0x7F)) & ~vm;  // bit 7: does not fit and h != 0
  }
  C[0] = (Hc[0] & ZB_K(0x87)) | ((Hc[1] & ZB_K(0x07)) << 4) | ((Hc[1] >> 4) & ZB_K(0x08));
  C[1] = (Hc[2] & ZB_K(0x87)) | ((Hc[3] & ZB_K(0x07)) << 4) | ((Hc[3] >> 4) & ZB_K(0x08));
  const uint32_t esc = (forced || (E & ZB_K(0x80))) ? 1 : 0;
  const uint32_t o16 = (o | (o >> 16)) & 0xFFFFu;
  uint32_t tz = ZB_POPC(~o16 & (o16 - 1));  // trailing zeros; 32 when o16 == 0
  tz = tz > 16 ? 16 : tz;
  const uint32_t te = esc ? 0 : (tz & ~1u);
  const uint32_t kp = 16 - te;
  const uint32_t a8 = kp >= 8 ? 1 : 0, full = kp == 16 ? 1 : 0;
  const uint32_t b = full ? 0 : kp - 8 * a8;  // 0, 2, 4, 6
  const uint32_t mk = 0x00010001u * (0xFFFFu >> te);
  const uint32_t m2b = (1u << (2 * b)) - 1;
  uint32_t z[4];
  ZB_UNROLL
  for (int a = 0; a < 4; a++) {
    // no mask: the te bits that come down from the upper element are zero in every element
    const uint32_t As = A[a] >> te, Bt = B[a] >> te;
    const uint32_t lo = ZB_PERM(As, Bt, 0x6420), hi = ZB_PERM(As, Bt, 0x7531);
    V[a] = lo;
    V[4 + a] = hi;
    // the 4 bytes of x are fields of b bits: z = the 4 fields one after the other
    const uint32_t x = a8 ? hi : lo;
    const uint32_t y = (x & 0x00FF00FFu) | ((x >> (8 - b)) & (0x00FF00FFu << b));
    // the upper 2b bits of y come down to bit 2b; what comes down from the lower half is below 2b (cut by m2b)
    z[a] = (y & m2b) | ((y >> (16 - 2 * b)) & ~m2b);
  }
  if (!full && (Sched & 4096)) {
    // Each z contains 4*b bits, i.e. 0..3 whole bytes. Unused R words
    // are never stored. Preserve the high piece in V[4..7] when full.
    const uint32_t a = z[0] | (z[1] << (4*b));
    const uint32_t d = z[2] | (z[3] << (4*b));
    V[4] = b == 2 ? a | (d << 16) : a;
    V[5] = b == 6 ? (z[1] >> 8) | (z[2] << 16) : d;
    V[6] = (z[2] >> 16) | (z[3] << 8);
  } else if (!full) {
    const uint64_t A64 = z[0] | ((uint64_t)z[1] << (4 * b)), B64 = z[2] | ((uint64_t)z[3] << (4 * b));
    const uint64_t lo64 = A64 | (B64 << (8 * b));
    V[4] = (uint32_t)lo64;
    V[5] = (uint32_t)(lo64 >> 32);
    V[6] = (uint32_t)((B64 >> 1) >> (63 - 8 * b));
  }
  return (kp >> 1) | (esc << 7);
}

// 4 codes (c: bits 0..2 of every byte, s: bit 7) -> 4 top bytes
ZBF uint32_t zr2CodeH(uint32_t c, uint32_t s, uint32_t Kb) {
  const uint32_t im = zvSgn(c * 16u + ZB_K(0x10));  // 16 * (c + 1) <= 0x80, no carry: 0xff when c == 7
  return ((Kb + c) & ~im) | s;
}
// The 16 elements of a block. C = its 2 words of codes, Bs, T = its bytes, M2 = its 4 words, lo / hi = its pieces
// of low and high bytes, rr = its 3 R words (whatever was loaded where the block has none), He = its top bytes
// when it is an escape block.
template <int Sched = 0>
ZBF void zr2UnpackBlk(const uint32_t* C, uint32_t Bs, uint32_t T, const uint32_t* M2, const uint32_t* lop,
                      const uint32_t* hip, const uint32_t* rr, const uint32_t* He, uint32_t* r) {
  const uint32_t esc = T >> 7, kp = 2 * (T & 0xF), te = 16 - kp;
  const uint32_t a8 = kp >= 8 ? 1 : 0, full = kp == 16 ? 1 : 0;
  const uint32_t b = full ? 0 : kp - 8 * a8;
  // the R words -> 4 words of 4 fields
  const uint32_t m4 = (1u << (4 * b)) - 1, m2 = (1u << (2 * b)) - 1, mb = 0x00010001u * ((1u << b) - 1);
  uint32_t z[4];
  if (Sched & 4096) {
    // Four fields of 1, 2 or 3 bytes. The three-byte case has two
    // cross-word fields: bytes [3..5] and [6..8]. m4=0 for no R run.
    z[0] = rr[0] & m4;
    z[1] = (b == 6 ? ZB_PERM(rr[0],rr[1],0x6543) : rr[0] >> (4*b)) & m4;
    z[2] = (b == 6 ? ZB_PERM(rr[1],rr[2],0x5432) : b == 4 ? rr[1] : rr[0] >> 16) & m4;
    z[3] = (b == 6 ? rr[2] >> 8 : b == 4 ? rr[1] >> 16 : rr[0] >> 24) & m4;
  } else {
    const uint64_t lo64 = rr[0] | ((uint64_t)rr[1] << 32);
    const uint64_t m8 = ((uint64_t)1 << (8 * b)) - 1;
    const uint64_t A64 = lo64 & m8;
    const uint64_t B64 = ((lo64 >> (8 * b)) | (((uint64_t)rr[2] << 1) << (63 - 8 * b))) & m8;
    z[0] = (uint32_t)A64 & m4;
    z[1] = (uint32_t)(A64 >> (4 * b));
    z[2] = (uint32_t)B64 & m4;
    z[3] = (uint32_t)(B64 >> (4 * b));
  }
  const uint32_t Kb = ZB_K(Bs);
  const uint32_t mk = 0x00010001u * ((0xFFFFu << te) & 0xFFFFu);
  ZB_UNROLL
  for (int a = 0; a < 4; a++) {
    const uint32_t y = (z[a] & m2) | ((z[a] >> (2 * b)) << 16);
    const uint32_t x = (y & mb) | ((y & (mb << b)) << (8 - b));
    const uint32_t lo = a8 ? lop[a] : x;
    const uint32_t hi = full ? hip[a] : (a8 ? x : 0);
    // every 16-bit field is below 2^kp: nothing crosses into the upper half
    const uint32_t As = ZB_PERM(lo, hi, 0x5140) << te, Bt = ZB_PERM(lo, hi, 0x7362) << te;
    const uint32_t c = C[a >> 1];
    const uint32_t Hd = (a & 1) ? zr2CodeH((c >> 4) & ZB_K(0x07), (c << 4) & ZB_K(0x80), Kb)
                                : zr2CodeH(c & ZB_K(0x07), c & ZB_K(0x80), Kb);
    const uint32_t H = esc ? He[a] : Hd;
    const uint32_t X = ZB_PERM(M2[a], H, 0x5140), Y = ZB_PERM(M2[a], H, 0x7362);
    r[4 * a] = ZB_PERM(As, X, 0x5410);
    r[4 * a + 1] = ZB_PERM(As, X, 0x7632);
    r[4 * a + 2] = ZB_PERM(Bt, Y, 0x5410);
    r[4 * a + 3] = ZB_PERM(Bt, Y, 0x7632);
  }
}
// The same with the 8 words V that zr2PackBlock makes
ZBF void zr2UnpackBlock(const uint32_t* C, uint32_t Bs, uint32_t T, const uint32_t* M2, const uint32_t* V,
                        const uint32_t* He, uint32_t* r) {
  zr2UnpackBlk(C, Bs, T, M2, V, V + 4, V + 4, He, r);
}

// Baseline reads all payload fields; optional schedules skip unused ones.
struct Zr2Blk {
  uint32_t lo[4], hi[4], rr[3];
};
// Where the warp is in the variable part of a hunk of the input slot
struct Zr2Rd {
  const char* wq;       // the R words of the next block
  const char* pq;       // the next run of pieces
  uint32_t preW, totW;  // R words per block still to come (fields of 8 bits): of the lanes below, of the warp
};
template <typename Cx>
ZBF void zr2RdInit(Cx& cx, Zr2Rd& rd, const char* vb, uint32_t T4) {
  rd.preW = cx.scan(zr2NR(T4), rd.totW);
  rd.wq = vb;
  rd.pq = vb + 16 * (size_t)((zr2Sum4(rd.totW) + 3) >> 2);
}
// Independent cursors: R words follow the scan, pieces follow the ballots.
// Sched bit 2048 suppresses loads for R words the decoder masks off anyway.
template <int Sched>
ZBF void zr2RdWords(Zr2Rd& rd, Zr2Blk& b, uint32_t nR) {
  const char* pr = rd.wq + 4 * (size_t)(rd.preW & 0xFF);
  rd.wq += 4 * (size_t)(rd.totW & 0xFF);
  rd.preW >>= 8;
  rd.totW >>= 8;
  if (Sched & 2048) {
    b.rr[0] = nR > 0 ? ZR2_LD32(pr) : 0;
    b.rr[1] = nR > 1 ? ZR2_LD32(pr + 4) : 0;
    b.rr[2] = nR > 2 ? ZR2_LD32(pr + 8) : 0;
  } else {
    b.rr[0] = ZR2_LD32(pr);
    b.rr[1] = ZR2_LD32(pr + 4);
    b.rr[2] = ZR2_LD32(pr + 8);
  }
}
template <int Sched, typename Cx>
ZBF void zr2RdPieces(Cx& cx, Zr2Rd& rd, uint32_t below, uint32_t Tb, Zr2Blk& b) {
  const uint32_t k2 = Tb & 0xF;
  const uint32_t bl = cx.ballot(k2 >= 4), bh = cx.ballot(k2 == 8);
  const char* pl = rd.pq + 16 * (size_t)ZB_POPC(bl & below);
  rd.pq += 16 * (size_t)ZB_POPC(bl);
  const char* ph = rd.pq + 16 * (size_t)ZB_POPC(bh & below);
  rd.pq += 16 * (size_t)ZB_POPC(bh);
  ZR2_LD4(pl, b.lo);
  if (!(Sched & 128) || bh) { ZR2_LD4(ph, b.hi); }
  else {
    ZB_UNROLL
    for (int i=0; i<4; ++i) b.hi[i]=0;
  }
}
// Only the local user input is stream-ordered and stable. Never apply this
// load policy to data in a FIFO slot, even when it happens to be local.
template <int Al, int Sched>
ZBF void zr2Local(const char* p, uint32_t* w) {
#if defined(__CUDA_ARCH__)
  if (Al == 1) {
    asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3]) : "l"(cvta_to_global(p)));
    return;
  }
#endif
  zrGet<Al>(p,w);
}
// Pre = 1 (PreMulSum, reduce AVG): scale the words of the local input loaded from src by mul before they take
// part in the adds (the pre-op of FuncPreMulSum); Pre = 0 (Sum): nothing.
template <int Pre>
ZBF void zr2Scale(uint32_t* w, int n, float mul) {
  if (Pre) {
    ZB_UNROLL
    for (int i = 0; i < n; i++) w[i] = ZR_MUL(w[i], mul);
  }
}
// Sends the loads of block 0 of group g: the local input (w), and of the input slot its M2 (M), the codes of
// blocks 0 and 1 (C) and the variable part (v). mt, dir = the meta word of the group and the directory word of
// its hunk, loaded before (they are needed here: B, T = the bytes of the group, rd = where its variable part is).
template <int In, int Al, int Sched, int Pre = 0, typename Cx>
ZBF void zr2Prep(Cx& cx, const Zr2Lay& l, const char* ib, const char* src, int g, uint32_t below, uint64_t mt,
                 uint32_t dir, uint32_t* w, uint32_t* M, uint32_t* C, uint32_t& B, uint32_t& T, Zr2Blk& v, Zr2Rd& rd,
                 float mul = 1.0f) {
  const char* s = src + zrOffD(g);
  ZB_UNROLL
  for (int a = 0; a < 4; a++) zr2Local<Al,Sched>(s + 512 * a, w + 4 * a);
  zr2Scale<Pre>(w, 16, mul);
  if (In) {
    const size_t hk = (size_t)(g >> 5);
    const int ln = g & 31;
    ZR2_LD4(ib + l.offC + hk * 1024 + ln * 16, C);
    ZR2_LD4(ib + l.offB + hk * 2048 + ln * 16, M);
    B = (uint32_t)mt;
    T = (uint32_t)(mt >> 32);
    zr2RdInit(cx, rd, ib + l.offP + 16 * (size_t)dir, T);
    zr2RdPieces<Sched>(cx, rd, below, T & 0xFF, v);
    zr2RdWords<Sched>(rd, v, T & 3);
  }
}

// Lane 0 of an encoding warp prefetches into L2 the local input and the raw input slot of its next hunk; of a
// decoding warp on Sched 1<<21, the packed input slot of its next hunk.
ZBF void zrPf(const void* p, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(n) : "memory");
#endif
}

// Specialize whole hunk loops separately: carrying both sides' live state
// over every rendezvous in the same loop causes heavy spills at 128 registers.
template <int In, int Out, int Al, int Sched, bool decode, bool encode, int Pre = 0, typename Cx>
ZBF void zr2Hunks(Cx& cx, const char* ib, const void* src, char* ob, const Zr2Lay& l,
                  int cap, uint32_t* warpR, uint32_t* tile, float mul = 1.0f) {
  const int W = cx.nworkers;
  constexpr bool paired = Sched & 1, meta = Sched & 2, m2 = Sched & 4;
  constexpr bool addRaw = Sched & 32768; // ib points past the raw header; no packed metadata
  constexpr bool aheadPieces = Sched & 16, aheadLocal = Sched & 32;
  constexpr bool pfSlot = In && (Sched & 2097152);
  constexpr int earlyPlanes = (Sched & 512) ? 4 : (Sched & 256) ? 2 : 0;
  static_assert(!earlyPlanes || aheadLocal, "split requires local lookahead");
  const int pairId = cx.tid >> 6;
  const int ln = cx.tid & 31;
  const uint32_t below = (1u << ln) - 1;
  // Loaded ahead: block 0 of the thread's next group (the N variables) and the meta of the group after that one
  uint32_t wN[16], MN[4], CN[4], BN = 0, TN = 0, dirA = 0;
  uint64_t mtA = 0;
  Zr2Blk vN;
  Zr2Rd rd;
  if (ZR2_AHEAD && cx.tid < l.G) {
    if (In) {
      mtA = ZR2_LD64(ib + l.offM + 8 * (size_t)cx.tid);
      dirA = ZR2_LD32(ib + l.offD + 4 * (size_t)(cx.tid >> 5));
    }
    zr2Prep<In, Al, Sched, Pre>(cx, l, ib, (const char*)src, cx.tid, below, mtA, dirA, wN, MN, CN, BN, TN, vN, rd, mul);
  }
  bool dead = false;
  const int first = paired ? 32 * pairId + ln : cx.tid;
  const int stride = paired ? W / 2 : W;
  for (int g = first; g < l.G; g += stride) {
    if (!paired && Out && dead) break;  // the same for all the lanes of a warp
    const size_t hk = (size_t)(g >> 5);
    const bool more = g + stride < l.G;  // the same for all the lanes of a warp
    const char* s = (const char*)src + zrOffD(g);
    uint32_t pfD = 0xFFFFFFFFu;  // Sched 1<<21: the directory word of the next hunk, to prefetch its variable part
    if (decode && Al == 1 && ln == 0 && more) {
      const size_t nh = (size_t)((g + stride) >> 5);
      if (!In) {
        zrPf((const char*)src + nh * 8192, 8192);
        if (addRaw) zrPf(ib + nh * 8192, 8192);
      } else if (pfSlot || (Sched & 1048576)) {
        if (Sched & 1048576) zrPf((const char*)src + nh * 8192, 8192);
        if (!pfSlot) goto pfdone;
        zrPf(ib + l.offM + nh * 256, 256);
        zrPf(ib + l.offB + nh * 2048, 2048);
        zrPf(ib + l.offC + nh * 1024, 1024);
        pfD = ZR2_LD32(ib + l.offD + 4 * nh);
      }
    }
    pfdone:
    const char* pMi = ib + l.offB + hk * 2048 + ln * 16;
    const char* pCi = ib + l.offC + hk * 1024 + ln * 16;
    uint32_t ws[64], Mi[16], Ci[8], raw[64];
    Zr2Blk vi[4];
    if (!ZR2_AHEAD && decode) {
      if (In && (!meta || g == first)) {
        mtA = ZR2_LD64(ib + l.offM + 8 * (size_t)g);
        dirA = ZR2_LD32(ib + l.offD + 4 * hk);
      }
      zr2Prep<In, Al, Sched, Pre>(cx, l, ib, (const char*)src, g, below, mtA, dirA, wN, MN, CN, BN, TN, vN, rd, mul);
    }
    const uint32_t Bi = BN, Ti = TN;
    if (decode) {
      ZB_UNROLL
      for (int i = 0; i < 16; i++) ws[i] = wN[i];
      ZB_UNROLL
      for (int i = 0; i < 4; i++) {
        Mi[i] = MN[i];
        Ci[i] = CN[i];
      }
      vi[0] = vN;
      if (ZR2_AHEAD && In && more) {
        mtA = ZR2_LD64(ib + l.offM + 8 * (size_t)(g + W));
        dirA = ZR2_LD32(ib + l.offD + 4 * (size_t)((g + W) >> 5));
      }
    }
    if (addRaw && ZR2_LOOK) {
      ZB_UNROLL
      for (int a = 0; a < 4; ++a) ZR2_LD4(ib + zrOffD(g) + 512*a, raw + 4*a);
    }
    uint32_t Vo[32], Co[8], Bo = 0, To = 0;
    char* pMo = ob + l.offB + hk * 2048 + ln * 16;
    char* d = ob + zrOffD(g);
    ZB_UNROLL
    for (int t = 0; t < 4; t++) {
      // the loads of a block: when its turn comes; of the next one when the thread only packs
      const int tl = (ZR2_LOOK && !In) ? t + 1 : t;
      if (decode && tl > 0 && tl < 4) {
        if (!aheadLocal) {
          ZB_UNROLL
          for (int a = 0; a < 4; a++) zr2Local<Al,Sched>(s + 512 * (4 * tl + a), ws + 16 * tl + 4 * a);
          zr2Scale<Pre>(ws + 16 * tl, 16, mul);
        }
        if (In) {
          if (!m2) ZR2_LD4(pMi + 512 * tl, Mi + 4 * tl);
          if (tl == 2 && !(Sched & 8192)) ZR2_LD4(pCi + 512, Ci + 4);
          if (!aheadPieces) zr2RdPieces<Sched>(cx, rd, below, (Ti >> (8 * tl)) & 0xFF, vi[tl]);
          if (!(Sched & 8)) zr2RdWords<Sched>(rd, vi[tl], (Ti >> (8 * tl)) & 3);
        }
      }
      if (decode && In && (Sched & 8) && t < 3)
        zr2RdWords<Sched>(rd, vi[t + 1], (Ti >> (8 * (t + 1))) & 3);
      if (decode && earlyPlanes && t < 3) {
        ZB_UNROLL
        for (int a=0; a<earlyPlanes; ++a)
          zr2Local<Al,Sched>(s + 512 * (4 * (t+1) + a), ws + 16 * (t+1) + 4 * a);
        zr2Scale<Pre>(ws + 16 * (t+1), earlyPlanes * 4, mul);
      }
      if (t == 3 && ZR2_AHEAD && more) {
        zr2Prep<In, Al, Sched, Pre>(cx, l, ib, (const char*)src, g + W, below, mtA, dirA, wN, MN, CN, BN, TN, vN, rd, mul);
      }
      if (pfSlot && t == 1 && pfD != 0xFFFFFFFFu) {
        // the first 6 KiB of the variable part, inside the packed slot (not longer than U bytes)
        const int at = l.offP + 16 * (int)pfD, n = min(6144, (l.NH * 8192 + l.tail - at) & ~15);
        if (n > 0) zrPf(ib + at, n);
      }
      uint32_t* w = ws + 16 * t;
      if (addRaw) {
        // Same block lookahead as first-hop encoding, now for both inputs.
        if (tl < 4) {
          ZB_UNROLL
          for (int a = 0; a < 4; ++a)
            ZR2_LD4(ib + zrOffD(g) + 512*(4*tl+a), raw + 16*tl + 4*a);
        }
        ZB_UNROLL
        for (int i = 0; i < 16; ++i) w[i] = ZR_ADD(w[i], raw[16*t+i]);
      }
      if (In && decode) {
        const uint32_t Tb = (Ti >> (8 * t)) & 0xFF;
        uint32_t He[4] = {0, 0, 0, 0}, r[16];
        if (Tb & 0x80) ZR2_LD4(ib + l.offP + 16 * (size_t)Ci[2 * t], He);
        zr2UnpackBlk<Sched>(Ci + 2 * t, (Bi >> (8 * t)) & 0xFF, Tb, Mi + 4 * t, vi[t].lo, vi[t].hi, vi[t].rr, He, r);
        ZB_UNROLL
        for (int i = 0; i < 16; i++) w[i] = ZR_ADD(w[i], r[i]);
        // Current input is dead after the adds. Pipeline the next piece/local
        // reads with this block's encode, without crossing a slot boundary.
        if (t < 3) {
          if ((Sched & 8192) && t == 1) ZR2_LD4(pCi + 512, Ci + 4);
          if (m2) ZR2_LD4(pMi + 512 * (t + 1), Mi + 4 * (t + 1));
          if (aheadPieces) zr2RdPieces<Sched>(cx, rd, below, (Ti >> (8 * (t+1))) & 0xFF, vi[t+1]);
          if (aheadLocal && earlyPlanes < 4) {
            ZB_UNROLL
            for (int a = earlyPlanes; a < 4; a++) zr2Local<Al,Sched>(s + 512 * (4 * (t+1) + a), ws + 16 * (t+1) + 4 * a);
            zr2Scale<Pre>(ws + 16 * (t+1) + 4 * earlyPlanes, (4 - earlyPlanes) * 4, mul);
          }
        }
        if (meta && t == 2 && more) {
          mtA = ZR2_LD64(ib + l.offM + 8 * (size_t)(g + stride));
          dirA = ZR2_LD32(ib + l.offD + 4 * (size_t)((g + stride) >> 5));
        }
      }
#ifdef __CUDACC__
      if (paired) {
        // Producer arrives after writing t; consumer arrives before reading t.
        // At the next rendezvous, t has been read and t+1 written to the other
        // buffer. No extra fence at hunk boundaries: 4 is even. Drain on overflow.
        uint4* q = reinterpret_cast<uint4*>(tile) + (t & 1) * 128 + ln;
        if (decode) {
          ZB_UNROLL
          for (int a = 0; a < 4; ++a)
            q[32*a] = make_uint4(w[4*a], w[4*a+1], w[4*a+2], w[4*a+3]);
        }
        asm volatile("barrier.sync %0, 64;" :: "r"(1 + pairId) : "memory");
        if (encode) {
          ZB_UNROLL
          for (int a = 0; a < 4; ++a) {
            const uint4 v = q[32*a];
            w[4*a] = v.x; w[4*a+1] = v.y; w[4*a+2] = v.z; w[4*a+3] = v.w;
          }
        }
      }
#endif
      if (Out && encode) {
        uint32_t Mo[4], Hw[4], b;
        const uint32_t T = zr2PackBlock<Sched>(w, Mo, Co + 2 * t, Vo + 8 * t, Hw, b);
        Bo |= b << (8 * t);
        To |= T << (8 * t);
        ZR2_ST4(pMo + 512 * t, Mo[0], Mo[1], Mo[2], Mo[3]);
        if (T & 0x80) {
          // escape block (rare): its top bytes get a unit of their own, the codes hold its place
          const int e = cx.add(1);
          if (e < cap) ZR2_ST4(ob + l.offP + 16 * (size_t)e, Hw[0], Hw[1], Hw[2], Hw[3]);
          Co[2 * t] = (uint32_t)e;
          Co[2 * t + 1] = 0;
        }
        // First 512 B of codes are final after both escape fixups.
        if ((Sched & 8192) && t == 1)
          ZR2_ST4(ob + l.offC + hk * 1024 + ln * 16, Co[0], Co[1], Co[2], Co[3]);
      } else if (!Out) {
        ZB_UNROLL
        for (int a = 0; a < 4; a++)
          zr2Put<Al>(d + 512 * (4 * t + a), w[4 * a], w[4 * a + 1], w[4 * a + 2], w[4 * a + 3]);
      }
    }
    if (Out && encode) {
      // These fixed stores do not depend on scan/alloc. If allocation fails,
      // raw replay overwrites the entire payload before the slot is published.
      if (Sched & 1024) {
        *(uint64_t*)(ob + l.offM + 8 * (size_t)g) = (uint64_t)Bo | ((uint64_t)To << 32);
        char* pC = ob + l.offC + hk * 1024 + ln * 16;
        if (!(Sched & 8192)) ZR2_ST4(pC, Co[0], Co[1], Co[2], Co[3]);
        ZR2_ST4(pC + 512, Co[4], Co[5], Co[6], Co[7]);
      }
      // the places in the variable part of the hunk: R words first, then the 8 runs of pieces
      int units, base;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (Sched & 16384) {
        // k2 = nR + 4*nPieces. Sum across bytes first (a column can
        // total 256). Allocate before per-lane prefix and ballot work.
        units = (__reduce_add_sync(0xffffffffu, zr2Sum4(To & 0x0f0f0f0fu)) + 3) >> 2;
        base = ln == 0 ? cx.add(units) : 0;
      }
#endif
      uint32_t totW, pos[8], npc = 0;
      const uint32_t preW = cx.scan(zr2NR(To), totW);
      const bool gatherR = warpR != nullptr; // caller supplies 4*32*3 words per warp
      ZB_UNROLL
      for (int t = 0; t < 4; t++) {
        const uint32_t k2 = (To >> (8 * t)) & 0xF;
        const uint32_t bl = cx.ballot(k2 >= 4), bh = cx.ballot(k2 == 8);
        pos[2 * t] = npc + ZB_POPC(bl & below);
        npc += ZB_POPC(bl);
        pos[2 * t + 1] = npc + ZB_POPC(bh & below);
        npc += ZB_POPC(bh);
      }
      const int nw16 = (int)((zr2Sum4(totW) + 3) >> 2);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      if (Sched & 16384) {
        base = __shfl_sync(0xffffffffu, base, 0);
      } else
#endif
      {
        units = nw16 + (int)npc;
        base = cx.alloc(units);
      }
      if (base + units > cap) {
        dead = true;  // the shared counter is above cap now: the slice is given up
      } else {
        if (ln == 0) *(uint32_t*)(ob + l.offD + 4 * hk) = (uint32_t)base;
        char* qw = ob + l.offP + 16 * (size_t)base;
        char* qp = qw + 16 * (size_t)nw16;
        // Optional warp-private staging for the R run only. Same prefix offsets
        // and padding; the larger 16-byte pieces still go directly to qp.
        if (gatherR) qw = (char*)warpR;
        ZB_UNROLL
        for (int t = 0; t < 4; t++) {
          const uint32_t k2 = (To >> (8 * t)) & 0xF, nR = k2 & 3;
          const uint32_t* V = Vo + 8 * t;
          if (k2 >= 4) ZR2_ST4(qp + 16 * (size_t)pos[2 * t], V[0], V[1], V[2], V[3]);
          if (k2 == 8) ZR2_ST4(qp + 16 * (size_t)pos[2 * t + 1], V[4], V[5], V[6], V[7]);
          char* qr = qw + 4 * (size_t)((preW >> (8 * t)) & 0xFF);
          if (nR > 0) *(uint32_t*)qr = V[4];
          if (nR > 1) *(uint32_t*)(qr + 4) = V[5];
          if (nR > 2) *(uint32_t*)(qr + 8) = V[6];
          qw += 4 * (size_t)((totW >> (8 * t)) & 0xFF);
        }
        if (gatherR) {
          // Initialize the last vector's padding so no unrelated scratch
          // bytes leave the device. All lanes agree on nw16.
          const int words = (int)zr2Sum4(totW);
          if (words + ln < nw16 * 4) warpR[words + ln] = 0;
#ifdef __CUDACC__
          __syncwarp();
#else
          cx.ballot(true); // host warp rendezvous
#endif
          for (int u = ln; u < nw16; u += 32) {
            const uint32_t* r = warpR + u * 4;
            ZR2_ST4(ob + l.offP + 16 * (size_t)(base + u), r[0], r[1], r[2], r[3]);
          }
#ifdef __CUDACC__
          __syncwarp(); // do not reuse scratch while another lane is reading it
#else
          cx.ballot(true);
#endif
        }
        if (!(Sched & 1024)) {
          *(uint64_t*)(ob + l.offM + 8 * (size_t)g) = (uint64_t)Bo | ((uint64_t)To << 32);
          char* pC = ob + l.offC + hk * 1024 + ln * 16;
          if (!(Sched & 8192)) ZR2_ST4(pC, Co[0], Co[1], Co[2], Co[3]);
          ZR2_ST4(pC + 512, Co[4], Co[5], Co[6], Co[7]);
        }
      }
    }
  }
}

// One slice of U bytes on one rank. Cx as in zc_brz.h, plus (the workers come in warps of 32, lane = tid & 31, and
// every worker of a warp makes the same calls):
//   scan(v, tot): the sum of v over the lanes below the caller's; tot = the sum over the warp
//   ballot(p):    bit i = p of lane i
//   alloc(n):     lane 0 adds n to the shared counter; every lane gets the value before the add
// The shared counter must be 0 on entry when Out. cx.nworkers must be a multiple of 32.
//   In:  1 = `in` is a packed slot (the partial sum of the ranks before); 0 = no input (the first rank of the ring)
//   Out: 1 = pack the result into the slot `out`; returns the number of units, or -1 when the packed form is not
//        shorter than the raw bytes (`out` then holds garbage: redo the slice with Out = 0 to out + ZB_HDR).
//        0 = write the result raw to `out` (the user output on the root); returns 0.
//   src: the slice of the local input, added to the input slot. Al: src (and out when !Out) alignment as in zrGet.
// Experimental middle-rank scheduling only. Sched bits: 1 = pair, 2 = prefetch
// next hunk directory/meta, 4 = prefetch next M2, 8 = issue the next block's
// three R loads before decoding the current block, 16/32 = prefetch pieces/local
// after the current add. Sched=44 overlaps R, M2 and local reads with arithmetic.
// 64 = ordinary local vector load, 128 = skip warp-empty high run,
// 256/512 = issue 2/4 local planes before decode, 1024 = post fixed stores before scan.
// 2048 = mask unused R loads, 4096 = bytewise R packing, 8192 = rolling codes,
// 16384 = issue allocation independently of R scan and piece ballots.
// Pair launches use 1..8 complete
// warp pairs, one shared array of 1024 words per pair, and barriers 1..8.
template <int In, int Out, int Al, int Sched = 0, int Pre = 0, typename Cx>
ZBF int zr2Slice(Cx& cx, const void* in, const void* src, void* out, int U, int slot,
                 uint32_t* warpR = nullptr, uint32_t* tile = nullptr, float mul = 1.0f) {
  // In means packed input. For raw->packed, in is the raw payload, not the slot header.
  constexpr bool addRaw = Sched & 32768;
  static_assert(!Sched || (Al == 1 && !ZR2_AHEAD && (addRaw ? (!In && Out && !(Sched & 1)) : In)), "invalid rdz2 schedule");
  const Zr2Lay l = zr2Lay(U);
  const int cap = Out ? zr2Cap(l, U, slot) : 0;
  const int W = cx.nworkers;
  const char* ib = (const char*)in;
  char* ob = (char*)out;
  if (!(Sched & 1)) {
    zr2Hunks<In,Out,Al,Sched,true,true,Pre>(cx,ib,src,ob,l,cap,warpR,tile,mul);
  } else if (cx.tid & 32) {
    zr2Hunks<In,Out,Al,Sched,false,true,Pre>(cx,ib,src,ob,l,cap,warpR,tile,mul);
  } else {
    zr2Hunks<In,Out,Al,Sched,true,false,Pre>(cx,ib,src,ob,l,cap,warpR,tile,mul);
  }
  // the tail, raw: 16-byte pieces, then single elements
  const size_t t0 = (size_t)l.NH * 8192;
  const char* st = (const char*)src + t0;
  const char* it = ib + (addRaw ? t0 : l.offT);
  char* ot = Out ? ob + l.offT : ob + t0;
  const int tp = l.tail >> 4;
  for (int i = cx.tid; i < tp; i += W) {
    uint32_t w[4];
    zrGet<Al>(st + 16 * i, w);
    zr2Scale<Pre>(w, 4, mul);
    if (In || addRaw) {
      uint32_t r[4];
      ZR2_LD4(it + 16 * i, r);
      ZB_UNROLL
      for (int k = 0; k < 4; k++) w[k] = ZR_ADD(w[k], r[k]);
    }
    if (Out) {
      ZR2_ST4(ot + 16 * i, w[0], w[1], w[2], w[3]);
    } else {
      zr2Put<Al>(ot + 16 * i, w[0], w[1], w[2], w[3]);
    }
  }
  for (int i = 4 * tp + cx.tid; i < (l.tail >> 2); i += W) {
    uint32_t w = zrGetW<Al>(st + 4 * i);
    if (Pre) w = ZR_MUL(w, mul);
    if (In || addRaw) w = ZR_ADD(w, ZR2_LD32(it + 4 * i));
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
  if (cx.tid == 0) *(uint64_t*)out = 2ull | ((uint64_t)(uint32_t)c << 32);
  return c;
}

#endif
