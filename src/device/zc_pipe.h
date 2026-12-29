// One command per channel range. CTA p owns steps p, p+P, ...; no shared codec
// allocator and no scratch payload. Only retirement is serialized. The token
// protects BOTH head (input reuse) and tail (including the proxy size field).
#pragma once
#include "zc_rdz3.h"
#include "zc_bfp.h"
#define ZP_CMD 16
struct ZpJob {
  ncclConnInfo *rx, *tx;
  char *src, *dst;
  size_t bytes, chunk;
  uint64_t firstIn, firstOut;
  int nt, mode;
};
static_assert(sizeof(ZpJob) <= 32*4, "mailbox words 16..47");

struct ZpCx : ZhCx {
  int barrier;
  int physicalTid;
  void* rel=nullptr;  // the stream worker's release of its share of the previous slice, still to do (zfPending)
  int relSc=0;        // its scope: 0 the block, 1 the cluster, 2 the device (zpRel)
  int* down=nullptr;  // a far helper: its counter of the variable parts, placed from the top of the slot (zfAlloc)
  bool flat=false;    // down is the one counter of the cluster and the far helper, from the bottom up (a network hop)
  __device__ __forceinline__ void sync() {
    // Outer barrier 13 includes the publisher. The two logical groups use
    // independent non-aligned barriers 10/11; legacy paths use barrier 12.
    // A negative barrier: the warps of the pool never meet (bit 10), only the lanes of a warp.
    if (barrier < 0) __syncwarp();
    else asm volatile("barrier.sync %0, %1;" :: "r"(barrier), "r"(nworkers) : "memory");
  }
};

// Each stripe has a single writer and completes in increasing step order.
// A later release on that stripe also covers all its earlier slices.
static_assert(ZC_MB_DONE(ZC_MB_MAXP-1)<192 && 192+8*ZC_MB_MAXP<=ZC_MB_N, "stripe watermarks");
__device__ inline uint64_t* zpReady(uint32_t* mb,int part) {
  return (uint64_t*)(mb+192+8*part);
}
__device__ inline bool zpDedicated(const ZpJob& j) {
  return (j.mode & 8) && j.nt>=64;
}

// Bit 28 splits the first chunk into q,q,2q,C-4q and the last one into 4r,2r,r,rest, so a long ring fills and
// drains with small slices. The network proxy must count the same steps: calcCollChunking (enqueue.cc) adds 6
// under the same condition.
__device__ inline bool zpRamp(const ZpJob& j) {
  return (j.mode & (1<<28)) && j.bytes > 2*j.chunk && j.chunk >= 8*4096;
}
__device__ inline size_t zpSlices(const ZpJob& j) {
  return (j.bytes+j.chunk-1)/j.chunk + (zpRamp(j) ? 6 : 0);
}
__device__ inline void zpSlice(const ZpJob& j, size_t i, size_t& off, int& U) {
  const size_t C=j.chunk;
  size_t at[5];
  if (zpRamp(j) && i<4) {
    const size_t q=(C/8)&~(size_t)4095;
    at[0]=0; at[1]=q; at[2]=2*q; at[3]=4*q; at[4]=C;
    off=at[i]; U=(int)(at[i+1]-at[i]);
    return;
  }
  const size_t o=zpRamp(j) ? i-3 : i, n0=(j.bytes+C-1)/C;
  if (!zpRamp(j) || o<n0-1) {
    off=o*C; U=(int)min(C,j.bytes-off);
    return;
  }
  // The remainder of an odd length stays in the final slice, so the other offsets stay 16-byte aligned.
  const size_t T=(n0-1)*C, L=j.bytes-T, r=(L/8)&~(size_t)15;
  at[0]=0; at[1]=4*r; at[2]=6*r; at[3]=7*r; at[4]=L;
  const size_t t=o-(n0-1);
  off=T+at[t]; U=(int)(at[t+1]-at[t]);
}

__device__ inline bool zpWait(uint64_t* addr, uint64_t want, volatile uint32_t* abort, int credit=0) {
  int spins = 0;
  while (ld_acquire_sys_global(addr)+credit < want) {
    if (++spins == NCCL_SPINS_BEFORE_CHECK_ABORT) {
      if (*abort) return false;
      spins = 0;
    }
  }
  return true;
}

// Only leaders of the same CTA exchange this token. zcRecvBytes is unused
// during zpRing. The system fence before each FIFO publication stays in place.
__device__ inline uint32_t zpBlockToken() {
  return (uint32_t)__cvta_generic_to_shared(&ncclShmem.groups[0].zcRecvBytes);
}
__device__ inline void zpReleaseBlock(uint64_t step) {
  asm volatile("st.release.cta.shared.u64 [%0], %1;" :: "r"(zpBlockToken()), "l"(step) : "memory");
}
__device__ inline bool zpWaitBlock(uint64_t want, volatile uint32_t* abort) {
  int spins=0;
  for (;;) {
    uint64_t step;
    asm volatile("ld.acquire.cta.shared.u64 %0, [%1];" : "=l"(step) : "r"(zpBlockToken()) : "memory");
    if (step>=want) return true;
    if (++spins==NCCL_SPINS_BEFORE_CHECK_ABORT) {
      if (*abort) return false;
      spins=0;
    }
  }
}
__device__ inline char* zpBuf(ncclConnInfo* c, uint64_t step) {
  const int k = step % NCCL_STEPS;
  const ssize_t off = c->connFifo && c->connFifo[k].mode == NCCL_MODE_OFFSET ?
    *(volatile ssize_t*)&c->connFifo[k].offset : (ssize_t)k * c->stepSize;
  return c->buffs[NCCL_PROTO_SIMPLE] + off;
}

// Bits 20..23 select a per-slice schedule, not a new wire tag. Each receiver
// uses the actual header even if the previous encoder ran out of capacity.
enum ZpSchedule { zpFull, zpAlternate, zpChannelPhase, zpPairPhase, zpSlicePhase,
                  zpHalfFull, zpQuarterFull, zpHalfBypass, zpQuarterBypass, zpBypass,
                  zpThirdBypass, zpHalfStripe, zpThirdStripe, zpQuarterStripe, zpThreeFifths, zpThirdFull };
__device__ inline int zpPolicy(int mode, size_t slice, int channel) {
  const int policy = (mode >> 20) & 15;
  const unsigned k = (unsigned)slice;
  // Return 0: existing, 1: alternate starting packed, 2: alternate starting
  // raw, 3: raw on all hops. Rotate by channel to avoid bursts on a link.
  switch (policy) {
    case zpAlternate: return 1;
    case zpChannelPhase: return 1 + (channel & 1);
    case zpPairPhase: return 1 + ((channel + k/2) & 1);
    case zpSlicePhase: return 1 + ((channel + k) & 1);
    case zpHalfFull: return ((channel + k) & 1) ? 0 : 1 + (((channel + k) >> 1) & 1);
    case zpQuarterFull: return ((channel + k) & 3) ? 1 + (((channel + k) >> 2) & 1) : 0;
    case zpHalfBypass: return ((channel + k/2) & 1) ? 3 : 0;
    case zpQuarterBypass: return ((channel + k/2) & 3) ? 0 : 3;
    case zpBypass: return 3; // diagnostic only
    case zpThirdBypass: return (channel + k/2) % 3 ? 0 : 3;
    case zpHalfStripe: return (channel + k) & 1 ? 3 : 0;
    case zpThirdStripe: return (channel + k) % 3 ? 0 : 3;
    case zpQuarterStripe: return (channel + k) & 3 ? 0 : 3;
    case zpThreeFifths: return (channel + k) % 5 < 3 ? 0 : 3;
    case zpThirdFull: return (channel + k) % 3 ? 1 + ((channel + k) & 1) : 0;
    default: return 0;
  }
}

// A raw slice needs enough independent outstanding LDGs to feed peer stores.
// Assign a full N*512 byte run to one warp, then use the original scalar
// epilogue for the final partial run. Never prefetch beyond this slot.
template<int N, bool Add>
static __device__ __forceinline__ int zpRawRuns(ZpCx& cx, const char* src, const char* in, char* dst, int U) {
  const int end = (U/16) / (N*32) * (N*32);
  for (int i = (cx.tid & ~31)*N + (cx.tid & 31); i < end; i += cx.nworkers*N) {
    uint32_t w[N][4], r[N][4];
#pragma unroll
    for (int j=0; j<N; ++j) ZB_LD4(src + 16*(i+32*j), w[j]);
    if (Add) {
#pragma unroll
      for (int j=0; j<N; ++j) ZB_LD4(in + ZB_HDR + 16*(i+32*j), r[j]);
#pragma unroll
      for (int j=0; j<N; ++j) {
#pragma unroll
        for (int k=0; k<4; ++k) w[j][k]=ZR_ADD(w[j][k],r[j][k]);
      }
    }
#pragma unroll
    for (int j=0; j<N; ++j) ZB_ST4(dst + 16*(i+32*j), w[j][0], w[j][1], w[j][2], w[j][3]);
  }
  return end;
}

// The producer writes a raw header on overflow. Never re-read in-place
// data after writing the root: the root doesn't attempt to pack.
static __device__ __noinline__ int zpCodec(ZpCx& cx, char* in, char* src, char* out, int U, int slot,
                                    int& skip, int& penalty, int mode, int policy) {
  const bool use3 = mode & 4;
  const uint64_t hdr=in ? ZB_LD64(in) : 0;
  int format=(int)(hdr&255);
  if (format==3 && ((hdr>>8)&0xffffffu)!=ZR3_MAGIC) format=0;
  const bool packed = format==2 || format==3;
  const uintptr_t ptrs = (uintptr_t)src | (uintptr_t)out;
  const bool aligned = !(ptrs & 15), words = !(ptrs & 3);
  const bool alternate = policy == 1 || policy == 2;
  // Policy 4 (network hop): pack whatever arrives, including the raw+encode case.
  const bool wantPack = policy == 4 ? !in || packed || (format == 0 && aligned)
                      : alternate ? (in ? format == 0 && aligned : policy == 1)
                                  : policy == 0 && (!in || packed);
  const bool attempt = slot && U >= ZR_MINBYTES && wantPack && !skip && words;
  // Other formats keep the old sticky-raw policy. A scheduled raw slice is
  // not an overflow and does not increase the penalty.
  if (attempt && (in ? format==3 : use3)) {
    int wire;
    if (aligned) wire = in ? zr3Slice<1,1,1>(cx,in,src,out,U) : zr3Slice<0,1,1>(cx,in,src,out,U);
    else wire = in ? zr3Slice<1,1,4>(cx,in,src,out,U) : zr3Slice<0,1,4>(cx,in,src,out,U);
    if (wire>=0) {
      penalty=0;
      return wire;
    }
    skip=penalty=min(64,penalty ? 2*penalty : 1);
  } else if (attempt) {
    int n;
    static_assert(ncclShmemScratchWarpSize() >= 4*32*3*sizeof(uint32_t), "R run scratch");
    uint32_t* r = (mode & 16) ? (uint32_t*)ncclScratchForWarp(cx.physicalTid >> 5) : nullptr;
    // Only read ahead inside a credited, published slot. Keep raw, unaligned,
    // first and last hops on the existing paths, including overflow replay.
    // Keep candidate schedules behind separate runtime bits for paired NVLink tests.
    if (in && !packed) n = zr2Slice<0,1,1,32768>(cx,in+ZB_HDR,src,out,U,slot,r);
    else if (aligned && in && (mode & 524288)) n = zr2Slice<1,1,1,28716>(cx,in,src,out,U,slot,r);
    else if (aligned && in && (mode & 262144)) n = zr2Slice<1,1,1,16428>(cx,in,src,out,U,slot,r);
    else if (aligned && in && (mode & 131072)) n = zr2Slice<1,1,1,8236>(cx,in,src,out,U,slot,r);
    else if (aligned && in && (mode & 65536)) n = zr2Slice<1,1,1,4140>(cx,in,src,out,U,slot,r);
    else if (aligned && in && (mode & 32768)) n = zr2Slice<1,1,1,2092>(cx,in,src,out,U,slot,r);
    else if (aligned && in && (mode & 16384)) n = zr2Slice<1,1,1,1260>(cx,in,src,out,U,slot,r);
    else if (aligned && in && (mode & 8192)) n = zr2Slice<1,1,1,1196>(cx,in,src,out,U,slot,r);
    else if (aligned && in && (mode & 4096)) n = zr2Slice<1,1,1,1132>(cx,in,src,out,U,slot,r);
    else if (aligned && in && (mode & 2048)) n = zr2Slice<1,1,1,1068>(cx,in,src,out,U,slot,r);
    else if (aligned && in && (mode & 512)) n = zr2Slice<1,1,1,44>(cx,in,src,out,U,slot,r);
    else if (aligned) n = in ? zr2Slice<1,1,1>(cx,in,src,out,U,slot,r) : zr2Slice<0,1,1>(cx,in,src,out,U,slot,r);
    else n = in ? zr2Slice<1,1,4>(cx,in,src,out,U,slot) : zr2Slice<0,1,4>(cx,in,src,out,U,slot);
    if (n >= 0) {
      penalty = 0;
      return zr2Wire(zr2Lay(U), n);
    }
    skip = penalty = min(64, penalty ? penalty*2 : 1);
  } else if (skip) --skip;
  char* dst = slot ? out + ZB_HDR : out;
  if (format==3) {
    if (aligned) zr3Slice<1,0,1>(cx,in,src,dst,U);
    else if (words) zr3Slice<1,0,4>(cx,in,src,dst,U);
    else zr3Slice<1,0,0>(cx,in,src,dst,U);
  } else if (packed) {
    if (aligned && (mode & (1<<24))) zr2Slice<1,0,1,8236>(cx,in,src,dst,U,slot);
    else if (aligned) zr2Slice<1,0,1>(cx,in,src,dst,U,slot);
    else if (words) zr2Slice<1,0,4>(cx,in,src,dst,U,slot);
    else zr2Slice<1,0,0>(cx,in,src,dst,U,slot);
  } else if (words && !aligned) {
    // Consecutive lanes handle consecutive words, including the final 1..3 words.
    for (int i=4*cx.tid; i<U; i+=4*cx.nworkers) {
      uint32_t x=ZB_LD32(src+i);
      if (in) x=ZR_ADD(x,ZB_LD32(in+ZB_HDR+i));
      zrPutW<4>(dst+i,x);
    }
  } else {
    int first=0;
    if (aligned && (mode & (1<<25))) {
      first=in ? zpRawRuns<8,true>(cx,src,in,dst,U) : zpRawRuns<8,false>(cx,src,in,dst,U);
    } else if (aligned && (mode & (1<<26))) {
      first=in ? zpRawRuns<4,true>(cx,src,in,dst,U) : zpRawRuns<4,false>(cx,src,in,dst,U);
    }
    for (int i=first+cx.tid; i<U/16; i+=cx.nworkers) {
      uint32_t w[4], r[4];
      if (aligned) { ZB_LD4(src+16*i,w); } else zrGet<0>(src+16*i,w);
      if (in) {
        ZB_LD4(in+ZB_HDR+16*i,r);
#pragma unroll
        for (int k=0;k<4;k++) w[k]=ZR_ADD(w[k],r[k]);
      }
      if (aligned) { ZB_ST4(dst+16*i,w[0],w[1],w[2],w[3]); }
      else zbPut<0>(dst+16*i,w[0],w[1],w[2],w[3]);
    }
    for (int i=(U&~15)+4*cx.tid;i<U;i+=4*cx.nworkers) {
      uint32_t x=zrGetW<0>(src+i);
      if (in) x=ZR_ADD(x,ZB_LD32(in+ZB_HDR+i));
      zrPutW<0>(dst+i,x);
    }
  }
  if (slot && !cx.tid) *(uint64_t*)out=0;
  return slot ? U+ZB_HDR : 0;
}

// Bit 27: always pack a network send; NVLink hops keep the per-slice schedule.
// Bits 29..30 pack only part of the network sends, 4/4, 2/4, 3/4 or 1/4 of the slices; the others go raw.
// Bit 1: every other slice goes raw on all NVLink hops, the others follow bits 20..23 (less SM work per slice).
__device__ inline int zpSlicePolicy(const ZpJob& j, size_t i, bool netPack) {
  const int ch=ncclShmem.channelId;
  const unsigned netShare=0x1324u>>(4*((j.mode>>29)&3))&15;
  return netPack ? (((unsigned)(ch+i)&3)<netShare ? 4 : 3)
       : (j.mode & 4) ? 0
       : (j.mode & 2) && ((ch+i)&1) ? 3 : zpPolicy(j.mode,i,ch);
}

// Bit 10 (one CTA, P == 1): the warps of the CTA never meet at the end of a slice. Each worker warp does its part
// of slice i as soon as the conductor (the last warp) has made slice i ready, then goes on to slice i+1. The
// conductor waits for the input and output credits, and publishes slice i once every worker warp has released it:
// it writes the header from the packing counter of the slice, has the worker warps replay an overflowing slice
// raw (each between two of its own slices), then fences and publishes, as the one thread that publishes after a
// barrier does. A slice so crosses a hop in about its own processing time, and no warp waits at the end of a slice
// for the slowest one. The parts rotate over the warps from one slice to the next, so the warps that get one hunk
// more are not always the same.
// Shared state of FIFO slot k: groups[2+k] (srcs[1] input, dsts[0] output, zcCount packing counter, dstSizes[0]
// warp releases so far, redOpArgs the time the slice was made ready, zcBase 0 if the slice must go raw);
// groups[1].zcRecvBytes the number of slices made ready, groups[1].zcMaxExp the stop flag, zcCount / dstSizes[0] /
// redOpArgs the raw replays (zpStreamRedo), zcBase set once everything is published.
static_assert(2+NCCL_STEPS <= NCCL_MAX_GROUPS, "stream slot state");
// P >= 2: a cluster launch (ZC_CLUSTER), the helper blocks join the worker warps of the main block.
__device__ inline bool zpPair(int P) {
  uint32_t n;
  asm("mov.u32 %0, %%cluster_nctarank;" : "=r"(n));
  return P>=2 && (n==(uint32_t)P || (P==3 && n==2));
}
__device__ inline bool zpStreamOn(const ZpJob& j, int P) {
  return (j.mode & 1024) && (P==1 || zpPair(P)) && !(j.mode & 4) && j.nt>=64 && !(j.nt & 31) &&
         !(((uintptr_t)j.src | (uintptr_t)j.dst | j.chunk) & 15);
}
__device__ inline uint32_t zpSh(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ inline uint64_t zpLdShared(const void* p) {
  uint64_t v;
  asm volatile("ld.acquire.cta.shared.u64 %0, [%1];" : "=l"(v) : "r"(zpSh(p)) : "memory");
  return v;
}
__device__ inline uint32_t zpLdShared32(const void* p) {
  uint32_t v;
  asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(zpSh(p)) : "memory");
  return v;
}
__device__ inline void zpStShared(void* p, uint64_t v) {
  asm volatile("st.release.cta.shared.u64 [%0], %1;" :: "r"(zpSh(p)), "l"(v) : "memory");
}
__device__ inline void zpReleaseAdd(void* p) {
  asm volatile("red.release.cta.shared.add.u32 [%0], 1;" :: "r"(zpSh(p)) : "memory");
}
__device__ inline void zpStShared32(void* p, uint32_t v) {
  asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(zpSh(p)), "r"(v) : "memory");
}
// The stream state through generic addresses: cl, in the shared memory of the main block of the cluster (the helper
// reaches it through mapa), at cluster scope; else in the own block at CTA scope.
__device__ inline uint64_t zpLd(const void* p, bool cl) {
  if (!cl) return zpLdShared(p);
  uint64_t v;
  asm volatile("ld.acquire.cluster.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ inline uint32_t zpLd32(const void* p, bool cl) {
  if (!cl) return zpLdShared32(p);
  uint32_t v;
  asm volatile("ld.acquire.cluster.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ inline void zpSt(void* p, uint64_t v, bool cl) {
  if (!cl) zpStShared(p,v);
  else asm volatile("st.release.cluster.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ inline void zpSt32(void* p, uint32_t v, bool cl) {
  if (!cl) zpStShared32(p,v);
  else asm volatile("st.release.cluster.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ inline void zpRel(void* p, int sc) {
  if (!sc) zpReleaseAdd(p);
  else if (sc==1) asm volatile("red.release.cluster.add.u32 [%0], 1;" :: "l"(p) : "memory");
  else asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory");
}
// sc 2: device memory shared with a far helper (zcFarLaunch), at device scope; else as zpLd / zpLd32 / zpSt
__device__ inline uint64_t zpLdS(const void* p, int sc) {
  if (sc<2) return zpLd(p,sc);
  uint64_t v;
  asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ inline uint32_t zpLdS32(const void* p, int sc) {
  if (sc<2) return zpLd32(p,sc);
  uint32_t v;
  asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ inline void zpStGpu(void* p, uint64_t v) {
  asm volatile("st.release.gpu.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
// A far helper (zcFarLaunch, part 2) shares no shared memory with the main block: what it needs of the stream state
// is here, in the words ZC_MB_FAR.. of the channel. The main block resets it before it posts the job. The far helper
// places the variable parts of its hunks from the top of the slot down (its own counter in its shared memory), the
// cluster from the bottom up: cnt, the units of the far helper's, written by its last warp of the slice; done: the
// warp releases of the far helper.
struct ZpFarSlot { char* in; char* out; uint32_t pack, cnt, done, zero; };
struct ZpFar { uint64_t ready; uint32_t stop, zero; ZpFarSlot s[NCCL_STEPS]; };
static_assert(4*ZC_MB_FAR+sizeof(ZpFar)<=4*ZC_MB_N, "far helper words");
__device__ inline ZpFar* zpFar(ncclKernelComm* comm) {
  return (ZpFar*)(comm->zcMb+ncclShmem.channelId*ZC_MB_N+ZC_MB_FAR);
}
__device__ inline bool zpFarLaunch(int P) {
  uint32_t n;
  asm("mov.u32 %0, %%cluster_nctarank;" : "=r"(n));
  return P==3 && n==2;
}
// A worker warp's share of a slice is done: count it (lane 0), after the stores of all lanes.
__device__ inline void zpRelWarp(void* p, int sc) {
  __syncwarp();
  if (!(threadIdx.x&31)) zpRel(p,sc);
}
// Inside the codec of the next slice, after its first copies were issued: the release waits for the stores of the
// previous slice (over NVLink) while those copies are in flight.
__device__ inline void zfPending(ZpCx& cx) {
  if (cx.rel) { zpRelWarp(cx.rel,cx.relSc); cx.rel=nullptr; }
}
__device__ inline int zfAlloc(ZpCx& cx, int units, int cap) {
  if (!cx.down) return cx.alloc(units);
  int b=0;
  if (!(cx.tid&31)) b=atomicAdd(cx.down,units);
  b=__shfl_sync(~0u,b,0);
  return cx.flat ? b : cap-b-units;
}
template<typename T> __device__ inline T* zpMain(T* p) {
  T* r;
  asm("mapa.u64 %0, %1, 0;" : "=l"(r) : "l"(p));
  return r;
}
// Mode bit 31: the stream path packs with bfp (format 3) instead of rdz2, when every warp of the block has its
// ZF_WARP_SMEM bytes of dynamic shared memory (the launch gives them with the bit), so the same on every block.
__device__ inline bool zpBfp(int mode) {
  uint32_t d;
  asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(d));
  return (mode & ZF_MODE) && blockDim.x <= 512 && d >= (blockDim.x >> 5) * ZF_WARP_SMEM;
}
__device__ inline char* zpBfpSmem() { return (char*)ncclShmemPerWarp + (threadIdx.x >> 5) * ZF_WARP_SMEM; }
// Same choice as zpCodec with skip == 0 for 16-byte aligned pointers and no rdz3 (format 3 here is bfp).
__device__ inline bool zpStreamPack(const char* in, int U, int slot, int policy, int format) {
  const bool packed=format==2 || format==3;
  const bool wantPack = policy == 4 ? !in || packed || format == 0
                      : policy == 1 || policy == 2 ? (in ? format == 0 : policy == 1)
                                                   : policy == 0 && (!in || packed);
  return slot && U >= ZR_MINBYTES && wantPack;
}
__device__ inline bool zpStreamPack(const char* in, int U, int slot, int policy) {
  return zpStreamPack(in,U,slot,policy,in ? (int)(ZB_LD64(in)&255) : 0);
}
// One warp's part of a slice (cx.tid, cx.nworkers). Nothing here waits for another warp; the conductor writes the
// header of the slot.
static __device__ __noinline__ void zpStreamCodec(ZpCx& cx, char* in, char* src, char* out, int U, int slot,
                                                  int mode, bool pack, uint64_t ih=~0ull) {
  if (zpBfp(mode)) {
    if (in && ih==~0ull) ih=ZB_LD64(in);
    const int format=in ? (int)(ih&255) : 0;
    char* wsm=zpBfpSmem();
    if (pack) {
      if (!in) zfSlice<0,1>(cx,in,src,out,U,slot,wsm);
      else if (format==3) zfSlice<2,1>(cx,in,src,out,U,slot,wsm,ih);
      else zfSlice<1,1>(cx,in+ZB_HDR,src,out,U,slot,wsm);
      return;
    }
    if (format==3) {
      zfSlice<2,0>(cx,in,src,slot ? out+ZB_HDR : out,U,slot,wsm,ih);
      return;
    }
  }
  zfPending(cx);
  const bool packed=in && (ZB_LD64(in)&255)==2;
  if (pack) {
    uint32_t* r = (mode & 16) ? (uint32_t*)ncclScratchForWarp(cx.physicalTid >> 5) : nullptr;
    if (in && !packed) zr2Slice<0,1,1,36864>(cx,in+ZB_HDR,src,out,U,slot,r);
    else if (in && (mode & 131072)) zr2Slice<1,1,1,8254 + 128>(cx,in,src,out,U,slot,r);
    else if (in) zr2Slice<1,1,1>(cx,in,src,out,U,slot,r);
    else zr2Slice<0,1,1>(cx,in,src,out,U,slot,r);
    return;
  }
  char* dst = slot ? out + ZB_HDR : out;
  if (packed) {
    if ((mode & (1<<24)) && slot) zr2Slice<1,0,1,8254>(cx,in,src,dst,U,slot);
    else if (mode & (1<<24)) zr2Slice<1,0,1,8254 + 128 + 3145728>(cx,in,src,dst,U,slot);  // root: prefetch the slot and src
    else zr2Slice<1,0,1>(cx,in,src,dst,U,slot);
    return;
  }
  int first=0;
  if (mode & (1<<25)) first=in ? zpRawRuns<8,true>(cx,src,in,dst,U) : zpRawRuns<8,false>(cx,src,in,dst,U);
  else if (mode & (1<<26)) first=in ? zpRawRuns<4,true>(cx,src,in,dst,U) : zpRawRuns<4,false>(cx,src,in,dst,U);
  for (int i=first+cx.tid; i<U/16; i+=cx.nworkers) {
    uint32_t w[4], r[4];
    ZB_LD4(src+16*i,w);
    if (in) {
      ZB_LD4(in+ZB_HDR+16*i,r);
#pragma unroll
      for (int k=0;k<4;k++) w[k]=ZR_ADD(w[k],r[k]);
    }
    ZB_ST4(dst+16*i,w[0],w[1],w[2],w[3]);
  }
  for (int i=(U&~15)+4*cx.tid;i<U;i+=4*cx.nworkers) {
    uint32_t x=ZB_LD32(src+i);
    if (in) x=ZR_ADD(x,ZB_LD32(in+ZB_HDR+i));
    *(uint32_t*)(dst+i)=x;
  }
}

// One worker warp's share of the raw replay of the slice the conductor found overflowing (groups[1].redOpArgs);
// the replays asked for so far are counted in groups[1].zcCount, the warp shares done in groups[1].dstSizes[0].
static __device__ __noinline__ void zpStreamRedo(const ZpJob& j, ncclShmemGroup* g, int tid, int W, int slot, bool cl) {
  __syncwarp();
  const size_t r=g[1].redOpArgs;
  ncclShmemGroup& t=g[2+r%NCCL_STEPS];
  size_t off; int U;
  zpSlice(j,r,off,U);
  ZpCx cx;
  cx.tid=tid; cx.nworkers=W; cx.cnt=&t.zcCount; cx.barrier=-1; cx.physicalTid=tid;
  zpStreamCodec(cx,(char*)t.srcs[1],j.src+off,(char*)t.dsts[0],U,slot,j.mode,false);
  __syncwarp();
  if (!(tid&31)) zpRel(&g[1].dstSizes[0],cl);
}

// Spin on a FIFO counter with relaxed loads (an acquire load at system scope also invalidates the L1 of the SM, under
// the codec of the worker warps), then acquire once.
__device__ inline bool zpReached(uint64_t* p, uint64_t& seen, uint64_t want, uint64_t slack=0) {
  if (seen+slack>=want) return true;
  if ((seen=ld_relaxed_sys_global(p))+slack<want) return false;
  seen=ld_acquire_sys_global(p);
  return true;
}

// Over NVLink a slice may run at most ZC_WIN slices ahead of the one the next rank last released: a faster rank
// (the first of the ring, the one in front of a NIC) then no longer fills all NCCL_STEPS slots of the next one,
// which the last slice waits behind on every hop. The network keeps all slots (its round trip is longer).
__device__ inline int zpWin(const ZpJob& j) {
  const int w=ncclShmem.comm.zcWin;
  return j.tx && !(j.tx->flags&NCCL_ZC_NET) && w>0 && w<NCCL_STEPS ? w : NCCL_STEPS;
}

// ZC_SEGS (raw slices over NVLink, mode bit 25): the runs of zpRawRuns<8> go in rounds of 8 * W pieces of 16 bytes
// (one run of 4 KiB per worker warp). Part k < K is the rounds [k * Rs, (k + 1) * Rs); the last part is the rest of
// the slice (the remaining rounds, the single pieces and the tail words). A sender publishes parts 0 .. K-1 of a
// raw slice as their worker warps finish them, before the slice: it writes the raw header, fences, then writes
// (step + 1) << 8 | parts to bytes 8..15 of the slot header (unused by the wire format), so the next rank can
// start on them. The tail still publishes the whole slice. Every rank has the same U and W, so the same parts.
#define ZP_ALL (1ull<<20)
struct ZpCut { int K, Rs, rounds; };
__device__ inline ZpCut zpCut(int U, int W) {
  ZpCut c;
  const int want=ncclShmem.comm.zcSegs&255, R=8*W;
  c.rounds=((U/16)/256*256+R-1)/R;
  c.Rs=want>1 ? (c.rounds+want-1)/want : 0;
  c.K=c.Rs ? min(min(want,9)-1,(c.rounds-1)/c.Rs) : 0;
  return c;
}
// ZC_SEGS bits 0..7: parts; diagnostics: bit 8 no part published early, bit 9 no slice made ready before its tail,
// bits 12..15 most early publications per slice (0: no limit)
__device__ inline bool zpCutOn(const ZpJob& j, const ncclConnInfo* c, int off=0) {
  const int z=ncclShmem.comm.zcSegs;
  return c && !(c->flags&NCCL_ZC_NET) && (j.mode&(1<<25)) && (z&255)>1 && !(z&off) && j.nt-32<=15*32;
}
// The parts of input slice i its sender has published so far (0: none, or not a cut slice).
__device__ inline uint64_t zpParts(const ZpJob& j, size_t i) {
  uint64_t* p=(uint64_t*)(zpBuf(j.rx,j.firstIn+i)+8);
  const uint64_t want=j.firstIn+i+1;
  uint64_t v=ld_relaxed_sys_global(p);
  if ((v>>8)!=want || !(v&255)) return 0;
  v=ld_acquire_sys_global(p);
  return (v>>8)==want ? (v&255) : 0;
}
// what zpStreamPack decides for a raw input
__device__ inline bool zpPackRaw(int U, int slot, int policy) {
  return slot && U >= ZR_MINBYTES && (policy == 4 || policy == 1 || policy == 2);
}

// Shared-memory words a worker warp reads while it waits for a part (32-bit shared addresses).
// sg: this slot's group, cg: the control group g[1].
#define ZP_AVAIL(sg) ((sg)+(uint32_t)offsetof(ncclShmemGroup,dsts)+8u)
#define ZP_PARTS(sg) ((sg)+(uint32_t)offsetof(ncclShmemGroup,srcs))
#define ZP_REDO(cg) ((cg)+(uint32_t)offsetof(ncclShmemGroup,zcCount))
#define ZP_STOP(cg) ((cg)+(uint32_t)offsetof(ncclShmemGroup,zcMaxExp))
__device__ inline uint64_t zpLdSh64(uint32_t a) {
  uint64_t v;
  asm volatile("ld.acquire.cta.shared.u64 %0, [%1];" : "=l"(v) : "r"(a) : "memory");
  return v;
}
__device__ inline uint32_t zpLdSh32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
// One worker warp: 0 once the conductor has made `want` parts of the input of a cut slice ready (ZP_ALL: all of it),
// 1 if it asks for a raw replay first (it may wait for that before it makes more parts ready), 2 on stop.
static __device__ __forceinline__ int zpWaitPart(uint32_t sg, uint32_t cg, uint64_t want, int lane, uint32_t seen) {
  int st=0;
  for (;;) {
    if (!lane) st=(zpLdSh64(ZP_AVAIL(sg))>=want ? 1 : 0) | (zpLdSh32(ZP_STOP(cg)) ? 2 : 0) | (zpLdSh32(ZP_REDO(cg))!=seen ? 4 : 0);
    st=__shfl_sync(~0u,st,0);
    if (st) break;
  }
  __syncwarp();
  return st&1 ? 0 : st&4 ? 1 : 2;
}

// The runs of zpRawRuns<8> that start in [i, stop), stepping by `step` pieces.
template<bool Add>
static __device__ __forceinline__ void zpRuns(const char* src, const char* in, char* dst, int i, int stop, int step) {
  for (; i<stop; i+=step) {
    uint32_t w[8][4], x[8][4];
#pragma unroll
    for (int k=0;k<8;++k) ZB_LD4(src+16*(i+32*k),w[k]);
    if (Add) {
#pragma unroll
      for (int k=0;k<8;++k) ZB_LD4(in+ZB_HDR+16*(i+32*k),x[k]);
#pragma unroll
      for (int k=0;k<8;++k) {
#pragma unroll
        for (int e=0;e<4;++e) w[k][e]=ZR_ADD(w[k][e],x[k][e]);
      }
    }
#pragma unroll
    for (int k=0;k<8;++k) ZB_ST4(dst+16*(i+32*k),w[k][0],w[k][1],w[k][2],w[k][3]);
  }
}

// One worker warp's part of a raw slice (input raw or none) with ZC_SEGS: the runs of zpRawRuns<8> part by part
// from part r0, each part of the input waited for, each part k < K of the output counted (nibble k of srcs[0] of
// the slot) when `count`. Returns 0 when done, else zpWaitPart's 1 or 2 | the part to go on with << 2.
template<bool Add>
static __device__ __noinline__ int zpStreamRawCut(uint32_t sg, uint32_t cg, const char* in, const char* src, char* dst, int U, int tid,
                                                  int nw, ZpCut c, bool count, uint32_t seen, int r0) {
  const int lane=tid&31, R=8*nw, end=(U/16)/256*256, base=(tid&~31)*8+lane;
  bool all=!Add;
#pragma unroll 1
  for (int p=r0;p<=c.K;++p) {
    if (!all) {
      const uint64_t want=p<c.K ? p+1 : ZP_ALL;
      const int q=zpWaitPart(sg,cg,want,lane,seen);
      if (q) return q|p<<2;
      all=__shfl_sync(~0u,!lane ? zpLdSh64(ZP_AVAIL(sg))==ZP_ALL : 0,0);
    }
    zpRuns<Add>(src,in,dst,p*c.Rs*R+base,p<c.K ? (p+1)*c.Rs*R : end,R);
    if (count && p<c.K) {
      __syncwarp();
      if (!lane) asm volatile("red.release.cta.shared.add.u32 [%0], %1;" :: "r"(ZP_PARTS(sg)), "r"(1u<<(4*p)) : "memory");
    }
  }
  for (int i=end+tid; i<U/16; i+=nw) {
    uint32_t w[4], x[4];
    ZB_LD4(src+16*i,w);
    if (Add) {
      ZB_LD4(in+ZB_HDR+16*i,x);
#pragma unroll
      for (int e=0;e<4;e++) w[e]=ZR_ADD(w[e],x[e]);
    }
    ZB_ST4(dst+16*i,w[0],w[1],w[2],w[3]);
  }
  for (int i=(U&~15)+4*tid;i<U;i+=4*nw) {
    uint32_t v=ZB_LD32(src+i);
    if (Add) v=ZR_ADD(v,ZB_LD32(in+ZB_HDR+i));
    *(uint32_t*)(dst+i)=v;
  }
  return 0;
}

#ifndef ZP_ADAPT
#define ZP_ADAPT 1
#endif
// Most slices sent raw in a row after an overflow (the count doubles with every overflow, as zpCodec's penalty).
#define ZP_MAXSKIP 256

// part 1 .. P-1 (cl, P > 1): the helper blocks of the cluster, all their warps are worker warps; the main block keeps
// the state. The worker warps of all blocks share every slice: W, NW count them all, Wm the threads of the main block.
static __device__ __noinline__ void zpStreamRun(const ZpJob& j, ncclKernelComm* comm, int part, int P) {
  const bool cl=P>1;
  // farMode: the main block and helper 1 in a cluster, helper 2 (far) through device memory (F); Wc, NWc: the worker
  // threads and warps of the cluster (the raw replays are theirs only), NWf the far helper's warps
  const bool farMode=zpFarLaunch(P), far=farMode && part==2;
  const int sc=far ? 2 : cl;
  ZpFar* F=farMode ? zpFar(comm) : nullptr;
  // split (bit 29, a cluster): two conductor warps, one makes the slices ready, one publishes them (its system fence
  // waits for the stores of the whole SM, µs long, and holds up nothing else then)
  const bool split=cl && (j.mode&(1<<29));
  const int tid=threadIdx.x, lane=tid&31, Wm=j.nt-(split ? 64 : 32), W=Wm+(P-1)*j.nt, NW=W/32;
  const int Wc=farMode ? Wm+j.nt : W, NWc=Wc/32, NWf=farMode ? j.nt/32 : 0;
  const size_t n=zpSlices(j);
  const bool netPack=(j.mode&(1<<27)) && j.tx && (j.tx->flags&NCCL_ZC_NET);
  // the proxy sends the bytes up to the end of the parts: on a network hop the far helper's parts must not sit at the
  // top of the slot, so the cluster and the far helper place theirs through one counter (F->s[k].cnt) from the bottom
  const bool flat=farMode && netPack;
  const int slot=j.tx ? j.tx->stepSize : 0;
  ncclShmemGroup* g=far ? nullptr : part ? zpMain(ncclShmem.groups) : ncclShmem.groups;
  ssize_t* ready=far ? (ssize_t*)&F->ready : &g[1].zcRecvBytes;
  volatile int* stop=far ? (volatile int*)&F->stop : &g[1].zcMaxExp;
  uint32_t* redoCount=far ? &F->zero : (uint32_t*)&g[1].zcCount;  // a far helper never replays
  const int segs=cl ? 0 : ncclShmem.comm.zcSegs;
  const bool cutRx=!cl && zpCutOn(j,j.rx,512), cutTx=!cl && zpCutOn(j,j.tx), pubTx=!cl && zpCutOn(j,j.tx,256);
  const bool cutAny=(segs&255)>1 && (j.mode&(1<<25)) && W<=15*32;
  const int maxPub=(segs>>12)&15;
  const bool pubBusy=segs>>10&1;
  if (part || tid<Wm) {
    if (zpBfp(j.mode)) zfInit(zpBfpSmem(),lane);
    if (far) {
      if (tid<NCCL_STEPS) { ncclShmem.groups[2+tid].zcCount=0; ncclShmem.groups[2+tid].dstSizes[1]=0; }
      asm volatile("bar.sync 1, %0;" :: "r"(j.nt) : "memory");
    }
    ZpCx cx;
    cx.nworkers=W; cx.barrier=-1; cx.physicalTid=tid;
    const int w=((part ? Wm+(part-1)*j.nt : 0)+tid)>>5;
    const int gtid=32*w+lane;
    uint32_t seen=0;
    // profile (lane 0): the time in the codec of the slices, waiting for slices to be made ready, the slices
    const bool wprof=(j.mode&256)!=0;
    uint64_t tBusy=0, tWait=0, nCalls=0, tw=wprof ? globaltimer() : 0, tRel=0, tSpin=0, tSet=0, tc=0;
    uint64_t rdy=0;
    void* pend=nullptr;  // the release of the warp's share of the previous slice, deferred into the next codec
    for (size_t i=0;i<n;++i) {
      const int k=(int)(i%NCCL_STEPS);
      ncclShmemGroup& s=far ? ncclShmem.groups[0] : g[2+k];
      int st=0;
      // ready only grows and lane 0 read it with acquire: a value seen covers the later slices too, the redo requests
      // and the stop are looked at only when no slice is ready (the conductor makes none while it waits on a redo)
      if (rdy<i+1) {
        if (!lane) rdy=zpLdS(ready,sc);
        rdy=__shfl_sync(~0u,rdy,0);
      }
      if (rdy>=i+1) st=1;
      else if (pend) { zpRelWarp(pend,sc); pend=nullptr; }  // not deferred over a wait for the next slice
      while (!st) {
        while (zpLdS(ready,sc)<i+1 && !*stop && zpLdS32(redoCount,sc)==seen) {}
        __syncwarp();
        if (!lane) {
          st=(zpLdS32(redoCount,sc)!=seen ? 4 : 0) | (*stop ? 2 : 0);
          rdy=zpLdS(ready,sc);
          if (rdy>=i+1) st|=1;
        }
        st=__shfl_sync(~0u,st,0);
        rdy=__shfl_sync(~0u,rdy,0);
        if (st&4) {
          zpStreamRedo(j,g,gtid,Wc,slot,cl);
          ++seen;
          st=0;
        }
      }
      __syncwarp();
      if (st&2) break;
      if (wprof) { tc=globaltimer(); tSpin+=tc-tw; }
      size_t off; int U;
      zpSlice(j,i,off,U);
      char* in=far ? F->s[k].in : (char*)s.srcs[1];
      char* out=far ? F->s[k].out : (char*)s.dsts[0];
      cx.tid=32*(int)((w+i)%NW)+lane;
      cx.cnt=&s.zcCount;
      if (flat) { cx.down=(int*)&F->s[k].cnt; cx.flat=true; }
      else if (far) cx.down=&ncclShmem.groups[2+k].zcCount;
      const uint64_t ih=in ? ZB_LD64(in) : 0;  // the header of the input, once (format, the end of its parts)
      const bool pack=(far ? F->s[k].pack : s.zcBase) && zpStreamPack(in,U,slot,zpSlicePolicy(j,i,netPack),(int)(ih&255));
      const ZpCut c=cutAny ? zpCut(U,W) : ZpCut{0,0,0};
      if (c.K && !pack && (!in || (ih&255)==0)) {
        if (pend) { zpRelWarp(pend,sc); pend=nullptr; }
        const uint32_t sg=zpSh(&s), cg=zpSh(&g[1]);
        char* dst=slot ? out+ZB_HDR : out;
        int q=0;
        while (((q=in ? zpStreamRawCut<true>(sg,cg,in,j.src+off,dst,U,cx.tid,W,c,cutTx,seen,q>>2)
                       : zpStreamRawCut<false>(sg,cg,in,j.src+off,dst,U,cx.tid,W,c,cutTx,seen,q>>2))&3)==1) {
          zpStreamRedo(j,g,gtid,W,slot,cl);
          ++seen;
        }
      } else {
        const uint64_t t0=wprof ? globaltimer() : 0;
        if (wprof) tSet+=t0-tc;
        cx.rel=pend; cx.relSc=sc; pend=nullptr;
        zpStreamCodec(cx,in,j.src+off,out,U,slot,j.mode,pack,in ? ih : ~0ull);
        if (wprof) { tw=globaltimer(); tBusy+=tw-t0; ++nCalls; }
      }
      if (far) {
        // the far helper's last warp of the slice: its units to the conductor, the counters back to 0 for the slice
        // after the next NCCL_STEPS - 1 (this slot is only made ready again once the slice was published)
        ncclShmemGroup& fs=ncclShmem.groups[2+k];
        __syncwarp();
        int last=0;
        if (!lane) { __threadfence_block(); last=atomicAdd(&fs.dstSizes[1],1)==NWf-1; }
        if (__shfl_sync(~0u,last,0) && !lane) {
          if (!flat) F->s[k].cnt=(uint32_t)atomicExch(&fs.zcCount,0);
          fs.dstSizes[1]=0;
        }
      }
      pend=far ? (void*)&F->s[k].done : (void*)&s.dstSizes[0];
    }
    if (pend) zpRelWarp(pend,sc);
    tWait=tRel+tSpin+tSet;
    if (wprof && !lane) {
      unsigned long long* zw=(unsigned long long*)(comm->zcStats+ncclShmem.channelId*ZC_STAT_N);
      atomicAdd(zw+24,(unsigned long long)tBusy); atomicAdd(zw+25,(unsigned long long)tWait);
      atomicAdd(zw+26,(unsigned long long)nCalls);
      // between the slices: the release of the warp's share, the spin for the next slice, the setup before the codec
      atomicAdd(zw+27,(unsigned long long)tRel); atomicAdd(zw+28,(unsigned long long)tSpin);
      atomicAdd(zw+29,(unsigned long long)tSet);
    }
    if (far) return;
    // the last slices may still overflow: serve replays until the conductor has published everything
    for (;;) {
      int q=0;
      if (!lane) q=(zpLd32(&g[1].zcCount,cl)!=seen ? 4 : 0) | (*stop ? 2 : 0) | (zpLd32(&g[1].zcBase,cl) ? 1 : 0);
      q=__shfl_sync(~0u,q,0);
      if (q&4) {
        zpStreamRedo(j,g,gtid,Wc,slot,cl);
        ++seen;
      } else if (q) {
        break;
      }
    }
    return;
  }
  const bool prof=(j.mode&256)!=0;
  unsigned long long* zs=(unsigned long long*)(comm->zcStats+ncclShmem.channelId*ZC_STAT_N);
  const uint64_t begin=prof ? globaltimer() : 0;
  size_t made=0, pub=0;
  uint64_t inSeen=0, outSeen=0;  // lane 0: the last input tail and output head read
  const int win=zpWin(j);
  int spins=0;
  uint32_t redos=0;
  int skip=0, penalty=0;     // lane 0: slices still to send raw, the last skip count
  bool suspect=false, probe=false;
  size_t probeAt=0;
  // profile: lane 0, the time the worker warps had nothing made ready while the conductor waited for the input
  // (blockIn) or for the output credit (blockOut); the publish times of the first, the middle and the last slice
  uint64_t lastT=begin, blockIn=0, blockOut=0, tFirst=0, tMid=0;
  // with slices in the stage: no slot free (all NCCL_STEPS made, not published), no output credit, no input
  uint64_t blockFull=0, blockCred=0, blockIn2=0;
  // ZC_SEGS, lane 0: the slice made ready with part of its input (n: none) and its parts; parts of slice pub published
  size_t partAt=n;
  uint64_t partHave=0;
  int cutPub=0, pubs=0;
  // bit 0 makes the slices ready, bit 1 publishes; split: the shared count of slices published and the raw back-off
  const int role=split ? 1+((tid-Wm)>>5) : 3;
  int32_t* pubSh=&g[1].dstSizes[3];
  volatile int* skipSh=&g[1].zcNetRecv;
  volatile int* suspSh=&g[1].zcNetSend;
  while ((role&2) ? pub<n : made<n) {
    bool moved=false;
    if (split) {
      if (role==1) {
        uint32_t v=0;
        if (!lane) v=zpLdShared32(pubSh);
        pub=__shfl_sync(~0u,v,0);
        if (!lane && probe && pub>probeAt) probe=false;
        if (*stop) break;
      } else {
        uint64_t v=0;
        if (!lane) v=zpLd(ready,cl);
        made=__shfl_sync(~0u,v,0);
      }
    }
    if (prof && !lane) {
      const uint64_t t=globaltimer();
      if (made==pub && made<n) {
        if (j.rx && inSeen<j.firstIn+made+1) blockIn+=t-lastT;
        else if (j.tx && outSeen+win<j.firstOut+made+1) blockOut+=t-lastT;
      } else if (made<n) {
        if (made>=pub+NCCL_STEPS) blockFull+=t-lastT;
        else if (j.tx && outSeen+win<j.firstOut+made+1) blockCred+=t-lastT;
        else if (j.rx && inSeen<j.firstIn+made+1) blockIn2+=t-lastT;
      }
      lastT=t;
    }
    // a slice made ready with only some parts of its input: more parts, or all of it once its tail is there
    if (cutRx && !lane && partAt<n) {
      ncclShmemGroup& s=g[2+partAt%NCCL_STEPS];
      if (zpReached(j.rx->tail,inSeen,j.firstIn+partAt+1)) {
        zpStShared(&s.dsts[1],ZP_ALL);
        partAt=n;
      } else {
        const uint64_t v=zpParts(j,partAt);
        if (v>partHave) {
          partHave=v;
          zpStShared(&s.dsts[1],v);
        }
      }
    }
    if ((role&1) && made<n && made<pub+NCCL_STEPS) {
      int go=0;
      uint64_t have=ZP_ALL;
      if (!lane && partAt==n && (!j.tx || zpReached(j.tx->head,outSeen,j.firstOut+made+1,win))) {
        go=!j.rx || zpReached(j.rx->tail,inSeen,j.firstIn+made+1);
        if (!go && cutRx) {
          // the parts of a raw input that a raw slice of this rank can start on (not one this rank packs)
          size_t off; int U;
          zpSlice(j,made,off,U);
          const bool pkNext=!ZP_ADAPT || (skip<=0 && !(suspect && probe));
          if (zpCut(U,W).K && !(pkNext && zpPackRaw(U,slot,zpSlicePolicy(j,made,netPack)))) {
            have=zpParts(j,made);
            go=have>0;
          }
        }
      }
      if (__shfl_sync(~0u,go,0)) {
        if (!lane) {
          ncclShmemGroup& s=g[2+made%NCCL_STEPS];
          size_t off; int U;
          zpSlice(j,made,off,U);
          s.srcs[1]=j.rx ? zpBuf(j.rx,j.firstIn+made) : nullptr;
          s.dsts[0]=j.tx ? zpBuf(j.tx,j.firstOut+made) : j.dst+off;
          s.zcCount=0;
          *(uint32_t*)&s.srcs[0]=0;
          *(uint64_t*)&s.dsts[1]=have;
          if (have<ZP_ALL) { partAt=made; partHave=have; }
          // After an overflow: the next `skip` slices go raw, then one slice at a time may pack again.
          int pk=1;
          if (ZP_ADAPT) {
            if ((split ? *skipSh : skip)>0) {
              pk=0;
              if (split) atomicSub((int*)skipSh,1); else --skip;
            } else if (split ? *suspSh!=0 : suspect) {
              if (probe) pk=0;
              else { probe=true; probeAt=made; }
            }
          }
          s.zcBase=pk;
          if (prof) s.redOpArgs=globaltimer();
          if (farMode) {
            ZpFarSlot& f=F->s[made%NCCL_STEPS];
            f.in=(char*)s.srcs[1]; f.out=(char*)s.dsts[0]; f.pack=pk; f.cnt=0;
            zpStGpu(&F->ready,made+1);
          }
          zpSt(ready,made+1,cl);
        }
        ++made; moved=true;
      }
    }
    if ((role&2) && pub<made) {
      ncclShmemGroup& s=g[2+pub%NCCL_STEPS];
      int done=0;
      if (!lane) done=zpLd32(&s.dstSizes[0],cl)>=(uint32_t)(NWc*(pub/NCCL_STEPS+1)) &&
                      (!farMode || zpLdS32(&F->s[pub%NCCL_STEPS].done,2)>=(uint32_t)(NWf*(pub/NCCL_STEPS+1)));
      if (__shfl_sync(~0u,done,0)) {
        const uint64_t t0=prof ? globaltimer() : 0;
        size_t off; int U;
        zpSlice(j,pub,off,U);
        if (!lane && probe && probeAt==pub) probe=false;
        char* out=(char*)s.dsts[0];
        int wire=0, wireBytes=-1;  // wireBytes: the bytes written, for the statistics, if not wire (far parts)
        if (j.tx) {
          uint64_t hdr=0;
          wire=U+ZB_HDR;
          if (__shfl_sync(~0u,!lane ? s.zcBase : 0,0) && zpStreamPack((char*)s.srcs[1],U,slot,zpSlicePolicy(j,pub,netPack))) {
            const bool bfp=zpBfp(j.mode);
            const Zr2Lay l=zr2Lay(U);
            const ZfLay lf=zfLay(U);
            const int cf=farMode ? *(volatile int*)&F->s[pub%NCCL_STEPS].cnt : 0;
            const int capU=bfp ? zfCap(lf,U,slot) : zr2Cap(l,U,slot);
            // with far parts at the top, the next rank reads runs up to the end of the space of the parts
            const int c0=*(volatile int*)&s.zcCount+cf, c=cf && !flat ? capU : c0;
            const bool fit=c0<=capU;
            if (!lane) {
              if (fit) {
                penalty=0; suspect=false;
              } else {
                penalty=min(ZP_MAXSKIP,penalty ? 2*penalty : 1);
                skip=penalty; suspect=true;
              }
              if (split) {
                *suspSh=!fit;
                if (!fit) atomicExch((int*)skipSh,penalty);
              }
            }
            if (fit) {
              hdr=(bfp ? 3ull : 2ull)|((uint64_t)(uint32_t)c<<32);
              wire=bfp ? zfWire(lf,c) : zr2Wire(l,c);
              if (cf && !flat) wireBytes=bfp ? zfWire(lf,c0) : zr2Wire(l,c0);
            } else {
              // the worker warps replay the slice raw over the packed bytes, between two of their slices
              ++redos;
              if (!lane) {
                g[1].redOpArgs=pub;
                zpSt32(&g[1].zcCount,redos,cl);
              }
              int ok=0, sp=0, ab=0;
              for (;;) {
                if (!lane) ok=zpLd32(&g[1].dstSizes[0],cl)>=(uint32_t)(NWc*redos);
                if (__shfl_sync(~0u,ok,0)) break;
                if (++sp==NCCL_SPINS_BEFORE_CHECK_ABORT) {
                  sp=0;
                  if (!lane) ab=*comm->abortFlag;
                  if (__shfl_sync(~0u,ab,0)) {
                    if (!lane) { *stop=1; if (farMode) *(volatile uint32_t*)&F->stop=1; }
                    return;
                  }
                }
              }
              __syncwarp();
            }
          }
          if (!lane) {
            *(uint64_t*)out=hdr;
            if (j.tx->connFifo) j.tx->connFifo[(j.firstOut+pub)%NCCL_STEPS].size=wire;
          }
        }
        if (!lane) {
          const uint64_t tA=prof ? globaltimer() : 0;
          fence_acq_rel_sys();
          const uint64_t tB=prof ? globaltimer() : 0;
          if (j.tx) st_relaxed_sys_global(j.tx->tail,j.firstOut+pub+1);
          if (j.rx) st_relaxed_sys_global(j.rx->head,j.firstIn+pub+1);
          if (prof) {
            const uint64_t t1=globaltimer();
            // the publish: before the fence (fit, header), the system fence, the stores of the step
            atomicAdd(zs+12,tA-t0); atomicAdd(zs+13,tB-tA); atomicAdd(zs+15,t1-tB);
            atomicAdd(zs+3,t0-s.redOpArgs); atomicAdd(zs+4,t1-t0);
            const int wb=wireBytes>=0 ? wireBytes : wire;
            atomicAdd(zs+5,1ull); atomicAdd(zs+6,(unsigned long long)U); atomicAdd(zs+10,(unsigned long long)wb);
            if (j.tx && wb<=U) atomicAdd(zs+14,1ull);
            if (!pub) tFirst=t1;
            if (pub==n/2) tMid=t1;
            // trace of the last kernel: its begin, then per slice the times it was made ready, found done, published
            if (!pub) zs[ZC_TRACE]=begin;
            if (pub<ZC_TRACE_N) {
              zs[ZC_TRACE+1+3*pub]=s.redOpArgs-begin; zs[ZC_TRACE+2+3*pub]=t0-begin; zs[ZC_TRACE+3+3*pub]=t1-begin;
            }
            if (pub+1==n) {
              if (zs[11]<8) { zs[ZC_KERN+2*zs[11]]=begin; zs[ZC_KERN+2*zs[11]+1]=t1-begin; }
              atomicAdd(zs+0,tFirst-begin); atomicAdd(zs+1,tMid-tFirst); atomicAdd(zs+2,t1-tMid);
              atomicAdd(zs+11,1ull);
            }
            if (!pub) {
              zs[7]=j.rx && (j.rx->flags&NCCL_ZC_NET); zs[8]=j.tx && (j.tx->flags&NCCL_ZC_NET);
              zs[20]=1; zs[21]=j.nt; zs[23]=W;
            }
          }
        }
        ++pub; moved=true;
        cutPub=0; pubs=0;
        if (split && !lane) zpStShared32(pubSh,(uint32_t)pub);
      } else if ((role&2) && pubTx && !lane && (!maxPub || pubs<maxPub)) {
        // the parts of a raw slice all worker warps have counted: publish them before the slice
        size_t off; int U;
        zpSlice(j,pub,off,U);
        const ZpCut c=zpCut(U,W);
        if (cutPub<c.K) {
          const uint32_t v=zpLdShared32(&s.srcs[0]);
          int k=cutPub;
          while (k<c.K && (int)((v>>(4*k))&15)==NW) ++k;
          // only while the next rank has released every slice before this one: it waits for this slice, while a
          // busy next rank would not start on it earlier and the extra fence would only slow this rank down
          if (k>cutPub && (pubBusy || zpReached(j.tx->head,outSeen,j.firstOut+pub))) {
            char* out=(char*)s.dsts[0];
            if (!cutPub) *(volatile uint64_t*)out=0;
            fence_acq_rel_sys();
            st_relaxed_sys_global((uint64_t*)(out+8),((uint64_t)(j.firstOut+pub+1)<<8)|(uint64_t)k);
            cutPub=k; ++pubs;
          }
        }
      }
    }
    if (!moved && ++spins==NCCL_SPINS_BEFORE_CHECK_ABORT) {
      spins=0;
      int ab=0;
      if (!lane) ab=*comm->abortFlag;
      if (__shfl_sync(~0u,ab,0)) {
        if (!lane) { *stop=1; if (farMode) *(volatile uint32_t*)&F->stop=1; }
        break;
      }
    }
  }
  if (!(role&2)) {
    if (prof && !lane) {
      atomicAdd(zs+17,blockIn); atomicAdd(zs+18,blockOut);
      atomicAdd(zs+9,blockCred); atomicAdd(zs+16,blockFull); atomicAdd(zs+30,blockIn2);
    }
    return;
  }
  if (!lane) zpSt32(&g[1].zcBase,1,cl);
  if (prof && !lane) {
    zs[22]+=globaltimer()-begin;
    atomicAdd(zs+17,blockIn); atomicAdd(zs+18,blockOut);
    // not the first kernel (its ranks start far apart)
    if (zs[11]>1) { atomicAdd(zs+9,blockCred); atomicAdd(zs+16,blockFull); atomicAdd(zs+30,blockIn2); }
  }
}

static __device__ __noinline__ void zpStripeImpl(const ZpJob& j, uint32_t* mb, ncclKernelComm* comm, int part, int P) {
  if (zpStreamOn(j,P)) {
    zpStreamRun(j,comm,part,P);
    return;
  }
  const int physicalTid=threadIdx.x;
  const bool groupRequested=(j.mode&32) || ((j.mode&64) && j.rx && j.tx);
  const bool grouped=groupRequested && P==1 && !(j.mode&8) && j.nt>=64 && !(j.nt&63);
  const bool localToken=grouped && (j.mode&128);
  const bool dedicated=zpDedicated(j);
  const int W=grouped ? j.nt/2 : j.nt-(dedicated && !part ? 32 : 0);
  const int group=grouped && physicalTid>=W;
  const int t=physicalTid-group*W;
  if (!grouped && t>=W) {
    // Only the last warp of CTA 0. It never waits on next-slice credits. With one CTA the workers hand each slice
    // over through the CTA token, so the system fence is paid here and not between two slices of the workers.
    if (t==W) {
      const size_t n=zpSlices(j);
      for (size_t i=0;i<n;++i) {
        if (!(P==1 ? zpWaitBlock(i+1,comm->abortFlag) : zpWait(zpReady(mb,i%P),i+1,comm->abortFlag))) break;
        fence_acq_rel_sys();
        if (j.tx) st_relaxed_sys_global(j.tx->tail,j.firstOut+i+1);
        if (j.rx) st_relaxed_sys_global(j.rx->head,j.firstIn+i+1);
      }
    }
    return;
  }
  ncclShmemGroup& sg=ncclShmem.groups[group];
  ZpCx cx;
  cx.tid=t; cx.nworkers=W; cx.cnt=&sg.zcCount;
  cx.barrier=grouped ? 10+group : 12;
  cx.physicalTid=physicalTid;
  uint64_t* token=(uint64_t*)(mb+48);
  const bool prof=(j.mode&256)!=0;
  unsigned long long* zs=(unsigned long long*)(comm->zcStats+ncclShmem.channelId*ZC_STAT_N);
  uint64_t begin=prof ? globaltimer() : 0;
  uint64_t rxWait=0, txWait=0, tokenWait=0;
  int skip=0, penalty=0; bool ok=true;
  const size_t firstSlice=grouped ? (size_t)group : (size_t)part;
  const size_t sliceStride=grouped ? 2u : (size_t)P;
  const bool netPack=(j.mode&(1<<27)) && !(j.mode&4) && j.tx && (j.tx->flags&NCCL_ZC_NET);
  const size_t nSlices=zpSlices(j);
  for (size_t i=firstSlice; i<nSlices; i+=sliceStride) {
    const uint64_t a=j.firstIn+i, b=j.firstOut+i;
    size_t off; int U;
    zpSlice(j,i,off,U);
    if (!t) {
      if (j.rx) {
        const uint64_t w0=prof ? globaltimer() : 0;
        ok=ok && zpWait(j.rx->tail,a+1,comm->abortFlag);
        if (prof) rxWait+=globaltimer()-w0;
      }
      if (j.tx) {
        const uint64_t w0=prof ? globaltimer() : 0;
        ok=ok && zpWait(j.tx->head,b+1,comm->abortFlag,NCCL_STEPS);
        if (prof) txWait+=globaltimer()-w0;
      }
      sg.srcs[1]=ok && j.rx ? zpBuf(j.rx,a) : nullptr;
      sg.dsts[0]=j.tx ? (ok ? zpBuf(j.tx,b) : nullptr) : j.dst+off;
      sg.zcCount=0; sg.zcBase=ok;
    }
    cx.sync();
    if (!sg.zcBase) break;
    const uint64_t start=prof ? globaltimer() : 0;
    const int wire=zpCodec(cx,(char*)sg.srcs[1],j.src+off,(char*)sg.dsts[0],U,
                           j.tx ? j.tx->stepSize : 0,skip,penalty,j.mode,zpSlicePolicy(j,i,netPack));
    cx.sync();
    if (!t) {
      const uint64_t done=prof ? globaltimer() : 0;
      if (j.tx && j.tx->connFifo) j.tx->connFifo[b%NCCL_STEPS].size=wire;
      if (dedicated) {
        if (P==1) zpReleaseBlock(i+1);
        else st_release_sys_global(zpReady(mb,part),i+1);
      } else {
        if ((grouped || P>1) && i) {
          const uint64_t w0=prof ? globaltimer() : 0;
          ok=localToken ? zpWaitBlock(i,comm->abortFlag) : zpWait(token,i,comm->abortFlag);
          if (prof) tokenWait+=globaltimer()-w0;
        }
        if (ok) {
          fence_acq_rel_sys();
          if (j.tx) st_relaxed_sys_global(j.tx->tail,b+1);
          if (j.rx) st_relaxed_sys_global(j.rx->head,a+1);
          if (localToken) zpReleaseBlock(i+1);
          else if (grouped || P>1) st_release_sys_global(token,i+1);
        }
      }
      if (prof) {
        atomicAdd(zs+3,done-start); atomicAdd(zs+4,globaltimer()-done);
        atomicAdd(zs+5,1ull); atomicAdd(zs+6,(unsigned long long)U); atomicAdd(zs+10,(unsigned long long)wire);
        if (j.tx && wire<=U) atomicAdd(zs+14,1ull);
        if (!part && !i) {
          zs[7]=j.rx && (j.rx->flags&NCCL_ZC_NET); zs[8]=j.tx && (j.tx->flags&NCCL_ZC_NET);
          zs[20]=P; zs[21]=j.nt; zs[23]=W;
        }
      }
    }
    // No end-of-iteration rendezvous is needed here: workers may wait at
    // the next iteration's setup barrier while lane 0 retires this slice.
    // The per-slice completion barrier above already protects the payload.
  }
  if (prof && !t) {
    if (!part && !group) zs[22]+=globaltimer()-begin;
    // The P>1 stripe path reuses the helper command loop, which owns 16..18.
    // Keep these counters in the newly reserved slots 24..26. Token is within post.
    atomicAdd(zs+24,rxWait);
    atomicAdd(zs+25,txWait);
    atomicAdd(zs+26,tokenWait);
  }
}

static __device__ __forceinline__ void zpStripe(uint32_t* mb, ncclKernelComm* comm, int part, int P) {
  const ZpJob j = *(const ZpJob*)(mb+16);
  if (threadIdx.x>=j.nt) return;
  zpStripeImpl(j,mb,comm,part,P);
}

static __device__ __noinline__ void zpRing(int nt, ncclDevWorkColl* w) {
  ncclKernelComm* comm=&ncclShmem.comm;
  int ch=ncclShmem.channelId;
  int P=gridDim.x/__popcll(ncclShmem.args.channelMask);
  uint32_t* mb=ncclShmem.comm.zcMb+ch*ZC_MB_N;
  size_t off,n,k;
  ncclCollCbdPart(w,ch,NCCL_PROTO_SIMPLE,4,(size_t*)nullptr,&off,&n,&k);
  if (!n) return;
  const bool prof=ncclShmem.comm.zcPipe&256;
  uint64_t begin=prof ? globaltimer() : 0;
  ZpJob j;
  uint32_t seq=0;
  if (!threadIdx.x) {
    auto& ring=ncclShmem.channel.ring;
    j.rx=ring.userRanks[ncclShmem.comm.nRanks-1]==w->root ? nullptr : ncclShmem.channel.peers[ring.prev]->recv;
    j.tx=ncclShmem.comm.rank==w->root ? nullptr : ncclShmem.channel.peers[ring.next]->send;
    j.src=(char*)w->sendbuff+4*off;
    j.dst=j.tx ? nullptr : (char*)w->recvbuff+4*off;
    j.bytes=4*n; j.chunk=4*k; j.nt=nt; j.mode=ncclShmem.comm.zcPipe;
    j.firstIn=j.rx ? j.rx->step : 0; j.firstOut=j.tx ? j.tx->step : 0;
    *(ZpJob*)(mb+16)=j;
    *(uint64_t*)(mb+48)=0;
    ncclShmem.groups[0].zcRecvBytes=0;
    if (zpDedicated(j)) {
      for (int p=0;p<P;++p) *zpReady(mb,p)=0;
      __threadfence();
    }
    if (zpStreamOn(j,P)) {
      ncclShmem.groups[1].zcRecvBytes=0;
      ncclShmem.groups[1].zcMaxExp=0;
      ncclShmem.groups[1].zcCount=0;
      ncclShmem.groups[1].dstSizes[0]=0;
      ncclShmem.groups[1].zcBase=0;
      ncclShmem.groups[1].dstSizes[3]=0;
      ncclShmem.groups[1].zcNetRecv=0;
      ncclShmem.groups[1].zcNetSend=0;
      for (int k=0;k<NCCL_STEPS;++k) ncclShmem.groups[2+k].dstSizes[0]=0;
      if (zpFarLaunch(P)) {
        ZpFar* F=zpFar(comm);
        F->ready=0; F->stop=0; F->zero=0;
        for (int k=0;k<NCCL_STEPS;++k) F->s[k].done=0;
      }
    }
    if (P>1) {
      seq=*(volatile uint32_t*)mb+1;
      mb[1]=ZP_CMD;
      __threadfence();
      *(volatile uint32_t*)mb=seq;
    }
  }
  barrier_sync(13,nt);
  zpStripe(mb,comm,0,P);
  barrier_sync(13,nt);
  if (!threadIdx.x) {
    for (int p=1;p<P;p++) {
      int spins=0;
      while (*(volatile uint32_t*)(mb+ZC_MB_DONE(p))!=seq) {
        if (++spins==NCCL_SPINS_BEFORE_CHECK_ABORT) {
          if (*comm->abortFlag) break;
          spins=0;
        }
      }
    }
    __threadfence();
    const size_t steps=zpSlices(j);
    if (j.rx) j.rx->step=j.firstIn+steps;
    if (j.tx) j.tx->step=j.firstOut+steps;
    if (prof) comm->zcStats[ch*ZC_STAT_N+9]+=globaltimer()-begin;
  }
  barrier_sync(13,nt);
}
