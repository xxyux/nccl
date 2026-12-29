/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "network/unpack/unpack.h"
#include <cassert>
#include <type_traits>

enum primsMode {
  primsModeDefault = 0,
  primsModePatRs = 1,
  primsModePatAg = 2
};

template <typename T, typename RedOp, typename Fan, int Direct, int SlicePerChunk, int StepPerSlice, int Unroll,
          int P2p, int MultimemSrcs, int MultimemDsts, bool isNetOffload, int ZcB>
class Primitives<T, RedOp, Fan, Direct,
                 ProtoSimple<SlicePerChunk, StepPerSlice, Unroll, MultimemSrcs, MultimemDsts, ZcB>, P2p, isNetOffload> {
  static constexpr int MaxRecv = Fan::MaxRecv, MaxSend = Fan::MaxSend;
  static constexpr int Input = 0, Output = 1;
  static constexpr int RoleInput = 0x01, RoleOutput = 0x02, RoleWaitRecv = 0x04, RoleWaitSend = 0x08,
                       RolePostSend = 0x10, RolePostRecv = 0x20, Aborted = 0x40, NetRegMode = 0x80,
                       ConnFifoEnabled = 0x100, DirectWrite = 0x200, DirectRead = 0x400, PatMode = 0x800,
                       NvlsMinPolling = 0x1000, NetDeviceUnpack = 0x2000, AnyNetDeviceUnpack = 0x4000,
                       RoleWaitPatNvls = 0x8000, RolePostPatNvls = 0x10000, ZcNet = 0x20000;
  const int tid, tidInBlock;
  const int nthreads;
  int nworkers;
  const int stepSize;
  Fan fan;
  int index; // Peer index I'm responsible for
  int flags;
  int group;
  uint64_t step;
  struct ncclPatPeer* patNvlsPeer = NULL;
  struct ncclConnInfo* conn = NULL;
  struct ncclConnFifo* connFifo = NULL;
  T* connEltsFifo;
  T* directBuff = NULL;
  uint64_t* connStepPtr;
  uint64_t connStepCache; // Cache last seen value of (*connStepPtr)
  int connStepSize; // Connection step size
  void* netDeviceHandle;
  uint64_t accSize;
#if ZC_EXP
  int zcMode, zcFake, zcBurn, zcSkip; // zc knobs, copied from ncclShmem.comm
#else
  // Production build (ZC_EXP=0, the default): the experiment knobs (ZC_PROF / ZC_FAKE / ZC_BURN / ZC_SKIP and the
  // net-hop packer) are compile-time zero, so everything except the brz broadcast compiles to the original code.
  // With the knobs as members the plain reduce / broadcast were 4-10% slower than the stock library at 16 channels
  // (runs/redprof_libh1, runs/redprof_lib4n): the kernels are built with -maxrregcount=96.
  static constexpr int zcMode = 0, zcFake = 0, zcBurn = 0, zcSkip = 0;
#endif
  uint64_t zcWait;             // zc: ns spent spinning in waitPeer since the last flush
  static constexpr int zcBrz = ZcB; // zc: 1 = the primitives of the packed broadcast, 2 / 3 = of the packed reduce
  int zcBrzSkip = 0, zcBrzPen = 0; // zc brz: raw slices left before the packer is tried again, last penalty

  // Don't use barrier 0 as it's used by the final sync
  __device__ void barrier() {
    if (nthreads == WARP_SIZE) __syncwarp();
    else {
      int bar = 15 - group;
      barrier_sync(bar, nthreads);
    }
  }
  __device__ void subBarrier() {
    if (nworkers == WARP_SIZE) __syncwarp();
    else {
      int bar = 15 - group - (nworkers != nthreads ? 1 : 0);
      barrier_sync(bar, nworkers);
    }
  }

  template <bool isHierarchical>
  __device__ __forceinline__ void patBarrier() {
    barrier_sync(15, isHierarchical ? NCCL_PAT_MULTI_RPN_NWORKERS : NCCL_PAT_NWORKERS);
  }

  __device__ bool barrierAny(int vote) {
    if (nthreads == WARP_SIZE) {
      return __any_sync(~0u, vote);
    } else {
      int name = 15 - group;
      return barrier_red_or(vote, name, nthreads);
    }
  }
  __device__ bool subBarrierAny(int vote) {
    if (nworkers == WARP_SIZE) {
      return __any_sync(~0u, vote);
    } else {
      int name = 15 - group - (nworkers != nthreads ? 1 : 0);
      return barrier_red_or(vote, name, nworkers);
    }
  }

  inline __device__ uint64_t loadStepValue(uint64_t* ptr) {
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12010
    if (flags & NvlsMinPolling) {
      uint64_t ans;
      asm volatile("multimem.ld_reduce.acquire.sys.global.min.u64 %0, [%1];"
                   : "=l"(ans)
                   : "l"(cvta_to_global(ptr))
                   : "memory");
      return ans;
    }
#endif
    // volatile is faster than acquire but not as correct. Make sure reduceCopy
    // loads data using volatile so it doesn't see stale data in L1.
    return ld_volatile_global(ptr);
  }

  template <int DirectRecv, int DirectSend, int Recv, int Send, int Src, int Dst>
  __device__ __forceinline__ void waitPeer(intptr_t srcIx, intptr_t dstIx, int offset, int nelts) {
    const bool isSendNotRecv = (Send && Recv) ? (flags & RoleWaitSend) : Send;
    // Yes, for some template arguments this code will be unreachable.  That's fine.
    // coverity[dead_error_line]
    if ((flags & (Recv * RoleWaitRecv)) || (flags & (Send * RoleWaitSend))) {
      int spins = 0;
      uint64_t zw0 = (zcMode & 1) ? globaltimer() : 0;
      while (connStepCache + (isSendNotRecv ? NCCL_STEPS : 0) < step + StepPerSlice) {
        connStepCache = loadStepValue(connStepPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
      if (zcMode & 1) zcWait += globaltimer() - zw0;
    }
    if ((zcMode & 6) && !isSendNotRecv && (flags & (Recv * RoleWaitRecv)) && (flags & ZcNet) && index == 0 &&
        connFifo != nullptr)
      ncclShmem.groups[group].zcRecvBytes = loadSsize(&connFifo[step % NCCL_STEPS].zcSize);

    if (flags & (Recv * RoleWaitRecv | Send * RoleWaitSend)) {
      if ((flags & ConnFifoEnabled) && (flags & (Send * RoleWaitSend))) {
        size_t zsz = nelts * sizeof(T);
        // zc fake ratio: put only zcFake/256 of the bytes on the wire (the receiver then reads stale bytes: timing only)
        if (zcFake && (flags & ZcNet) && zsz >= 65536) zsz = ((zsz * zcFake) >> 8) & ~(size_t)15;
        connFifo[step % NCCL_STEPS].size = zsz;
      }

      void** ptrs = isSendNotRecv ? (ncclShmem.groups[group].dsts + Dst) : (ncclShmem.groups[group].srcs + Src);
      if ((flags & NetRegMode) && ((!isSendNotRecv && DirectRecv) || (isSendNotRecv && DirectSend))) {
        if (P2p) {
          ptrs[index] = NULL;
        } else {
          if (isSendNotRecv) {
            if (!Recv) ptrs[index] = NULL;
            else ptrs[index] = (T*)ncclShmem.groups[group].userOutput + dstIx + offset;
          } else {
            ptrs[index] = (T*)ncclShmem.groups[group].userOutput + srcIx + offset;
          }
        }
      } else if ((flags & ConnFifoEnabled) && connFifo[step % NCCL_STEPS].mode == NCCL_MODE_OFFSET) {
        ptrs[index] = connEltsFifo + loadSsize(&connFifo[step % NCCL_STEPS].offset) / sizeof(T);
      } else if (isSendNotRecv && DirectSend) {
        if (flags & DirectWrite) {
          ptrs[index] = directBuff + dstIx + offset;
        } else if (flags & DirectRead) {
          // empty send
          ptrs[index] = nullptr;
        } else {
          ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
        }
      } else if (!isSendNotRecv && DirectRecv) {
        if (flags & DirectRead) {
          ptrs[index] = directBuff + srcIx + offset;
        } else if (flags & DirectWrite) {
          ptrs[index] = directBuff + dstIx + offset;  // send to next from my output buffer
        } else {
          ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
        }
      } else {
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
        ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
      }
      if (flags & NetDeviceUnpack) {
        ncclNetDeviceIncrementHead(group, index);
      }
      step += StepPerSlice;
    }
  }

  template <int Recv, int Send>
  inline __device__ void postPeer(bool dataStored) {
    if (flags & (Recv * RolePostRecv | Send * RolePostSend)) {
      step += StepPerSlice;
      if (Send && (flags & RolePostSend) && (dataStored || (flags & ConnFifoEnabled))) {
        fence_acq_rel_sys();
      }
      st_relaxed_sys_global(connStepPtr, step);
    }
  }


  // ---- zc: fused reduce/copy with a fixed-rate exponent packer on one network peer ----
  // K = 1: T is float, SUM.  8 elements = 4 u64 raw  ->  3 u64 of sign+mantissa (24 bit each) + u32 of 4-bit codes
  // K = 2: bytes that are bf16 pairs, copy. 8 elements = 2 u64 raw  ->  1 u64 (8 bit each) + u32 of 4-bit codes
  // Code c < 14: exponent base + c; 14: exponent 0 (zeros, denormals); 15: escape, the element's bits are in a patch.
  // Packed slot: u64 count | base << 32, u64 magic | G << 32, rest[G * RW] u64, codes[G rounded up to even] u32,
  //              patches[count] u64 (element index | bits << 32).
  // Lossless for any data and any base. Returns false when the escapes do not fit (packDst only): the caller then
  // writes the slice raw; the receiver tells the two apart by the number of bytes received.
  // ---- zc brz: ring broadcast with packed slices (zc_brz.h) ----
  struct ZbCx {
    int tid, nworkers;
    int* cnt;
    Primitives* p;
    __device__ __forceinline__ int count() { return *(volatile int*)cnt; }
    __device__ __forceinline__ int add(int v) { return atomicAdd(cnt, v); }
    __device__ __forceinline__ void sync() { p->subBarrier(); }
    // zc rdz2: the workers of a warp (all 32 are workers and make the same calls). scan: the sum of v over the
    // lanes below, tot = over the warp. ballot: bit i = p of lane i. alloc: lane 0 adds n to the shared counter, every lane gets the old value.
    __device__ __forceinline__ uint32_t scan(uint32_t v, uint32_t& tot) {
      const int lane = tid & 31;
      uint32_t s = v;
#pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const uint32_t u = __shfl_up_sync(0xffffffffu, s, d);
        if (lane >= d) s += u;
      }
      tot = __shfl_sync(0xffffffffu, s, 31);
      return s - v;
    }
    __device__ __forceinline__ uint32_t ballot(bool p) { return __ballot_sync(0xffffffffu, p); }
    __device__ __forceinline__ int alloc(int n) {
      int b = 0;
      if ((tid & 31) == 0) b = atomicAdd(cnt, n);
      return __shfl_sync(0xffffffffu, b, 0);
    }
  };
  template <int Recv, int Send, int Dst>
  __device__ __forceinline__ bool zcBrzSlice(std::false_type, int U, int& zwire, int& zpk) {
    return false;
  }
  // One slice of U bytes. Every slot starts with the header (ZB_HDR bytes); the root packs or falls back to raw, the
  // other ranks follow the header: unpack to the user output and pass the slot on as it came.
  //   root (send, copySend):  srcs[0] user input, dsts[Dst] slot, dsts[0] user output when Dst
  //   others (recv, recvCopySend): srcs[0] slot, dsts[0] user output, dsts[1] slot when Send
  template <int Recv, int Send, int Dst>
  __device__ __forceinline__ bool zcBrzSlice(std::true_type, int U, int& zwire, int& zpk) {
    ncclShmemGroup& sg = ncclShmem.groups[group];
    const int slot = stepSize * (int)sizeof(T);
    ZbCx cx = {tid, nworkers, &sg.zcCount, this};
    if (!Recv) {
      void* src = sg.srcs[0];
      char* pk = (char*)sg.dsts[Dst];
      void* out = Dst ? sg.dsts[0] : nullptr;
      const bool tryPack = U >= ZB_MINBYTES && zcBrzSkip == 0 && (((uintptr_t)src | (uintptr_t)out) & 15) == 0;
      int np = -1;
      if (tryPack) np = zbPackSlice(cx, src, out, pk, U, slot);
      if (np >= 0) {
        zcBrzPen = 0;
        zwire = zbWire(zbLay(U), np);
        zpk = 1;
      } else {
        // raw; after a slice that did not fit, skip the packer for 1, 2, 4 .. 64 slices
        if (tryPack) {
          zcBrzPen = zcBrzPen == 0 ? 1 : (zcBrzPen < 64 ? 2 * zcBrzPen : 64);
          zcBrzSkip = zcBrzPen;
        } else if (zcBrzSkip > 0) {
          zcBrzSkip--;
        }
        void* zd[2];
        zd[0] = Dst ? out : (void*)(pk + ZB_HDR);
        zd[1] = pk + ZB_HDR;
        reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 2, /*PreOpSrcs*/ 0>(tid, nworkers, /*redArg*/ 0, false, 1,
                                                                         sg.srcs, 1 + Dst, zd, U);
        if (tid == 0) *(uint64_t*)pk = 0;
        zwire = U + ZB_HDR;
      }
    } else {
      char* pk = (char*)sg.srcs[0];
      char* fw = Send ? (char*)sg.dsts[1] : nullptr;
      const int np = Send ? zbUnpackSlice<1>(cx, pk, fw, sg.dsts[0], U) : zbUnpackSlice<0>(cx, pk, fw, sg.dsts[0], U);
      if (np >= 0) {
        zwire = zbWire(zbLay(U), np);
        zpk = 2;
      } else {
        void* zs[1];
        void* zd[2];
        zs[0] = pk + ZB_HDR;
        zd[0] = sg.dsts[0];
        zd[1] = fw + ZB_HDR;
        reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 2, /*PreOpSrcs*/ 0>(tid, nworkers, /*redArg*/ 0, false, 1, zs,
                                                                         1 + Send, zd, U);
        if (Send && tid == 0) *(uint64_t*)fw = 0;
        zwire = U + ZB_HDR;
      }
    }
    if (Send && (flags & RoleWaitSend) && (flags & ConnFifoEnabled))
      connFifo[(step - StepPerSlice) % NCCL_STEPS].size = zwire;
    return true;
  }

  // ---- zc rdz: ring reduce of fp32 sums with packed partial sums (zc_rdz.h) ----
  template <int Recv, int Send>
  __device__ __forceinline__ bool zcRdzSlice(std::false_type, int U, int& zwire, int& zpk) {
    return false;
  }
  // One slice of U bytes. Every slot starts with the header (ZB_HDR bytes).
  //   first rank (send):         srcs[0] user input, dsts[0] slot: packs, or sends raw
  //   others (recvReduceSend):   srcs[0] user input, srcs[1] slot in, dsts[0] slot out: unpacks, adds, packs again;
  //                              a raw slot in is passed on raw
  //   root (recvReduceCopy):     srcs[0] user input, srcs[1] slot in, dsts[0] user output
  template <int Recv, int Send>
  __device__ __forceinline__ bool zcRdzSlice(std::true_type, int U, int& zwire, int& zpk) {
    ncclShmemGroup& sg = ncclShmem.groups[group];
    // PreMulSum (reduce AVG): the local input is scaled by the op's scalar (1 / nRanks) before the adds, as
    // the pre-op of FuncPreMulSum does; the packed wire format itself is untouched
    constexpr bool ZPre = std::is_same<T, float>::value && std::is_same<RedOp, FuncPreMulSum<float>>::value;
    constexpr int ZP = ZPre ? 1 : 0;
    const float zmul = ZPre ? __uint_as_float((uint32_t)sg.redOpArgs) : 1.0f;
    const int slot = stepSize * (int)sizeof(T);
    ZbCx cx = {tid, nworkers, &sg.zcCount, this};
    void* src = sg.srcs[0];
    char* in = Recv ? (char*)sg.srcs[1] : nullptr;
    char* out = (char*)sg.dsts[0];
    const int npIn = Recv ? zrHdr(in) : 0;
    const bool al = (((uintptr_t)src | (Send ? (uintptr_t)0 : (uintptr_t)out)) & 15) == 0;
    void* zs[2];
    void* zd[1];
    zs[0] = src;
    zs[1] = in + ZB_HDR;
    if (Send) {
      const bool tryPack = U >= ZR_MINBYTES && zcBrzSkip == 0 && npIn >= 0;
      int np = -1;
      if (tryPack) {
        if (Recv) np = al ? zrSlice<1, 1, 1, ZP>(cx, in, npIn, src, out, U, slot, zmul) : zrSlice<1, 1, 0, ZP>(cx, in, npIn, src, out, U, slot, zmul);
        else np = al ? zrSlice<0, 1, 1, ZP>(cx, in, 0, src, out, U, slot, zmul) : zrSlice<0, 1, 0, ZP>(cx, in, 0, src, out, U, slot, zmul);
      }
      if (np >= 0) {
        zcBrzPen = 0;
        zwire = zrWire(zrLay(U), np);
        zpk = 1;
      } else {
        // raw; after a slice that did not fit, skip the packer for 1, 2, 4 .. 64 slices
        if (tryPack) {
          zcBrzPen = zcBrzPen == 0 ? 1 : (zcBrzPen < 64 ? 2 * zcBrzPen : 64);
          zcBrzSkip = zcBrzPen;
        } else if (zcBrzSkip > 0) {
          zcBrzSkip--;
        }
        if (Recv && npIn >= 0) {
          if (al) zrSlice<1, 0, 1, ZP>(cx, in, npIn, src, out + ZB_HDR, U, slot, zmul);
          else zrSlice<1, 0, 0, ZP>(cx, in, npIn, src, out + ZB_HDR, U, slot, zmul);
        } else {
          zd[0] = out + ZB_HDR;
          reduceCopy<Unroll, RedOp, T, 0, 1 + Recv, 1 + Recv, 0, 1, 1, ZP>(
            tid, nworkers, sg.redOpArgs, false, 1 + Recv, zs, 1, zd, U / (int)sizeof(T));
        }
        if (tid == 0) *(uint64_t*)out = 0;
        zwire = U + ZB_HDR;
      }
    } else if (npIn >= 0) {
      if (al) zrSlice<1, 0, 1, ZP>(cx, in, npIn, src, out, U, slot, zmul);
      else zrSlice<1, 0, 0, ZP>(cx, in, npIn, src, out, U, slot, zmul);
      zpk = 2;
    } else {
      zd[0] = out;
      reduceCopy<Unroll, RedOp, T, 0, 2, 2, 0, 1, 1, ZP>(tid, nworkers, sg.redOpArgs, false, 2, zs, 1, zd,
                                                        U / (int)sizeof(T));
    }
    if (Send && (flags & RoleWaitSend) && (flags & ConnFifoEnabled))
      connFifo[(step - StepPerSlice) % NCCL_STEPS].size = zwire;
    return true;
  }

  // ---- zc rdz2: the same roles with the second format (zc_rdz2.h, ZC_RDZ=2) ----
  template <int Recv, int Send>
  __device__ __forceinline__ bool zcRdz2Slice(std::false_type, int U, int& zwire, int& zpk) {
    return false;
  }
  // The workers of this block in the pool of the P blocks of the channel (P = 1: the block alone, as ZbCx).
  // ZC_MB_N in device.h: what the blocks share.
  struct ZbCx2 {
    int tid, nworkers;  // in the pool
    int* cnt;
    int* cntS;  // P > 1: the copy of the counter in the shared memory of this block, made when the slice is joined
    Primitives* p;
    uint32_t* mb;
    int P;
    uint32_t seq;  // the command of the slice (thread 0 only)
    uint64_t t0;   // when it was posted (ZC_PROF)
    __device__ __forceinline__ int count() { return *(volatile int*)cntS; }
    __device__ __forceinline__ int add(int v) { return atomicAdd(cnt, v); }
    // the end of a slice: the workers of this block, then the helpers
    __device__ __forceinline__ void sync() {
      p->subBarrier();
      if (P > 1) {
        if (tid == 0) {
          const bool zp = p->zcMode & 1;
          uint64_t t1 = 0;
          if (zp) t1 = globaltimer();
          for (int q = 1; q < P; q++) {
            int spins = 0, abort = 0;
            while (*(volatile uint32_t*)(mb + ZC_MB_DONE(q)) != seq) {
              if (checkAbort(abort, 1, spins)) break;
            }
          }
          *(volatile int*)cntS = *(volatile int*)cnt;
          if (zp) {
            uint64_t* zs = ncclShmem.comm.zcStats + ncclShmem.channelId * ZC_STAT_N;
            zs[11] += globaltimer() - t1;
            zs[19] += t1 - t0;
          }
        }
        p->subBarrier();
      }
    }
    __device__ __forceinline__ uint32_t scan(uint32_t v, uint32_t& tot) {
      const int lane = tid & 31;
      uint32_t s = v;
#pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const uint32_t u = __shfl_up_sync(0xffffffffu, s, d);
        if (lane >= d) s += u;
      }
      tot = __shfl_sync(0xffffffffu, s, 31);
      return s - v;
    }
    __device__ __forceinline__ uint32_t ballot(bool p) { return __ballot_sync(0xffffffffu, p); }
    __device__ __forceinline__ int alloc(int n) {
      int b = 0;
      if ((tid & 31) == 0) b = atomicAdd(cnt, n);
      return __shfl_sync(0xffffffffu, b, 0);
    }
  };
  // zr2Slice on the pool: thread 0 posts the command of the slice to the helpers first; a slice without packed
  // output (which has no count to wait for) is joined here
  template <int In, int Out, int Al, int Pre = 0>
  __device__ __forceinline__ int zr2Run(ZbCx2& cx, const void* in, const void* src, void* out, int U, int slot,
                                       float mul = 1.0f) {
    if (cx.P > 1 && tid == 0) {
      uint32_t* mb = cx.mb;
      const uint32_t s = *(volatile uint32_t*)mb + 1;
      if (zcMode & 1) {
        cx.t0 = globaltimer();
        *(uint64_t*)(mb + ZC_MB_T0) = cx.t0;
      }
      mb[1] = In | (Out << 1) | (Al << 2) | (Pre << 3);
      mb[5] = Pre ? __float_as_uint(mul) : 0;
      mb[2] = (uint32_t)U;
      mb[3] = (uint32_t)slot;
      mb[4] = (uint32_t)nworkers | ((uint32_t)(cx.nworkers - nworkers) / (cx.P - 1)) << 16;
      *(uint64_t*)(mb + 6) = (uint64_t)(uintptr_t)in;
      *(uint64_t*)(mb + 8) = (uint64_t)(uintptr_t)src;
      *(uint64_t*)(mb + 10) = (uint64_t)(uintptr_t)out;
      mb[ZC_MB_CNT] = 0;
      __threadfence();
      *(volatile uint32_t*)mb = s;
      cx.seq = s;
    }
    if (cx.P > 1) subBarrier();  // the counter is reset before a worker of this block uses it
    const int n = zr2Slice<In, Out, Al, 0, Pre>(cx, in, src, out, U, slot, nullptr, nullptr, mul);
    if (!Out && cx.P > 1) cx.sync();
    return n;
  }
  template <int Recv, int Send>
  __device__ __forceinline__ bool zcRdz2Slice(std::true_type, int U, int& zwire, int& zpk) {
    ncclShmemGroup& sg = ncclShmem.groups[group];
    constexpr bool ZPre = std::is_same<T, float>::value && std::is_same<RedOp, FuncPreMulSum<float>>::value;
    constexpr int ZP = ZPre ? 1 : 0;
    const float zmul = ZPre ? __uint_as_float((uint32_t)sg.redOpArgs) : 1.0f;
    const int slot = stepSize * (int)sizeof(T);
    const int zP = (int)gridDim.x / __popcll(ncclShmem.args.channelMask);
    uint32_t* zmb = ncclShmem.comm.zcMb + ncclShmem.channelId * ZC_MB_N;
    // the pool: the workers of this block first, then those of the helpers (which may have fewer warps)
    const int zWh = zP > 1 ? max(nworkers - WARP_SIZE * ncclShmem.comm.zcMbLess, WARP_SIZE) : 0;
    ZbCx2 cx = {tid, nworkers + (zP - 1) * zWh, zP > 1 ? (int*)(zmb + ZC_MB_CNT) : &sg.zcCount, &sg.zcCount, this, zmb, zP, 0, 0};
    void* src = sg.srcs[0];
    char* in = Recv ? (char*)sg.srcs[1] : nullptr;
    char* out = (char*)sg.dsts[0];
    const int nIn = Recv ? zr2Hdr(in) : 0;
    const bool al = (((uintptr_t)src | (Send ? (uintptr_t)0 : (uintptr_t)out)) & 15) == 0;
    void* zs[2];
    void* zd[1];
    zs[0] = src;
    zs[1] = in + ZB_HDR;
    if (Send) {
      // the threads of a warp work together (scan / alloc): whole warps of workers only
      const bool tryPack = U >= ZR_MINBYTES && zcBrzSkip == 0 && nIn >= 0 && (nworkers & 31) == 0;
      int np = -1;
      if (tryPack) {
        if (Recv) np = al ? zr2Run<1, 1, 1, ZP>(cx, in, src, out, U, slot, zmul) : zr2Run<1, 1, 0, ZP>(cx, in, src, out, U, slot, zmul);
        else np = al ? zr2Run<0, 1, 1, ZP>(cx, in, src, out, U, slot, zmul) : zr2Run<0, 1, 0, ZP>(cx, in, src, out, U, slot, zmul);
      }
      if (np >= 0) {
        zcBrzPen = 0;
        zwire = zr2Wire(zr2Lay(U), np);
        zpk = 1;
      } else {
        // raw; after a slice that did not fit, skip the packer for 1, 2, 4 .. 64 slices
        if (tryPack) {
          zcBrzPen = zcBrzPen == 0 ? 1 : (zcBrzPen < 64 ? 2 * zcBrzPen : 64);
          zcBrzSkip = zcBrzPen;
        } else if (zcBrzSkip > 0) {
          zcBrzSkip--;
        }
        if (Recv && nIn >= 0) {
          if (al) zr2Run<1, 0, 1, ZP>(cx, in, src, out + ZB_HDR, U, slot, zmul);
          else zr2Run<1, 0, 0, ZP>(cx, in, src, out + ZB_HDR, U, slot, zmul);
        } else {
          zd[0] = out + ZB_HDR;
          reduceCopy<Unroll, RedOp, T, 0, 1 + Recv, 1 + Recv, 0, 1, 1, ZP>(
            tid, nworkers, sg.redOpArgs, false, 1 + Recv, zs, 1, zd, U / (int)sizeof(T));
        }
        if (tid == 0) *(uint64_t*)out = 0;
        zwire = U + ZB_HDR;
      }
    } else if (nIn >= 0) {
      if (al) zr2Run<1, 0, 1, ZP>(cx, in, src, out, U, slot, zmul);
      else zr2Run<1, 0, 0, ZP>(cx, in, src, out, U, slot, zmul);
      zpk = 2;
    } else {
      zd[0] = out;
      reduceCopy<Unroll, RedOp, T, 0, 2, 2, 0, 1, 1, ZP>(tid, nworkers, sg.redOpArgs, false, 2, zs, 1, zd,
                                                          U / (int)sizeof(T));
    }
    if (Send && (flags & RoleWaitSend) && (flags & ConnFifoEnabled))
      connFifo[(step - StepPerSlice) % NCCL_STEPS].size = zwire;
    return true;
  }

  // zc skip: touch user memory only (read src and/or write dst), 64 bytes per thread per iteration
  __device__ __forceinline__ void zcTouch(void* src, void* dst, size_t nBytes) {
    const size_t n = nBytes / 64;
    uint64_t a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t i = tid; i < n; i += nworkers) {
      if (src) {
        uint64_t* p = (uint64_t*)src + i * 8;
        for (int k = 0; k < 8; k++) a[k] = ld_volatile_global(p + k);
      }
      if (dst) {
        uint64_t* q = (uint64_t*)dst + i * 8;
        for (int k = 0; k < 8; k++) q[k] = a[k];
      }
    }
  }

  template <int K>
  __device__ __forceinline__ uint64_t zcAdd(uint64_t a, uint64_t b) {
    if (K != 1) return a;
    uint32_t lo = __float_as_uint(__uint_as_float((uint32_t)a) + __uint_as_float((uint32_t)b));
    uint32_t hi = __float_as_uint(__uint_as_float((uint32_t)(a >> 32)) + __uint_as_float((uint32_t)(b >> 32)));
    return (uint64_t)lo | ((uint64_t)hi << 32);
  }
  static __device__ __forceinline__ int zcPatchCap(int G) { return G / 2 - 8; }
  template <int K>
  static __device__ __forceinline__ int zcWireBytes(int G, int count) {
    constexpr int RW = (K == 1) ? 3 : 1;
    return (16 + G * RW * 8 + ((G + 1) & ~1) * 4 + count * 8 + 15) & ~15;
  }

  template <int K>
  __device__ __forceinline__ bool zcOp(int nSrcs, void** srcs, int nDsts, void** dsts, int packSrc, int packDst,
                                       int nBytes) {
    constexpr int W = (K == 1) ? 4 : 2;
    constexpr int RW = (K == 1) ? 3 : 1;
    const int G = nBytes / (8 * W);
    const int pcap = zcPatchCap(G);
    ncclShmemGroup& sg = ncclShmem.groups[group];
    uint32_t base = 0, cnt = 0;
    uint64_t* pk = (uint64_t*)(packSrc >= 0 ? srcs[packSrc] : dsts[packDst]);
    uint64_t* prest = pk + 2;
    uint32_t* pcodes = (uint32_t*)(prest + (size_t)G * RW);
    uint64_t* ppatch = (uint64_t*)(pcodes + ((G + 1) & ~1));
    if (packSrc >= 0) {
      uint64_t h0 = ld_volatile_global(pk);
      cnt = (uint32_t)h0;
      base = (uint32_t)(h0 >> 32);
    } else {
      base = (uint32_t)sg.zcBase;
    }
    uint32_t mx = 0;
    int lesc = 0;
    for (int g = tid; g < G; g += nworkers) {
      uint64_t acc[4] = {0, 0, 0, 0};
      for (int s = 0; s < nSrcs; s++) {
        uint64_t v[4] = {0, 0, 0, 0};
        if (s == packSrc) {
          uint64_t r[3] = {0, 0, 0};
          for (int i = 0; i < RW; i++) r[i] = ld_volatile_global(prest + (size_t)g * RW + i);
          uint32_t c = ld_volatile_global<4>(cvta_to_global(pcodes + g)).native;
          for (int k = 0; k < 8; k++) {
            uint32_t ck = (c >> (4 * k)) & 15;
            uint32_t e = ck < 14 ? base + ck : 0;
            if (K == 1) {
              int off = 24 * k;
              uint64_t rr = r[off >> 6] >> (off & 63);
              if ((off & 63) > 40) rr |= r[(off >> 6) + 1] << (64 - (off & 63));
              uint32_t x = ((uint32_t)((rr >> 23) & 1) << 31) | (e << 23) | ((uint32_t)rr & 0x7fffff);
              if (ck == 15) x = 0;
              v[k >> 1] |= (uint64_t)x << (32 * (k & 1));
            } else {
              uint32_t rr = (uint32_t)(r[0] >> (8 * k)) & 0xff;
              uint32_t x = ((rr >> 7) << 15) | (e << 7) | (rr & 0x7f);
              if (ck == 15) x = 0;
              v[k >> 2] |= (uint64_t)x << (16 * (k & 3));
            }
          }
        } else {
          uint64_t* p = (uint64_t*)srcs[s] + (size_t)g * W;
          for (int w = 0; w < W; w++) v[w] = ld_volatile_global(p + w);
        }
        if (s == 0) {
          for (int w = 0; w < W; w++) acc[w] = v[w];
        } else {
          for (int w = 0; w < W; w++) acc[w] = zcAdd<K>(acc[w], v[w]);
        }
      }
      for (int d = 0; d < nDsts; d++) {
        if (d == packDst) {
          uint64_t r[3] = {0, 0, 0};
          uint32_t c = 0;
          for (int k = 0; k < 8; k++) {
            uint32_t x, e;
            if (K == 1) {
              x = (uint32_t)(acc[k >> 1] >> (32 * (k & 1)));
              e = (x >> 23) & 0xff;
            } else {
              x = (uint32_t)(acc[k >> 2] >> (16 * (k & 3))) & 0xffff;
              e = (x >> 7) & 0xff;
            }
            mx = mx > e ? mx : e;
            uint32_t ck = e == 0 ? 14 : (e - base < 14u ? e - base : 15);
            if (ck == 15) {
              if (lesc < 32) {
                int slot = atomicAdd(&sg.zcCount, 1);
                if (slot < pcap) ppatch[slot] = (uint64_t)(uint32_t)(8 * g + k) | ((uint64_t)x << 32);
              }
              lesc++;
            }
            c |= ck << (4 * k);
            if (K == 1) {
              uint64_t rr = ((uint64_t)(x >> 31) << 23) | (x & 0x7fffff);
              int off = 24 * k;
              r[off >> 6] |= rr << (off & 63);
              if ((off & 63) > 40) r[(off >> 6) + 1] |= rr >> (64 - (off & 63));
            } else {
              r[0] |= (uint64_t)(((x >> 15) << 7) | (x & 0x7f)) << (8 * k);
            }
          }
          for (int i = 0; i < RW; i++) prest[(size_t)g * RW + i] = r[i];
          pcodes[g] = c;
        } else {
          uint64_t* p = (uint64_t*)dsts[d] + (size_t)g * W;
          for (int w = 0; w < W; w++) p[w] = acc[w];
        }
      }
    }
    if (packDst >= 0) {
      if (lesc > 32) atomicAdd(&sg.zcCount, pcap + 1); // this thread stopped recording: force the raw fallback
      atomicMax(&sg.zcMaxExp, (int)mx);
      subBarrier();
      int c = sg.zcCount;
      if (c > pcap) return false;
      if (tid == 0) {
        pk[0] = (uint64_t)(uint32_t)c | ((uint64_t)base << 32);
        pk[1] = 0x7a63ull | ((uint64_t)(uint32_t)G << 32);
      }
      return true;
    }
    if (cnt > 0) {
      // escaped elements were decoded as 0 above: every other source is still intact (x + 0), redo them from the patch
      subBarrier();
      for (uint32_t j = tid; j < cnt; j += nworkers) {
        uint64_t ent = ld_volatile_global(ppatch + j);
        uint32_t idx = (uint32_t)ent, x = (uint32_t)(ent >> 32);
        if (K == 1) {
          float f = __uint_as_float(x);
          for (int s = 0; s < nSrcs; s++) {
            if (s != packSrc) f += __uint_as_float(ld_volatile_global<4>(cvta_to_global((uint32_t*)srcs[s] + idx)).native);
          }
          for (int d = 0; d < nDsts; d++) ((uint32_t*)dsts[d])[idx] = __float_as_uint(f);
        } else {
          for (int d = 0; d < nDsts; d++) ((uint16_t*)dsts[d])[idx] = (uint16_t)x;
        }
      }
    }
    return true;
  }

  template <int DirectRecv1, int DirectSend1, int Recv, int Send, int SrcBuf, int DstBuf>
  __device__ __forceinline__ void genericOp(intptr_t srcIx, intptr_t dstIx, int nelem, bool postOp) {
    constexpr int DirectRecv = 1 && Direct && DirectRecv1;
    constexpr int DirectSend = 1 && Direct && DirectSend1;
    constexpr int Src = SrcBuf != -1;
    constexpr int Dst = DstBuf != -1;

    nelem = nelem < 0 ? 0 : nelem;
    int sliceSize = stepSize * StepPerSlice;
    sliceSize = max(divUp(nelem, 16 * SlicePerChunk) * 16, sliceSize / 32);
    int slice = 0;
    int offset = 0;

    if (tid < nworkers && offset < nelem && !isNetOffload) {
      // Worker-only loop for non-empty slices. Non-workers and empty slices are
      // processed in the loop following this if block. The benefit of splitting
      // the loop like this is we pull two branches out of the critical path.
      // Using "number of branch insns (taken or not) encountered dynamically"
      // as the performance metric, then:
      //   perf_orig = 2*numslices
      //   perf_new = 2+numslices
      // So the new code and old code behave the same for numslices=2, and for
      // numslices>2 the new code is superior. And note that in the case
      // numslices=1, the loop is trivially unrollable (single iteration) so we
      // don't incur that that tail branch and we still have perf_new=2.
      //
      // ORIGINAL CODE:
      //   unrolled for(slices) {
      //     if(worker) { // This branch removed
      //       wait();
      //       subBarrier();
      //       if(slice not empty) // This branch removed
      //         ReduceCopyMulti();
      //     }
      //     barrier();
      //     post();
      //   } // Since we no longer unroll, new branch added here
#if __CUDA_ARCH__ < 700
      // Above doesn't matter on older hardware.
      NVCC_PRAGMA_UNROLL(SlicePerChunk)
#else
      NVCC_PRAGMA_UNROLL_DISABLED
#endif
      do {
        sliceSize = sliceSize < nelem - offset ? sliceSize : nelem - offset;
        if (tid == 0) {
          T* userInput = (T*)ncclShmem.groups[group].userInput;
          T* userOutput = (T*)ncclShmem.groups[group].userOutput;
          if (Src) ncclShmem.groups[group].srcs[0] = (SrcBuf == Input ? userInput : userOutput) + srcIx + offset;
          if (Dst) ncclShmem.groups[group].dsts[0] = (DstBuf == Input ? userInput : userOutput) + dstIx + offset;
          if (zcBrz) ncclShmem.groups[group].zcCount = 0;
          if (zcMode & 6) {
            ncclShmemGroup& sg = ncclShmem.groups[group];
            if (sg.zcMaxExp > 0) sg.zcBase = sg.zcMaxExp > 14 ? sg.zcMaxExp - 13 : 1;
            sg.zcCount = 0;
            sg.zcMaxExp = 0;
          }
        }
        const bool zp = zcMode & 1;
        int zpk = 0, zwire = 0;
        uint64_t z0 = 0, z1 = 0, z2 = 0, z3 = 0;
        if (zp) z0 = globaltimer();
        waitPeer<DirectRecv, DirectSend, Recv, Send, Src, Dst>(srcIx, dstIx, offset, sliceSize);
        if (zp) z1 = globaltimer();
        subBarrier();
        if (zp) z2 = globaltimer();
        /* if user abort the kernel, we don't need to actually perform copy/reduce; just set size
         * to 0 to avoid unnecessary workload. */
        int workSize = ncclShmem.aborted ? 0 : sliceSize;
        if (flags & AnyNetDeviceUnpack) {
          ncclNetDeviceUnpack<Recv>(tid, tidInBlock, nworkers, group,
                                    ncclShmem.groups[group].devicePlugin.unpack.unpackNetDeviceIndexMask, Src,
                                    workSize);
          // Sync here to make sure all workers are reading from the updated srcs)
          subBarrier();
        }

        if (DirectRecv &&
            ncclShmem.groups[group].srcs[0] == ncclShmem.groups[group].dsts[0]
            /* NVLS can have srcs[0] == dsts[0], but we cannot enter this "if branch",
             * so we need to check whether MultimemSrcs and MultimemDsts are 0. */
            && MultimemSrcs == 0 && MultimemDsts == 0 && !Src) {
          // We can only have one direct receive. Since srcs[0] == dstPtr+offset, skip one copy
          if (Send && Dst && ncclShmem.groups[group].srcs[0] != ncclShmem.groups[group].dsts[1]) {
            reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, MaxSend, /*PreOpSrcs*/ 0>(
              tid, nworkers, /*redArg*/ 0, /*postOp*/ false, 1, ncclShmem.groups[group].srcs, fan.nsend(),
              ncclShmem.groups[group].dsts + 1, workSize);
          }
        } else if (DirectSend && !DirectRecv && SrcBuf != Input && ncclShmem.groups[group].dsts[Dst] == nullptr) {
          // For broadcast in CollNet to do empty send
          reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs*/ 0>(tid, nworkers,
                                                                          ncclShmem.groups[group].redOpArgs, postOp,
                                                                          Recv, ncclShmem.groups[group].srcs, Dst,
                                                                          ncclShmem.groups[group].dsts, workSize);
        } else if (ncclShmem.groups[group].srcs[0] && ncclShmem.groups[group].dsts[0]) {
          constexpr int PreOpSrcs = SrcBuf != Input ? 0 : 1;
          if (Send && Dst && ncclShmem.groups[group].dsts[1] == nullptr) {
            // this case should only be directCopySend() with registered buffers and send to net peer
            reduceCopy<Unroll, RedOp, T, 0, Recv + Src, Recv * MaxRecv + Src, 0, 1, 1, PreOpSrcs>(
              tid, nworkers, ncclShmem.groups[group].redOpArgs, postOp, Recv * fan.nrecv() + Src,
              ncclShmem.groups[group].srcs, 1, ncclShmem.groups[group].dsts, workSize);
          } else {
            // zc burn: redo the whole reduce/copy of this slice (send | recv << 8 extra times) on network hops
            int zrep = 1;
            if (zcBurn && ncclShmem.groups[group].srcs[0] != ncclShmem.groups[group].dsts[0]) {
              if (Send && ncclShmem.groups[group].zcNetSend) zrep += zcBurn & 0xff;
              if (Recv && ncclShmem.groups[group].zcNetRecv) zrep += (zcBurn >> 8) & 0xff;
            }
            bool zdone = false;
            constexpr bool ZPre = std::is_same<T, float>::value && std::is_same<RedOp, FuncPreMulSum<float>>::value;
            constexpr int ZK = (std::is_same<T, float>::value &&
                                (std::is_same<RedOp, FuncSum<float>>::value || ZPre)) ? 1 :
                               std::is_same<T, int8_t>::value ? 2 : 0;
            const int zbytes = workSize * (int)sizeof(T);
            if (ZK == 2 && ZcB == 1 && MultimemSrcs == 0 && MultimemDsts == 0 && !DirectRecv && !DirectSend &&
                (Recv ? Dst : (Send && Src)))
              zdone = zcBrzSlice<Recv, Send, Dst>(std::integral_constant<bool, (ZK == 2 && ZcB == 1)>(), zbytes, zwire, zpk);
            if (ZK == 1 && ZcB == 2 && MultimemSrcs == 0 && MultimemDsts == 0 && !DirectRecv && !DirectSend && Src &&
                (Send ? !Dst : (Recv && Dst)))
              zdone = zcRdzSlice<Recv, Send>(std::integral_constant<bool, (ZK == 1 && ZcB == 2)>(), zbytes, zwire, zpk);
            if (ZK == 1 && ZcB == 3 && MultimemSrcs == 0 && MultimemDsts == 0 && !DirectRecv && !DirectSend && Src &&
                (Send ? !Dst : (Recv && Dst)))
              zdone = zcRdz2Slice<Recv, Send>(std::integral_constant<bool, (ZK == 1 && ZcB == 3)>(), zbytes, zwire, zpk);
            if (!zdone && ZK != 0 && !ZPre && MultimemSrcs == 0 && MultimemDsts == 0 && (zcMode & (ZK == 1 ? 2 : 4)) &&
                zbytes >= 65536 &&
                zbytes % (ZK == 1 ? 32 : 16) == 0) {
              ncclShmemGroup& sg = ncclShmem.groups[group];
              const int zns = Recv * fan.nrecv() + Src, znd = Send * fan.nsend() + Dst;
              const bool znr = Recv && sg.zcNetRecv, znsd = Send && sg.zcNetSend;
              bool zal = (ZK == 1 || zns == 1) && fan.nrecv() <= 1 && fan.nsend() <= 1;
              for (int i = 0; i < zns; i++) zal &= ((uintptr_t)sg.srcs[i] & 7) == 0;
              for (int i = 0; i < znd; i++) zal &= ((uintptr_t)sg.dsts[i] & 7) == 0;
              const int zG = zbytes / (ZK == 1 ? 32 : 16);
              if (znr) {
                // packed iff fewer bytes than the raw slice arrived
                if (sg.zcRecvBytes > 0 && sg.zcRecvBytes != zbytes) {
                  zdone = zcOp<ZK == 1 ? 1 : 2>(zns, sg.srcs, znd, sg.dsts, Src, -1, zbytes);
                  zpk = 2;
                }
              } else if (znsd && zal) {
                zdone = zcOp<ZK == 1 ? 1 : 2>(zns, sg.srcs, znd, sg.dsts, -1, Dst, zbytes);
                if (zdone) {
                  zpk = 1;
                  zwire = zcWireBytes<ZK == 1 ? 1 : 2>(zG, sg.zcCount);
                  if (flags & RoleWaitSend) connFifo[(step - StepPerSlice) % NCCL_STEPS].size = zwire;
                }
              }
            }
            int zfull = workSize;
            if (zcSkip && zbytes >= 65536 && (Recv || Send)) zfull = (int)(((int64_t)workSize * zcSkip) >> 8) & ~63;
            if (!zdone)
            for (int zi = 0; zi < zrep; zi++)
            reduceCopy<Unroll, RedOp, T, MultimemSrcs, Recv + Src, Recv * MaxRecv + Src, MultimemDsts, Send + Dst,
                       Send * MaxSend + Dst, PreOpSrcs>(tid, nworkers, ncclShmem.groups[group].redOpArgs, postOp,
                                                        Recv * fan.nrecv() + Src, ncclShmem.groups[group].srcs,
                                                        Send * fan.nsend() + Dst, ncclShmem.groups[group].dsts,
                                                        zfull);
            if (zfull < workSize) {
              const size_t zoff = (size_t)zfull * sizeof(T), znb = (size_t)(workSize - zfull) * sizeof(T);
              void* zs = Src ? (void*)((char*)ncclShmem.groups[group].srcs[0] + zoff) : nullptr;
              void* zd = Dst ? (void*)((char*)ncclShmem.groups[group].dsts[0] + zoff) : nullptr;
              if (zs != zd) zcTouch(zs, zd, znb);
            }
          }
        } else {
          // we will come here when calling prims.directSend with net peer,
          // in this case, ncclShmem.groups[group].dsts[0] == NULL, so we
          // skip data flush.
          workSize = 0;
        }
        if (zp) z3 = globaltimer();
        barrier(); // This barrier has a counterpart in following loop
        postPeer<Recv, Send>(0 < workSize);
        if (zp && (size_t)sliceSize * sizeof(T) >= 65536) {
          // zc counters per channel: 0 recv-wait ns | 1 send-wait ns | 2 sync ns | 3 copy ns | 4 barrier+post ns |
          // 5 slices | 6 bytes | 7 recv is net | 8 send is net | 9 total ns | 10 packed wire bytes |
          // 12 slices with Recv | 13 slices with Send | 14 slices sent packed | 15 slices received packed
          uint64_t z4 = globaltimer();
          uint64_t* zs = ncclShmem.comm.zcStats + ncclShmem.channelId * ZC_STAT_N;
          if (tid == 0) {
            zs[2] += z2 - z1;
            zs[3] += z3 - z2;
            zs[4] += z4 - z3;
            zs[5] += 1;
            zs[6] += (uint64_t)sliceSize * sizeof(T);
            zs[9] += z4 - z0;
            zs[12] += Recv;
            zs[13] += Send;
            zs[10] += zwire;
            zs[14] += zpk == 1;
            zs[15] += zpk == 2;
          }
          if (flags & RoleWaitRecv) {
            zs[0] += zcWait;
            zs[7] = (flags & ZcNet) ? 1 : 0;
          }
          if (flags & RoleWaitSend) {
            zs[1] += zcWait;
            zs[8] = (flags & ZcNet) ? 1 : 0;
          }
        }
        zcWait = 0;
        offset += sliceSize;
        slice += 1;
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_line]
      } while (slice < SlicePerChunk && offset < nelem);
    }

    // Non-workers come straight here. Workers too but only once the remaining
    // slices are all empty. Since empty slices are the uncommon case, and
    // worker perf is the limiter, perf-wise this loop is effectively unentered,
    // hence just a single branch insn.
    NVCC_PRAGMA_UNROLL_DISABLED
    while (slice < SlicePerChunk) {
      sliceSize = sliceSize < nelem - offset ? sliceSize : nelem - offset;
      { // Only workers could have Wait roles so we know the slice must be empty
        // since we've exited the loop above.
        waitPeer<DirectRecv, DirectSend, Recv, Send, Src, Dst>(0, 0, 0, sliceSize);
      }
      barrier(); // Has couterpart in preceding worker-only loop.
      int workSize = ncclShmem.aborted ? 0 : sliceSize;
      postPeer<Recv, Send>(0 < workSize);
      offset += sliceSize;
      slice += 1;
    }
  }

public:
  static inline __device__ void sendPeerNotify(int peer, int connIndex, int steps) {
    ncclDevChannelPeer* peerPtr = ncclShmem.channel.peers[peer];
    peerPtr->send[connIndex].step += steps;
    st_relaxed_sys_global(peerPtr->send[connIndex].tail, peerPtr->send[connIndex].step);
  }

  static inline __device__ void recvPeerNotify(int peer, int connIndex, int steps) {
    int spins = 0;
    ncclDevChannelPeer* peerPtr = ncclShmem.channel.peers[peer];
    peerPtr->recv[connIndex].step += steps;
    st_relaxed_sys_global(peerPtr->recv[connIndex].head, peerPtr->recv[connIndex].step);
    while (ld_volatile_global(peerPtr->recv[connIndex].tail) < peerPtr->recv[connIndex].step) {
      int abort = 0;
      if (checkAbort(abort, 1, spins)) break;
    }
  }

  template <int Recv, int Send, typename Fn>
  __device__ __forceinline__ void process(Fn&& fn, uint32_t sendDirectFlag = 0, uint32_t recvDirectFlag = 0) {
    NVCC_PRAGMA_UNROLL_DISABLED
    for (int slice = 0; slice < SlicePerChunk; slice++) {
      if (tid < nworkers) {
        int nsend, nrecv;
        if (flags & (Recv * RoleWaitRecv | Send * RoleWaitSend)) {
          const bool isSendNotRecv = (Send && Recv) ? (flags & RoleWaitSend) : Send;
          int spins = 0;
          while (connStepCache + (isSendNotRecv ? NCCL_STEPS : 0) < step + StepPerSlice) {
            connStepCache = loadStepValue(connStepPtr);
            if (checkAbort(flags, Aborted, spins)) break;
          }
          void** ptrs = isSendNotRecv ? ncclShmem.groups[group].dsts : ncclShmem.groups[group].srcs;
          if ((flags & ConnFifoEnabled) && connFifo[step % NCCL_STEPS].mode == NCCL_MODE_OFFSET) {
            ssize_t offset = loadSsize(&connFifo[step % NCCL_STEPS].offset);
            ptrs[index] = connEltsFifo + offset / sizeof(T);
          } else if (Direct && fn.work->regUsed) {
            if (isSendNotRecv) {
              if (flags & DirectWrite) {
                ptrs[index] = directBuff;
              } else if (flags & DirectRead) {
                // empty send
                ptrs[index] = nullptr;
              } else {
                ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
              }
            } else {
              if (flags & DirectRead) {
                ptrs[index] = directBuff;
              } else if (flags & DirectWrite) {
                if (Send) ptrs[index] = directBuff;  // send to next from my output buffer
                else ptrs[index] = nullptr;
              } else {
                ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
              }
            }
          } else {
            ptrs[index] = connEltsFifo + (step % NCCL_STEPS) * connStepSize;
          }
        }
        subBarrier();
        if (Recv == 0 || ncclShmem.groups[group].srcs[0] == nullptr) {
          nrecv = 0;
        } else {
          nrecv = fan.nrecv();
        }

        if (Send == 0 || ncclShmem.groups[group].dsts[0] == nullptr) {
          nsend = 0;
        } else {
          nsend = fan.nsend();
        }
        fn.template operator()<SlicePerChunk, 0, Recv * MaxRecv, 0, Send * MaxSend, MultimemSrcs, MultimemDsts>(
          tid, nworkers, slice, stepSize * StepPerSlice, nrecv, ncclShmem.groups[group].srcs, nsend,
          ncclShmem.groups[group].dsts, ncclShmem.groups[group].dstSizes, sendDirectFlag, recvDirectFlag);
      }
      barrier();
      int32_t dstSize = 0;
      if (flags & Send * RolePostSend) {
        // Yes, for some template arguments this code will be unreachable.  That's fine.
        // coverity[dead_error_begin]
        dstSize = ncclShmem.groups[group].dstSizes[index];
        ncclShmem.groups[group].dstSizes[index] = 0;
        if (flags & ConnFifoEnabled) connFifo[step % NCCL_STEPS].size = dstSize * sizeof(T);
      }
      barrier();
      if (flags & (Recv * (RoleWaitRecv | RolePostRecv) | Send * (RoleWaitSend | RolePostSend))) {
        step += StepPerSlice;
      }
      if (flags & (Recv * RolePostRecv | Send * RolePostSend)) {
        if (Send && (!Recv || (flags & RolePostSend)) && (dstSize != 0 || (flags & ConnFifoEnabled))) {
          fence_acq_rel_sys();
        }
        st_relaxed_sys_global(connStepPtr, step);
      }
    }
  }

private:
  // Scatter/Gather generic op
  // skip: my own rank order in the buffer chunks
  // shift: peer offset to avoid all ranks sending to or receiving from same peer
  template <int DirectRecv1, int DirectSend1, int Recv, int Send>
  __device__ __forceinline__ void ScatterGatherOp(intptr_t inpIx, intptr_t outIx, ssize_t totalElem, int peerElem,
                                                  ssize_t peerOffset, int skip, int shift, bool postOp) {
    constexpr int DirectRecv = 1 && Direct && DirectRecv1;
    constexpr int DirectSend = 1 && Direct && DirectSend1;
    int offset = 0; // slice offset
    int sliceSize = stepSize * StepPerSlice;
    int dataSize = max(DIVUP(peerElem, 16 * SlicePerChunk) * 16, sliceSize / 32);  // per-peer slice size

    NVCC_PRAGMA_UNROLL_AUTO
    for (int slice = 0; slice < SlicePerChunk; ++slice) {
      ssize_t realSize = max(0, min(dataSize, peerElem - offset));
      bool fenceNeeded = false;
      if (tid < nworkers) {
        if (Send) {
          // Scatter pre-scales data of input buffer only in non-Direct case
          constexpr int PreOpSrcs = DirectSend ? 0 : 1;
          if (tid == 0) ncclShmem.groups[group].srcs[0] = (T*)ncclShmem.groups[group].userInput + inpIx + offset;
          // realSize is not accurate here; but intra-node does not rely on sizes FIFO
          waitPeer<0, DirectSend, 0, 1, 1, 0>(0, inpIx, offset, realSize);
          subBarrier();
          NVCC_PRAGMA_UNROLL_AUTO
          // Loop over peers
          for (int j = 0; j < fan.nsend(); j++) {
            int i = (j + shift) % fan.nsend();
            ssize_t pOffset = i * peerOffset;
            // Skip the data I am responsible of reducing myself
            if (skip >= 0 && i >= skip) pOffset += peerOffset;
            void* src0 = (T*)ncclShmem.groups[group].srcs[0] + pOffset;
            ssize_t realPeerSize = min(realSize, totalElem - pOffset);
            if (realPeerSize > 0 && ncclShmem.groups[group].dsts[i] != nullptr) {
              reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, PreOpSrcs>(tid, nworkers,
                                                                        ncclShmem.groups[group].redOpArgs, false, 1,
                                                                        &src0, 1, ncclShmem.groups[group].dsts + i,
                                                                        realPeerSize);
              // Mark for threadfence at the end
              fenceNeeded |= true;
            }
          }
        } else if (Recv) {
          if (tid == 0) ncclShmem.groups[group].dsts[0] = (T*)ncclShmem.groups[group].userOutput + outIx + offset;
          ssize_t pOffset = index * peerOffset;
          if (skip >= 0 && index >= skip) pOffset += peerOffset;
          // Adjust remote index with peer offset in case we are directly pulling from peer's output buffer
          waitPeer<DirectRecv, 0, 1, 0, 0, 1>(outIx + pOffset, outIx + pOffset, offset, realSize);
          subBarrier();
          NVCC_PRAGMA_UNROLL_AUTO
          for (int j = 0; j < fan.nrecv(); j++) {
            int i = (j + shift) % fan.nrecv();
            pOffset = i * peerOffset;
            if (skip >= 0 && i >= skip) pOffset += peerOffset;
            void* dst0 = (T*)ncclShmem.groups[group].dsts[0] + pOffset;
            ssize_t realPeerSize = min(realSize, totalElem - pOffset);
            if (DirectRecv && ncclShmem.groups[group].srcs[i] == dst0) realPeerSize = 0;
            if (realPeerSize > 0)
              reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>(tid, nworkers,
                                                                              ncclShmem.groups[group].redOpArgs, postOp,
                                                                              1, ncclShmem.groups[group].srcs + i, 1,
                                                                              &dst0, realPeerSize);
          }
        }
      }
      fenceNeeded = barrierAny(fenceNeeded);
      postPeer<Recv, Send>(fenceNeeded);
      offset += realSize;
    }
  }

  __device__ __forceinline__ void loadRecvConn(ncclDevChannelPeer* peer, int connIndex, uint32_t direct, int ipcRegFlag,
                                               int netRegFlag) {
    conn = &peer->recv[connIndex];
    if (conn->netDeviceHandle.netDeviceType == NCCL_NET_DEVICE_UNPACK) {
      // handle must be a device ptr
      netDeviceHandle = conn->netDeviceHandle.handle;
      // Cache the handle
      ncclNetDeviceUnpackSetup(netDeviceHandle, group, index);
      flags |= NetDeviceUnpack;
    }
    step = conn->step;
    step = roundUp(step, SlicePerChunk * StepPerSlice);
    if (flags & RolePostRecv) {
      connStepPtr = conn->head;
      *connStepPtr = step; // Return credits in case we rounded up.
    }
    if (flags & RoleWaitRecv) {
      // WaitRecv role saves since that's who needs it in setDataPtrs()
      if ((flags & PatMode) == 0) ncclShmem.groups[group].recvConns[index] = conn;
      flags |= (conn->flags & NCCL_NVLS_MIN_POLL) ? NvlsMinPolling : 0;
      if (conn->flags & NCCL_ZC_NET) flags |= ZcNet;
      if (index == 0) ncclShmem.groups[group].zcNetRecv = (conn->flags & NCCL_ZC_NET) ? 1 : 0;
      connStepPtr = conn->tail;
      connStepCache = loadStepValue(connStepPtr);
      connStepSize = conn->stepSize / sizeof(T);
      connEltsFifo = (T*)conn->buffs[NCCL_PROTO_SIMPLE];
      if (conn->connFifo != nullptr) {
        flags |= ConnFifoEnabled;
        connFifo = conn->connFifo;
      }
      if (Direct) {
        if (ipcRegFlag) {
          // User buffers have been registered
          if (conn->flags & (NCCL_P2P_READ | NCCL_P2P_WRITE)) {
            if (P2p) {
              flags |= conn->flags & NCCL_P2P_WRITE ? DirectWrite : DirectRead;
            } else if (connIndex == 1 && direct) {
              flags |= DirectRead;
            } else {
              flags |= direct & NCCL_P2P_READ ? DirectRead : DirectWrite;
            }
          } else if ((conn->flags & NCCL_NVLS_MIN_POLL)) {
            /* NVLS direct */
            flags |= DirectRead;
          }
        }
        if (netRegFlag) {
          if (conn->flags & NCCL_DIRECT_NIC) {
            flags |= NetRegMode;
            connFifo[step % NCCL_STEPS].size = 0;
          }
        }
      }
    }
  }

  __device__ __forceinline__ void loadSendConn(ncclDevChannelPeer* peer, int connIndex, uint32_t direct, int ipcRegFlag,
                                               int netRegFlag) {
    conn = &peer->send[connIndex];
    step = conn->step;
    step = roundUp(step, SlicePerChunk * StepPerSlice);

    connFifo = conn->connFifo;
    if (connFifo != nullptr) flags |= ConnFifoEnabled;

    if (flags & RolePostSend) {
      connStepPtr = conn->tail;
      connEltsFifo = (T*)conn->buffs[NCCL_PROTO_SIMPLE];
    }
    if (flags & RoleWaitSend) {
      // WaitSend role saves since that's who needs it in setDataPtrs()
      if ((flags & PatMode) == 0) ncclShmem.groups[group].sendConns[index] = conn;
      flags |= (conn->flags & NCCL_NVLS_MIN_POLL) ? NvlsMinPolling : 0;
      if (conn->flags & NCCL_ZC_NET) flags |= ZcNet;
      if (index == 0) ncclShmem.groups[group].zcNetSend = (conn->flags & NCCL_ZC_NET) ? 1 : 0;
      connStepPtr = conn->head;
      connStepCache = loadStepValue(connStepPtr);
      connStepSize = conn->stepSize / sizeof(T);
      connEltsFifo = (T*)conn->buffs[NCCL_PROTO_SIMPLE];
      if (Direct) {
        if (ipcRegFlag) {
          // User buffers have been registered
          if (conn->flags & (NCCL_P2P_WRITE | NCCL_P2P_READ)) {
            if (P2p) {
              flags |= conn->flags & NCCL_P2P_WRITE ? DirectWrite : DirectRead;
            } else if (connIndex == 1 && direct) {
              flags |= DirectRead;  // scatter-reduce use direct pull
            } else {
              flags |= direct & NCCL_P2P_READ ? DirectRead : DirectWrite;
            }
          } else if ((conn->flags & NCCL_NVLS_MIN_POLL)) {
            /* NVLS direct */
            flags |= DirectWrite;
          }
        }
        if (netRegFlag) {
          if (conn->flags & NCCL_DIRECT_NIC) {
            flags |= NetRegMode;
          }
        }
      }
    }
  }

  template <int primsMode>
  __device__ __forceinline__ void initPatNvlsState(struct ncclPatPeer* dims) {
    constexpr bool IsAg = primsMode == primsModePatAg;
    constexpr int nvlsConnIdx = 0;

    const bool isWaitThread = IsAg && tid == 5;
    const bool isOwnerThread = tid == nthreads - 1;

    if (isWaitThread || isOwnerThread) {
      if (isWaitThread) {
        flags |= RoleWaitPatNvls;
      }
      if (!IsAg && isOwnerThread) {
        flags |= RoleWaitPatNvls;
      }
      if (isOwnerThread) {
        flags |= RolePostPatNvls;
      }

      const int intraPeer = ncclShmem.channel.nvls.down;
      ncclDevChannelPeer* channelPeer = ncclShmem.channel.peers[intraPeer];
      struct ncclConnInfo* c = IsAg ? &channelPeer->send[nvlsConnIdx] : &channelPeer->recv[nvlsConnIdx];
      flags |= (c->flags & NCCL_NVLS_MIN_POLL) ? NvlsMinPolling : 0;

      if (isOwnerThread) {
        struct ncclPatPeer* nvlsPeer = patNvlsPeer = dims + NCCL_PAT_NDIMS;
        nvlsPeer->conn = c;
        nvlsPeer->step = c->step;
        nvlsPeer->buff = c->buffs[NCCL_PROTO_SIMPLE];
        nvlsPeer->tailPtr = c->tail;
        nvlsPeer->headPtr = c->head;
        nvlsPeer->stepCache = 0;
        nvlsPeer->accSize = 0;
        nvlsPeer->connStepSize = c->stepSize / sizeof(T);
      }
    }
  }

public:
  __device__ Primitives(int tid, int nthreads, int const* recvPeers, int const* sendPeers, void const* inputBuf,
                        void* outputBuf, uint64_t redOpArg, uint8_t group = 0, uint8_t connIndexRecv = 0,
                        uint8_t connIndexSend = 0, struct ncclDevWorkColl* collWork = nullptr,
                        struct ncclDevWorkP2p* p2pWork = nullptr, int stepSize_ = 0, int mode = primsModeDefault)
    : tid(tid), nthreads(nthreads), tidInBlock(threadIdx.x), group(group),
      stepSize(stepSize_ == 0 ? ncclShmem.comm.buffSizes[NCCL_PROTO_SIMPLE] / NCCL_STEPS / sizeof(T) : stepSize_) {
    int peer = -1;
    flags = 0;
    index = -1;
#if ZC_EXP
    zcMode = ncclShmem.comm.zcMode;
    zcFake = ncclShmem.comm.zcFake;
    zcBurn = ncclShmem.comm.zcBurn;
    zcSkip = ncclShmem.comm.zcSkip;
#endif
    zcWait = 0;
    if (mode == primsModeDefault) {
      // Connect to ranks in sendPeers/recvPeers
      // For send operations, we need an extra warp to overlap the threadfence and the copy
      this->nworkers = nthreads - (MaxSend > 0 && nthreads >= NCCL_SIMPLE_EXTRA_GROUP_IF_NTHREADS_GE ? WARP_SIZE : 0);

      int nrecv = 0, nsend = 0;
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      while (nrecv < MaxRecv && recvPeers[nrecv] != -1) nrecv++;
      // coverity[dead_error_line]
      while (nsend < MaxSend && sendPeers[nsend] != -1) nsend++;
      this->fan = Fan(nrecv, nsend);
      if (tid == 0) {
        if (nrecv == 0) ncclShmem.groups[group].zcNetRecv = 0;
        if (nsend == 0) ncclShmem.groups[group].zcNetSend = 0;
        ncclShmem.groups[group].zcCount = 0;
        ncclShmem.groups[group].zcMaxExp = 0;
        ncclShmem.groups[group].zcBase = 0;
        ncclShmem.groups[group].zcRecvBytes = 0;
      }

      constexpr int ThreadPerSync =
        // NVLS may have an arity > 8. In that case increase the size of the groups
        MaxSend >= 16 || MaxRecv >= 16 ?
          32 :
        MaxSend >= 8 || MaxRecv >= 8 ?
          16 :
          8; // Allows for all roles (WaitRecv/WaitSend/PostRecv/PostSend) within a single warp
      static_assert(MaxSend <= ThreadPerSync && MaxRecv <= ThreadPerSync, "Not enough threads to cover all peers");

      assert(2 * (nrecv + nsend) <= nthreads); // Ensure no thread is assigned more than one role.
      // Coverity assumes that index will equal tid based on the line below, but it doesn't consider the setting
      // of flags.  This results in multiple false positive overruns being reported here and in all_reduce.h.
      // Unfortunately, we've been unsuccessful in trying to silence them with a single directive here so
      // instead it's being done at the callers.
      // coverity[assignment:FALSE]
      if (tid < nrecv) {
        flags |= RoleWaitRecv;
        index = tid;
      }
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_begin]
      else if (tid < nrecv + nsend) {
        flags |= RoleWaitSend;
        index = tid - nrecv;
      } else if (nthreads - nsend <= tid) {
        flags |= RolePostSend;
        index = tid - (nthreads - nsend);
      } else if (nthreads - nrecv - nsend <= tid) {
        flags |= RolePostRecv;
        index = tid - (nthreads - nrecv - nsend);
      }

      if (flags & (RoleWaitRecv | RolePostRecv)) peer = recvPeers[index];
      if (flags & (RoleWaitSend | RolePostSend)) peer = sendPeers[index];

      // Coverity thinks that index could be -1 here but that's not actually the case.
      // coverity[negative_returns:FALSE]
      int sendIpcReg;
      int recvIpcReg;
      int sendNetReg;
      int recvNetReg;
      if (P2p) {
        sendIpcReg = p2pWork ? p2pWork->sendIpcReg : 0;
        recvIpcReg = p2pWork ? p2pWork->recvIpcReg : 0;
        sendNetReg = p2pWork ? p2pWork->sendNetReg : 0;
        recvNetReg = p2pWork ? p2pWork->recvNetReg : 0;
      } else {
        recvIpcReg = sendIpcReg = collWork ? collWork->regUsed : 0;
        recvNetReg = sendNetReg = collWork ? collWork->netRegUsed : 0;
      }

      // coverity[overrun-call] => Coverity think prims.index can be greater than 1
      if (flags & (RoleWaitRecv | RolePostRecv))
        loadRecvConn(ncclShmem.channel.peers[peer], connIndexRecv, collWork ? collWork->direct : 0, recvIpcReg,
                     recvNetReg);
      // coverity[overrun-call] => Coverity think prims.index can be greater than 1
      if (flags & (RoleWaitSend | RolePostSend))
        loadSendConn(ncclShmem.channel.peers[peer], connIndexSend, collWork ? collWork->direct : 0, sendIpcReg,
                     sendNetReg);

      // coverity[negative_returns:FALSE] => coverity thinks that index could be -1 but that's not actually the case
      // coverity[var_deref_model] => coverity thinks work can dereferenced if NULL but this is not the case
      setDataPtrs(inputBuf, outputBuf, redOpArg, (struct ncclDevWorkCollReg*)collWork, sendIpcReg || recvIpcReg, peer);
      // coverity[uninit_member] => coverity thinks fan.n is not initialized

      if (barrierAny(flags & NetDeviceUnpack)) {
        flags |= AnyNetDeviceUnpack;
        // RoleWaitRecv starts at tid=0, so this creates the bitmask of which recv peers
        // have NetDeviceUnpack.
        uint32_t mask = __ballot_sync(~0u, ((flags & RoleWaitRecv) && (flags & NetDeviceUnpack)) ? 1 : 0);
        if (tid == 0) {
          ncclShmem.groups[this->group].devicePlugin.unpack.unpackNetDeviceIndexMask = mask;
        }
      }
    } else if (mode == primsModePatRs || mode == primsModePatAg) {
      // Connect to all ranks that are at nodes +/- 2^n
      struct ncclPatPeer* recvDims = (struct ncclPatPeer*)recvPeers;
      struct ncclPatPeer* sendDims = (struct ncclPatPeer*)sendPeers;
      flags |= PatMode;

      const int roles[5] = {RoleWaitRecv, RolePostRecv, RoleWaitSend, RolePostSend, RoleInput | RoleOutput};
      if (tid < 5) flags |= roles[tid];

      int nranks = ncclShmem.comm.nRanks;
      int nNodes = ncclShmem.comm.nNodes;
      int localRanks = nranks / nNodes;

      if (tid < NCCL_PAT_NDIMS && ((1UL << tid) < nNodes)) {
        int node = ncclShmem.comm.node;
        uint32_t mask = 1 << tid;
        int denseLocalRank = localRanks > 1 ? ncclShmem.channel.nvls.headRank : 0;
        int prevDensePeer = ((node + nNodes - mask) % nNodes) * localRanks + denseLocalRank;
        int nextDensePeer = ((node + mask) % nNodes) * localRanks + denseLocalRank;
        int prevPeer = prevDensePeer;
        int nextPeer = nextDensePeer;
        if (localRanks > 1) {
          int* denseToUserRank = ncclShmem.comm.denseToUserRank;
          prevPeer = denseToUserRank[prevDensePeer];
          nextPeer = denseToUserRank[nextDensePeer];
        }
        int recvPeer = mode == primsModePatRs ? prevPeer : nextPeer;
        int sendPeer = mode == primsModePatAg ? prevPeer : nextPeer;

        // Load recv peer
        struct ncclPatPeer* peer = recvDims + tid;
        struct ncclConnInfo* conn = peer->conn = ncclShmem.channel.peers[recvPeer]->recv + connIndexRecv;
        peer->step = conn->step;
        peer->buff = conn->buffs[NCCL_PROTO_SIMPLE];
        peer->stepCache = loadStepValue(peer->tailPtr = conn->tail);
        peer->headPtr = conn->head;
        peer->accSize = 0;
        peer->connStepSize = conn->stepSize / sizeof(T);
        // Load send peer
        peer = sendDims + tid;
        conn = peer->conn = ncclShmem.channel.peers[sendPeer]->send + connIndexSend;
        peer->step = conn->step;
        peer->connFifo = conn->connFifo;
        peer->buff = conn->buffs[NCCL_PROTO_SIMPLE];
        peer->stepCache = loadStepValue(peer->headPtr = conn->head);
        peer->tailPtr = conn->tail;
        peer->accSize = 0;
        peer->connStepSize = conn->stepSize / sizeof(T);
      }
      if (tid == 0) {
        ncclShmem.groups[group].userInput = (void*)inputBuf;
        ncclShmem.groups[group].userOutput = (void*)outputBuf;
        ncclShmem.groups[group].redOpArgs = redOpArg; // scaler for local input
      }

      if (localRanks > 1) {
        if (mode == primsModePatAg) this->fan = Fan(0, 1);
        if (group == 0) {
          if (mode == primsModePatAg) {
            // Initialize state for the local NVLS broadcast. tid 5 waits,
            // and the last tid loads its state and posts.
            initPatNvlsState<primsModePatAg>(sendDims);
          } else if (mode == primsModePatRs) {
            // Initialize state for the local NVLS reduction. The last tid
            // loads its state, waits, and posts its step.
            initPatNvlsState<primsModePatRs>(recvDims);
          }
        }
      }
      if (localRanks > 1) {
        patBarrier</*isHierarchical=*/true>();
      } else {
        patBarrier</*isHierarchical=*/false>();
      }
    }
  }

  __device__ ~Primitives() {
    if (flags & PatMode) {
      if (patNvlsPeer != NULL) patNvlsPeer->conn->step = patNvlsPeer->step;
      return;
    }
    // Save steps for the next operation
    if (flags & (RolePostSend | RolePostRecv)) conn->step = step;
    if ((flags & NetRegMode) && (flags & RoleWaitSend)) {
      // Make sure we wait until the proxy has sent data before we return.
      // We don't want the next CUDA kernel to overwrite the send buffer which
      // was accessed directly.
      uint64_t prevStep = step - StepPerSlice;
      volatile ssize_t* ptr = &(connFifo[prevStep % NCCL_STEPS].size);
      int spins = 0;
      while (*ptr != -1) {
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }

    if (flags & NetDeviceUnpack) {
      ncclNetDeviceSaveHead(netDeviceHandle, group, index);
    }

    // Make sure all threads are done writing back conn->step and done using
    // ncclShmem.groups[group]
    barrier();

    if ((flags & DirectRead) && (flags & RoleWaitSend) && P2p) {
      // For sendrecv DirectRead, sender needs to wait for receiver reading data from src.
      // This has to be done after barrier() since post thread might have contention with
      // this check.
      int spins = 0;
      volatile uint64_t* tail = conn->tail;
      volatile uint64_t* head = conn->head;
      while (*tail > *head) {
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
  }

  __device__ void setDataPtrs(void const* inputBuf, void* outputBuf, uint64_t redOpArg, struct ncclDevWorkCollReg* work,
                              uint8_t ipcReg, int peer) {
    if (tid == 0) {
      ncclShmem.groups[group].userInput = (void*)inputBuf;
      ncclShmem.groups[group].userOutput = (void*)outputBuf;
      ncclShmem.groups[group].redOpArgs = redOpArg; // scaler for local input
    }

    if (Direct && ipcReg) {
      bool recvProvider = (flags & RoleWaitRecv) && (flags & DirectWrite);
      bool sendAcceptor = (flags & RoleWaitSend) && (flags & DirectWrite);
      // sender provides direct buffer (to be fetched)
      bool sendProvider = (flags & RoleWaitSend) && (flags & DirectRead);
      bool recvAcceptor = (flags & RoleWaitRecv) && (flags & DirectRead); // receiver accepts direct buffer
      if (recvProvider) {
        int spins = 0;
        void* volatile* slot = ncclShmem.groups[group].recvConns[index]->ptrExchange;
        // Wait for consumer to consume previous value before trampling it.
        if (slot) {
          T* exchgPtr;
          directBuff = (T*)outputBuf;
          while (*slot != nullptr && !checkAbort(flags, Aborted, spins));
          if (P2p) {
            exchgPtr = (T*)outputBuf;
          } else {
            // For cross-clique P2P, use peer rank directly to avoid localRank conflicts between cliques
            int localPeer = ncclShmem.comm.p2pCrossClique ? peer : ncclShmem.comm.rankToLocalRank[peer];
            // coverity[deref_parm:FALSE] => work cannot be NULL if ipcReg != NULL
            exchgPtr = (T*)(work->coll.recvbuffOffset + work->coll.recvbuffRmtAddrs[localPeer]);
          }
          *slot = reinterpret_cast<void*>(exchgPtr);
        }
      }
      if (sendAcceptor) {
        int spins = 0;
        void* volatile* slot = ncclShmem.groups[group].sendConns[index]->ptrExchange;
        void* ptr;
        while (slot) {
          ptr = *slot;
          if (ptr != nullptr || checkAbort(flags, Aborted, spins)) break;
        }

        if (slot) {
          directBuff = reinterpret_cast<T*>(ptr);
          *slot = nullptr;
        } else {
          // coverity[var_deref_op]
          directBuff = (T*)work->dnOutputs[index];
        }
      }
      if (sendProvider) {
        int spins = 0;
        void* volatile* slot = ncclShmem.groups[group].sendConns[index]->ptrExchange;
        // Wait for consumer to consume previous value before trampling it.
        if (slot) {
          T* exchgPtr;
          while ((*slot != nullptr) && !checkAbort(flags, Aborted, spins));
          // If there is no recv, then we are directly pulling from input buffer (e.g. directScatter)
          // Otherwise, we are pulling from output buffer (e.g. recvCopyDirectSend)
          directBuff = MaxRecv == 0 ? (T*)inputBuf : (T*)outputBuf;
          if (P2p) {
            exchgPtr = MaxRecv == 0 ? (T*)inputBuf : (T*)outputBuf;
          } else {
            // For cross-clique P2P, use peer rank directly to avoid localRank conflicts between cliques
            int localPeer = ncclShmem.comm.p2pCrossClique ? peer : ncclShmem.comm.rankToLocalRank[peer];
            if (MaxRecv == 0)
              // coverity[var_deref_op]
              exchgPtr = (T*)(work->coll.sendbuffOffset + work->coll.sendbuffRmtAddrs[localPeer]);
            else
              // coverity[var_deref_op]
              exchgPtr = (T*)(work->coll.recvbuffOffset + work->coll.recvbuffRmtAddrs[localPeer]);
          }

          // Exchange pre-scalers for use in direct pull
          *slot = reinterpret_cast<T*>(exchgPtr);
        }
      }
      if (recvAcceptor) {
        int spins = 0;
        void* volatile* slot = ncclShmem.groups[group].recvConns[index]->ptrExchange;
        void* ptr;
        while (slot) {
          ptr = *slot;
          if (ptr != nullptr || checkAbort(flags, Aborted, spins)) break;
        }

        if (slot) {
          directBuff = reinterpret_cast<T*>(ptr);
          *slot = nullptr;
        } else {
          // Coverity complains about work being possibly NULL below.  However, slot
          // being NULL means that the NVLS buffer is registered (regUsed == 1)
          // so work can't be NULL in this code path.
          // coverity[var_deref_op]
          directBuff = (T*)work->dnInputs[index];
        }
      }
    }
  }

  __device__ void moveDataPtrs(intptr_t delta) {
    if (tid == 0) {
      ncclShmem.groups[group].userInput = (T*)ncclShmem.groups[group].userInput + delta;
      ncclShmem.groups[group].userOutput = (T*)ncclShmem.groups[group].userOutput + delta;
    }
  }

  __device__ __forceinline__ void send(intptr_t inpIx, int eltN) {
    genericOp<0, 0, 0, 1, Input, -1>(inpIx, -1, eltN, false);
  }
  __device__ __forceinline__ void sendFromOutput(intptr_t outIx, int eltN) {
    genericOp<0, 0, 0, 1, Output, -1>(outIx, -1, eltN, false);
  }
  __device__ __forceinline__ void directSend(intptr_t inpIx, intptr_t outIx, int eltN) {
    genericOp<0, 1, 0, 1, Input, -1>(inpIx, outIx, eltN, false);
  }
  __device__ __forceinline__ void directSendFromOutput(intptr_t outIx, int eltN) {
    genericOp<0, 1, 0, 1, Output, -1>(outIx, outIx, eltN, false);
  }

  __device__ __forceinline__ void recv(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 0, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecv(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<1, 0, 1, 0, -1, Output>(outIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvCopy(intptr_t inpIx, intptr_t outIx, int eltN) {
    genericOp<1, 0, 1, 0, -1, Output>(inpIx, outIx, eltN, /*postOp=*/false);
  }

  __device__ __forceinline__ void copySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 0, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 1, 0, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void recvSend(int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 1, -1, -1>(-1, -1, eltN, postOp);
  }
  __device__ __forceinline__ void recvCopySend(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 1, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvCopyDirectSend(intptr_t inpIx, intptr_t outIx, int eltN,
                                                           bool postOp = false) {
    genericOp<1, 1, 1, 1, -1, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<1, 1, 1, 1, -1, -1>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void recvDirectSend(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 1, 1, 1, -1, -1>(-1, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvSend(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<1, 0, 1, 1, -1, -1>(outIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void recvCopyDirectSend(intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 1, 1, 1, -1, Output>(-1, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void recvReduceCopy(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 0, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceCopy(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<1, 0, 1, 0, Input, Output>(inpIx, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void recvReduceSend(intptr_t inpIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 1, Input, -1>(inpIx, -1, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceSend(intptr_t inpIx, int eltN, bool postOp = false) {
    genericOp<1, 0, 1, 1, Input, -1>(inpIx, -1, eltN, postOp);
  }
  __device__ __forceinline__ void recvReduceDirectSend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 1, 1, 1, Input, -1>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceDirectSend(intptr_t inpIx, intptr_t outIx, ssize_t eltN,
                                                             bool postOp = false) {
    genericOp<1, 1, 1, 1, Input, -1>(inpIx, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void recvReduceCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    genericOp<0, 0, 1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void recvReduceCopyDirectSend(intptr_t inpIx, intptr_t outIx, int eltN,
                                                           bool postOp = false) {
    // Direct is only for the send part
    genericOp<0, 1, 1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ __forceinline__ void directRecvReduceCopyDirectSend(intptr_t inpIx, intptr_t outIx, ssize_t eltN,
                                                                 bool postOp = false) {
    genericOp<1, 1, 1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }

  __device__ __forceinline__ void scatter(intptr_t inpIx, ssize_t totalElem, int peerElem, ssize_t peerOffset, int skip,
                                          int shift) {
    ScatterGatherOp<0, 0, 0, 1>(inpIx, -1, totalElem, peerElem, peerOffset, skip, shift, /*postOp=*/false);
  }
  __device__ __forceinline__ void directScatter(intptr_t inpIx, ssize_t totalElem, int peerElem, ssize_t peerOffset,
                                                int skip, int shift) {
    ScatterGatherOp<0, 1, 0, 1>(inpIx, -1, totalElem, peerElem, peerOffset, skip, shift, /*postOp=*/false);
  }

  __device__ __forceinline__ size_t nvlsDenseToUserOffset(size_t denseOffset, size_t count) {
    if (count == 0) return 0;
    int denseRank = (int)(denseOffset / count);
    size_t rankOffset = denseOffset - (size_t)denseRank * count;
    int* denseToUserRank = ncclShmem.comm.denseToUserRank;
    int userRank = denseToUserRank[denseRank];
    return (size_t)userRank * count + rankOffset;
  }

  // PAT scatter/gather cannot reuse ScatterGatherOp: parallel PAT groups share
  // an NVLS step, but use per-group offsets and completion metadata.
  // Scatter one PAT step from user input into the local NVLS send FIFOs.
  __device__ __forceinline__ void patScatter(struct ncclPatStep* ps, struct ncclPatShmem* shmem, int psIdx,
                                             int parallelFactor, int localRanks, size_t count) {
    int localIdx = psIdx % parallelFactor;
    bool skipped = ps->flags & PatSkipped;
    int nelem = skipped ? 0 : (ps->nelem < 0 ? 0 : ps->nelem);
    T* userInput = (T*)ncclShmem.groups[group].userInput;

    if (flags & RoleWaitSend) {
      if (localIdx == 0) {
        int spins = 0;
        while (connStepCache + NCCL_STEPS < step + StepPerSlice) {
          connStepCache = loadStepValue(connStepPtr);
          if (checkAbort(flags, Aborted, spins)) break;
        }
      }
      shmem->patScatterDsts[index] = (void*)(connEltsFifo + (step % NCCL_STEPS) * connStepSize + ps->nvlsOffset);
    }
    barrier();

    // Primitives reserves the final warp for send/fence overlap. Those threads
    // still participate in the full-group barriers below, but not in the copy.
    if (!skipped && tid < nworkers) {
      for (int i = 0; i < fan.nsend(); i++) {
        ssize_t remaining = (ssize_t)localRanks * (ssize_t)count - (ssize_t)i * (ssize_t)count;
        ssize_t realSize = min((ssize_t)nelem, remaining);
        int workSize = (ncclShmem.aborted || realSize < 0) ? 0 : (int)realSize;
        if (workSize > 0) {
          size_t inpIx = nvlsDenseToUserOffset(ps->inpIx + (size_t)i * count, count);
          void* src = (void*)(userInput + inpIx);
          void* dst = shmem->patScatterDsts[i];
          reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/1>(tid, nworkers,
                                                                          ncclShmem.groups[group].redOpArgs,
                                                                          /*postOp=*/false, 1, &src, 1, &dst, workSize);
        }
      }
    }

    if (localIdx == 0 && tid == 0) shmem->patGroupFenceNeeded = false;
    bool stepStoredData = barrierAny(!skipped && nelem > 0);
    if (tid == 0 && stepStoredData) shmem->patGroupFenceNeeded = true;
    if (localIdx == parallelFactor - 1 && (flags & (RoleWaitSend | RolePostSend))) {
      step += StepPerSlice;
    }
    barrier();
    if (localIdx == parallelFactor - 1 && (flags & RolePostSend)) {
      if (shmem->patGroupFenceNeeded || (flags & ConnFifoEnabled)) fence_acq_rel_sys();
      st_relaxed_sys_global(connStepPtr, step);
    }
  }

  __device__ __forceinline__ void gather(intptr_t outIx, ssize_t totalElem, int peerElem, ssize_t peerOffset, int skip,
                                         int shift, bool postOp = false) {
    ScatterGatherOp<0, 0, 1, 0>(-1, outIx, totalElem, peerElem, peerOffset, skip, shift, postOp);
  }
  __device__ __forceinline__ void directGather(intptr_t outIx, ssize_t totalElem, int peerElem, ssize_t peerOffset,
                                               int skip, int shift) {
    ScatterGatherOp<1, 0, 1, 0>(-1, outIx, totalElem, peerElem, peerOffset, skip, shift, /*postOp=*/false);
  }

  // Use the local NVLS reduction as this PAT-RS step's local input.
  template <bool needsNvlsReduce = false>
  __device__ __forceinline__ void patReduce(struct ncclPatStep* ps, struct ncclPatShmem* shmem) {
    struct ncclPatPeer* nvlsReducePeer = shmem->recvDims + NCCL_PAT_NDIMS;
    bool nvlsWaiter = needsNvlsReduce && (flags & RoleWaitPatNvls);
    bool nvlsPoster = needsNvlsReduce && (flags & RolePostPatNvls);
    uint64_t nvlsStep = needsNvlsReduce ? nvlsReducePeer->step : 0;
    if (nvlsWaiter) {
      int spins = 0;
      while (nvlsReducePeer->stepCache < nvlsStep + StepPerSlice) {
        nvlsReducePeer->stepCache = loadStepValue(nvlsReducePeer->tailPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
    if (ps->flags & PatSkipped) {
      patBarrier</*isHierarchical=*/needsNvlsReduce>();
      if (nvlsPoster) {
        nvlsReducePeer->step += StepPerSlice;
      }
      patBarrier</*isHierarchical=*/needsNvlsReduce>();
      if (nvlsPoster) {
        st_relaxed_sys_global(nvlsReducePeer->headPtr, nvlsReducePeer->step);
      }
      return;
    } // Skipped
    int nelem = ps->nelem < 0 ? 0 : ps->nelem;
    T* userInput = (T*)ncclShmem.groups[group].userInput;
    T* userOutput = (T*)ncclShmem.groups[group].userOutput;
    T* localInput = needsNvlsReduce ? ((T*)nvlsReducePeer->buff) +
                                        (nvlsStep % NCCL_STEPS) * nvlsReducePeer->connStepSize + ps->nvlsOffset :
                                      userInput + ps->inpIx;

    bool recv = ps->recvDim >= 0 && (flags & (RolePostRecv | RoleWaitRecv));
    bool send = ps->sendDim >= 0 && (flags & (RolePostSend | RoleWaitSend));
    bool postRecv = ps->postRecv && recv;
    bool postSend = ps->postSend && send;
    struct ncclPatPeer* peer = NULL;
    if (recv) {
      peer = shmem->recvDims + ps->recvDim;
      step = peer->step;
    }
    if (send) {
      peer = shmem->sendDims + ps->sendDim;
      step = peer->step;
    }

    if (recv && (flags & RoleWaitRecv)) {
      ncclShmem.groups[group].srcs[needsNvlsReduce ? 1 : 0] =
        ((T*)peer->buff) + (step % NCCL_STEPS) * peer->connStepSize + ps->recvOffset;
      int spins = 0;
      while (peer->stepCache < step + StepPerSlice) {
        peer->stepCache = loadStepValue(peer->tailPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
    if (send && (flags & RoleWaitSend)) {
      int spins = 0;
      while (peer->stepCache + NCCL_STEPS < step + ps->stepOffset + StepPerSlice) {
        peer->stepCache = loadStepValue(peer->headPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
      ncclShmem.groups[group].dsts[0] =
        ((T*)peer->buff) + ((step + ps->stepOffset) % NCCL_STEPS) * peer->connStepSize + ps->sendOffset;
      if (peer->accSize < ps->sendOffset + nelem + (step + ps->stepOffset) * peer->connStepSize) {
        // New data, add our own data to it.
        ncclShmem.groups[group].srcs[needsNvlsReduce ? 0 : 1] = localInput;
      } else {
        // There is already data in there, accumulate instead of writing to it.
        ncclShmem.groups[group].srcs[needsNvlsReduce ? 0 : 1] = ncclShmem.groups[group].dsts[0];
      }
    }
    long long int localAccSize = shmem->localAccSize;
    if (ps->sendDim < 0 && (flags & RoleOutput)) {
      // Destination is our own local buffer
      ncclShmem.groups[group].dsts[0] = userOutput + ps->outIx;
      if (localAccSize < ps->outIx + nelem) {
        // New data, add our own data to it.
        ncclShmem.groups[group].srcs[needsNvlsReduce ? 0 : 1] = localInput;
        localAccSize = ps->outIx + nelem;
      } else {
        // There is already data in there, accumulate instead of writing to it.
        ncclShmem.groups[group].srcs[needsNvlsReduce ? 0 : 1] = ncclShmem.groups[group].dsts[0];
      }
    }
    patBarrier</*isHierarchical=*/needsNvlsReduce>();
    int nSrcs = (ps->recvDim < 0) ? 1 : 2;
    void** srcs =
      needsNvlsReduce ? ncclShmem.groups[group].srcs : ncclShmem.groups[group].srcs + (ps->recvDim < 0 ? 1 : 0);

    int workSize = ncclShmem.aborted ? 0 : nelem;

    if (needsNvlsReduce && srcs[0] == localInput) {
      reduceCopy<Unroll, RedOp, T, 1, 1, 2, 0, 1, 1, /*PreOpSrcs*/ 0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, nSrcs, srcs, 1,
                                                                      ncclShmem.groups[group].dsts, workSize);
    } else {
      reduceCopy<Unroll, RedOp, T, 0, 1, 2, 0, 1, 1, /*PreOpSrcs*/ 0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, nSrcs, srcs, 1,
                                                                      ncclShmem.groups[group].dsts, workSize);
    }

    // Store conn step here inside the two barriers to make sure next reload will see the update.
    if (postSend && (flags & RolePostSend)) {
      if (peer->connFifo) {
        peer->connFifo[step % NCCL_STEPS].size = (ps->sendOffset + nelem) * sizeof(T);
      }
      peer->step = step += StepPerSlice;
      st_relaxed_sys_global(&peer->conn->step, step);
    }
    if (postRecv && (flags & RolePostRecv)) {
      peer->step = step += StepPerSlice;
      st_relaxed_sys_global(&peer->conn->step, step); // Also save in global mem for next op
    }

    // Update accSize
    if (ps->sendDim < 0 && (flags & RoleOutput)) atomicMax(&shmem->localAccSize, localAccSize);
    if (ps->sendDim >= 0 && (flags & RoleWaitSend))
      atomicMax(&peer->accSize, ps->sendOffset + nelem + (step + ps->stepOffset) * peer->connStepSize);
    if (nvlsPoster) {
      nvlsReducePeer->step += StepPerSlice;
    }

    patBarrier</*isHierarchical=*/needsNvlsReduce>();

    if (postSend && (flags & RolePostSend)) {
      if (nelem > 0 || peer->connFifo) fence_acq_rel_sys();
      st_relaxed_sys_global(peer->tailPtr, step);
    }
    if (postRecv && (flags & RolePostRecv)) {
      st_relaxed_sys_global(peer->headPtr, step);
    }
    if (nvlsPoster) {
      st_relaxed_sys_global(nvlsReducePeer->headPtr, nvlsReducePeer->step);
    }
  }

  __device__ __forceinline__ void patNvlsBcast(struct ncclPatStep* ps, struct ncclPatShmem* shmem, int workSize,
                                               bool skipped) {
    struct ncclPatPeer* nvlsBcastPeer = shmem->sendDims + NCCL_PAT_NDIMS;

    if (flags & RoleWaitPatNvls) {
      int spins = 0;
      while (nvlsBcastPeer->stepCache + NCCL_STEPS < nvlsBcastPeer->step + StepPerSlice) {
        nvlsBcastPeer->stepCache = loadStepValue(nvlsBcastPeer->headPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
    if (tid == 1) {
      ncclShmem.groups[group].dsts[1] =
        ((T*)nvlsBcastPeer->buff) + (nvlsBcastPeer->step % NCCL_STEPS) * nvlsBcastPeer->connStepSize + ps->nvlsOffset;
    }
    patBarrier</*isHierarchical=*/true>();
    if (workSize > 0) {
      reduceCopy<Unroll, RedOp, T, 0, 1, 1, 1, 1, 1, /*PreOpSrcs*/ 0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, 1, ncclShmem.groups[group].srcs,
                                                                      1, ncclShmem.groups[group].dsts + 1, workSize);
    }
    patBarrier</*isHierarchical=*/true>();

    if (flags & RolePostPatNvls) {
      nvlsBcastPeer->step += StepPerSlice;
      if (workSize > 0 || skipped) fence_acq_rel_sys();
      st_relaxed_sys_global(nvlsBcastPeer->tailPtr, nvlsBcastPeer->step);
    }
  }

  // Forward PAT-AG output through the local NVLS broadcast when requested.
  template <bool needsBcast = false>
  __device__ __forceinline__ void patCopy(struct ncclPatStep* ps, struct ncclPatShmem* shmem) {
    bool skipped = ps->flags & PatSkipped;
    if (skipped) {
      patBarrier</*isHierarchical=*/needsBcast>();
      patBarrier</*isHierarchical=*/needsBcast>();
      if (needsBcast) patNvlsBcast(ps, shmem, 0, /*skipped=*/true);
      return;
    } // Skipped
    int nelem = ps->nelem < 0 ? 0 : ps->nelem;
    T* userInput = (T*)ncclShmem.groups[group].userInput;
    T* userOutput = (T*)ncclShmem.groups[group].userOutput;

    bool recv = ps->recvDim >= 0 && (flags & (RolePostRecv | RoleWaitRecv));
    bool send = ps->sendDim >= 0 && (flags & (RolePostSend | RoleWaitSend));
    bool postRecv = ps->postRecv && recv;
    bool postSend = ps->postSend && send;
    struct ncclPatPeer* peer = NULL;
    if (recv) {
      peer = shmem->recvDims + ps->recvDim;
      step = peer->step;
    }
    if (send) {
      peer = shmem->sendDims + ps->sendDim;
      step = peer->step;
    }

    if (recv && (flags & RoleWaitRecv)) {
      ncclShmem.groups[group].srcs[0] =
        ((T*)peer->buff) + ((step + ps->stepOffset) % NCCL_STEPS) * peer->connStepSize + ps->recvOffset;
      int spins = 0;
      while (peer->stepCache < step + ps->stepOffset + StepPerSlice) {
        peer->stepCache = loadStepValue(peer->tailPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }

      if (!needsBcast) {
        if (peer->accSize < ps->recvOffset + nelem + (step + ps->stepOffset) * peer->connStepSize) {
          // New data, copy to our output buffer.
          ncclShmem.groups[group].dsts[1] = userOutput + ps->outIx;
        } else {
          ncclShmem.groups[group].dsts[1] = ncclShmem.groups[group].srcs[0]; // Already done
        }
      }
    }
    if (send && (flags & RoleWaitSend)) {
      int spins = 0;
      while (peer->stepCache + NCCL_STEPS < step + StepPerSlice) {
        peer->stepCache = loadStepValue(peer->headPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
      ncclShmem.groups[group].dsts[0] = ((T*)peer->buff) + (step % NCCL_STEPS) * peer->connStepSize + ps->sendOffset;
    }
    long long int localAccSize = shmem->localAccSize;
    if (ps->recvDim < 0 && (flags & RoleInput)) {
      // Source is our own local buffer
      ncclShmem.groups[group].srcs[0] = userInput + ps->inpIx;
      if (localAccSize < ps->inpIx + nelem) {
        if (!needsBcast) ncclShmem.groups[group].dsts[1] = userOutput + ps->outIx;
        localAccSize = ps->inpIx + nelem;
      } else if (!needsBcast) {
        ncclShmem.groups[group].dsts[1] = ncclShmem.groups[group].srcs[0]; // Already done
      }
    }
    patBarrier</*isHierarchical=*/needsBcast>();

    int workSize = ncclShmem.aborted ? 0 : nelem;

    if (needsBcast) {
      if (ps->sendDim >= 0) {
        reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs*/ 0>(
          tid, nthreads, ncclShmem.groups[group].redOpArgs,
          /*postOp=*/false, 1, ncclShmem.groups[group].srcs, 1, ncclShmem.groups[group].dsts, workSize);
      }
    } else {
      int nDsts = 2;
      void** dsts = ncclShmem.groups[group].dsts;
      if (ps->sendDim < 0) {
        dsts++;
        nDsts--;
      } // No peer to send to, remove one dest
      if (ncclShmem.groups[group].srcs[0] == ncclShmem.groups[group].dsts[1]) nDsts--; // In-place or already done.

      reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 2, /*PreOpSrcs*/ 0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, 1, ncclShmem.groups[group].srcs,
                                                                      nDsts, dsts, workSize);
    }

    // Store conn step here inside the two barriers to make sure next reload will see the update.
    if (postSend && (flags & RolePostSend)) {
      if (peer->connFifo) {
        peer->connFifo[step % NCCL_STEPS].size = (ps->sendOffset + nelem) * sizeof(T);
      }
      peer->step = step += StepPerSlice;
      st_relaxed_sys_global(&peer->conn->step, step);
    }
    if (postRecv && (flags & RolePostRecv)) {
      peer->step = step += StepPerSlice;
      st_relaxed_sys_global(&peer->conn->step, step);
    }

    // Update accSize
    if (ps->recvDim < 0 && (flags & RoleInput)) atomicMax(&shmem->localAccSize, localAccSize);
    if (ps->recvDim >= 0 && (flags & RoleWaitRecv))
      atomicMax(&peer->accSize, ps->recvOffset + nelem + (step + ps->stepOffset) * peer->connStepSize);

    patBarrier</*isHierarchical=*/needsBcast>();

    if (postSend && (flags & RolePostSend)) {
      if (nelem > 0 || peer->connFifo) fence_acq_rel_sys();
      st_relaxed_sys_global(peer->tailPtr, step);
    }
    if (needsBcast) {
      patNvlsBcast(ps, shmem, workSize, /*skipped=*/false);
    }
    if (postRecv && (flags & RolePostRecv)) {
      st_relaxed_sys_global(peer->headPtr, step);
    }
  }

  // Gather one PAT step from the local NVLS recv FIFOs into user-rank order.
  __device__ __forceinline__ void patGather(struct ncclPatStep* ps, struct ncclPatShmem* shmem, int psIdx,
                                            int parallelFactor, size_t count) {
    int localIdx = psIdx % parallelFactor;
    if ((flags & RoleWaitRecv) && localIdx == 0) {
      int spins = 0;
      while (connStepCache < step + StepPerSlice) {
        connStepCache = loadStepValue(connStepPtr);
        if (checkAbort(flags, Aborted, spins)) break;
      }
    }
    if (ps->flags & PatSkipped) {
      barrier();
      if (localIdx == parallelFactor - 1 && (flags & (RoleWaitRecv | RolePostRecv))) {
        step += StepPerSlice;
      }
      barrier();
      if (localIdx == parallelFactor - 1 && (flags & RolePostRecv)) {
        st_relaxed_sys_global(connStepPtr, step);
      }
      return;
    }

    int nelem = ps->nelem < 0 ? 0 : ps->nelem;
    T* userOutput = (T*)ncclShmem.groups[group].userOutput;

    if (flags & RoleWaitRecv) {
      shmem->patGatherSrcs[index] = (void*)(connEltsFifo + (step % NCCL_STEPS) * connStepSize + ps->nvlsOffset);
    }
    barrier();

    int workSize = ncclShmem.aborted ? 0 : nelem;
    for (int i = 0; i < fan.nrecv(); i++) {
      void* src = shmem->patGatherSrcs[i];
      size_t outIx = nvlsDenseToUserOffset(ps->outIx + (size_t)i * count, count);
      void* dst = (void*)(userOutput + outIx);
      reduceCopy<Unroll, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>(tid, nthreads, ncclShmem.groups[group].redOpArgs,
                                                                      /*postOp=*/false, 1, &src, 1, &dst, workSize);
    }

    if (localIdx == parallelFactor - 1 && (flags & (RoleWaitRecv | RolePostRecv))) {
      step += StepPerSlice;
    }
    barrier();

    if (localIdx == parallelFactor - 1 && (flags & RolePostRecv)) {
      st_relaxed_sys_global(connStepPtr, step);
    }
  }
};
