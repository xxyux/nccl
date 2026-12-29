/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "device.h"
#include "collectives.h"
#include "primitives.h"

namespace {
template <typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runRing(int tid, int nthreads, struct ncclDevWorkColl* work) {
  ncclRing* ring = &ncclShmem.channel.ring;
  const int nranks = ncclShmem.comm.nRanks;
  const int rank = ncclShmem.comm.rank;
  const int prevRank = ring->userRanks[nranks - 1];
  const int root = work->root;
  size_t chunkCount;
  size_t channelCount;
  size_t gridOffset;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (size_t*)nullptr, &gridOffset, &channelCount,
                  &chunkCount);
  size_t offset;
  int nelem;

  // Coverity reports that the callee treats &ring->next as an array.  However, due to the use of
  // FanSymmetric<1>, only the first element is ever accessed, so it's fine.
  // coverity[callee_ptr_arith:FALSE]
  Primitives<T, RedOp, FanSymmetric<1>, 0, Proto, 0> prims(tid, nthreads, &ring->prev, &ring->next, work->sendbuff,
                                                           work->recvbuff, work->redOpArg);

  if (prevRank == root) {
    for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
      offset = gridOffset + elemOffset;
      nelem = min(chunkCount, channelCount - elemOffset);
      prims.send(offset, nelem);
    }
  } else if (rank == root) {
    for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
      offset = gridOffset + elemOffset;
      nelem = min(chunkCount, channelCount - elemOffset);
      prims.recvReduceCopy(offset, offset, nelem, /*postOp=*/true);
    }
  } else {
    for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
      offset = gridOffset + elemOffset;
      nelem = min(chunkCount, channelCount - elemOffset);
      prims.recvReduceSend(offset, nelem);
    }
  }
}
// zc rdz: the packed reduce (fp32 SUM, zc_rdz.h) is its own function, not inlined into the kernel, and exists only
// in the float / sum kernel: every other reduce compiles to the original code.
template <typename T, typename RedOp, typename Proto>
__device__ __noinline__ void runRingZcRdz(int tid, int nthreads, struct ncclDevWorkColl* work) {
  runRing<T, RedOp, Proto>(tid, nthreads, work);
}
template <typename T, typename RedOp>
__device__ __forceinline__ bool zcRunRdz(std::false_type, int tid, int nthreads, struct ncclDevWorkColl* work) {
  return false;
}
template <typename T, typename RedOp>
__device__ __forceinline__ bool zcRunRdz(std::true_type, int tid, int nthreads, struct ncclDevWorkColl* work) {
  using ProtoZ = ProtoSimple<REDUCE_CHUNKSTEPS / REDUCE_SLICESTEPS, REDUCE_SLICESTEPS, COLL_UNROLL, 0, 0, 2>;
  using ProtoZ2 = ProtoSimple<REDUCE_CHUNKSTEPS / REDUCE_SLICESTEPS, REDUCE_SLICESTEPS, COLL_UNROLL, 0, 0, 3>;
  if ((work->zcBrz != 2 && work->zcBrz != 3) || (work->isOneRPN && work->netRegUsed)) return false;
  if (work->zcBrz == 3) runRingZcRdz<T, RedOp, ProtoZ2>(tid, nthreads, work);  // the second format (zc_rdz2.h)
  else runRingZcRdz<T, RedOp, ProtoZ>(tid, nthreads, work);
  return true;
}
} // namespace

// zc rdz2 with several blocks per channel (ZC_MB_N in device.h): a helper block. It takes the commands of the main
// block of its channel and works on the slices as part `part` of the pool, until the main block ends the kernel.
struct ZhCx {
  int tid, nworkers;  // in the pool
  int* cnt;
  __device__ __forceinline__ int count() { return *(volatile int*)cnt; }
  __device__ __forceinline__ int add(int v) { return atomicAdd(cnt, v); }
  __device__ __forceinline__ void sync() {}  // the main block joins the pool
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
#include "zc_pipe.h"
// The shared memory of a helper block is its own: the command of the slice is kept in ncclShmem.groups[0]
// (srcs[0] src, srcs[1] in, dsts[0] out, userInput the words of the channel, dstSizes[0] U, dstSizes[1] op,
// dstSizes[2] slot, dstSizes[3] workers of the main block | of a helper << 16).
template <typename T>
__device__ __noinline__ void zcRdz2Helper(uint64_t channelMask, struct ncclKernelComm* comm) {
  const int ltid = threadIdx.x;
  const int nCh = __popcll(channelMask);
  int bidx, part;
  zcBlockPart(channelMask, bidx, part);
  const int P = gridDim.x / nCh;
  if (ltid < MAXCHANNELS && (channelMask & (1ull << ltid)) && __popcll(channelMask & ((1ull << ltid) - 1)) == bidx)
    ncclShmem.channelId = ltid;
  __syncthreads();
  ncclShmemGroup& sg = ncclShmem.groups[0];
  uint32_t* mb = nullptr;
  volatile uint32_t* abortFlag = nullptr;
  uint32_t last = 0;
#if ZC_EXP
  uint64_t tSeen = 0;
#endif
  if (ltid == 0) {
    mb = comm->zcMb + ncclShmem.channelId * ZC_MB_N;
    abortFlag = comm->abortFlag;
    last = *(volatile uint32_t*)(mb + ZC_MB_DONE(part));
  }
  while (true) {
    if (ltid == 0) {
      uint32_t s;
      int spins = 0;
      bool ab = false;
      while ((s = *(volatile uint32_t*)mb) == last) {
        if (++spins == NCCL_SPINS_BEFORE_CHECK_ABORT) {
          spins = 0;
          if (*abortFlag) {
            ab = true;
            break;
          }
        }
      }
      last = s;
#if ZC_EXP
      tSeen = globaltimer();
#endif
      // all the loads first: a load that waits for the one before it costs a round trip to the memory each
      const uint32_t cOp = *(volatile uint32_t*)(mb + 1), cU = *(volatile uint32_t*)(mb + 2);
      const uint32_t cSlot = *(volatile uint32_t*)(mb + 3), cW = *(volatile uint32_t*)(mb + 4);
      const uint32_t cMul = *(volatile uint32_t*)(mb + 5);
      const uint64_t cIn = *(volatile uint64_t*)(mb + 6), cSrc = *(volatile uint64_t*)(mb + 8);
      const uint64_t cOut = *(volatile uint64_t*)(mb + 10);
      sg.dstSizes[1] = ab ? (ZC_MB_EXIT | 0x100) : (int32_t)cOp;
      sg.dstSizes[0] = (int32_t)cU;
      sg.dstSizes[2] = (int32_t)cSlot;
      sg.dstSizes[3] = (int32_t)cW;
      sg.dstSizes[4] = (int32_t)cMul;
      sg.srcs[1] = (void*)(uintptr_t)cIn;
      sg.srcs[0] = (void*)(uintptr_t)cSrc;
      sg.dsts[0] = (void*)(uintptr_t)cOut;
      sg.userInput = (void*)mb;
    }
    __syncthreads();
    const int op = sg.dstSizes[1];
    if (op & ZC_MB_EXIT) {
      if (ltid == 0 && !(op & 0x100)) *(volatile uint32_t*)(mb + ZC_MB_DONE(part)) = last;
      break;
    }
    const int W = sg.dstSizes[3] & 0xFFFF, Wh = (sg.dstSizes[3] >> 16) & 0xFFFF;
    if (op == ZP_CMD) {
      __threadfence();
      zpStripe((uint32_t*)sg.userInput,comm,part,P);
    } else if (ltid < Wh) {
      ZhCx cx = {W + (part - 1) * Wh + ltid, W + (P - 1) * Wh, (int*)((uint32_t*)sg.userInput + ZC_MB_CNT)};
      const void* in = sg.srcs[1];
      const void* src = sg.srcs[0];
      void* out = sg.dsts[0];
      const int U = sg.dstSizes[0], slot = sg.dstSizes[2];
      const float mul = __uint_as_float((uint32_t)sg.dstSizes[4]);
      const bool pre = (op & 8) != 0;
      if (pre) {
        switch (op & 7) {
        case 2: zr2Slice<0, 1, 0, 0, 1>(cx, in, src, out, U, slot, nullptr, nullptr, mul); break;
        case 6: zr2Slice<0, 1, 1, 0, 1>(cx, in, src, out, U, slot, nullptr, nullptr, mul); break;
        case 3: zr2Slice<1, 1, 0, 0, 1>(cx, in, src, out, U, slot, nullptr, nullptr, mul); break;
        case 7: zr2Slice<1, 1, 1, 0, 1>(cx, in, src, out, U, slot, nullptr, nullptr, mul); break;
        case 1: zr2Slice<1, 0, 0, 0, 1>(cx, in, src, out, U, slot, nullptr, nullptr, mul); break;
        case 5: zr2Slice<1, 0, 1, 0, 1>(cx, in, src, out, U, slot, nullptr, nullptr, mul); break;
        default: break;
        }
      } else {
        switch (op & 7) {
        case 2: zr2Slice<0, 1, 0>(cx, in, src, out, U, slot); break;
        case 6: zr2Slice<0, 1, 1>(cx, in, src, out, U, slot); break;
        case 3: zr2Slice<1, 1, 0>(cx, in, src, out, U, slot); break;
        case 7: zr2Slice<1, 1, 1>(cx, in, src, out, U, slot); break;
        case 1: zr2Slice<1, 0, 0>(cx, in, src, out, U, slot); break;
        case 5: zr2Slice<1, 0, 1>(cx, in, src, out, U, slot); break;
        default: break;
        }
      }
    }
    __syncthreads();
    if (ltid == 0) {
      fence_acq_rel_sys();  // as the block that posts the slice does for its own stores
      *(volatile uint32_t*)(mb + ZC_MB_DONE(part)) = last;
#if ZC_EXP
      if (comm->zcMode & 1) {
        unsigned long long* zs = (unsigned long long*)(comm->zcStats + ncclShmem.channelId * ZC_STAT_N);
        atomicAdd(zs + 16, (unsigned long long)(globaltimer() - tSeen));
        atomicAdd(zs + 17, (unsigned long long)(tSeen - *(volatile uint64_t*)(mb + ZC_MB_T0)));
        atomicAdd(zs + 18, 1ull);
      }
#endif
    }
  }
}
// Only the kernel of the fp32 reduces (the one the packed reduce runs in) has helper blocks.
template <>
struct ZcKernelHelper<RunWorkBatch<ncclFuncReduce, float, FuncSum<float>, NCCL_ALGO_RING, NCCL_PROTO_LL>> {
  static __device__ __forceinline__ bool run(struct ncclDevKernelArgs const* args) {
    const uint64_t mask = args->channelMask;
    int bidx, part;
    zcBlockPart(mask, bidx, part);
    if (!part) return false;
    zcRdz2Helper<float>(mask, args->comm);
    return true;
  }
};
// reduce AVG (ncclAvg -> ncclDevPreMulSum float) runs the same packed reduce
template <>
struct ZcKernelHelper<RunWorkBatch<ncclFuncReduce, float, FuncPreMulSum<float>, NCCL_ALGO_RING, NCCL_PROTO_LL>> {
  static __device__ __forceinline__ bool run(struct ncclDevKernelArgs const* args) {
    const uint64_t mask = args->channelMask;
    int bidx, part;
    zcBlockPart(mask, bidx, part);
    if (!part) return false;
    zcRdz2Helper<float>(mask, args->comm);
    return true;
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    using Proto = ProtoSimple<REDUCE_CHUNKSTEPS / REDUCE_SLICESTEPS, REDUCE_SLICESTEPS>;
    constexpr bool Zr = std::is_same<T, float>::value &&
                        (std::is_same<RedOp, FuncSum<float>>::value || std::is_same<RedOp, FuncPreMulSum<float>>::value);
    if (std::is_same<RedOp, FuncSum<float>>::value && work->zcBrz == 3 && ncclShmem.comm.zcPipe &&
        !(work->isOneRPN && work->netRegUsed)) {
      zpRing(nthreads,work);
      return;
    }
    if (zcRunRdz<T, RedOp>(std::integral_constant<bool, Zr>(), tid, nthreads, work)) return;
    runRing<T, RedOp, Proto>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncReduce, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};
