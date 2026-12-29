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
// Zb = 1: the packed broadcast (zc brz), Proto is then the ZcBrz flavour of ProtoSimple
template <typename T, typename RedOp, typename Proto, int Zb = 0>
__device__ __forceinline__ void runRing(int tid, int nthreads, struct ncclDevWorkColl* work) {
  ncclRing* ring = &ncclShmem.channel.ring;
  const int rank = ring->userRanks[0];
  const int nextRank = ring->userRanks[1];
  const int root = work->root;
  ssize_t chunkCount;
  ssize_t channelCount;
  ssize_t gridOffset;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr, &gridOffset, &channelCount,
                  &chunkCount);
  size_t offset;
  int nelem;
  int workNthreads;
  bool isNetOffload = work->isOneRPN && work->netRegUsed;

  T* inputBuf = (T*)work->sendbuff;
  T* outputBuf = (T*)work->recvbuff;
  workNthreads = isNetOffload ? WARP_SIZE : nthreads;
#if ZC_EXP
  uint64_t* zprog = work->zcProg != nullptr ? work->zcProg + (ncclShmem.channelId - work->channelLo) : nullptr;
#endif

  if (tid < workNthreads) {
    // Coverity reports that the callee treats &ring->next as an array.  However, due to the use of
    // FanSymmetric<1>, only the first element is ever accessed, so it's fine.
    // coverity[callee_ptr_arith:FALSE]
    Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0> prims(tid, workNthreads, &ring->prev, &ring->next, inputBuf,
                                                             outputBuf, work->redOpArg, 0, 0, 0, work);

    for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
      offset = gridOffset + elemOffset;
      nelem = min(chunkCount, channelCount - elemOffset);

#if ZC_EXP
      if (zprog != nullptr && rank == root) {
        // zc bzip: the packer runs ahead of us, wait until this chunk is packed
        if (tid == 0) {
          const volatile uint64_t* zp = zprog;
          while (*zp < (uint64_t)(elemOffset + nelem) * sizeof(T)) {
          }
        }
        if (workNthreads == WARP_SIZE) __syncwarp();
        else barrier_sync(15, workNthreads);
      }
#endif
      if (Zb) {
        // zc brz: the slices travel packed through the transport buffers, every rank unpacks to its output
        if (rank == root) {
          if (inputBuf == outputBuf) prims.send(offset, nelem);
          else prims.copySend(offset, offset, nelem);
        } else if (nextRank == root) {
          prims.recv(offset, nelem);
        } else {
          prims.recvCopySend(offset, nelem);
        }
      } else if (rank == root) {
        if (inputBuf == outputBuf || isNetOffload) {
          prims.directSend(offset, offset, nelem);
        } else {
          prims.directCopySend(offset, offset, nelem);
        }
      } else if (nextRank == root) {
        prims.directRecv(offset, nelem);
      } else {
        prims.directRecvCopyDirectSend(offset, offset, nelem);
      }
#if ZC_EXP
      if (zprog != nullptr && rank != root && tid == 0) {
        // zc bzip: tell the unpacker how much of this channel's part has arrived
        __threadfence();
        *(volatile uint64_t*)zprog = (uint64_t)(elemOffset + nelem) * sizeof(T);
      }
#endif
    }
  } else if (inputBuf != outputBuf && rank == root) {
    inputBuf = inputBuf + gridOffset;
    outputBuf = outputBuf + gridOffset;
    reduceCopy<COLL_UNROLL, RedOp, T, 0, 1, 1, 0, 1, 1, /*PreOpSrcs=*/0>(tid - workNthreads, nthreads - workNthreads,
                                                                         work->redOpArg, false, 1, (void**)&inputBuf, 1,
                                                                         (void**)&outputBuf, channelCount);
  }
  if (isNetOffload) barrier_sync(14, nthreads);
}
// zc brz: its own function, not inlined into the kernel. The kernels are built with -maxrregcount=96; with the
// packer inlined next to it the plain broadcast was 4-7% slower than the stock library (runs/redprof_libh2, libh3).
template <typename T, typename RedOp, typename Proto>
__device__ __noinline__ void runRingZcBrz(int tid, int nthreads, struct ncclDevWorkColl* work) {
  runRing<T, RedOp, Proto, 1>(tid, nthreads, work);
}
// zc brz over LL128 (ZC_BRZ=4/5/6): the same ring loop with the packed slices of prims_ll128.h (zcChunk).
// Only valid on the LL128 ring broadcast; enqueue validation zeroes zcBrz 4/5/6 on every other path.
template <typename T, typename RedOp, typename Proto>
__device__ __noinline__ void runRingZcLL128(int tid, int nthreads, struct ncclDevWorkColl* work) {
  ncclRing* ring = &ncclShmem.channel.ring;
  const int rank = ring->userRanks[0];
  const int nextRank = ring->userRanks[1];
  const int root = work->root;
  ssize_t chunkCount;
  ssize_t channelCount;
  ssize_t gridOffset;
  ncclCollCbdPart(work, ncclShmem.channelId, Proto::Id, sizeof(T), (ssize_t*)nullptr, &gridOffset, &channelCount,
                  &chunkCount);
  T* inputBuf = (T*)work->sendbuff;
  T* outputBuf = (T*)work->recvbuff;
  Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0> prims(tid, nthreads, &ring->prev, &ring->next, inputBuf,
                                                           outputBuf, work->redOpArg, 0, 0, 0, work);
  for (size_t elemOffset = 0; elemOffset < channelCount; elemOffset += chunkCount) {
    size_t offset = gridOffset + elemOffset;
    int nelem = min(chunkCount, channelCount - elemOffset);
    if (rank == root) {
      if (inputBuf == outputBuf) prims.zcSend(offset, nelem);
      else prims.zcCopySend(offset, offset, nelem);
    } else if (nextRank == root) {
      prims.zcRecv(offset, nelem);
    } else {
      prims.zcRecvCopySend(offset, nelem);
    }
  }
}
} // namespace

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_SIMPLE> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    using Proto = ProtoSimple<BROADCAST_CHUNKSTEPS / BROADCAST_SLICESTEPS, BROADCAST_SLICESTEPS>;
    using ProtoZ = ProtoSimple<BROADCAST_CHUNKSTEPS / BROADCAST_SLICESTEPS, BROADCAST_SLICESTEPS, COLL_UNROLL, 0, 0, 1>;
    if (work->zcBrz && sizeof(T) == 1 && !(work->isOneRPN && work->netRegUsed)) runRingZcBrz<T, RedOp, ProtoZ>(tid, nthreads, work);
    else runRing<T, RedOp, Proto, 0>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    runRing<T, RedOp, ProtoLL>(tid, nthreads, work);
  }
};

template <typename T, typename RedOp>
struct RunWorkColl<ncclFuncBroadcast, T, RedOp, NCCL_ALGO_RING, NCCL_PROTO_LL128> {
  __device__ __forceinline__ void run(int tid, int nthreads, struct ncclDevWorkColl* work) {
    if (work->zcBrz >= 4 && sizeof(T) == 1 && !(work->isOneRPN && work->netRegUsed))
      runRingZcLL128<T, RedOp, ProtoLL128>(tid, nthreads, work);
    else
      runRing<T, RedOp, ProtoLL128>(tid, nthreads, work);
  }
};
