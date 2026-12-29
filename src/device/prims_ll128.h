/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2016-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "op128.h"
#include "zc_brz_ll128.h"

#define NCCL_LL128_FLAGTHREAD (NCCL_LL128_LINEELEMS - 1)

template <typename T, typename RedOp, typename Fan, int Direct, int P2p, bool isNetOffload>
class Primitives<T, RedOp, Fan, Direct, ProtoLL128, P2p, isNetOffload>
  : public PrimitivesWithoutDirect<Primitives<T, RedOp, Fan, Direct, ProtoLL128, P2p, isNetOffload>> {
  static constexpr int MaxRecv = Fan::MaxRecv, MaxSend = Fan::MaxSend;
  static constexpr int Input = 0, Output = 1;
  RedOp redOp;
  const int tid; // thread index in primitives group
  const int nthreads; // thread count in primitives group
  const int wid; // lane index in warp
  const int stepSize;
  const int warp; // warp index in primitives group
  const int warpInBlock; // warp index in thread block
  const bool flagThread;
  const int group;
  Fan fan;
  T* userBufs[2];
  struct ncclConnInfo* recvConn = NULL;
  volatile uint64_t* recvConnHeadPtr = NULL;
  uint64_t recvConnHead;

  struct ncclConnInfo* sendConn = NULL;
  volatile struct ncclConnFifo* sendConnFifo = NULL;
  volatile uint64_t* sendConnTailPtr = NULL;
  uint64_t sendConnTail;
  volatile uint64_t* sendConnHeadPtr = NULL;
  uint64_t sendConnHead;
  uint64_t sendConnHeadCache; // Cache last seen value

  uint64_t recvStep[MaxRecv];
  uint64_t sendStep[MaxSend];
  uint64_t* recvBuff[MaxRecv];
  uint64_t* sendBuff[MaxSend];

  inline __device__ int recvOffset(int i) {
    return (recvStep[i] % NCCL_STEPS) * stepSize;
  }
  inline __device__ int sendOffset(int i) {
    return (sendStep[i] % NCCL_STEPS) * stepSize;
  }
  inline __device__ uint64_t* recvPtr(int i) {
    return recvBuff[i] + recvOffset(i);
  }
  inline __device__ uint64_t* sendPtr(int i) {
    return sendBuff[i] + sendOffset(i);
  }
  inline __device__ uint64_t recvFlag(int i) {
    return recvStep[i] + 1;
  }
  inline __device__ uint64_t sendFlag(int i) {
    return sendStep[i] + 1;
  }

  inline __device__ void barrier() {
    barrier_sync(15 - group, nthreads);
  }

  int abort = 0;
  // zc brz (LL128): raw slices left before the packer is tried again, last penalty (see zcChunk)
  int zcBrzSkip = 0, zcBrzPen = 0;
  int zcRawOnly;  // diag (ZC_BRZ=4): the zc path with the packer disabled
  int zcSkipWaitSend;  // one-shot: the raw fallback inside zcChunk already did waitSend for the chunk
  int zcDbg;  // diag (ZC_BRZ=6, ZC_DBG=1): per-chunk [ZC_DBG3] printf + cycle stats
  int zcDbgChunk;

  inline __device__ void waitSend(int nbytes) {
    if (sendConnHeadPtr) {
      int spins = 0;
      while (sendConnHeadCache + NCCL_STEPS < sendConnHead + 1) {
        sendConnHeadCache = *sendConnHeadPtr;
        if (checkAbort(abort, 1, spins)) break;
      }
      if (sendConnFifo) {
        sendConnFifo[sendStep[wid] % NCCL_STEPS].size = nbytes;
      }
      sendConnHead += 1;
    }
  }

  inline __device__ void postRecv() {
    if (recvConnHeadPtr) *recvConnHeadPtr = recvConnHead += 1;
  }
  inline __device__ void postSend() {
    if (sendConnTailPtr) {
#if __CUDA_ARCH__ >= 900
      __threadfence_system();
#else
      __threadfence();
#endif
      *sendConnTailPtr = sendConnTail += 1;
    }
  }

  template <int WordPerThread>
  __device__ __forceinline__ void loadRegsBegin(uint64_t (&regs)[WordPerThread], T const* src, int eltN) {
    constexpr int EltPer16B = 16 / sizeof(T);
    if (reinterpret_cast<uintptr_t>(src) % 16 == 0) {
      /* We are aligned to 16 bytes, so load directly to registers no shmem.
       * Flag threads load half as much data which gets shuffled to the even
       * registers during Finish. The point of splitting into two phases is to
       * defer that shuffle, which incurs a dependency stall, until after other
       * memops are launched by the caller.
       */
      NVCC_PRAGMA_UNROLL_AUTO
      for (int g = 0; g < WordPerThread / 2; g++) {
        int ix = g * WARP_SIZE - 4 * (g / 2) + wid - (g % 2) * (wid / 8);
        if (!flagThread || g % 2 == 0) {
          if (ix * EltPer16B < eltN) load128((uint64_t*)(src + ix * EltPer16B), regs[2 * g + 0], regs[2 * g + 1]);
        }
      }
    } else {
      // Not aligned. Stage the smallest 16 byte aligned region subsuming the
      // buffer into shmem.
      int misalignment = reinterpret_cast<uintptr_t>(src) % 16;
      uint64_t* src8 = reinterpret_cast<uint64_t*>(reinterpret_cast<uintptr_t>(src) & -uintptr_t(16));
      uint64_t* shm8 = shmemCvtPtr((uint64_t*)ncclScratchForWarp(warpInBlock));
      NVCC_PRAGMA_UNROLL_AUTO
      for (int g = 0; g < WordPerThread / 2; g++)
        if ((g * WARP_SIZE + wid) * 16 < misalignment + eltN * sizeof(T))
          load128(src8 + 2 * (g * WARP_SIZE + wid), regs[2 * g + 0], regs[2 * g + 1]);
      NVCC_PRAGMA_UNROLL_AUTO
      for (int g = 0; g < WordPerThread / 2; g++)
        storeShmem128(shm8 + 2 * (g * WARP_SIZE + wid), regs[2 * g + 0], regs[2 * g + 1]);

      __syncwarp();

      // Now load from shmem stage to regs. Preserve the same pre-shuffled layout
      // as the aligned case since Finish() will be applied regardless.
      T* shm = (T*)shm8 + misalignment / sizeof(T);
      NVCC_PRAGMA_UNROLL_AUTO
      for (int g = 0; g < WordPerThread / 2; g++) {
        int ix = g * WARP_SIZE - 4 * (g / 2) + wid - (g % 2) * (wid / 8);
        if (!flagThread || g % 2 == 0) {
          if (ix * EltPer16B < eltN) loadShmemMisaligned128(shm + ix * EltPer16B, regs[2 * g + 0], regs[2 * g + 1]);
        }
      }
    }
  }

  template <int WordPerThread>
  __device__ __forceinline__ void loadRegsFinish(uint64_t (&regs)[WordPerThread]) {
    // Move data out of flag registers into the vacant registers.
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 1; g < WordPerThread / 2; g += 2) {
      if (flagThread) regs[2 * g] = regs[2 * g - 1];
    }
  }

  template <int WordPerThread>
  __device__ __forceinline__ void storeRegs(T* dst, uint64_t (&regs)[WordPerThread], int eltN) {
    constexpr int EltPer16B = 16 / sizeof(T);
    // Reverse Finish() register permuatation.
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 1; g < WordPerThread / 2; g += 2) {
      if (flagThread) regs[2 * g - 1] = regs[2 * g];
    }
    // Write to dst if 16-byte aligned, shmem otherwise.
    int misalignment = reinterpret_cast<uintptr_t>(dst) % 16;
    uint64_t* shm8 = shmemCvtPtr((uint64_t*)ncclScratchForWarp(warpInBlock));
    NVCC_PRAGMA_UNROLL_AUTO
    for (int g = 0; g < WordPerThread / 2; g++) {
      int ix = g * WARP_SIZE - 4 * (g / 2) + wid - (g % 2) * (wid / 8);
      if (!flagThread || g % 2 == 0) {
        if (misalignment == 0 && (ix + 1) * EltPer16B <= eltN)
          store128((uint64_t*)(dst + ix * EltPer16B), regs[2 * g + 0], regs[2 * g + 1]);
        else storeShmem128(shm8 + 2 * ix, regs[2 * g + 0], regs[2 * g + 1]);
      }
    }
    __syncwarp();
    // Write rest from shmem to dst. No need to coalesce stores to 16-bytes,
    // the hardware keeps up fine.
    T* shm = (T*)ncclScratchForWarp(warpInBlock);
    int skip = misalignment == 0 ? eltN & -EltPer16B : 0;
    for (int i = skip + wid; i < eltN; i += WARP_SIZE) dst[i] = shm[i];
  }

#define WARP_MASK 0xffffffff

  template <int ELEMS_PER_THREAD, int RECV, int SEND, int SrcBuf, int DstBuf>
  __device__ __forceinline__ void recvReduceSendCopy(uint64_t (&v)[ELEMS_PER_THREAD], int ll128Offset, bool postOp) {
    constexpr int SRC = SrcBuf != -1 ? 1 : 0;
    uint64_t vr[ELEMS_PER_THREAD];

    __syncwarp();
    /************************ Wait first recv ********************/
    if (RECV) {
      uint64_t* ptr = recvPtr(0) + ll128Offset;
      uint64_t flag = recvFlag(0);
      bool needReload;
      int spins = 0;
      do {
        needReload = false;
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);
          needReload |= flagThread && (vr[u + 1] != flag);
        }
        needReload &= (0 == checkAbort(abort, 1, spins));
      } while (__any_sync(WARP_MASK, needReload));

      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < ELEMS_PER_THREAD; u += 2) load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);
    }

    /************* Finish register load **************/
    if (SRC) {
      // By deferring register shuffle here we've overlapped spinning on first
      // peer's data with memory loads of src data.
      loadRegsFinish(v);
      if (SrcBuf == Input) {
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          v[u] = applyPreOp(redOp, v[u]);
          if (!flagThread) v[u + 1] = applyPreOp(redOp, v[u + 1]);
        }
      }
    }

    /************************ Recv rest *********************/
    if (RECV) {
      { // Consume data from first recv
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          v[u] = SRC ? applyReduce(redOp, vr[u], v[u]) : vr[u];
          v[u + 1] = SRC ? applyReduce(redOp, vr[u + 1], v[u + 1]) : vr[u + 1];
        }
      }

      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      for (int i = 1; i < MaxRecv && i < fan.nrecv(); i++) {
        uint64_t flag = recvFlag(i);
        uint64_t* ptr = recvPtr(i) + ll128Offset;
        bool needReload;
        int spins = 0;
        do {
          needReload = false;
          NVCC_PRAGMA_UNROLL_AUTO
          for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
            load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);
            needReload |= flagThread && (vr[u + 1] != flag);
          }
          needReload &= (0 == checkAbort(abort, 1, spins));
        } while (__any_sync(WARP_MASK, needReload));

        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) load128(ptr + u * WARP_SIZE, vr[u], vr[u + 1]);

        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          v[u] = applyReduce(redOp, vr[u], v[u]);
          v[u + 1] = applyReduce(redOp, vr[u + 1], v[u + 1]);
        }
      }
    }
    /********************** End Recv ************************/

    if (postOp) {
      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
        v[u] = applyPostOp(redOp, v[u]);
        v[u + 1] = applyPostOp(redOp, v[u + 1]);
      }
    }

    /************************ Send **************************/
    if (SEND) {
      // Yes, for some template arguments this code will be unreachable.  That's fine.
      // coverity[dead_error_line]
      for (int i = 1; i < MaxSend && i < fan.nsend(); i++) {
        uint64_t flag = sendFlag(i);
        uint64_t* ptr = sendPtr(i) + ll128Offset;
        NVCC_PRAGMA_UNROLL_AUTO
        for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
          store128(ptr + u * WARP_SIZE, v[u], flagThread ? flag : v[u + 1]);
        }
      }
      uint64_t flag = sendFlag(0);
      uint64_t* ptr = sendPtr(0) + ll128Offset;
      NVCC_PRAGMA_UNROLL_AUTO
      for (int u = 0; u < ELEMS_PER_THREAD; u += 2) {
        store128(ptr + u * WARP_SIZE, v[u], flagThread ? flag : v[u + 1]);
      }
    }
    /********************** End Send ************************/
  }

  static constexpr int WireWordPerSlice = WARP_SIZE * NCCL_LL128_SHMEM_ELEMS_PER_THREAD;
  static constexpr int DataEltPerSlice =
    (WireWordPerSlice - WireWordPerSlice / NCCL_LL128_LINEELEMS) * (sizeof(uint64_t) / sizeof(T));

  template <int RECV, int SEND, int SrcBuf, int DstBuf>
  __device__ __forceinline__ void GenericOp(intptr_t srcIx, intptr_t dstIx, int nelem, bool postOp) {
    constexpr int SRC = SrcBuf != -1 ? 1 : 0;
    constexpr int DST = DstBuf != -1 ? 1 : 0;
    T const* srcPtr = SrcBuf == -1 ? nullptr : userBufs[SrcBuf] + srcIx;
    T* dstPtr = DstBuf == -1 ? nullptr : userBufs[DstBuf] + dstIx;
    int wireOffset = WireWordPerSlice * warp + 2 * wid;
    const int nwarps = nthreads / WARP_SIZE;
    nelem = nelem < 0 ? 0 : nelem;

    if (SEND) {
      const int wireBytes = divUp(nelem, DataEltPerSlice) * WireWordPerSlice * (int)sizeof(uint64_t);
      if (!zcSkipWaitSend) waitSend(wireBytes);
      else if (sendConnHeadPtr && sendConnFifo) sendConnFifo[sendStep[wid] % NCCL_STEPS].size = wireBytes;
    }
    barrier();
    nelem -= DataEltPerSlice * warp;
    srcPtr += DataEltPerSlice * warp;
    dstPtr += DataEltPerSlice * warp;
    while (nelem > 0) {
      const int eltInSlice = min(nelem, DataEltPerSlice);
      uint64_t regs[NCCL_LL128_SHMEM_ELEMS_PER_THREAD];
      if (SRC) loadRegsBegin(regs, srcPtr, eltInSlice);
      recvReduceSendCopy<NCCL_LL128_SHMEM_ELEMS_PER_THREAD, RECV, SEND, SrcBuf, DstBuf>(regs, wireOffset, postOp);
      if (DST) storeRegs(dstPtr, regs, eltInSlice);

      wireOffset += WireWordPerSlice * nwarps;
      srcPtr += DataEltPerSlice * nwarps;
      dstPtr += DataEltPerSlice * nwarps;
      nelem -= DataEltPerSlice * nwarps;
    }

    barrier();
    if (SEND) {
      for (int i = 0; i < MaxSend; i++) sendStep[i] += 1;
      postSend();
    }
    if (RECV) {
      for (int i = 0; i < MaxRecv; i++) recvStep[i] += 1;
      postRecv();
    }
  }

  // ---- zc brz (LL128) v8: ring broadcast packed directly in the LL128 wire slices (doc/32, zc_brz_ll128.h) ----
  // Root: cut the chunk U into slices of Z3_PACK (2240) user bytes, one wire slice (2048 B) each. Single
  // speculative pass: z3SendPackedLoop / z3SendPackedSliceLoop pack each slice straight from src into the wire
  // (L/C/Bm in the non-flag lanes, escape patches in the 4 flag lanes' lo words as a 32-u32 pool, and the packed
  // flag flag | Z3_MODEBIT inline in the flag lanes' 128-bit stores, so each slice publishes itself -> slice-level
  // pipelining like stock LL128) and copy the same bytes to dst. If any warp hits a slice with > Z3_NP (31)
  // escapes its loop returns false; the barrier aggregates the per-warp failure flags and the chunk falls back to
  // the raw stock LL128 GenericOp path (which reuses the waitSend slot, corrects the fifo size and rewrites every
  // slice with the plain flag, bit 63 clear). After a failed try the packer is skipped for 1, 2, 4 .. 64 chunks.
  // Receiver / middle ranks poll each wire slice: all 16 flag hi words == rflag | Z3_MODEBIT -> packed, forward
  // the slices as they are (flag inline in store128) and unpack (z3UnpackFull / z3UnpackSlice apply the pool
  // patches); any flag hi == rflag (bit 63 clear; v13: detected per slice in the poll) -> raw/abort and
  // the whole chunk runs the raw GenericOp (re-writing dst and the forward buffer). An abort at one hop thus
  // propagates hop by hop. The per-slice loops live in the noinline helpers (zc_brz_ll128.h) so the hot loop
  // keeps its 8 wire u64 in registers.
  template <int RECV, int SEND, int DST>
  __device__ __forceinline__ void zcChunk(intptr_t srcIx, intptr_t dstIx, int nelem) {
    static_assert(sizeof(T) == 1, "zc brz LL128 is for byte transfers");
    static_assert(WireWordPerSlice == Z3_WIRE, "zc brz LL128 wire stride");
    const int U = nelem < 0 ? 0 : nelem;
    constexpr int SB = RECV ? -1 : Input;
    constexpr int DB = DST ? Output : -1;
    if (zcRawOnly) {
      GenericOp<RECV, SEND, SB, DB>(srcIx, dstIx, nelem, false);
      return;
    }
    char* src = RECV ? nullptr : (char*)userBufs[Input] + srcIx;
    char* dst = DST ? (char*)userBufs[Output] + dstIx : nullptr;
    const int nwarps = nthreads / WARP_SIZE;
    const uint32_t shaW = cvta_to_shared((char*)ncclScratchForWarp(warpInBlock));
    const int dbgCi = zcDbg ? zcDbgChunk++ : 0;
    const bool dbgOn = zcDbg && tid == 0 && (dbgCi < 6 || (dbgCi & 63) == 0);
    const int rk = zcDbg ? (int)ncclShmem.comm.rank : 0;
    const long long td0 = dbgOn ? clock64() : 0;

    if (!RECV) {
      const bool al = (((uintptr_t)src | (uintptr_t)dst) & 15) == 0;
      if (!(U >= Z3_MINBYTES && al && zcBrzSkip == 0)) {
        if (zcBrzSkip > 0) zcBrzSkip--;
        GenericOp<RECV, SEND, SB, DB>(srcIx, dstIx, nelem, false);
        if (dbgOn && atomicAdd(&z3DbgPrintN, 1u) < 1500u)
          printf("[ZC_DBG3 root-raw] rank %d blk %d/%d bdim %d nw %d U %d al %d skip %d pen %d ci %d cyc %lld\n", rk,
                 (int)blockIdx.x, (int)gridDim.x, (int)blockDim.x, nwarps, U, (int)al, zcBrzSkip, zcBrzPen, dbgCi,
                 clock64() - td0);
        return;
      }
      const int S = divUp(U, Z3_PACK);
      const int Sfull = al ? U / Z3_PACK : 0;
      if (SEND) waitSend(S * WireWordPerSlice * (int)sizeof(uint64_t));
      barrier();
      const long long td1 = dbgOn ? clock64() : 0;
      uint64_t* wire = sendPtr(0);
      const uint64_t flag = sendFlag(0);
      uint32_t bad = 0u;
      if (Sfull > 0) bad |= z3SendPackedLoop<DST>(wire, src, dst, Sfull, nwarps, shaW, flag) ? 0u : 1u;
      if (Sfull < S) bad |= z3SendPackedSliceLoop<DST>(wire, src, dst, Sfull, S, nwarps, U, al, shaW, flag) ? 0u : 1u;
      if (wid == 0) z3StS32(shaW, bad);
      const long long td2 = dbgOn ? clock64() : 0;
      barrier();
      const uint32_t sha0 = cvta_to_shared((char*)ncclScratchForWarp(warpInBlock - warp));
      uint32_t any = 0;
      for (int w = 0; w < nwarps; w++) any |= z3LdS32(sha0 + w * (int)ncclShmemScratchWarpSize());
      const long long td3 = dbgOn ? clock64() : 0;
      if (any != 0) {
        zcBrzPen = zcBrzPen == 0 ? 1 : (zcBrzPen < 64 ? 2 * zcBrzPen : 64);
        zcBrzSkip = zcBrzPen;
        zcSkipWaitSend = 1;
        GenericOp<RECV, SEND, SB, DB>(srcIx, dstIx, nelem, false);
        zcSkipWaitSend = 0;
        if (dbgOn && atomicAdd(&z3DbgPrintN, 1u) < 1500u)
          printf("[ZC_DBG3 root-fail] rank %d blk %d/%d bdim %d nw %d U %d S %d Sfull %d wait %lld pack %lld bar %lld "
                 "ci %d\n",
                 rk, (int)blockIdx.x, (int)gridDim.x, (int)blockDim.x, nwarps, U, S, Sfull, td1 - td0, td2 - td1,
                 td3 - td2, dbgCi);
        return;
      }
      zcBrzPen = 0;
      if (SEND) {
        for (int i = 0; i < MaxSend; i++) sendStep[i] += 1;
        postSend();
      }
      if (dbgOn && atomicAdd(&z3DbgPrintN, 1u) < 1500u)
        printf("[ZC_DBG3 root] rank %d blk %d/%d bdim %d nw %d U %d S %d Sfull %d wait %lld pack %lld bar %lld ci %d\n",
               rk, (int)blockIdx.x, (int)gridDim.x, (int)blockDim.x, nwarps, U, S, Sfull, td1 - td0, td2 - td1,
               td3 - td2, dbgCi);
    } else {
      const bool al = (((uintptr_t)dst) & 15) == 0;
      uint64_t* rp0 = recvPtr(0);
      const uint64_t rflag = recvFlag(0);
      // v13: no slice-0 mode probe and no barrier up front. Every slice is polled by exactly one warp in the
      // per-slice loops (z3RecvFullLoop / z3RecvSliceLoop) and a raw slice (flag hi == rflag, bit 63 clear)
      // makes that warp return false; the barrier after the loop aggregates it and the chunk runs GenericOp
      // exactly like the abort path. A raw chunk has every slice raw, so all warps bail on their first slice.
      const long long td1 = dbgOn ? clock64() : 0;
      const int S = divUp(U, Z3_PACK);
      const int Sfull = al ? U / Z3_PACK : 0;
      if (SEND) {
        waitSend(S * WireWordPerSlice * (int)sizeof(uint64_t));
        barrier();
      } else {
        // start-of-chunk sync (as stock GenericOp's barrier): keeps the next chunk's ab-slot write after
        // every warp has read this chunk's aggregate.
        barrier();
      }
      const long long td2 = dbgOn ? clock64() : 0;
      uint64_t* sp0 = SEND ? sendPtr(0) : nullptr;
      const uint64_t sflag = SEND ? (sendFlag(0) | Z3_MODEBIT) : 0ull;
      bool ab = false;
      if (Sfull > 0) ab |= !z3RecvFullLoop<SEND, DST>(rp0, dst, Sfull, nwarps, rflag, sp0, sflag, shaW);
      if (Sfull < S) ab |= !z3RecvSliceLoop<SEND, DST>(rp0, dst, Sfull, S, nwarps, U, al, rflag, sp0, sflag, shaW);
      if (wid == 0) z3StS32(shaW, ab ? 1u : 0u);
      const long long td3 = dbgOn ? clock64() : 0;
      barrier();
      const uint32_t sha0 = cvta_to_shared((char*)ncclScratchForWarp(warpInBlock - warp));
      uint32_t any = 0;
      for (int w = 0; w < nwarps; w++) any |= z3LdS32(sha0 + w * (int)ncclShmemScratchWarpSize());
      if (any != 0) {
        if (SEND) zcSkipWaitSend = 1;
        GenericOp<RECV, SEND, SB, DB>(srcIx, dstIx, nelem, false);
        zcSkipWaitSend = 0;
        if (dbgOn && atomicAdd(&z3DbgPrintN, 1u) < 1500u)
          printf("[ZC_DBG3 recv-abort] rank %d blk %d/%d bdim %d nw %d SEND %d DST %d U %d S %d Sfull %d wait %lld "
                 "loop %lld bar %lld ci %d\n",
                 rk, (int)blockIdx.x, (int)gridDim.x, (int)blockDim.x, nwarps, SEND, DST, U, S, Sfull, td2 - td1,
                 td3 - td2, clock64() - td0, dbgCi);
        return;
      }
      const long long td4 = dbgOn ? clock64() : 0;
      if (SEND) {
        for (int i = 0; i < MaxSend; i++) sendStep[i] += 1;
        postSend();
      }
      for (int i = 0; i < MaxRecv; i++) recvStep[i] += 1;
      postRecv();
      if (dbgOn && atomicAdd(&z3DbgPrintN, 1u) < 1500u)
        printf("[ZC_DBG3 recv] rank %d blk %d/%d bdim %d nw %d SEND %d DST %d U %d S %d Sfull %d wait %lld "
               "loop %lld bar %lld ci %d\n",
               rk, (int)blockIdx.x, (int)gridDim.x, (int)blockDim.x, nwarps, SEND, DST, U, S, Sfull, td2 - td1,
               td3 - td2, td4 - td3, dbgCi);
    }
  }

  __device__ __forceinline__ void loadRecvConn(struct ncclConnInfo* conn, int i) {
    recvBuff[i] = (uint64_t*)conn->buffs[NCCL_PROTO_LL128];
    recvStep[i] = conn->step;
    if (wid == i) recvConn = conn;
  }
  __device__ __forceinline__ void loadRecvSync() {
    if (tid >= nthreads - WARP_SIZE && wid < fan.nrecv()) {
      recvConnHeadPtr = recvConn->head;
      recvConnHead = recvConn->step;
    }
  }

  __device__ __forceinline__ void loadSendConn(struct ncclConnInfo* conn, int i) {
    sendBuff[i] = (uint64_t*)conn->buffs[NCCL_PROTO_LL128];
    sendStep[i] = conn->step;
    if (wid == i) sendConn = conn;
  }
  __device__ __forceinline__ void loadSendSync() {
    if (tid < fan.nsend()) {
      sendConnHeadPtr = sendConn->head;
      sendConnHeadCache = *sendConnHeadPtr;
      sendConnHead = sendConn->step;
      sendConnFifo = sendConn->connFifo;
    }
    if (tid >= nthreads - WARP_SIZE && wid < fan.nsend()) {
      if (sendConn->connFifo) {
        sendConnTailPtr = sendConn->tail;
        sendConnTail = sendConn->step;
      }
    }
  }

public:
  __device__ Primitives(const int tid, const int nthreads, int const* recvPeers, int const* sendPeers,
                        void const* inputBuf, void* outputBuf, uint64_t redOpArg, uint8_t group = 0,
                        uint8_t connIndexRecv = 0, uint8_t connIndexSend = 0, struct ncclDevWorkColl* e = nullptr,
                        bool ipcReg = false, bool netReg = false, int stepSize_ = 0)
    : redOp(redOpArg), tid(tid), nthreads(nthreads), wid(tid % WARP_SIZE), warp(tid / WARP_SIZE),
      warpInBlock(threadIdx.x / WARP_SIZE), flagThread((tid % 8) == 7), group(group),
      stepSize(ncclShmem.comm.buffSizes[NCCL_PROTO_LL128] / NCCL_STEPS / sizeof(uint64_t)),
      zcRawOnly(e != nullptr && e->zcBrz == 4), zcSkipWaitSend(0), zcDbg(e != nullptr && e->zcBrz == 6), zcDbgChunk(0) {
    auto* channel = &ncclShmem.channel;
    int nrecv = 0, nsend = 0;
    while (nrecv < MaxRecv && recvPeers[nrecv] >= 0) {
      loadRecvConn(&channel->peers[recvPeers[nrecv]]->recv[connIndexRecv], nrecv);
      nrecv++;
    }
    while (nsend < MaxSend && sendPeers[nsend] >= 0) {
      loadSendConn(&channel->peers[sendPeers[nsend]]->send[connIndexSend], nsend);
      nsend++;
    }
    this->fan = Fan(nrecv, nsend);
    // Coverity reports recvConn and sendConn being possibly NULL at this point but that won't actually
    // happen given the two "while" loops just above.
    // coverity[var_deref_model:FALSE]
    loadRecvSync();
    // coverity[var_deref_model:FALSE]
    loadSendSync();
    setDataPtrs(inputBuf, outputBuf);
  }

  __device__ ~Primitives() {
    // Save steps for the next operation
    if (tid >= nthreads - WARP_SIZE && wid < fan.nrecv()) recvConn->step = recvConnHead;
    if (tid < fan.nsend()) sendConn->step = sendConnHead;
    // Ensure all steps written back
    barrier();
  }

  __device__ void setDataPtrs(void const* inputBuf, void* outputBuf) {
    userBufs[Input] = (T*)inputBuf;
    userBufs[Output] = (T*)outputBuf;
  }

  __device__ void moveDataPtrs(intptr_t delta) {
    userBufs[Input] += delta;
    userBufs[Output] += delta;
  }

  __device__ void send(intptr_t inpIx, int eltN) {
    return GenericOp<0, 1, Input, -1>(inpIx, -1, eltN, false);
  }
  __device__ void sendFromOutput(intptr_t outIx, int eltN) {
    return GenericOp<0, 1, Output, -1>(outIx, -1, eltN, false);
  }
  __device__ void recv(intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<1, 0, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ void recvReduceSend(intptr_t inpIx, int eltN) {
    return GenericOp<1, 1, Input, -1>(inpIx, -1, eltN, false);
  }
  __device__ void recvReduceCopy(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<1, 0, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ void copySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<0, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  __device__ void recvCopySend(intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<1, 1, -1, Output>(-1, outIx, eltN, postOp);
  }
  __device__ void recvReduceCopySend(intptr_t inpIx, intptr_t outIx, int eltN, bool postOp = false) {
    return GenericOp<1, 1, Input, Output>(inpIx, outIx, eltN, postOp);
  }
  // zc brz (LL128): ring broadcast primitives, see zcChunk
  __device__ __forceinline__ void zcSend(intptr_t inpIx, int eltN) {
    return zcChunk<0, 1, 0>(inpIx, -1, eltN);
  }
  __device__ __forceinline__ void zcCopySend(intptr_t inpIx, intptr_t outIx, int eltN) {
    return zcChunk<0, 1, 1>(inpIx, outIx, eltN);
  }
  __device__ __forceinline__ void zcRecv(intptr_t outIx, int eltN) {
    return zcChunk<1, 0, 1>(-1, outIx, eltN);
  }
  __device__ __forceinline__ void zcRecvCopySend(intptr_t outIx, int eltN) {
    return zcChunk<1, 1, 1>(-1, outIx, eltN);
  }
};
