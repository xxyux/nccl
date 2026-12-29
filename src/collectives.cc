/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "argcheck.h" // Need some checks here since we access comm
#include "collectives.h"
#include "config/collconfig.h"
#include "enqueue.h"
#include "group.h"
#include "zc_bzip.h"
#include "nccl.h"
#include "nvtx_payload_schemas.h"
#include <dlfcn.h>
#include <mutex>
#include <string>

const char* ncclFuncToString(ncclFunc_t fn) {
  switch (fn) {
  case ncclFuncAllGather:
    return "AllGather";
  case ncclFuncAllReduce:
    return "AllReduce";
  case ncclFuncAlltoAll:
    return "AlltoAll";
  case ncclFuncBroadcast:
    return "Broadcast";
  case ncclFuncGather:
    return "Gather";
  case ncclFuncRecv:
    return "Recv";
  case ncclFuncReduce:
    return "Reduce";
  case ncclFuncReduceScatter:
    return "ReduceScatter";
  case ncclFuncScatter:
    return "Scatter";
  case ncclFuncSendRecv:
    return "SendRecv";
  case ncclFuncSend:
    return "Send";
  case ncclFuncPutSignal:
    return "PutSignal";
  case ncclFuncSignal:
    return "Signal";
  case ncclFuncWaitSignal:
    return "WaitSignal";
  default:
    return "Invalid";
  }
}

const char* ncclDevRedOpToString(ncclDevRedOp_t op) {
  switch (op) {
  case ncclDevSum:
    return "Sum";
  case ncclDevProd:
    return "Prod";
  case ncclDevMinMax:
    return "MinMax";
  case ncclDevPreMulSum:
    return "PreMulSum";
  case ncclDevSumPostDiv:
    return "SumPostDiv";
  default:
    return "Unknown";
  }
}

const char* ncclDatatypeToString(ncclDataType_t type) {
  switch (type) {
  case ncclInt8:
    return "ncclInt8";
  case ncclInt32:
    return "ncclInt32";
  case ncclUint32:
    return "ncclUint32";
  case ncclInt64:
    return "ncclInt64";
  case ncclUint64:
    return "ncclUint64";
  case ncclFloat16:
    return "ncclFloat16";
  case ncclFloat32:
    return "ncclFloat32";
  case ncclFloat64:
    return "ncclFloat64";
  case ncclBfloat16:
    return "ncclBfloat16";
  case ncclFloat8e4m3:
    return "ncclFloat8e4m3";
  case ncclFloat8e5m2:
    return "ncclFloat8e5m2";
  default:
    return "Unknown";
  }
}

const char* ncclAlgoToString(int algo) {
  switch (algo) {
  case NCCL_ALGO_TREE:
    return "TREE";
  case NCCL_ALGO_RING:
    return "RING";
  case NCCL_ALGO_COLLNET_DIRECT:
    return "COLLNET_DIRECT";
  case NCCL_ALGO_COLLNET_CHAIN:
    return "COLLNET_CHAIN";
  case NCCL_ALGO_NVLS:
    return "NVLS";
  case NCCL_ALGO_NVLS_TREE:
    return "NVLS_TREE";
  case NCCL_ALGO_PAT:
    return "PAT";
  default:
    return "Unknown";
  }
}

const char* ncclProtoToString(int proto) {
  switch (proto) {
  case NCCL_PROTO_LL:
    return "LL";
  case NCCL_PROTO_LL128:
    return "LL128";
  case NCCL_PROTO_SIMPLE:
    return "SIMPLE";
  default:
    return "Unknown";
  }
}

static inline ncclResult_t ncclAllGatherConfigImpl(const void* sendbuff, void* recvbuff, size_t sendcount,
                                                   ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream,
                                                   const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncAllGather, "AllGather",
                          sendbuff, recvbuff, sendcount, datatype, ncclSum, 0, comm, stream, /* Args */
                          ALLGATHER_CHUNKSTEPS, ALLGATHER_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclAllGather, const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
         ncclComm_t comm, cudaStream_t stream);
ncclResult_t ncclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
                           ncclComm_t comm, cudaStream_t stream) {
  // Just pass the size of one message and not the total bytes sent/received.
  NVTX3_FUNC_WITH_PARAMS(AllGather, NcclNvtxParamsAllGather,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, sendcount * ncclTypeSize(datatype)));
  return ncclAllGatherConfigImpl(sendbuff, recvbuff, sendcount, datatype, comm, stream, nullptr);
}

NCCL_API(ncclResult_t, ncclAllGatherConfig, const void* sendbuff, void* recvbuff, size_t sendcount,
         ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclAllGatherConfig(const void* sendbuff, void* recvbuff, size_t sendcount, ncclDataType_t datatype,
                                 ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  // Just pass the size of one message and not the total bytes sent/received.
  NVTX3_FUNC_WITH_PARAMS(AllGatherConfig, NcclNvtxParamsAllGather,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, sendcount * ncclTypeSize(datatype)));
  return ncclAllGatherConfigImpl(sendbuff, recvbuff, sendcount, datatype, comm, stream, config);
}

static inline ncclResult_t ncclAlltoAllConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                  ncclDataType_t datatype, ncclComm_t comm, cudaStream_t stream,
                                                  const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncAlltoAll, "AlltoAll",
                          sendbuff, recvbuff, count, datatype, ncclSum, 0, comm, stream, /* Args */
                          ALLTOALL_CHUNKSTEPS, ALLTOALL_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclAlltoAll, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclAlltoAll(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclComm* comm,
                          cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(AlltoAll, NcclNvtxParamsAlltoAll,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype)));
  return ncclAlltoAllConfigImpl(sendbuff, recvbuff, count, datatype, comm, stream, nullptr);
}

NCCL_API(ncclResult_t, ncclAlltoAllConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclAlltoAllConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(AlltoAllConfig, NcclNvtxParamsAlltoAll,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype)));
  return ncclAlltoAllConfigImpl(sendbuff, recvbuff, count, datatype, comm, stream, config);
}

static inline ncclResult_t ncclAllReduceConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                   ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                                                   cudaStream_t stream, const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncAllReduce, "AllReduce",
                          sendbuff, recvbuff, count, datatype, op, 0, comm, stream, /* Args */
                          ALLREDUCE_CHUNKSTEPS, ALLREDUCE_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclAllReduce, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclRedOp_t op, ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclAllReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op,
                           ncclComm* comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(AllReduce, NcclNvtxParamsAllReduce,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), op));
  return ncclAllReduceConfigImpl(sendbuff, recvbuff, count, datatype, op, comm, stream, nullptr);
}

NCCL_API(ncclResult_t, ncclAllReduceConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclAllReduceConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                 ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(AllReduceConfig, NcclNvtxParamsAllReduce,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), op));
  return ncclAllReduceConfigImpl(sendbuff, recvbuff, count, datatype, op, comm, stream, config);
}

static inline ncclResult_t ncclBroadcastConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                   ncclDataType_t datatype, int root, ncclComm_t comm,
                                                   cudaStream_t stream, const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncBroadcast, "Broadcast",
                          sendbuff, recvbuff, count, datatype, ncclSum, root, comm, stream, /* Args */
                          BROADCAST_CHUNKSTEPS, BROADCAST_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclBroadcast, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm_t comm, cudaStream_t stream);
// zc bzip (env ZC_BZIP=1): broadcasts of 16-bit elements travel packed. Bit-exact for any data: data that does not
// fit the fixed-size packed form is detected (escape count in the trailer, identical on every rank) and then sent
// by the plain broadcast. Sets *done when recvbuff holds the result. The call blocks until the side kernels of this
// rank are done (source: packing; receiver: the whole broadcast).
static ncclResult_t zcBzipBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                                    int root, ncclComm_t comm, cudaStream_t stream, bool* done) {
  static int mode = -1, waves = 8, verbose = 0;
  static size_t minBytes = 64u << 20;
  *done = false;
  if (mode < 0) {
    const char* e;
    if ((e = getenv("ZC_BZIP_WAVES"))) waves = atoi(e);
    if ((e = getenv("ZC_BZIP_MIN"))) minBytes = strtoull(e, nullptr, 0);
    if ((e = getenv("ZC_BZIP_VERBOSE"))) verbose = atoi(e);
    mode = (e = getenv("ZC_BZIP")) ? atoi(e) : 0;
#if !ZC_EXP
    mode = 0; // production build: the ring kernel has no bzip hooks
#endif
  }
  if (verbose > 0 && comm != nullptr) {
    verbose--;
    fprintf(stderr, "ZCBZ rank %d call: dtype %d size %d count %zu root %d group %d mode %d min %zu\n", comm->rank,
            (int)datatype, ncclTypeSize(datatype), count, root, ncclGroupDepth, mode, minBytes);
  }
  if (mode == 0 || comm == nullptr || ncclTypeSize(datatype) != 2 || count * 2 < minBytes || (count >> 32) != 0 ||
      ncclGroupDepth != 0 || comm->nRanks < 2 || root < 0 || root >= comm->nRanks)
    return ncclSuccess;
  ZcbzState* st = zcbzGet(comm);
  if (st == nullptr || !zcbzTry(st)) {
    if (verbose > 0) fprintf(stderr, "ZCBZ rank %d skip: state %p\n", comm->rank, (void*)st);
    return ncclSuccess;
  }
  const size_t wire = zcbzWireBytes(count);
  uint64_t* prog = nullptr;
  void* buf = zcbzPrepare(st, wire, stream, &prog);
  if (buf == nullptr) {
    WARN("zc bzip: cannot allocate %zu bytes, disabled on this communicator", wire);
    return ncclInternalError; // the other ranks are packing: cannot fall back alone
  }
  const bool isRoot = comm->rank == root;
  // every rank: the side kernels start only after the progress words were reset on the user stream
  if (zcbzRootBegin(st, stream) != 0) return ncclUnhandledCudaError;
  uint64_t layout[4] = {0, 0, 0, 0}; // parts, bytes of the first / middle / last part
  ncclZcBcastProg = prog;
  ncclZcBcastLayout = layout;
  ncclResult_t ret = ncclBroadcastConfigImpl(buf, buf, wire, ncclInt8, root, comm, stream, nullptr);
  ncclZcBcastProg = nullptr;
  ncclZcBcastLayout = nullptr;
  const int nparts = (int)layout[0];
  bool layoutOk = nparts >= 1 && nparts <= ZCBZ_MAXPARTS;
  uint64_t lo[ZCBZ_MAXPARTS], hi[ZCBZ_MAXPARTS];
  if (layoutOk) {
    uint64_t off = 0;
    for (int p = 0; p < nparts; p++) {
      lo[p] = off;
      off += p == 0 ? layout[1] : (p == nparts - 1 ? layout[3] : layout[2]);
      hi[p] = off;
    }
    layoutOk = off == wire;
  }
  if (verbose > 0) fprintf(stderr, "ZCBZ rank %d enqueued: ret %d nparts %d\n", comm->rank, (int)ret, nparts);
  if (ret != ncclSuccess) return ret;
  if (ret == ncclSuccess && !layoutOk && isRoot && layout[0] != 0 && zcbzRootRelease(st) != 0)
    return ncclUnhandledCudaError; // the kernel hooks are on: do not leave the ring waiting
  if (!layoutOk) {
    // not scheduled as a plain ring broadcast (same on every rank): the bytes sent are garbage, send raw
    WARN("zc bzip: unexpected schedule (%d parts), disabled on this communicator", nparts);
    zcbzDisable(st);
    return ncclSuccess;
  }
  if (verbose > 0)
    fprintf(stderr, "ZCBZ rank %d layout: %d parts, %llu %llu %llu, wire %zu, stream %p\n", comm->rank, nparts,
            (unsigned long long)layout[1], (unsigned long long)layout[2], (unsigned long long)layout[3], wire,
            (void*)stream);
  int rc = isRoot ? zcbzRootPack(st, sendbuff, count, nparts, lo, hi, waves) :
                    zcbzRecvUnpack(st, recvbuff, count, nparts, lo, hi, waves);
  if (verbose > 0) fprintf(stderr, "ZCBZ rank %d side kernels queued: rc %d\n", comm->rank, rc);
  uint32_t escapes = 0;
  if (rc != 0 || zcbzFinish(st, &escapes) != 0) return ncclUnhandledCudaError;
  const bool fit = escapes <= zcbzPatchCap(count);
  if (verbose > 0) fprintf(stderr, "ZCBZ rank %d done: parts %d wire %zu escapes %u cap %u fit %d\n", comm->rank, nparts, wire,
                           escapes, zcbzPatchCap(count), (int)fit);
  zcbzReport(st, fit);
  if (!fit) return ncclSuccess;
  if (isRoot && recvbuff != sendbuff)
    CUDACHECK(cudaMemcpyAsync(recvbuff, sendbuff, count * 2, cudaMemcpyDeviceToDevice, stream));
  *done = true;
  return ncclSuccess;
}

// Canopy Broadcast (libzccanopy.so, bench/tree/zccanopy.cu): NCCL_ZC_BCAST (read at every call) 0 / unset off, 1 for
// 16-bit broadcasts of at least NCCL_ZC_BCAST_MIN bytes (256 MiB), 2 for any size (>= 512 bytes), outside of a group
// and of a graph capture. The receivers decode the XOR of new and old in place; the library falls back to shipping
// the data as it is whenever the ranks do not hold the same old (agreed on the device). Measured faster than the ring
// and ZipCast at every node count tried (B 1-8, GB 1-8 nodes, doc 28), so the node count does not gate it.
// NCCL_ZC_CANOPY_LIB: the library (default libzccanopy.so next to libnccl, then the loader's search path).
typedef int (*zcCanopyBcastFn)(const void*, void*, size_t, int, ncclComm_t, cudaStream_t, const int*);
void* ncclZcCanopyLib = nullptr;
static zcCanopyBcastFn zcCanopyLoad() {
  static std::once_flag once;
  static zcCanopyBcastFn fn = nullptr;
  std::call_once(once, [] {
    std::string path;
    const char* e = getenv("NCCL_ZC_CANOPY_LIB");
    if (e && *e) {
      path = e;
    } else {
      Dl_info di;
      if (dladdr((void*)&zcCanopyLoad, &di) && di.dli_fname) {
        path = di.dli_fname;
        const size_t k = path.rfind('/');
        path = (k == std::string::npos ? std::string(".") : path.substr(0, k)) + "/libzccanopy.so";
      }
    }
    void* h = path.empty() ? nullptr : dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h && !(e && *e)) h = dlopen("libzccanopy.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      WARN("NCCL_ZC_BCAST: cannot load %s: %s", path.empty() ? "libzccanopy.so" : path.c_str(), dlerror());
      return;
    }
    fn = (zcCanopyBcastFn)dlsym(h, "zcCanopyBroadcast");
    if (!fn) WARN("NCCL_ZC_BCAST: no zcCanopyBroadcast in %s", path.c_str());
    ncclZcCanopyLib = h;
    INFO(NCCL_INIT, "NCCL_ZC_BCAST: loaded %s", path.c_str());
  });
  return fn;
}

ncclResult_t ncclBroadcast(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                           ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Broadcast, NcclNvtxParamsBroadcast,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  {
    const char* zb = getenv("NCCL_ZC_BCAST");
    const int zm = zb && *zb ? atoi(zb) : 0;
    // Compass: Canopy from NCCL_ZC_BCAST_MIN bytes on; by default 512 MiB within one node (<= 8 ranks: below that
    // ZipCast's ring is as fast, GB1 crossover ~500 MiB) and 32 MiB across nodes (Canopy 1.1 ms vs ZipCast 21 at 64 MiB, GB4)
    static const char* zMinEnv = getenv("NCCL_ZC_BCAST_MIN");
    const size_t zMin = zMinEnv && *zMinEnv ? strtoull(zMinEnv, nullptr, 0)
                        : comm != nullptr && comm->nRanks > 8 ? (size_t(32) << 20) : (size_t(512) << 20);
    if (zm && comm != nullptr && ncclTypeSize(datatype) == 2 && count * 2 >= (zm == 2 ? 512 : zMin) &&
        ncclGroupDepth == 0 && comm->nRanks > 1) {
      zcCanopyBcastFn fn = zcCanopyLoad();
      if (fn) {
        const int info[4] = {comm->MNNVL, comm->nNodes, comm->localRanks, 0};
        const int r = fn(sendbuff, recvbuff, count, root, comm, stream, info);
        if (r == 0) return ncclSuccess;
        if (r < 0) {
          WARN("NCCL_ZC_BCAST: the Canopy broadcast failed");
          return ncclInternalError;
        }
      }
    }
  }
  bool zcDone = false;
  NCCLCHECK(zcBzipBroadcast(sendbuff, recvbuff, count, datatype, root, comm, stream, &zcDone));
  if (zcDone) return ncclSuccess;
  // zc brz: 16-bit elements are packed slice by slice inside the ring kernel (same ZC_BRZ on every rank)
  //   ZC_BRZ=1 (default): Simple packed brz (zc_brz.h). Forced RING+SIMPLE (no LL128 / NVLS) and only across
  //     nodes, where the network link is the bottleneck; a single-node group stays on the plain path.
  //   ZC_BRZ=4/5/6: LL128 packed brz (zc_brz_ll128.h: 4 = raw-only, 5 = packed, 6 = debug). Only valid on the
  //     LL128 ring broadcast: enqueue.cc never forces Simple for these, so the planner's protocol is kept
  //     (run NCCL_PROTO=LL128); if the planner picked anything else ncclTasksRegAndEnqueue drops zcBrz.
  //   ZC_BRZ unset (default): auto - LL128 packed (5) for a cross-node 16-bit broadcast, off otherwise.
  static const char* zcBrzEnv = getenv("ZC_BRZ");
  static const int zcBrz = zcBrzEnv ? atoi(zcBrzEnv) : -1;
  static const size_t zcBrzMin = getenv("ZC_BRZ_MIN") ? strtoull(getenv("ZC_BRZ_MIN"), nullptr, 0) : (size_t(1) << 20);
  // "cross-host": under MNNVL (GB multi-node) the clique merges hosts into one topology node so comm->nNodes == 1;
  // detect hosts via contiguousRanksPerHost (ranks per host, INT_MAX if non-uniform; == nRanks on a single host).
  const bool zcCrossHost = comm->nNodes > 1 || comm->contiguousRanksPerHost != comm->nRanks;
  int zcMode;
  if (zcBrz < 0) zcMode = zcCrossHost ? 5 : 0;
  else zcMode = (zcBrz == 4 || zcBrz == 5 || zcBrz == 6) ? zcBrz : (zcBrz != 0 ? 1 : 0);
  const bool zcBrzOk = ncclTypeSize(datatype) == 2 && count * 2 >= zcBrzMin &&
                       (zcMode == 1 ? zcCrossHost : (zcMode == 0 ? false : true));
  ncclZcBcastBrz = zcBrzOk ? zcMode : 0;
  ncclResult_t zcRet = ncclBroadcastConfigImpl(sendbuff, recvbuff, count, datatype, root, comm, stream, nullptr);
  ncclZcBcastBrz = 0;
  return zcRet;
}

NCCL_API(ncclResult_t, ncclBroadcastConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclBroadcastConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                                 ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(BroadcastConfig, NcclNvtxParamsBroadcast,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  return ncclBroadcastConfigImpl(sendbuff, recvbuff, count, datatype, root, comm, stream, config);
}
/* Deprecated original "in place" function, similar to MPI */
NCCL_API(ncclResult_t, ncclBcast, void* buff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclBcast(void* buff, size_t count, ncclDataType_t datatype, int root, ncclComm_t comm,
                       cudaStream_t stream) {
  return ncclBroadcast(buff, buff, count, datatype, root, comm, stream);
}

static inline ncclResult_t ncclGatherConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                ncclDataType_t datatype, int root, ncclComm_t comm, cudaStream_t stream,
                                                const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncGather, "Gather",
                          sendbuff, recvbuff, count, datatype, ncclSum, root, comm, stream, /* Args */
                          GATHER_CHUNKSTEPS, GATHER_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclGather, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclGather(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                        ncclComm* comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Gather, NcclNvtxParamsGather,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  return ncclGatherConfigImpl(sendbuff, recvbuff, count, datatype, root, comm, stream, nullptr);
}

NCCL_API(ncclResult_t, ncclGatherConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclGatherConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                              ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(GatherConfig, NcclNvtxParamsGather,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  return ncclGatherConfigImpl(sendbuff, recvbuff, count, datatype, root, comm, stream, config);
}

static inline ncclResult_t ncclReduceConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                ncclDataType_t datatype, ncclRedOp_t op, int root, ncclComm_t comm,
                                                cudaStream_t stream, const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncReduce, "Reduce",
                          sendbuff, recvbuff, count, datatype, op, root, comm, stream, /* Args */
                          REDUCE_CHUNKSTEPS, REDUCE_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

// The two-level reduce (libzchier.so, bench/hier/dev/zchier.cu): NCCL_ZC_REDUCE (read at every call) 0 / unset off,
// 1 auto (zcHierAuto), 2 whenever it applies; fp32 sums of at least NCCL_ZC_REDUCE_MIN bytes (256 MiB) outside of a
// group. NCCL_ZC_HIER_LIB: the library (default libzchier.so next to libnccl, then the loader's search path).
typedef int (*zcHierReduceFn)(const void*, void*, size_t, int, ncclComm_t, cudaStream_t, const int*);
void* ncclZcHierLib = nullptr;
static bool zcHierAvg = false;  // the library scales the root's sum by 1 / nRanks for ncclAvg (it exports zcHierAvg)
static zcHierReduceFn zcHierLoad() {
  static std::once_flag once;
  static zcHierReduceFn fn = nullptr;
  std::call_once(once, [] {
    std::string path;
    const char* e = getenv("NCCL_ZC_HIER_LIB");
    if (e && *e) {
      path = e;
    } else {
      Dl_info di;
      if (dladdr((void*)&zcHierLoad, &di) && di.dli_fname) {
        path = di.dli_fname;
        const size_t k = path.rfind('/');
        path = (k == std::string::npos ? std::string(".") : path.substr(0, k)) + "/libzchier.so";
      }
    }
    void* h = path.empty() ? nullptr : dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h && !(e && *e)) h = dlopen("libzchier.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      WARN("NCCL_ZC_REDUCE: cannot load %s: %s", path.empty() ? "libzchier.so" : path.c_str(), dlerror());
      return;
    }
    fn = (zcHierReduceFn)dlsym(h, "zcHierReduce");
    if (!fn) WARN("NCCL_ZC_REDUCE: no zcHierReduce in %s", path.c_str());
    zcHierAvg = dlsym(h, "zcHierAvg") != nullptr;
    ncclZcHierLib = h;
    INFO(NCCL_INIT, "NCCL_ZC_REDUCE: loaded %s", path.c_str());
  });
  return fn;
}
// auto: the ring when it carries the zc ring compression (ZC_RDZ) and spans at most NCCL_ZC_REDUCE_RING_TEAMS (2)
// NVLink domains (MNNVL cliques, else nodes): its hops, each a decode + add + encode, grow with the ranks, and only
// within a domain or two does the compression outrun the tree (GB 1 / 4 / 8 nodes: -31% / -16.5% / -11%). Else the
// tree: its depth is log2 of the domains, its root's load does not grow with them (B 4 / 8 nodes -14% / -15%, GB 16
// nodes -4%), and without the compression it beats the stock ring in a single domain too (GB 1 node -9%)
static bool zcHierAuto(ncclComm_t comm, int zcRdz) {
  if (!zcRdz) return true;
  const int teams = comm->MNNVL && comm->clique.size > 0 ? comm->nRanks / comm->clique.size : comm->nNodes;
  const char* e = getenv("NCCL_ZC_REDUCE_RING_TEAMS");
  return teams > (e && *e ? atoi(e) : 2);
}
NCCL_API(ncclResult_t, ncclReduce, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream);
ncclResult_t ncclReduce(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, ncclRedOp_t op,
                        int root, ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Reduce, NcclNvtxParamsReduce,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root, op));
  // zc rdz: fp32 sums are packed slice by slice inside the ring kernel (ZC_RDZ=1 on every rank)
  // (ZC_RDZ_DYNAMIC, for the tests: ZC_RDZ is read again at every call, to compare both paths in one process)
  static const bool zcRdzDyn = getenv("ZC_RDZ_DYNAMIC") != nullptr;
  static const int zcRdz0 = getenv("ZC_RDZ") ? atoi(getenv("ZC_RDZ")) : 2;
  const int zcRdz = zcRdzDyn ? (getenv("ZC_RDZ") ? atoi(getenv("ZC_RDZ")) : 2) : zcRdz0;
  {
    const char* zr = getenv("NCCL_ZC_REDUCE");
    const int zm = zr && *zr ? atoi(zr) : 0;
    static const size_t zMin = getenv("NCCL_ZC_REDUCE_MIN") ? strtoull(getenv("NCCL_ZC_REDUCE_MIN"), nullptr, 0) : (size_t(256) << 20);
    // the ring compression packs sums only: an ncclAvg ring is the stock ring, which the tree beats in any setup
    if (zm && comm != nullptr && datatype == ncclFloat32 && (op == ncclSum || op == ncclAvg) && count * 4 >= zMin &&
        ncclGroupDepth == 0 && comm->nRanks > 1 && (zm == 2 || zcHierAuto(comm, op == ncclSum ? zcRdz : 0))) {
      zcHierReduceFn fn = zcHierLoad();
      if (fn && (op == ncclSum || zcHierAvg)) {
        const int info[4] = {comm->MNNVL, comm->nNodes, comm->localRanks, op == ncclAvg};
        const int r = fn(sendbuff, recvbuff, count, root, comm, stream, info);
        if (r == 0) return ncclSuccess;
        if (r < 0) {
          WARN("NCCL_ZC_REDUCE: the two-level reduce failed");
          return ncclInternalError;
        }
      }
    }
  }
  static const size_t zcRdzMin = getenv("ZC_RDZ_MIN") ? strtoull(getenv("ZC_RDZ_MIN"), nullptr, 0) : (size_t(1) << 20);
  // ZC_RDZ=1: zc_rdz.h (2), ZC_RDZ=2: the second format, zc_rdz2.h (3)
  ncclZcBcastBrz = (zcRdz != 0 && comm->nNodes > 1 && datatype == ncclFloat32 && (op == ncclSum || op == ncclAvg) && count * 4 >= zcRdzMin) ? (zcRdz == 2 ? 3 : 2) : 0;
  ncclResult_t zcRet = ncclReduceConfigImpl(sendbuff, recvbuff, count, datatype, op, root, comm, stream, nullptr);
  ncclZcBcastBrz = 0;
  return zcRet;
}

NCCL_API(ncclResult_t, ncclReduceConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclReduceConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
                              ncclRedOp_t op, int root, ncclComm_t comm, cudaStream_t stream,
                              const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(ReduceConfig, NcclNvtxParamsReduce,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root, op));
  return ncclReduceConfigImpl(sendbuff, recvbuff, count, datatype, op, root, comm, stream, config);
}

static inline ncclResult_t ncclReduceScatterConfigImpl(const void* sendbuff, void* recvbuff, size_t recvcount,
                                                       ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm,
                                                       cudaStream_t stream, const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncReduceScatter, "ReduceScatter",
                          sendbuff, recvbuff, recvcount, datatype, op, 0, comm, stream, /* Args */
                          REDUCESCATTER_CHUNKSTEPS, REDUCESCATTER_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclReduceScatter, const void* sendbuff, void* recvbuff, size_t recvcount,
         ncclDataType_t datatype, ncclRedOp_t op, ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclReduceScatter(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                               ncclRedOp_t op, ncclComm* comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(ReduceScatter, NcclNvtxParamsReduceScatter,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, recvcount * ncclTypeSize(datatype), op));
  // zc rdz for reduce-scatter: same packed ring as ncclReduce (ZC_RDZ=1 -> 2, =2 -> 3), the ring carries
  // nRanks * recvcount fp32 elements. Only the explicit API sets it; the Config variant runs an explicit plan.
  static const bool zcRdzDyn = getenv("ZC_RDZ_DYNAMIC") != nullptr;
  static const int zcRdz0 = getenv("ZC_RDZ") ? atoi(getenv("ZC_RDZ")) : 2;
  const int zcRdz = zcRdzDyn ? (getenv("ZC_RDZ") ? atoi(getenv("ZC_RDZ")) : 2) : zcRdz0;
  static const size_t zcRdzMin = getenv("ZC_RDZ_MIN") ? strtoull(getenv("ZC_RDZ_MIN"), nullptr, 0) : (size_t(1) << 20);
  ncclZcBcastBrz = (zcRdz != 0 && comm->nNodes > 1 && datatype == ncclFloat32 && (op == ncclSum || op == ncclAvg) &&
                    recvcount * comm->nRanks * 4 >= zcRdzMin) ? (zcRdz == 2 ? 3 : 2) : 0;
  ncclResult_t zcRet = ncclReduceScatterConfigImpl(sendbuff, recvbuff, recvcount, datatype, op, comm, stream, nullptr);
  ncclZcBcastBrz = 0;
  return zcRet;
}

NCCL_API(ncclResult_t, ncclReduceScatterConfig, const void* sendbuff, void* recvbuff, size_t recvcount,
         ncclDataType_t datatype, ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclReduceScatterConfig(const void* sendbuff, void* recvbuff, size_t recvcount, ncclDataType_t datatype,
                                     ncclRedOp_t op, ncclComm_t comm, cudaStream_t stream,
                                     const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(ReduceScatterConfig, NcclNvtxParamsReduceScatter,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, recvcount * ncclTypeSize(datatype), op));
  return ncclReduceScatterConfigImpl(sendbuff, recvbuff, recvcount, datatype, op, comm, stream, config);
}

static inline ncclResult_t ncclScatterConfigImpl(const void* sendbuff, void* recvbuff, size_t count,
                                                 ncclDataType_t datatype, int root, ncclComm_t comm,
                                                 cudaStream_t stream, const ncclCollConfig_t* config) {
  // clang-format off
  struct ncclInfo info = {ncclFuncScatter, "Scatter",
                          sendbuff, recvbuff, count, datatype, ncclSum, root, comm, stream, /* Args */
                          SCATTER_CHUNKSTEPS, SCATTER_SLICESTEPS};
  // clang-format on
  NCCLCHECK(ncclParseCollConfig(config, &info.collConfig));
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclScatter, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm* comm, cudaStream_t stream);
ncclResult_t ncclScatter(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                         ncclComm* comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Scatter, NcclNvtxParamsScatter,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  return ncclScatterConfigImpl(sendbuff, recvbuff, count, datatype, root, comm, stream, nullptr);
}

NCCL_API(ncclResult_t, ncclScatterConfig, const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype,
         int root, ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config);
ncclResult_t ncclScatterConfig(const void* sendbuff, void* recvbuff, size_t count, ncclDataType_t datatype, int root,
                               ncclComm_t comm, cudaStream_t stream, const ncclCollConfig_t* config) {
  NVTX3_FUNC_WITH_PARAMS(ScatterConfig, NcclNvtxParamsScatter,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), root));
  return ncclScatterConfigImpl(sendbuff, recvbuff, count, datatype, root, comm, stream, config);
}

NCCL_API(ncclResult_t, ncclSend, const void* sendbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclSend(const void* sendbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
                      cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Send, NcclNvtxParamsSendRecv,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), peer));

  struct ncclInfo info = {ncclFuncSend,
                          "Send",
                          NULL,
                          (void*)sendbuff,
                          count,
                          datatype,
                          ncclSum,
                          peer,
                          comm,
                          stream, /* Args */
                          1,
                          1};
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclRecv, void* recvbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclRecv(void* recvbuff, size_t count, ncclDataType_t datatype, int peer, ncclComm_t comm,
                      cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Recv, NcclNvtxParamsSendRecv,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), peer));

  struct ncclInfo info = {ncclFuncRecv,
                          "Recv",
                          NULL,
                          recvbuff,
                          count,
                          datatype,
                          ncclSum,
                          peer,
                          comm,
                          stream, /* Args */
                          1,
                          1};
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclPutSignal, const void* localbuff, size_t count, ncclDataType_t datatype, int peer,
         ncclWindow_t peerWin, size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclPutSignal(const void* localbuff, size_t count, ncclDataType_t datatype, int peer, ncclWindow_t peerWin,
                           size_t peerWinOffset, int sigIdx, int ctx, unsigned int flags, ncclComm_t comm,
                           cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(PutSignal, NcclNvtxParamsPut,
                         NVTX3_PAYLOAD(comm ? comm->commHash : 0, count * ncclTypeSize(datatype), peer, ctx));

  struct ncclInfo info = {ncclFuncPutSignal,
                          "PutSignal",
                          localbuff,
                          NULL,
                          count,
                          datatype,
                          ncclSum,
                          peer,
                          comm,
                          stream, /* Args */
                          1,
                          1, /* chunkSteps, sliceSteps */
                          peerWinOffset,
                          peerWin,
                          sigIdx,
                          ctx,
                          flags, /* peerWinOffset, peerWin, sigIdx, ctx, flags */
                          0,
                          NULL}; /* nDesc, signalDescs */
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclSignal, int peer, int sigIdx, int ctx, unsigned int flags, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclSignal(int peer, int sigIdx, int ctx, unsigned int flags, ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(Signal, NcclNvtxParamsSignal, NVTX3_PAYLOAD(comm ? comm->commHash : 0, peer, ctx));

  struct ncclInfo info = {ncclFuncSignal,
                          "Signal",
                          NULL,
                          NULL,
                          0,
                          ncclInt8,
                          ncclSum,
                          peer,
                          comm,
                          stream, /* Args */
                          1,
                          1, /* chunkSteps, sliceSteps */
                          0,
                          NULL,
                          sigIdx,
                          ctx,
                          flags, /* peerWinOffset, peerWin, sigIdx, ctx, flags */
                          0,
                          NULL}; /* nDesc, signalDescs */
  return ncclEnqueueCheck(&info);
}

NCCL_API(ncclResult_t, ncclWaitSignal, int nDesc, ncclWaitSignalDesc_t* signalDescs, ncclComm_t comm,
         cudaStream_t stream);
ncclResult_t ncclWaitSignal(int nDesc, ncclWaitSignalDesc_t* signalDescs, ncclComm_t comm, cudaStream_t stream) {
  NVTX3_FUNC_WITH_PARAMS(WaitSignal, NcclNvtxParamsWaitSignal, NVTX3_PAYLOAD(comm ? comm->commHash : 0, nDesc, 0));

  struct ncclInfo info = {ncclFuncWaitSignal,
                          "WaitSignal",
                          NULL,
                          NULL,
                          0,
                          ncclInt32,
                          ncclSum,
                          0,
                          comm,
                          stream, /* Args */
                          1,
                          1, /* chunkSteps, sliceSteps */
                          0,
                          NULL,
                          0,
                          0,
                          0, /* peerWinOffset, peerWin, sigIdx, ctx, flags */
                          nDesc,
                          signalDescs}; /* nDesc, signalDescs */
  return ncclEnqueueCheck(&info);
}
