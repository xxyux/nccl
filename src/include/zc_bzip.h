// zc bzip: lossless packing of 16-bit broadcasts, done by side kernels that run next to the ring kernel.
// The ring moves the packed bytes as plain bytes (fewer bytes = less ring work); the source packs ahead of the ring
// and the receivers unpack behind it. See device/zc_bzip.cu for the format.
#ifndef NCCL_ZC_BZIP_H_
#define NCCL_ZC_BZIP_H_

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#define ZCBZ_MAXPARTS 64

struct ZcbzState;

// Per-communicator state (created on first use). Never fails softly: returns nullptr on allocation errors.
ZcbzState* zcbzGet(void* key);
// false while backing off after data that did not fit (identical on all ranks: they all see the same outcomes).
bool zcbzTry(ZcbzState* st);
void zcbzReport(ZcbzState* st, bool fit);
void zcbzDisable(ZcbzState* st);

size_t zcbzWireBytes(size_t n);  // n = number of 16-bit elements
uint32_t zcbzPatchCap(size_t n);

// Temp buffer of `wire` bytes; resets the progress words on the user stream. *prog: one u64 per ring part.
void* zcbzPrepare(ZcbzState* st, size_t wire, cudaStream_t user, uint64_t** prog);
// Source, before the ring is enqueued: the packer may start once the work already queued on `user` is done.
int zcbzRootBegin(ZcbzState* st, cudaStream_t user);
// Source, after the ring is enqueued. lo/hi: wire byte range of each ring part.
int zcbzRootPack(ZcbzState* st, const void* x, size_t n, int nparts, const uint64_t* lo, const uint64_t* hi, int waves);
// Receiver, after the ring is enqueued.
int zcbzRecvUnpack(ZcbzState* st, void* out, size_t n, int nparts, const uint64_t* lo, const uint64_t* hi, int waves);
// Blocks until the side kernels are done; *count = number of escapes (> zcbzPatchCap(n): the data did not fit and
// the output is NOT valid, the caller must broadcast the buffer raw).
// Source only: let the ring kernel send whatever is in the buffer (used when the packing is abandoned).
int zcbzRootRelease(ZcbzState* st);
int zcbzFinish(ZcbzState* st, uint32_t* count);

#endif
