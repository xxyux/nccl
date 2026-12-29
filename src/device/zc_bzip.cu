// zc bzip: fixed-rate lossless packer for 16-bit data (made for bf16: [sign 1 | exponent 8 | mantissa 7]).
//
// Bits 7..14 of every element are replaced by a 4-bit code through a table of the 15 most frequent values (sampled
// from the data, travels in the header). Code 15 is the escape: the element's 16 bits go to a patch list.
// 8 elements (16 bytes) -> 8 bytes + 8 x 4 bit = 12 bytes. Any 16-bit data is handled without loss: data that does
// not fit the patch area is reported through the trailer and the caller sends it raw.
//
// Wire layout, n elements, G = n / 8 groups, P = patch capacity:
//   [0, 64)            header: u8 lut[16] | u16 tail[8] (the n % 8 last elements) | u64 n | u32 magic
//   [64, 64 + 12G)     packed groups, 3 x u32 each: low bytes of elements 0..3, of 4..7, codes
//   [.., + 4P)         patch element index (u32)
//   [.., + 2P)         patch value (u16)
//   last 16 bytes      trailer: u32 escape count | u32 magic
// Group g lives at a fixed position, so any part of the buffer can be packed / unpacked independently: the source
// packs in "waves" ahead of the ring kernel (which waits on per-part progress words), the receivers unpack in waves
// behind it (a one-thread gate kernel waits for the ring's progress words before each wave).
#include "zc_bzip.h"
#include <mutex>
#include <stdio.h>
#include <string.h>
#include <unordered_map>
#include <stdlib.h>
#include <unistd.h>

#define ZB_HDR 64
#define ZB_MAGIC 0x31627a7au

struct ZbParts {
  uint64_t g0[ZCBZ_MAXPARTS];
  uint64_t len[ZCBZ_MAXPARTS];
};
struct ZbVals {
  uint64_t v[ZCBZ_MAXPARTS];
};

namespace {

__device__ __forceinline__ uint64_t zbMix(uint64_t z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

__global__ void zbHist(const uint8_t* x, uint64_t n, uint64_t cnt, uint32_t* hist) {
  uint64_t j = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= cnt) return;
  uint64_t i = cnt == n ? j : zbMix(j) % n;
  uint32_t e = (uint32_t)x[2 * i] | ((uint32_t)x[2 * i + 1] << 8);
  atomicAdd(&hist[(e >> 7) & 0xff], 1u);
}

// One thread: table of the 15 most frequent values, header, encoder table, reset of the escape counter.
__global__ void zbLut(uint32_t* hist, uint8_t* hdr, uint8_t* inv, const uint8_t* x, uint64_t n, uint32_t* cnt) {
  uint8_t lut[16];
  for (int i = 0; i < 256; i++) inv[i] = 15;
  for (int k = 0; k < 15; k++) {
    int best = -1;
    for (int i = 0; i < 256; i++)
      if (inv[i] == 15 && (best < 0 || hist[i] > hist[best])) best = i;
    lut[k] = (uint8_t)best;
    inv[best] = (uint8_t)k;
  }
  lut[15] = 0;
  for (int i = 0; i < 16; i++) hdr[i] = lut[i];
  uint64_t t = n % 8;
  for (uint64_t i = 0; i < 8; i++) {
    hdr[16 + 2 * i] = i < t ? x[2 * (n - t + i)] : 0;
    hdr[17 + 2 * i] = i < t ? x[2 * (n - t + i) + 1] : 0;
  }
  *(uint64_t*)(hdr + 32) = n;
  *(uint32_t*)(hdr + 40) = ZB_MAGIC;
  for (int i = 44; i < ZB_HDR; i++) hdr[i] = 0;
  *cnt = 0;
  for (int i = 0; i < 256; i++) hist[i] = 0;
}

// Block size 256. Block b works on part b / bpp, groups g0[part] + (b % bpp) * 256 + tid.
__global__ void zbEnc(const uint8_t* x, ZbParts p, uint32_t bpp, uint32_t* out, uint32_t* cnt, uint32_t* pidx,
                      uint16_t* pval, uint32_t pcap, const uint8_t* inv, int aligned) {
  __shared__ uint8_t sInv[256];
  sInv[threadIdx.x] = inv[threadIdx.x];
  __syncthreads();
  uint32_t part = blockIdx.x / bpp;
  uint64_t loc = (uint64_t)(blockIdx.x % bpp) * 256 + threadIdx.x;
  if (loc >= p.len[part]) return;
  uint64_t g = p.g0[part] + loc;
  uint64_t v[2];
  if (aligned) {
    const uint64_t* xw = (const uint64_t*)x;
    v[0] = xw[2 * g];
    v[1] = xw[2 * g + 1];
  } else {
    v[0] = v[1] = 0;
    for (int k = 0; k < 16; k++) v[k >> 3] |= (uint64_t)x[16 * g + k] << (8 * (k & 7));
  }
  uint32_t rest[2] = {0, 0}, codes = 0;
  for (int k = 0; k < 8; k++) {
    uint32_t e = (uint32_t)(v[k >> 2] >> (16 * (k & 3))) & 0xffff;
    uint32_t c = sInv[(e >> 7) & 0xff];
    if (c == 15) {
      uint32_t slot = atomicAdd(cnt, 1u);
      if (slot < pcap) {
        pidx[slot] = (uint32_t)(8 * g + k);
        pval[slot] = (uint16_t)e;
      }
    }
    rest[k >> 2] |= (((e >> 8) & 0x80) | (e & 0x7f)) << (8 * (k & 3));
    codes |= c << (4 * k);
  }
  out[3 * g] = rest[0];
  out[3 * g + 1] = rest[1];
  out[3 * g + 2] = codes;
}

__global__ void zbDec(const uint32_t* in, ZbParts p, uint32_t bpp, uint8_t* out, const uint8_t* hdr, int aligned) {
  uint32_t part = blockIdx.x / bpp;
  uint64_t loc = (uint64_t)(blockIdx.x % bpp) * 256 + threadIdx.x;
  if (loc >= p.len[part]) return;
  uint64_t g = p.g0[part] + loc;
  uint64_t l[2] = {((const uint64_t*)hdr)[0], ((const uint64_t*)hdr)[1]};
  uint32_t rest[2] = {in[3 * g], in[3 * g + 1]}, codes = in[3 * g + 2];
  uint64_t v[2] = {0, 0};
  for (int k = 0; k < 8; k++) {
    uint32_t r = (rest[k >> 2] >> (8 * (k & 3))) & 0xff;
    uint32_t c = (codes >> (4 * k)) & 0xf;
    uint32_t e = (uint32_t)(l[c >> 3] >> (8 * (c & 7))) & 0xff;
    uint32_t w = ((r & 0x80) << 8) | (e << 7) | (r & 0x7f);
    v[k >> 2] |= (uint64_t)w << (16 * (k & 3));
  }
  if (aligned) {
    uint64_t* ow = (uint64_t*)out;
    ow[2 * g] = v[0];
    ow[2 * g + 1] = v[1];
  } else {
    for (int k = 0; k < 16; k++) out[16 * g + k] = (uint8_t)(v[k >> 3] >> (8 * (k & 7)));
  }
}

// Escaped elements (only when they all fit) and the n % 8 tail elements.
__global__ void zbPatch(uint8_t* out, const uint32_t* trailer, const uint32_t* pidx, const uint16_t* pval,
                        uint32_t pcap, uint64_t n, const uint8_t* hdr) {
  uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t cnt = trailer[0] <= pcap ? trailer[0] : 0;
  if (j < cnt) {
    uint64_t i = pidx[j];
    uint16_t v = pval[j];
    out[2 * i] = (uint8_t)v;
    out[2 * i + 1] = (uint8_t)(v >> 8);
  }
  uint64_t t = n % 8;
  if (j < t) {
    out[2 * (n - t + j)] = hdr[16 + 2 * j];
    out[2 * (n - t + j) + 1] = hdr[17 + 2 * j];
  }
}

__global__ void zbMark(uint64_t* prog, ZbVals v, int nparts) {
  for (int c = 0; c < nparts; c++) prog[c] = v.v[c];
}

__global__ void zbFin(uint32_t* trailer, const uint32_t* cnt) {
  trailer[0] = *cnt;
  trailer[1] = ZB_MAGIC;
  trailer[2] = 0;
  trailer[3] = 0;
}

// One thread: wait until the ring kernel has received need[c] bytes of every part.
__global__ void zbGate(const uint64_t* prog, ZbVals need, int nparts) {
  const volatile uint64_t* p = prog;
  for (;;) {
    bool ok = true;
    for (int c = 0; c < nparts; c++)
      if (p[c] < need.v[c]) ok = false;
    if (ok) break;
  }
}

std::mutex zbMu;
std::unordered_map<void*, ZcbzState*> zbStates;

inline uint64_t zbClampGroup(uint64_t wireOff, uint64_t G, bool up) {
  if (wireOff <= ZB_HDR) return 0;
  uint64_t g = (wireOff - ZB_HDR + (up ? 11 : 0)) / 12;
  return g < G ? g : G;
}

template <typename F>
void zbLaunchParts(const ZbParts& p, int nparts, F&& f) {
  uint64_t mx = 0;
  for (int c = 0; c < nparts; c++) mx = p.len[c] > mx ? p.len[c] : mx;
  if (mx == 0) return;
  uint32_t bpp = (uint32_t)((mx + 255) / 256);
  f(bpp, (unsigned)(bpp * (uint32_t)nparts));
}

} // namespace

struct ZcbzState {
  void* buf = nullptr;
  size_t cap = 0, wire = 0;
  uint8_t* scratch = nullptr; // hist u32[256] @0 | inv u8[256] @1024 | cnt u32 @1280 | prog u64[64] @2048
  cudaStream_t priv = nullptr;
  cudaEvent_t ev0 = nullptr;
  int skip = 0, backoff = 0;
  bool disabled = false;
  uint64_t nFit = 0, nRaw = 0;
};

ZcbzState* zcbzGet(void* key) {
  std::lock_guard<std::mutex> lock(zbMu);
  auto it = zbStates.find(key);
  if (it != zbStates.end()) return it->second;
  ZcbzState* st = new ZcbzState();
  if (cudaMalloc(&st->scratch, 4096) != cudaSuccess ||
      cudaStreamCreateWithFlags(&st->priv, cudaStreamNonBlocking) != cudaSuccess ||
      cudaEventCreateWithFlags(&st->ev0, cudaEventDisableTiming) != cudaSuccess ||
      cudaMemset(st->scratch, 0, 4096) != cudaSuccess) {
    delete st;
    return nullptr;
  }
  {
    // Launch every side kernel once, with nothing to do. The first launch of a kernel loads its code (lazy module
    // loading), and that does not happen while another kernel of the context is running: without this the packer
    // would wait for the ring kernel, which itself waits for the packer.
    ZbParts p;
    ZbVals v;
    memset(&p, 0, sizeof(p));
    memset(&v, 0, sizeof(v));
    uint8_t* sc = st->scratch;
    cudaStream_t s = st->priv;
    zbHist<<<1, 256, 0, s>>>(sc, 0, 0, (uint32_t*)sc);
    zbLut<<<1, 1, 0, s>>>((uint32_t*)sc, sc + 3072, sc + 1024, sc, 0, (uint32_t*)(sc + 1280));
    zbEnc<<<1, 256, 0, s>>>(sc, p, 1, (uint32_t*)sc, (uint32_t*)(sc + 1280), (uint32_t*)sc, (uint16_t*)sc, 0, sc + 1024, 1);
    zbDec<<<1, 256, 0, s>>>((const uint32_t*)sc, p, 1, sc, sc, 1);
    zbPatch<<<1, 256, 0, s>>>(sc, (const uint32_t*)sc, (const uint32_t*)sc, (const uint16_t*)sc, 0, 0, sc);
    zbMark<<<1, 1, 0, s>>>((uint64_t*)(sc + 2048), v, 0);
    zbFin<<<1, 1, 0, s>>>((uint32_t*)(sc + 3072), (const uint32_t*)(sc + 1280));
    zbGate<<<1, 1, 0, s>>>((const uint64_t*)(sc + 2048), v, 0);
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
      delete st;
      return nullptr;
    }
  }
  zbStates[key] = st;
  return st;
}

bool zcbzTry(ZcbzState* st) {
  if (st->disabled) return false;
  if (st->skip > 0) {
    st->skip--;
    return false;
  }
  return true;
}

void zcbzReport(ZcbzState* st, bool fit) {
  if (fit) {
    st->nFit++;
    st->backoff = 0;
  } else {
    st->nRaw++;
    st->backoff = st->backoff ? (st->backoff < 1024 ? st->backoff * 2 : 1024) : 8;
    st->skip = st->backoff;
  }
}

void zcbzDisable(ZcbzState* st) { st->disabled = true; }

uint32_t zcbzPatchCap(size_t n) {
  size_t p = n / 256;
  return (uint32_t)(p < 1024 ? 1024 : p);
}

size_t zcbzWireBytes(size_t n) {
  size_t w = ZB_HDR + (n / 8) * 12 + 6 * (size_t)zcbzPatchCap(n) + 16;
  return (w + 15) & ~(size_t)15;
}

void* zcbzPrepare(ZcbzState* st, size_t wire, cudaStream_t user, uint64_t** prog) {
  if (st->cap < wire) {
    if (st->buf) cudaFree(st->buf);
    st->buf = nullptr;
    st->cap = 0;
    if (cudaMalloc(&st->buf, wire) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    st->cap = wire;
  }
  st->wire = wire;
  *prog = (uint64_t*)(st->scratch + 2048);
  if (cudaMemsetAsync(*prog, 0, ZCBZ_MAXPARTS * sizeof(uint64_t), user) != cudaSuccess) return nullptr;
  return st->buf;
}

int zcbzRootBegin(ZcbzState* st, cudaStream_t user) {
  if (cudaEventRecord(st->ev0, user) != cudaSuccess) return -1;
  if (cudaStreamWaitEvent(st->priv, st->ev0, 0) != cudaSuccess) return -1;
  return 0;
}

int zcbzRootPack(ZcbzState* st, const void* xv, size_t n, int nparts, const uint64_t* lo, const uint64_t* hi,
                 int waves) {
  cudaStream_t s = st->priv;
  const uint8_t* x = (const uint8_t*)xv;
  uint8_t* buf = (uint8_t*)st->buf;
  uint32_t* hist = (uint32_t*)st->scratch;
  uint8_t* inv = st->scratch + 1024;
  uint32_t* cnt = (uint32_t*)(st->scratch + 1280);
  uint64_t* prog = (uint64_t*)(st->scratch + 2048);
  const uint64_t G = n / 8;
  const uint32_t pcap = zcbzPatchCap(n);
  uint32_t* packed = (uint32_t*)(buf + ZB_HDR);
  uint32_t* pidx = (uint32_t*)(buf + ZB_HDR + 12 * G);
  uint16_t* pval = (uint16_t*)((uint8_t*)pidx + 4 * (size_t)pcap);
  const int aligned = ((uintptr_t)x & 7) == 0;
  if (waves < 1) waves = 1;

  uint64_t samples = n < (1u << 20) ? n : (1u << 20);
  zbHist<<<(unsigned)((samples + 255) / 256), 256, 0, s>>>(x, n, samples, hist);
  zbLut<<<1, 1, 0, s>>>(hist, buf, inv, x, n, cnt);

  // part c packs the groups that START in it (the group straddling into part c - 1 comes with part c's first wave)
  uint64_t gf[ZCBZ_MAXPARTS + 1];
  for (int c = 0; c < nparts; c++) gf[c] = c == 0 ? 0 : zbClampGroup(lo[c], G, false);
  gf[nparts] = G;
  for (int c = 0; c < nparts; c++)
    if (gf[c + 1] < gf[c]) gf[c + 1] = gf[c];
  for (int w = 0; w < waves; w++) {
    ZbParts p;
    ZbVals ready;
    memset(&p, 0, sizeof(p));
    memset(&ready, 0, sizeof(ready));
    for (int c = 0; c < nparts; c++) {
      uint64_t len = gf[c + 1] - gf[c];
      uint64_t a = gf[c] + len * w / waves, b = gf[c] + len * (w + 1) / waves;
      p.g0[c] = a;
      p.len[c] = b - a;
      uint64_t end = ZB_HDR + 12 * b; // wire bytes [lo[c], end) of this part are final
      uint64_t r = end > lo[c] ? end - lo[c] : 0;
      ready.v[c] = r < hi[c] - lo[c] ? r : hi[c] - lo[c];
    }
    zbLaunchParts(p, nparts, [&](uint32_t bpp, unsigned grid) {
      zbEnc<<<grid, 256, 0, s>>>(x, p, bpp, packed, cnt, pidx, pval, pcap, inv, aligned);
    });
    if (w < waves - 1) zbMark<<<1, 1, 0, s>>>(prog, ready, nparts);
  }
  zbFin<<<1, 1, 0, s>>>((uint32_t*)(buf + st->wire - 16), cnt);
  ZbVals all;
  memset(&all, 0, sizeof(all));
  for (int c = 0; c < nparts; c++) all.v[c] = hi[c] - lo[c];
  zbMark<<<1, 1, 0, s>>>(prog, all, nparts);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int zcbzRecvUnpack(ZcbzState* st, void* outv, size_t n, int nparts, const uint64_t* lo, const uint64_t* hi,
                   int waves) {
  cudaStream_t s = st->priv;
  uint8_t* out = (uint8_t*)outv;
  const uint8_t* buf = (const uint8_t*)st->buf;
  const uint64_t* prog = (const uint64_t*)(st->scratch + 2048);
  const uint64_t G = n / 8;
  const uint32_t pcap = zcbzPatchCap(n);
  const uint64_t A = ZB_HDR + 12 * G; // end of the packed groups
  const uint32_t* packed = (const uint32_t*)(buf + ZB_HDR);
  const uint32_t* pidx = (const uint32_t*)(buf + A);
  const uint16_t* pval = (const uint16_t*)((const uint8_t*)pidx + 4 * (size_t)pcap);
  const int aligned = ((uintptr_t)out & 7) == 0;
  if (waves < 1) waves = 1;

  // part c unpacks the groups that lie entirely inside it; the straddling ones are done at the end
  uint64_t gs[ZCBZ_MAXPARTS], ge[ZCBZ_MAXPARTS];
  for (int c = 0; c < nparts; c++) {
    gs[c] = c == 0 ? 0 : zbClampGroup(lo[c], G, true);
    ge[c] = zbClampGroup(hi[c] < A ? hi[c] : A, G, false);
    if (ge[c] < gs[c]) ge[c] = gs[c];
  }
  const uint64_t need0 = hi[0] - lo[0] < ZB_HDR ? hi[0] - lo[0] : ZB_HDR; // the table is in the header
  for (int w = 0; w < waves; w++) {
    ZbParts p;
    ZbVals need;
    memset(&p, 0, sizeof(p));
    memset(&need, 0, sizeof(need));
    for (int c = 0; c < nparts; c++) {
      uint64_t len = ge[c] - gs[c];
      uint64_t a = gs[c] + len * w / waves, b = gs[c] + len * (w + 1) / waves;
      p.g0[c] = a;
      p.len[c] = b - a;
      need.v[c] = b > a ? ZB_HDR + 12 * b - lo[c] : 0;
    }
    if (need.v[0] < need0) need.v[0] = need0;
    zbLaunchParts(p, nparts, [&](uint32_t bpp, unsigned grid) {
      zbGate<<<1, 1, 0, s>>>(prog, need, nparts);
      zbDec<<<grid, 256, 0, s>>>(packed, p, bpp, out, buf, aligned);
    });
  }
  ZbVals all;
  ZbParts p;
  memset(&all, 0, sizeof(all));
  memset(&p, 0, sizeof(p));
  for (int c = 0; c < nparts; c++) all.v[c] = hi[c] - lo[c];
  for (int c = 0; c + 1 < nparts; c++) {
    p.g0[c] = ge[c];
    p.len[c] = gs[c + 1] > ge[c] ? gs[c + 1] - ge[c] : 0;
  }
  zbGate<<<1, 1, 0, s>>>(prog, all, nparts);
  zbLaunchParts(p, nparts, [&](uint32_t bpp, unsigned grid) {
    zbDec<<<grid, 256, 0, s>>>(packed, p, bpp, out, buf, aligned);
  });
  uint64_t m = pcap > 8 ? pcap : 8;
  zbPatch<<<(unsigned)((m + 255) / 256), 256, 0, s>>>(out, (const uint32_t*)(buf + st->wire - 16), pidx, pval, pcap,
                                                      n, buf);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int zcbzRootRelease(ZcbzState* st) {
  ZbVals all;
  for (int c = 0; c < ZCBZ_MAXPARTS; c++) all.v[c] = ~0ull;
  zbMark<<<1, 1, 0, st->priv>>>((uint64_t*)(st->scratch + 2048), all, ZCBZ_MAXPARTS);
  if (cudaGetLastError() != cudaSuccess) return -1;
  return cudaStreamSynchronize(st->priv) == cudaSuccess ? 0 : -1;
}

int zcbzFinish(ZcbzState* st, uint32_t* count) {
  uint32_t t[2] = {0xffffffffu, 0};
  if (getenv("ZC_BZIP_VERBOSE")) {
    // debug: if the side kernels are not done after a few seconds, show the progress words
    static cudaStream_t dbg = nullptr;
    if (dbg == nullptr) cudaStreamCreateWithFlags(&dbg, cudaStreamNonBlocking);
    int ms = 0, dumps = 0;
    cudaError_t q = cudaStreamQuery(st->priv);
    (void)q;
    while (cudaStreamQuery(st->priv) == cudaErrorNotReady) {
      usleep(1000);
      if (++ms % 4000 == 0 && dumps < 3) {
        dumps++;
        uint64_t pr[ZCBZ_MAXPARTS];
        uint32_t cnt = 0, hdr[12];
        cudaMemcpyAsync(pr, st->scratch + 2048, sizeof(pr), cudaMemcpyDeviceToHost, dbg);
        cudaMemcpyAsync(&cnt, st->scratch + 1280, sizeof(cnt), cudaMemcpyDeviceToHost, dbg);
        cudaMemcpyAsync(hdr, st->buf, sizeof(hdr), cudaMemcpyDeviceToHost, dbg);
        cudaStreamSynchronize(dbg);
        char line[1024];
        int o = 0;
        for (int c = 0; c < 20; c++) o += snprintf(line + o, sizeof(line) - o, " %llu", (unsigned long long)pr[c]);
        fprintf(stderr, "ZCBZ stuck %d ms: wire %zu cnt %u magic %x n %llu prog%s\n", ms, st->wire, cnt, hdr[10],
                (unsigned long long)(hdr[8] | ((uint64_t)hdr[9] << 32)), line);
      }
    }
    cudaGetLastError();
  }
  if (cudaMemcpyAsync(t, (uint8_t*)st->buf + st->wire - 16, sizeof(t), cudaMemcpyDeviceToHost, st->priv) !=
      cudaSuccess)
    return -1;
  if (cudaStreamSynchronize(st->priv) != cudaSuccess) return -1;
  *count = t[1] == ZB_MAGIC ? t[0] : 0xffffffffu;
  return 0;
}
