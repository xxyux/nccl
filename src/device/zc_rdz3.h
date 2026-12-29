// Experimental lossless fp32 format. A group of 8 words uses 16 fixed bytes:
// sign + 12 high mantissa bits + a 3-bit exponent delta. The low 11 mantissa
// bits use 0..3 nibble planes; exceptional exponent windows use four raw planes.
#pragma once
#include "zc_rdz.h"
#define ZR3_MAGIC 0x5A3C21u

ZBF unsigned zr3Pack(const uint32_t* x, uint32_t* main, uint32_t* extra, unsigned& planes) {
  unsigned eMin=255, eMax=0, low=0;
  ZB_UNROLL
  for (int k=0; k<8; ++k) {
    const unsigned e=(x[k]>>23)&255;
    eMin=eMin<e ? eMin:e;
    eMax=eMax>e ? eMax:e;
    low |= x[k]&0x7ffu;
  }
  const unsigned base=eMin&~1u;
  const bool raw=eMax==255 || eMax-base>7;
  planes=raw ? 4 : ((low&15) ? 3 : (low&255) ? 2 : low ? 1 : 0);
  ZB_UNROLL
  for (int i=0; i<4; ++i) {
    const uint32_t a=x[2*i], b=x[2*i+1];
    if (raw) {
      main[i]=ZB_PERM(a,b,0x7632);
      extra[i]=ZB_PERM(a,b,0x5410);
    } else {
      const unsigned ea=(a>>23)&255, eb=(b>>23)&255;
      main[i]=((a>>16)&0x8000u) | ((ea-base)<<12) | ((a&0x7fffffu)>>11) |
              (((b>>16)&0x8000u)<<16) | ((eb-base)<<28) | ((b&0x7fffffu)>>11)<<16;
      extra[i]=0;
    }
  }
  if (!raw) {
    ZB_UNROLL
    for (int p=0; p<3; ++p) {
      uint32_t v=0;
      ZB_UNROLL
      for (int k=0; k<8; ++k) v|=((x[k]>>(8-4*p))&15u)<<(4*k);
      extra[p]=v;
    }
  }
  return raw ? 0x80u : (base>>1);
}

ZBF void zr3Unpack(unsigned tag, unsigned planes, const uint32_t* main, const uint32_t* extra, uint32_t* x) {
  if (tag&0x80) {
    ZB_UNROLL
    for (int k=0; k<8; ++k)
      x[k]=ZB_PERM(extra[k/2],main[k/2],k%2 ? 0x7632:0x5410);
    return;
  }
  const unsigned base=(tag&127)<<1;
  ZB_UNROLL
  for (int k=0; k<8; ++k) {
    const uint32_t m=main[k/2]>>(16*(k%2));
    const unsigned e=base+((m>>12)&7);
    uint32_t low=0;
    if (planes>0) low|=((extra[0]>>(4*k))&15u)<<8;
    if (planes>1) low|=((extra[1]>>(4*k))&15u)<<4;
    if (planes>2) low|=((extra[2]>>(4*k))&15u);
    x[k]=((m&0x8000u)<<16) | (e<<23) | ((m&0xfffu)<<11) | low;
  }
}

// One 1 KiB tile contains 32 groups (one per lane). The tile directory is
// four warp ballot masks, followed by one base word and compacted planes.
template<bool In, bool Out, int Al, class Cx>
ZBF int zr3Slice(Cx& cx, const char* in, const char* src, char* out, int U) {
  const int tiles=U>>10, lane=cx.tid&31;
  const int tags=ZB_HDR+512*tiles;
  const int dirs=tags+32*tiles;
  const int tail=dirs+20*tiles;
  const int planesOff=(tail+(U&1023)+15)&~15;
  const unsigned below=(1u<<lane)-1;
  for (int g=cx.tid; g<tiles*32; g+=cx.nworkers) {
    const int tile=g>>5, local=tile*1024+16*lane;
    uint32_t main[4], extra[4]={}, w[8];
    unsigned tag=0, np=0;
    uint32_t masks[4]={};
    int pos=0;
    if (In) {
      pos=ZB_LD32(in+dirs+20*tile+16);
      ZB_UNROLL
      for (int p=0; p<4; ++p) masks[p]=ZB_LD32(in+dirs+20*tile+4*p);
      tag=ZB_LD8(in+tags+g);
      ZB_LD4(in+ZB_HDR+16*g,main);
    }
    zrGet<Al>(src+local,w);
    zrGet<Al>(src+local+512,w+4);
    if (In) {
      ZB_UNROLL
      for (int p=0; p<4; ++p) {
        if (masks[p]&(1u<<lane)) {
          extra[p]=ZB_LD32(in+planesOff+4*(pos+ZB_POPC(masks[p]&below)));
          ++np;
        }
        pos+=ZB_POPC(masks[p]);
      }
      uint32_t r[8];
      zr3Unpack(tag,np,main,extra,r);
      ZB_UNROLL
      for (int k=0; k<8; ++k) w[k]=ZR_ADD(w[k],r[k]);
    }
    if (Out) {
      tag=zr3Pack(w,main,extra,np);
      ZB_UNROLL
      for (int p=0; p<4; ++p) masks[p]=cx.ballot(np>p);
      int words=0, index[4];
      ZB_UNROLL
      for (int p=0; p<4; ++p) { index[p]=words+ZB_POPC(masks[p]&below); words+=ZB_POPC(masks[p]); }
      const int base=cx.alloc(words);
      if (planesOff+4*(base+words)>U) break;
      if (!lane) {
        ZB_UNROLL
        for (int p=0; p<4; ++p) *(uint32_t*)(out+dirs+20*tile+4*p)=masks[p];
        *(uint32_t*)(out+dirs+20*tile+16)=base;
      }
      out[tags+g]=(unsigned char)tag;
      ZB_ST4(out+ZB_HDR+16*g,main[0],main[1],main[2],main[3]);
      ZB_UNROLL
      for (int p=0; p<4; ++p) if (masks[p]&(1u<<lane))
        *(uint32_t*)(out+planesOff+4*(base+index[p]))=extra[p];
    } else {
      zbPut<Al>(out+local,w[0],w[1],w[2],w[3]);
      zbPut<Al>(out+local+512,w[4],w[5],w[6],w[7]);
    }
  }
  for (int i=4*cx.tid; i<(U&1023); i+=4*cx.nworkers) {
    const int off=tiles*1024+i;
    uint32_t x=zrGetW<Al>(src+off);
    if (In) x=ZR_ADD(x,ZB_LD32(in+tail+i));
    if (Out) *(uint32_t*)(out+tail+i)=x;
    else zrPutW<Al>(out+off,x);
  }
  if (!Out) return 0;
  cx.sync();
  const int wire=planesOff+4*cx.count();
  if (wire>U) return -1;
  if (!cx.tid) *(uint64_t*)out=3ull | ((uint64_t)ZR3_MAGIC<<8) | ((uint64_t)(uint32_t)wire<<32);
  return wire;
}
