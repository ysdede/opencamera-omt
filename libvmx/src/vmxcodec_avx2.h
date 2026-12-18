/*
* MIT License
*
* Copyright (c) 2025 Open Media Transport Contributors
*
* Permission is hereby granted, free of charge, to any person obtaining a copy
* of this software and associated documentation files (the "Software"), to deal
* in the Software without restriction, including without limitation the rights
* to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
* copies of the Software, and to permit persons to whom the Software is
* furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in all
* copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
* AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
* SOFTWARE.
*
*/
#pragma once
#include "vmxcodec.h"
#include "vmxcodec_hybrid.h"
#if defined(AVX2)

#if defined(__GNUC__) && !defined(__lzcnt)
#define __lzcnt(t) __builtin_clz(t)
#endif
#if defined(__linux__) | defined(__APPLE__)
#include <x86intrin.h>
#define VMX_BUFFERSWAP(t) __builtin_bswap64(t)
#else
#include <intrin.h>
#define VMX_BUFFERSWAP(t) _byteswap_uint64(t)
#endif

void VMX_ZIG_INVQUANTIZE_IDCT_8X8_256(short* srca, short* srcb, unsigned short* matrix, BYTE* dst, int stride, short addVal);
void VMX_ZIG_INVQUANTIZE_IDCT_8X8_256_16(short* srca, short* srcb, unsigned short* matrix, BYTE* dst, int stride, short addVal);
void VMX_FDCT_8X8_QUANT_ZIG_256(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m256i* out0, __m256i* out1, __m256i* out2, __m256i* out3, __m256i* out4, __m256i* out5, __m256i* out6, __m256i* out7);
void VMX_FDCT_8X8_QUANT_ZIG_256_16(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m256i* out0, __m256i* out1, __m256i* out2, __m256i* out3, __m256i* out4, __m256i* out5, __m256i* out6, __m256i* out7);
void VMX_EncodePlaneInternal256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);
void VMX_EncodeSliceFromUYVY256(VMX_INSTANCE* instance, VMX_SLICE_SET* s, const BYTE* src, int srcStride);
void VMX_EncodeSliceFromYUY2256(VMX_INSTANCE* instance, VMX_SLICE_SET* s, const BYTE* src, int srcStride);
void VMX_EncodePlaneInternal256_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);
void VMX_DecodePlaneInternal256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);
void VMX_DecodePlanePairInternal256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* sA, VMX_SLICE_SET* sB);
void VMX_DecodePlanePairInternal256_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* sA, VMX_SLICE_SET* sB);
void VMX_DecodePlaneInternal256_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);
void VMX_DecodePlanePreview256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);
void VMX_BGRAToYUV4224_256(BYTE* pSrc, int srcStride, BYTE* pDstY, int iStrideY, BYTE* pDstU, int iStrideU, BYTE* pDstV, int iStrideV, BYTE* pDstA, int iStrideA, VMX_SIZE sz, const ByteBGRXVec* colorTables);
void VMX_YUV4224ToBGRA_256(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pSrcA, int iStrideA, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable);
void VMX_YUV4224ToBGRX_256(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable);
void VMX_UYVYToPlanar_256(BYTE* src, int stride, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size);
void VMX_YUY2ToPlanar_256(BYTE* src, int stride, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size);
void VMX_PlanarToUYVY_256(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dst, int stride, VMX_SIZE size);
void VMX_PlanarToYUY2_256(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dst, int stride, VMX_SIZE size);
void VMX_NV12ToPlanar_256(BYTE* srcY, int strideY, BYTE* srcUV, int strideUV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size);
void VMX_P216ToPlanar_256(BYTE* srcY, int srcStrideY, BYTE* srcUV, int srcStrideUV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size);
void VMX_PlanarToP216_256(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dstY, int dstStrideY, BYTE* dstUV, int dstStrideUV, VMX_SIZE size);
void VMX_BGRXToUYVYInternal_256(BYTE* pSrc, int srcStride, BYTE* pDst, int iStride, VMX_SIZE sz, const ByteBGRXVec* colorTables);
int VMX_BGRXToUYVYConditionalInternal_256(BYTE* pSrc, BYTE* pSrcPrev, int srcStride, BYTE* pDst, int iStride, VMX_SIZE sz, const ByteBGRXVec* colorTables);
void VMX_EncodeCompactPlane256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s, const VMX_HYBRID_PLANE* hp, int sliceIdx);
void VMX_DecodeCompactPlanePair256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* sA, VMX_SLICE_SET* sB, VMX_HYBRID_PLANE* hp, int sliceIdxA, int sliceIdxB);
void VMX_DecodeCompactPlaneSingle256(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s, VMX_HYBRID_PLANE* hp, int sliceIdx);

#endif