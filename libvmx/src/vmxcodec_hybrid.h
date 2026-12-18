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

#ifdef __cplusplus
extern "C" {
#endif

/**
* Per-8x8-block compact coefficient header (16 bytes, std430 uvec4-compatible).
*
* Encode input (GPU/external transform -> CPU entropy):
*   - dc:           quantized zigzag[0] after DCShift rounding: (qdc + dcround) >> dcShift
*   - acWordOffset: offset in uint32_t words into the plane's acWords[] buffer; each word
*                   packs two signed int16_t zigzag AC values (low16 = even, high16 = odd)
*   - maskLo:       nonzero bitmask for zigzag indices 0..31 (bit 0 must be 0)
*   - maskHi:       nonzero bitmask for zigzag indices 32..63
*
* Decode output (CPU entropy -> GPU/external inverse transform):
*   - dc:           reconstructed DC (accumulated with predictor and scaled by 1 << dcShift)
*   - acWordOffset: offset in uint32_t words into the plane's acWords[] buffer
*   - maskLo:       nonzero bitmask for zigzag indices 1..31; bit 0 is set when the block
*                   needs the full inverse DCT (an AC symbol started inside it), even if
*                   no AC value is nonzero, to stay bit-exact with the CPU decoder
*   - maskHi:       nonzero bitmask for zigzag indices 32..63
*                   When (maskLo | maskHi) == 0, the block is DC-only:
*                   8-bit sample = clamp(((dc + 4) >> 3) + addVal, 0, 255).
*/
typedef struct VMX_HYBRID_BLOCK_HDR {
	int32_t  dc;
	uint32_t acWordOffset;
	uint32_t maskLo;
	uint32_t maskHi;
} VMX_HYBRID_BLOCK_HDR;

/**
* Plane descriptor for hybrid compact-block encode and decode.
* Blocks are indexed by (sliceIdx * 2 + sy) * blockCols + bx, where sy in {0, 1}.
* For progressive frames this is plain row-major block order (blockY * blockCols + blockX).
*/
typedef struct VMX_HYBRID_PLANE {
	VMX_HYBRID_BLOCK_HDR* blocks;
	uint32_t* acWords;
	uint32_t blockCols;
	uint32_t blockRows;
	uint32_t sliceAcWordStride;
	uint32_t totalBlocks;
	uint32_t totalAcWords;
} VMX_HYBRID_PLANE;

/**
* Quantization and color-space parameters for external/GPU transforms.
* Stored as uint32_t arrays for direct std140/std430 shader upload.
*/
typedef struct VMX_HYBRID_QUANT_PARAMS {
	uint32_t corr[64];
	uint32_t recip[64];
	uint32_t scale[64];
	uint32_t dequant[64];
	int32_t  dcShift;
	int32_t  quality;
	int32_t  colorSpace;
	int32_t  alignedHeight;
	int32_t  sliceCount;
	int32_t  width;
	int32_t  height;
	int32_t  reserved;
} VMX_HYBRID_QUANT_PARAMS;

/**
* Retrieve current quantization matrices and codec parameters for an instance.
*/
VMX_API VMX_ERR VMX_GetHybridQuantParams(VMX_INSTANCE* instance, VMX_HYBRID_QUANT_PARAMS* outParams);

/**
* Populate geometry fields (blockCols, blockRows, sliceAcWordStride, totalBlocks, totalAcWords)
* for planeCount planes (3 for YUV 4:2:2, 4 for YUVA 4:2:2:4). Does not allocate buffers.
*/
VMX_API VMX_ERR VMX_GetHybridLayout(VMX_INSTANCE* instance, int planeCount, VMX_HYBRID_PLANE* outPlanes);

/**
* Entropy-encode pre-transformed compact blocks into instance slice streams (ready for VMX_SaveTo).
* Bit-exact with VMX_EncodeBGRA / VMX_EncodeBGRX / VMX_EncodePlanar when given matching coefficients.
* planeCount must be 3 (Y, U, V) or 4 (Y, U, V, A).
*/
VMX_API VMX_ERR VMX_EncodeFromCompactBlocks(VMX_INSTANCE* instance, const VMX_HYBRID_PLANE* planes, int planeCount, int interlaced);

/**
* Write a frame whose slice streams were entropy-coded elsewhere (for example on a GPU), in the
* same layout as VMX_SaveTo after VMX_EncodeFromCompactBlocks, and adjust the bitrate as VMX_SaveTo
* does. Slice i's DC stream starts at dcStreams + i * dcSliceStride and is lengths[2*i] bytes; its
* AC stream starts at acStreams + i * acSliceStride and is lengths[2*i+1] bytes.
* The DC streams are also copied into the instance's slice streams, so VMX_GetEncodedPreviewLength
* describes this frame; the instance's AC streams are left empty, so a later VMX_SaveTo would not
* reproduce it. Returns the bytes written, or 0 on error (a stream longer than the instance's
* capacity, or maxLen too small).
* If dcStreams and acStreams are both NULL, the streams are taken to be in dst already, at the
* positions this function would copy them to, and only the header and lengths are written (no
* stream copy). The frame is the header (5 bytes if VMX_GetEncodingParameters reports a dcShift
* above 0, else 3), then every slice's DC stream as [uint32 length][bytes], then every slice's AC
* stream the same way, all slices in order.
*/
VMX_API int VMX_SaveFromSliceStreams(VMX_INSTANCE* instance, int planeCount, int interlaced,
                                     const BYTE* dcStreams, size_t dcSliceStride,
                                     const BYTE* acStreams, size_t acSliceStride,
                                     const uint32_t* lengths, BYTE* dst, int maxLen);

/**
* Apply the bitrate control step to the instance's quality, given the length of the frame that was
* just written. VMX_SaveTo and VMX_SaveFromSliceStreams already do this; call it yourself only
* when you restored the instance's quality after writing a frame (for example an asynchronous
* encoder that writes each frame with the quality it was submitted at). It does nothing unless
* VMX_SetEncodingParameters set a target range, or when prevFrameLength is 0.
*/
VMX_API void VMX_AdjustBitrate(VMX_INSTANCE* instance, int prevFrameLength);

/**
* Capacity in bytes of one slice's DC stream and of one slice's AC stream (every slice of an
* instance has the same). A stream longer than this cannot be written by VMX_SaveTo or
* VMX_SaveFromSliceStreams, so an external entropy coder sizes its per-slice output with it and
* treats a longer stream as an overflow, as the CPU encoder does.
*/
VMX_API VMX_ERR VMX_GetSliceStreamCapacity(VMX_INSTANCE* instance, uint32_t* dcBytes, uint32_t* acBytes);

/**
* Entropy-decode loaded instance slice streams (after VMX_LoadFrom) into caller-supplied compact
* block buffers, skipping IDCT and pixel format conversion.
* planeCount must be 3 (Y, U, V) or 4 (Y, U, V, A).
*/
VMX_API VMX_ERR VMX_DecodeToCompactBlocks(VMX_INSTANCE* instance, VMX_HYBRID_PLANE* planes, int planeCount);

#ifdef __cplusplus
}
#endif
