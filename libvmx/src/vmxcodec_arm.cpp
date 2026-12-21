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
#include "pch.h"
#include "vmxcodec_arm.h"
#include <cstring>
#include <type_traits>
#if defined(ARM64)


#define Get2MagSignV(input) { \
	__m128i b = _mm_adds_epi16(input, input);  \
	__m128i c = _mm_srai_epi16(input, 15);  \
	input = _mm_xor_si128(b, c); \
}

#define Get2MagSignPlusOneV(input) { \
	__m128i b = _mm_adds_epi16(input, input);  \
	__m128i c = _mm_srai_epi16(input, 15);  \
	input = _mm_xor_si128(b, c); \
	input = _mm_add_epi16(input, _mm_set1_epi16(1)); \
}

//===========================
//Forward DCT8x8 + Quantize + ZigZag, native NEON
//===========================
//
// Bit-exact port of the SSE kernel in vmxcodec_x86.cpp (an AP-922 style
// integer DCT). Every step keeps the SSE arithmetic exactly:
//   _mm_adds/subs_epi16    -> vqaddq/vqsubq_s16 (same saturation)
//   _mm_slli_epi16         -> vshlq_n_s16 (both wrap)
//   _mm_mulhi_epi16(x, c)  -> vqdmulhq_n_s16(x, c / 2): every constant here is
//                             even, so (2*x*(c/2)) >> 16 == (x*c) >> 16, and the
//                             one saturating case (both operands -32768) cannot
//                             occur because |c / 2| <= 16384.
//   row pass (pmaddwd)     -> the same products summed with smull/smlal in 32
//                             bits, which wrap like _mm_add_epi32; the rows are
//                             transposed first so each lane holds one row and
//                             the row tables become per-lane coefficient vectors.
//   + round, >> 16, packs  -> vaddhn_s32: (a + round) >> 16 always fits in 16
//                             bits, so _mm_packs_epi32 never saturates here.
//   _mm_mulhi_epu16        -> umull/umull2 + uzp2
//   _mm_sign_epi16(b, x)   -> b * clamp(x, -1, 1), wrapping like psignw
//   zigzag shuffles        -> two table lookups per output row.
// tests/fdct_ref_test.cpp checks this against a scalar model of the SSE code.

// Row-pass constants, one lane per row (= vertical frequency). The SSE code
// multiplies with four AP-922 tables, used by the rows in the order
// 1,2,3,4,1,4,3,2. Every entry of those tables is one of these seven per-row
// constants or its negation, so each output is four products with fixed
// signs (smlal/smlsl). The products and the 32-bit wrap-around sum are the
// same as with _mm_madd_epi16, so the result is bit-exact.
//   out0 = n*s0 + n*s1 + n*s2 + n*s3      out4 = n*s0 - n*s1 - n*s2 + n*s3
//   out2 = A*s0 + B*s1 - B*s2 - A*s3      out6 = B*s0 - A*s1 + A*s2 - B*s3
//   out1 = c1*d0 + c3*d1 + c5*d2 + c7*d3  out3 = c3*d0 - c7*d1 - c1*d2 - c5*d3
//   out5 = c5*d0 - c1*d1 + c7*d2 + c3*d3  out7 = c7*d0 - c5*d1 + c3*d2 - c1*d3
// with s[i] = x[i] + x[7-i] and d[i] = x[i] - x[7-i] (saturating).
alignas(16) static const int16_t kFdctRowConst[7][8] = {
	{ 16384, 22725, 21407, 19266, 16384, 19266, 21407, 22725 }, // n
	{ 21407, 29692, 27969, 25172, 21407, 25172, 27969, 29692 }, // A
	{ 8867, 12299, 11585, 10426, 8867, 10426, 11585, 12299 }, // B
	{ 22725, 31521, 29692, 26722, 22725, 26722, 29692, 31521 }, // c1
	{ 19266, 26722, 25172, 22654, 19266, 22654, 25172, 26722 }, // c3
	{ 12873, 17855, 16819, 15137, 12873, 15137, 16819, 17855 }, // c5
	{ 4520, 6270, 5906, 5315, 4520, 5315, 5906, 6270 }, // c7
};

// Lanes 0-3 of kFdctRowConst in both halves of a vector, for the half row pass: n twice, then
// the pairs [A|B], [B|A], [c1|c3], [c7|c5], [c3|c7] and [c5|c1].
alignas(16) static const int16_t kFdctRowHalf[7][8] = {
	{ 16384, 22725, 21407, 19266, 16384, 22725, 21407, 19266 }, // N
	{ 21407, 29692, 27969, 25172, 8867, 12299, 11585, 10426 }, // AB
	{ 8867, 12299, 11585, 10426, 21407, 29692, 27969, 25172 }, // BA
	{ 22725, 31521, 29692, 26722, 19266, 26722, 25172, 22654 }, // K13
	{ 4520, 6270, 5906, 5315, 12873, 17855, 16819, 15137 }, // K75
	{ 19266, 26722, 25172, 22654, 4520, 6270, 5906, 5315 }, // K37
	{ 12873, 17855, 16819, 15137, 22725, 31521, 29692, 26722 }, // K51
};

// Zigzag as byte indices into the 8 coefficient vectors of the transposed
// layout the row pass leaves (vector c holds column c, lane r holds row r):
// the first 8 entries index vectors 0-3 (bytes 0-63), the last 8 vectors 4-7;
// 255 selects nothing.
alignas(16) static const uint8_t kZigZag[16][16] = {
	// kZigZagLo
	{ 0, 1, 16, 17, 2, 3, 4, 5, 18, 19, 32, 33, 48, 49, 34, 35 },
	{ 20, 21, 6, 7, 8, 9, 22, 23, 36, 37, 50, 51, 255, 255, 255, 255 },
	{ 255, 255, 52, 53, 38, 39, 24, 25, 10, 11, 12, 13, 26, 27, 40, 41 },
	{ 54, 55, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 56, 57, 42, 43, 28, 29, 14, 15, 30, 31, 44, 45, 58, 59, 255, 255 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 60, 61 },
	{ 46, 47, 62, 63, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	// kZigZagHi
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0, 1, 16, 17 },
	{ 2, 3, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255 },
	{ 255, 255, 4, 5, 18, 19, 32, 33, 48, 49, 34, 35, 20, 21, 6, 7 },
	{ 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 8, 9 },
	{ 22, 23, 36, 37, 50, 51, 52, 53, 38, 39, 24, 25, 10, 11, 255, 255 },
	{ 255, 255, 255, 255, 12, 13, 26, 27, 40, 41, 54, 55, 56, 57, 42, 43 },
	{ 28, 29, 14, 15, 30, 31, 44, 45, 58, 59, 60, 61, 46, 47, 62, 63 },
};

static inline int16x8_t VMX_MulHiU16(int16x8_t a, uint16x8_t b)
{
	uint16x8_t ua = vreinterpretq_u16_s16(a);
	uint32x4_t lo = vmull_u16(vget_low_u16(ua), vget_low_u16(b));
	uint32x4_t hi = vmull_high_u16(ua, b);
	return vreinterpretq_s16_u16(vuzp2q_u16(vreinterpretq_u16_u32(lo), vreinterpretq_u16_u32(hi)));
}

static inline void VMX_Transpose8x8(int16x8_t& r0, int16x8_t& r1, int16x8_t& r2, int16x8_t& r3,
	int16x8_t& r4, int16x8_t& r5, int16x8_t& r6, int16x8_t& r7)
{
	int16x8_t a0 = vtrn1q_s16(r0, r1), a1 = vtrn2q_s16(r0, r1);
	int16x8_t a2 = vtrn1q_s16(r2, r3), a3 = vtrn2q_s16(r2, r3);
	int16x8_t a4 = vtrn1q_s16(r4, r5), a5 = vtrn2q_s16(r4, r5);
	int16x8_t a6 = vtrn1q_s16(r6, r7), a7 = vtrn2q_s16(r6, r7);

	int32x4_t b0 = vtrn1q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a2));
	int32x4_t b2 = vtrn2q_s32(vreinterpretq_s32_s16(a0), vreinterpretq_s32_s16(a2));
	int32x4_t b1 = vtrn1q_s32(vreinterpretq_s32_s16(a1), vreinterpretq_s32_s16(a3));
	int32x4_t b3 = vtrn2q_s32(vreinterpretq_s32_s16(a1), vreinterpretq_s32_s16(a3));
	int32x4_t b4 = vtrn1q_s32(vreinterpretq_s32_s16(a4), vreinterpretq_s32_s16(a6));
	int32x4_t b6 = vtrn2q_s32(vreinterpretq_s32_s16(a4), vreinterpretq_s32_s16(a6));
	int32x4_t b5 = vtrn1q_s32(vreinterpretq_s32_s16(a5), vreinterpretq_s32_s16(a7));
	int32x4_t b7 = vtrn2q_s32(vreinterpretq_s32_s16(a5), vreinterpretq_s32_s16(a7));

	r0 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b0), vreinterpretq_s64_s32(b4)));
	r4 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b0), vreinterpretq_s64_s32(b4)));
	r1 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b1), vreinterpretq_s64_s32(b5)));
	r5 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b1), vreinterpretq_s64_s32(b5)));
	r2 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b2), vreinterpretq_s64_s32(b6)));
	r6 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b2), vreinterpretq_s64_s32(b6)));
	r3 = vreinterpretq_s16_s64(vtrn1q_s64(vreinterpretq_s64_s32(b3), vreinterpretq_s64_s32(b7)));
	r7 = vreinterpretq_s16_s64(vtrn2q_s64(vreinterpretq_s64_s32(b3), vreinterpretq_s64_s32(b7)));
}

// The quantizer matrix rearranged for the NEON kernel: the same three rows of
// 64 (correction, reciprocal, scale), each transposed so that vector c of a
// row holds column c of the 8x8 block, which is the layout the row pass
// produces. The encoder's scale entries are powers of two (createReciprocal
// builds them as 1 << n in 16 bits, which wraps to 0 for n >= 16), and
// mulhi(t, 1 << n) == t >> (16 - n) exactly, while mulhi(t, 0) == 0 == t >> 16.
// When every scale is such a value, the third row holds the shift count
// n - 16 (or -16 for 0) so the kernel can use one shift instead of a
// multiply-high.
// Zigzag position -> index of that coefficient in the unzigzagged row pass output
// (vector c = column c, lane r = row r, so index c * 8 + r).
alignas(16) static const uint8_t kZzStore[64] = { 0, 8, 1, 2, 9, 16, 24, 17, 10, 3, 4, 11, 18, 25, 32, 40, 33, 26, 19, 12, 5, 6, 13, 20, 27, 34, 41, 48, 56, 49, 42, 35, 28, 21, 14, 7, 15, 22, 29, 36, 43, 50, 57, 58, 51, 44, 37, 30, 23, 31, 38, 45, 52, 59, 60, 53, 46, 39, 47, 54, 61, 62, 55, 63 };

struct VMX_FdctMatrixNeon
{
	alignas(16) uint16_t m[192];
	bool scaleIsShift;
	// Every quantized magnitude is at most 16383, so 2 * |q| + (q >= 0) cannot
	// saturate and the encode loop can build the value codes from the magnitude.
	bool magFits;
	// Every AC coefficient of a block quantizes to zero when the column pass outputs satisfy
	// max |r1..r7| <= zeroM and max(r0) - min(r0) <= zeroR (see VMX_AcIsZero). -1 disables it.
	int zeroM;
	int zeroR;
	// The half row pass (VMX_FdctRowQuantHalf) takes a block whose column pass rows 4-7 satisfy
	// max |rk| <= halfZ[k - 4][*] (-1 disables it), and quantizes with mh: the three rows of m
	// for rows 0-3 of columns [0|4], [2|6], [1|3] and [5|7], one vector each, rows 64 apart.
	alignas(16) int16_t halfZ[4][8];
	alignas(16) uint16_t mh[192];
	// A copy of kFdctRowConst. The row pass reads it through this struct, whose address the encode
	// loop already holds, so each constant is one load. From the static table every block paid an
	// address computation (adrp) for each of its 14 halves as well.
	alignas(16) int16_t rowConst[7][8];
	// Copies of kZigZag and kZzStore, and the bit weights 1, 2, 4 .. 128 twice, for the same reason.
	alignas(16) uint8_t zigzag[16][16];
	alignas(16) uint8_t zzStore[64];
	alignas(16) uint8_t bitWeight[16];
	// And of kFdctRowHalf, for the half row pass.
	alignas(16) int16_t rowHalf[7][8];
};

static inline void VMX_PrepareFdctMatrixNeon(const unsigned short* matrix, VMX_FdctMatrixNeon& prep)
{
	bool shift = true;
	for (int r = 0; r < 8; r++)
	{
		for (int c = 0; c < 8; c++)
		{
			const int src = r * 8 + c;
			const int dst = c * 8 + r;
			prep.m[dst] = matrix[src];
			prep.m[dst + 64] = matrix[src + 64];
			const unsigned int scale = matrix[src + 128];
			if (scale & (scale - 1)) shift = false;
		}
	}
	for (int r = 0; r < 8; r++)
	{
		for (int c = 0; c < 8; c++)
		{
			const unsigned int scale = matrix[r * 8 + c + 128];
			uint16_t v = static_cast<uint16_t>(scale);
			if (shift)
			{
				const int n = scale ? (int)_tzcnt_u64(scale) - 16 : -16;
				v = static_cast<uint16_t>(static_cast<int16_t>(n));
			}
			prep.m[c * 8 + r + 128] = v;
		}
	}
	prep.scaleIsShift = shift;
	bool fits = true;
	for (int i = 0; i < 64; i++)
	{
		// |x| is at most 32768 and the 16-bit add of the correction can only wrap downwards,
		// so the largest sum is min(32768 + correction, 65535). Left shifts are taken unwrapped.
		uint32_t sum = 32768u + prep.m[i];
		if (sum > 65535u) sum = 65535u;
		uint32_t b = (sum * prep.m[i + 64]) >> 16;
		if (shift)
		{
			const int n = (int16_t)prep.m[i + 128];
			b = n >= 0 ? b << n : b >> -n;
		}
		else b = (b * prep.m[i + 128]) >> 16;
		if (b > 16383) fits = false;
	}
	prep.magFits = fits;

	// T: the largest |y| that quantizes to zero at every AC position. With b = |y| + correction,
	// q is ((b * recip) >> 16) shifted, so it is zero once b * recip < 2^(16 + right shift).
	int T = shift ? 32767 : -1;
	for (int i = 1; i < 64 && T >= 0; i++)
	{
		const uint32_t recip = prep.m[i + 64];
		const int n = (int16_t)prep.m[i + 128];
		const uint64_t lim = (uint64_t)1 << (16 + (n < 0 ? -n : 0));
		const int64_t t = recip ? (int64_t)((lim + recip - 1) / recip) - (int64_t)prep.m[i] - 1 : 32767;
		if (t < T) T = t < 0 ? -1 : (int)t;
	}
	// Row pass bounds, with s/d the saturated pair sums and differences it starts from:
	// rows 1-7: |y| <= (4 * 22725 * 2 * M) >> 16, + 1 for the rounding (the largest per-row constant sum is n's);
	// row 0: |s0 - s1 - s2 + s3| <= 4 R, so |y4| <= R + 1, and y1-y3 and y5-y7 stay below that.
	// Rows 4-7 alone, per row: lane k of the row pass reads only column pass row k, and its
	// |y| <= (2 * S * max |rk| + 32768) >> 16, with S the largest sum of |constants| over the
	// outputs of lane k (4n, 2(A + B) or c1 + c3 + c5 + c7), so no coefficient of row k leaves zero
	// while max |rk| <= (Tk * 65536 - 1) / (2 * S), Tk the smallest zero bound of row k.
	for (int k = 4; k < 8; k++)
	{
		int Tk = shift ? 32767 : -1;
		for (int c = 0; c < 8 && Tk >= 0; c++)
		{
			const int i = c * 8 + k;
			const uint32_t recip = prep.m[i + 64];
			const int n = (int16_t)prep.m[i + 128];
			const uint64_t lim = (uint64_t)1 << (16 + (n < 0 ? -n : 0));
			const int64_t t = recip ? (int64_t)((lim + recip - 1) / recip) - (int64_t)prep.m[i] - 1 : 32767;
			if (t < Tk) Tk = t < 0 ? -1 : (int)t;
		}
		int S = 4 * kFdctRowConst[0][k];
		const int ab = 2 * (kFdctRowConst[1][k] + kFdctRowConst[2][k]);
		const int odd = kFdctRowConst[3][k] + kFdctRowConst[4][k] + kFdctRowConst[5][k] + kFdctRowConst[6][k];
		if (ab > S) S = ab;
		if (odd > S) S = odd;
		const int z = Tk > 0 ? (int)(((int64_t)Tk * 65536 - 1) / (2 * S)) : -1;
		for (int l = 0; l < 8; l++) prep.halfZ[k - 4][l] = (int16_t)z;
	}
	static const int kHalfCols[4][2] = { { 0, 4 }, { 2, 6 }, { 1, 3 }, { 5, 7 } };
	for (int v = 0; v < 4; v++)
		for (int l = 0; l < 8; l++)
		{
			const int c = kHalfCols[v][l >> 2];
			for (int row = 0; row < 3; row++) prep.mh[row * 64 + v * 8 + l] = prep.m[row * 64 + c * 8 + (l & 3)];
		}
	prep.zeroM = T > 0 ? (int)(((int64_t)T * 65536 - 1) / 181800) : -1;
	prep.zeroR = T > 0 ? T - 1 : -1;
	memcpy(prep.rowConst, kFdctRowConst, sizeof(kFdctRowConst));
	memcpy(prep.rowHalf, kFdctRowHalf, sizeof(kFdctRowHalf));
	memcpy(prep.zigzag, kZigZag, sizeof(kZigZag));
	memcpy(prep.zzStore, kZzStore, sizeof(kZzStore));
	for (int i = 0; i < 16; i++) prep.bitWeight[i] = (uint8_t)(1 << (i & 7));
}

// A zero vector the compiler cannot see through, so that vabaq_s16(c, x, zero) stays one SABA
// instead of being folded back into ABS + ADD.
static inline int16x8_t VMX_OpaqueZero()
{
	int16x8_t z = vdupq_n_s16(0);
#if defined(__GNUC__) || defined(__clang__)
	__asm__("" : "+w"(z));
#endif
	return z;
}

// Quantize one vector of 8 coefficients. matrix rows are 64 entries apart:
// correction, reciprocal, then scale (or the shift count that replaces it).
template <bool ScaleIsShift>
static inline int16x8_t VMX_FdctQuant(int16x8_t x, const uint16_t* matrix)
{
	// |x| + correction in one SABA: the absolute difference with 0 wraps -32768 to 0x8000 like ABS.
	int16x8_t b = vabaq_s16(vld1q_s16((const int16_t*)matrix), x, VMX_OpaqueZero());
	b = VMX_MulHiU16(b, vld1q_u16(matrix + 64));
	if (ScaleIsShift) b = vreinterpretq_s16_u16(vshlq_u16(vreinterpretq_u16_s16(b), vld1q_s16((const int16_t*)matrix + 128)));
	else b = VMX_MulHiU16(b, vld1q_u16(matrix + 128));
	return vmulq_s16(b, vmaxq_s16(vminq_s16(x, vdupq_n_s16(1)), vdupq_n_s16(-1)));
}

// 2 * |q| + (q >= 0) for the quantized q of VMX_FdctQuant, valid while |q| <= 16383
// (VMX_FdctMatrixNeon::magFits). For q = 0 it is 0 or 1, which the caller ignores.
template <bool ScaleIsShift>
static inline int16x8_t VMX_FdctQuantMag(int16x8_t x, const uint16_t* matrix)
{
	uint16x8_t b = vreinterpretq_u16_s16(vabaq_s16(vld1q_s16((const int16_t*)matrix), x, VMX_OpaqueZero()));
	b = vreinterpretq_u16_s16(VMX_MulHiU16(vreinterpretq_s16_u16(b), vld1q_u16(matrix + 64)));
	if (ScaleIsShift) b = vshlq_u16(b, vld1q_s16((const int16_t*)matrix + 128));
	else b = vreinterpretq_u16_s16(VMX_MulHiU16(vreinterpretq_s16_u16(b), vld1q_u16(matrix + 128)));
	return vreinterpretq_s16_u16(vsliq_n_u16(vcgezq_s16(x), b, 1));
}

// One horizontal output of the row pass for all 8 rows:
// (c0*v0 +/- c1*v1 +/- c2*v2 +/- c3*v3 + round) >> 16, with Neg1-3 picking
// the minus signs.
template <bool Neg1, bool Neg2, bool Neg3>
static inline int16x8_t VMX_FdctRowOut(int16x8_t v0, int16x8_t c0, int16x8_t v1, int16x8_t c1,
	int16x8_t v2, int16x8_t c2, int16x8_t v3, int16x8_t c3, int32x4_t round)
{
	int32x4_t lo = vmull_s16(vget_low_s16(v0), vget_low_s16(c0));
	int32x4_t hi = vmull_high_s16(v0, c0);
	if (Neg1) { lo = vmlsl_s16(lo, vget_low_s16(v1), vget_low_s16(c1)); hi = vmlsl_high_s16(hi, v1, c1); }
	else { lo = vmlal_s16(lo, vget_low_s16(v1), vget_low_s16(c1)); hi = vmlal_high_s16(hi, v1, c1); }
	if (Neg2) { lo = vmlsl_s16(lo, vget_low_s16(v2), vget_low_s16(c2)); hi = vmlsl_high_s16(hi, v2, c2); }
	else { lo = vmlal_s16(lo, vget_low_s16(v2), vget_low_s16(c2)); hi = vmlal_high_s16(hi, v2, c2); }
	if (Neg3) { lo = vmlsl_s16(lo, vget_low_s16(v3), vget_low_s16(c3)); hi = vmlsl_high_s16(hi, v3, c3); }
	else { lo = vmlal_s16(lo, vget_low_s16(v3), vget_low_s16(c3)); hi = vmlal_high_s16(hi, v3, c3); }
	return vaddhn_high_s32(vaddhn_s32(lo, round), hi, round);
}

// The row pass has to stay inside its callers: as a separate call it costs about 5% on Cortex-A55.
#if defined(_MSC_VER) && !defined(__clang__)
#define VMX_FORCEINLINE __forceinline
#define VMX_ARM_NOINLINE __declspec(noinline)
#else
#define VMX_FORCEINLINE inline __attribute__((always_inline))
#define VMX_ARM_NOINLINE __attribute__((noinline))
#endif
// Reorder a block from the row pass layout (index column * 8 + row) to zigzag order.
static inline void VMX_ZigzagBlock(int16x8_t y0, int16x8_t y1, int16x8_t y2, int16x8_t y3,
	int16x8_t y4, int16x8_t y5, int16x8_t y6, int16x8_t y7, int16x8_t* out, const uint8_t (*zigzag)[16] = kZigZag)
{
	int8x16x4_t lo = { { vreinterpretq_s8_s16(y0), vreinterpretq_s8_s16(y1), vreinterpretq_s8_s16(y2), vreinterpretq_s8_s16(y3) } };
	int8x16x4_t hi = { { vreinterpretq_s8_s16(y4), vreinterpretq_s8_s16(y5), vreinterpretq_s8_s16(y6), vreinterpretq_s8_s16(y7) } };
	out[0] = vreinterpretq_s16_s8(vqtbl4q_s8(lo, vld1q_u8(zigzag[0])));
	for (int i = 1; i < 7; i++)
		out[i] = vreinterpretq_s16_s8(vqtbx4q_s8(vqtbl4q_s8(lo, vld1q_u8(zigzag[i])), hi, vld1q_u8(zigzag[i + 8])));
	out[7] = vreinterpretq_s16_s8(vqtbl4q_s8(hi, vld1q_u8(zigzag[15])));
}

// Two-term row output: (c0*v0 +/- c1*v1 + round) >> 16.
template <bool Neg1>
static inline int16x8_t VMX_FdctRowOut2(int16x8_t v0, int16x8_t c0, int16x8_t v1, int16x8_t c1, int32x4_t round)
{
	int32x4_t lo = vmull_s16(vget_low_s16(v0), vget_low_s16(c0));
	int32x4_t hi = vmull_high_s16(v0, c0);
	if (Neg1) { lo = vmlsl_s16(lo, vget_low_s16(v1), vget_low_s16(c1)); hi = vmlsl_high_s16(hi, v1, c1); }
	else { lo = vmlal_s16(lo, vget_low_s16(v1), vget_low_s16(c1)); hi = vmlal_high_s16(hi, v1, c1); }
	return vaddhn_high_s32(vaddhn_s32(lo, round), hi, round);
}

// Mag: output 2 * |q| + (q >= 0) per coefficient (the value code plus one) in place of q.
// Centered: the samples are in -128..127, so the even sums below fit in 16 bits.
// DcBias: the caller took 8192 off r0 to center 0..255 samples (see VMX_FdctEncode8); add the
// row pass's share of it back to the DC.
template <int ShiftRow, int RoundRow, bool ScaleIsShift, bool Zig = true, bool Mag = false, bool Centered = false, bool DcBias = false>
static VMX_FORCEINLINE void VMX_FdctRowQuantZig(int16x8_t r0, int16x8_t r1, int16x8_t r2, int16x8_t r3,
	int16x8_t r4, int16x8_t r5, int16x8_t r6, int16x8_t r7, const uint16_t* matrix, int16x8_t* out,
	const int16_t (*rowConst)[8] = kFdctRowConst)
{
	static_assert(ShiftRow == 16, "vaddhn narrows by exactly 16 bits");
	// Row pass. After the transpose, vector c holds column c of every row.
	VMX_Transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7);
	int16x8_t s0 = vqaddq_s16(r0, r7), d0 = vqsubq_s16(r0, r7);
	int16x8_t s1 = vqaddq_s16(r1, r6), d1 = vqsubq_s16(r1, r6);
	int16x8_t s2 = vqaddq_s16(r2, r5), d2 = vqsubq_s16(r2, r5);
	int16x8_t s3 = vqaddq_s16(r3, r4), d3 = vqsubq_s16(r3, r4);

	const int32x4_t round = vdupq_n_s32(RoundRow);
	const int16x8_t n = vld1q_s16(rowConst[0]);
	const int16x8_t A = vld1q_s16(rowConst[1]);
	const int16x8_t B = vld1q_s16(rowConst[2]);
	const int16x8_t c1 = vld1q_s16(rowConst[3]);
	const int16x8_t c3 = vld1q_s16(rowConst[4]);
	const int16x8_t c5 = vld1q_s16(rowConst[5]);
	const int16x8_t c7 = vld1q_s16(rowConst[6]);
	int16x8_t y0, y4, y2, y6;
	if (Centered)
	{
		const int16x8_t e0 = vaddq_s16(s0, s3), e1 = vaddq_s16(s1, s2);
		const int16x8_t f0 = vsubq_s16(s0, s3), f1 = vsubq_s16(s1, s2);
		// out0 and out4 share n: (n*e0 + round) +/- n*e1, one pair of products for both.
		const int32x4_t p0lo = vaddq_s32(vmull_s16(vget_low_s16(e0), vget_low_s16(n)), round);
		const int32x4_t p0hi = vaddq_s32(vmull_high_s16(e0, n), round);
		const int32x4_t p1lo = vmull_s16(vget_low_s16(e1), vget_low_s16(n));
		const int32x4_t p1hi = vmull_high_s16(e1, n);
		y0 = vaddhn_high_s32(vaddhn_s32(p0lo, p1lo), p0hi, p1hi);
		y4 = vsubhn_high_s32(vsubhn_s32(p0lo, p1lo), p0hi, p1hi);
		y2 = VMX_FdctRowOut2<false>(f0, A, f1, B, round);
		y6 = VMX_FdctRowOut2<true>(f0, B, f1, A, round);
		if (DcBias) y0 = vaddq_s16(y0, vsetq_lane_s16(16384, vdupq_n_s16(0), 0));
	}
	else
	{
		y0 = VMX_FdctRowOut<false, false, false>(s0, n, s1, n, s2, n, s3, n, round);
		y4 = VMX_FdctRowOut<true, true, false>(s0, n, s1, n, s2, n, s3, n, round);
		y2 = VMX_FdctRowOut<false, true, true>(s0, A, s1, B, s2, B, s3, A, round);
		y6 = VMX_FdctRowOut<true, false, true>(s0, B, s1, A, s2, A, s3, B, round);
	}
	int16x8_t y1 = VMX_FdctRowOut<false, false, false>(d0, c1, d1, c3, d2, c5, d3, c7, round);
	int16x8_t y3 = VMX_FdctRowOut<true, true, true>(d0, c3, d1, c7, d2, c1, d3, c5, round);
	int16x8_t y5 = VMX_FdctRowOut<true, false, false>(d0, c5, d1, c1, d2, c7, d3, c3, round);
	int16x8_t y7 = VMX_FdctRowOut<true, false, true>(d0, c7, d1, c5, d2, c3, d3, c1, round);

	// Vector c now holds column c of the 8 rows (lane r = row r). Quantize and
	// zigzag in this layout with the transposed matrix and zigzag tables, which
	// saves transposing back.
	// Quantize: sign(x) * mulhi(mulhi(|x| + corr, recip), scale).
	if (Mag)
	{
		out[0] = VMX_FdctQuantMag<ScaleIsShift>(y0, matrix + 0);
		out[1] = VMX_FdctQuantMag<ScaleIsShift>(y1, matrix + 8);
		out[2] = VMX_FdctQuantMag<ScaleIsShift>(y2, matrix + 16);
		out[3] = VMX_FdctQuantMag<ScaleIsShift>(y3, matrix + 24);
		out[4] = VMX_FdctQuantMag<ScaleIsShift>(y4, matrix + 32);
		out[5] = VMX_FdctQuantMag<ScaleIsShift>(y5, matrix + 40);
		out[6] = VMX_FdctQuantMag<ScaleIsShift>(y6, matrix + 48);
		out[7] = VMX_FdctQuantMag<ScaleIsShift>(y7, matrix + 56);
		return;
	}
	y0 = VMX_FdctQuant<ScaleIsShift>(y0, matrix + 0);
	y1 = VMX_FdctQuant<ScaleIsShift>(y1, matrix + 8);
	y2 = VMX_FdctQuant<ScaleIsShift>(y2, matrix + 16);
	y3 = VMX_FdctQuant<ScaleIsShift>(y3, matrix + 24);
	y4 = VMX_FdctQuant<ScaleIsShift>(y4, matrix + 32);
	y5 = VMX_FdctQuant<ScaleIsShift>(y5, matrix + 40);
	y6 = VMX_FdctQuant<ScaleIsShift>(y6, matrix + 48);
	y7 = VMX_FdctQuant<ScaleIsShift>(y7, matrix + 56);

	if (!Zig)
	{
		out[0] = y0; out[1] = y1; out[2] = y2; out[3] = y3; out[4] = y4; out[5] = y5; out[6] = y6; out[7] = y7;
		return;
	}
	VMX_ZigzagBlock(y0, y1, y2, y3, y4, y5, y6, y7, out);
}

template <int ShiftCol>
static VMX_FORCEINLINE void VMX_FdctCol(int16x8_t x0, int16x8_t x1, int16x8_t x2, int16x8_t x3,
	int16x8_t x4, int16x8_t x5, int16x8_t x6, int16x8_t x7, int16x8_t* r)
{
	// Column pass (vertical 1-D DCT, one column per lane).
	int16x8_t x0m7 = vqsubq_s16(x0, x7);
	int16x8_t x07 = vqaddq_s16(x7, x0);
	int16x8_t x2m5 = vqsubq_s16(x2, x5);
	int16x8_t x25 = vqaddq_s16(x5, x2);
	int16x8_t x3m4 = vqsubq_s16(x3, x4);
	int16x8_t x34 = vqaddq_s16(x4, x3);
	int16x8_t x1m6 = vqsubq_s16(x1, x6);
	int16x8_t x16 = vqaddq_s16(x6, x1);

	int16x8_t tm03 = vqsubq_s16(x07, x34);
	int16x8_t tm12 = vqsubq_s16(x16, x25);
	x34 = vqaddq_s16(x34, x34);
	x25 = vqaddq_s16(x25, x25);
	int16x8_t tp03 = vqaddq_s16(x34, tm03);
	int16x8_t tp12 = vqaddq_s16(x25, tm12);

	x2m5 = vshlq_n_s16(x2m5, ShiftCol + 1);
	x1m6 = vshlq_n_s16(x1m6, ShiftCol + 1);
	tp03 = vshlq_n_s16(tp03, ShiftCol);
	tp12 = vshlq_n_s16(tp12, ShiftCol);
	tm03 = vshlq_n_s16(tm03, ShiftCol);
	tm12 = vshlq_n_s16(tm12, ShiftCol);
	x3m4 = vshlq_n_s16(x3m4, ShiftCol);
	x0m7 = vshlq_n_s16(x0m7, ShiftCol);

	int16x8_t r4 = vqsubq_s16(tp03, tp12);
	int16x8_t diff = vqsubq_s16(x1m6, x2m5);
	tp12 = vqaddq_s16(tp12, tp12);
	x2m5 = vqaddq_s16(x2m5, x2m5);
	int16x8_t r0 = vqaddq_s16(tp12, r4);
	int16x8_t sum = vqaddq_s16(x2m5, diff);

	const int16x8_t one = vdupq_n_s16(1);
	const int16_t tan1h = (int16_t)FDCT_TAN1 / 2;
	const int16_t tan2h = (int16_t)FDCT_TAN2 / 2;
	const int16_t tan3h = (int16_t)FDCT_TAN3 / 2;
	const int16_t sqrt2h = (int16_t)FDCT_SQRT2 / 2;

	int16x8_t r6 = vqsubq_s16(vqdmulhq_n_s16(tm03, tan2h), tm12);
	int16x8_t r2 = vqaddq_s16(vqdmulhq_n_s16(tm12, tan2h), tm03);
	int16x8_t tp65 = vorrq_s16(vqdmulhq_n_s16(sum, sqrt2h), one);
	r2 = vorrq_s16(r2, one);
	r6 = vorrq_s16(r6, one);
	int16x8_t tm65 = vqdmulhq_n_s16(diff, sqrt2h);

	int16x8_t tm465 = vqsubq_s16(x3m4, tm65);
	int16x8_t tm765 = vqsubq_s16(x0m7, tp65);
	int16x8_t tp765 = vqaddq_s16(tp65, x0m7);
	int16x8_t tp465 = vqaddq_s16(tm65, x3m4);

	int16x8_t tmp3 = vqaddq_s16(vqdmulhq_n_s16(tm465, tan3h), tm465);
	int16x8_t tmp4 = vqdmulhq_n_s16(tp465, tan1h);
	int16x8_t tmp5 = vqaddq_s16(vqdmulhq_n_s16(tm765, tan3h), tm765);
	int16x8_t tmp6 = vqdmulhq_n_s16(tp765, tan1h);

	r[0] = r0; r[2] = r2; r[4] = r4; r[6] = r6;
	r[1] = vqaddq_s16(tmp4, tp765);
	r[3] = vqsubq_s16(tm765, tmp3);
	r[5] = vqaddq_s16(tm465, tmp5);
	r[7] = vqsubq_s16(tmp6, tp465);
}

// Column pass straight from 8-bit rows, with the same results as VMX_FdctCol<SHIFT_FRW_COL> on
// the widened (and, when Center, -128 centered) rows. 8-bit input cannot saturate any stage of
// that pass, so plain arithmetic matches it, and the pair sums and differences come from the bytes
// in one widening op each. Centering cancels in every difference and only offsets r0.
template <bool Center>
static VMX_FORCEINLINE void VMX_FdctCol8(const BYTE* src, int stride, int16x8_t* r)
{
	const uint8x8_t a0 = vld1_u8(src), a1 = vld1_u8(src + stride), a2 = vld1_u8(src + 2 * stride), a3 = vld1_u8(src + 3 * stride);
	const uint8x8_t a4 = vld1_u8(src + 4 * stride), a5 = vld1_u8(src + 5 * stride), a6 = vld1_u8(src + 6 * stride), a7 = vld1_u8(src + 7 * stride);
	const int16x8_t x0m7 = vreinterpretq_s16_u16(vsubl_u8(a0, a7)), x07 = vreinterpretq_s16_u16(vaddl_u8(a0, a7));
	const int16x8_t x1m6 = vreinterpretq_s16_u16(vsubl_u8(a1, a6)), x16 = vreinterpretq_s16_u16(vaddl_u8(a1, a6));
	const int16x8_t x2m5 = vreinterpretq_s16_u16(vsubl_u8(a2, a5)), x25 = vreinterpretq_s16_u16(vaddl_u8(a2, a5));
	const int16x8_t x3m4 = vreinterpretq_s16_u16(vsubl_u8(a3, a4)), x34 = vreinterpretq_s16_u16(vaddl_u8(a3, a4));

	const int16x8_t tm03 = vshlq_n_s16(vsubq_s16(x07, x34), SHIFT_FRW_COL);
	const int16x8_t tm12 = vshlq_n_s16(vsubq_s16(x16, x25), SHIFT_FRW_COL);
	const int16x8_t tp03 = vaddq_s16(x07, x34), tp12 = vaddq_s16(x16, x25);
	const int16x8_t r4 = vshlq_n_s16(vsubq_s16(tp03, tp12), SHIFT_FRW_COL);
	const int16x8_t r0 = Center ? vmlaq_n_s16(vdupq_n_s16(-1024 * (1 << SHIFT_FRW_COL)), vaddq_s16(tp03, tp12), 1 << SHIFT_FRW_COL)
		: vshlq_n_s16(vaddq_s16(tp03, tp12), SHIFT_FRW_COL);
	const int16x8_t s1m6 = vshlq_n_s16(x1m6, SHIFT_FRW_COL + 1), s2m5 = vshlq_n_s16(x2m5, SHIFT_FRW_COL + 1);
	const int16x8_t s3m4 = vshlq_n_s16(x3m4, SHIFT_FRW_COL), s0m7 = vshlq_n_s16(x0m7, SHIFT_FRW_COL);
	const int16x8_t diff = vsubq_s16(s1m6, s2m5);
	const int16x8_t sum = vaddq_s16(s1m6, s2m5);

	const int16x8_t one = vdupq_n_s16(1);
	const int16_t tan1h = (int16_t)FDCT_TAN1 / 2;
	const int16_t tan2h = (int16_t)FDCT_TAN2 / 2;
	const int16_t tan3h = (int16_t)FDCT_TAN3 / 2;
	const int16_t sqrt2h = (int16_t)FDCT_SQRT2 / 2;

	const int16x8_t r6 = vorrq_s16(vsubq_s16(vqdmulhq_n_s16(tm03, tan2h), tm12), one);
	const int16x8_t r2 = vorrq_s16(vaddq_s16(vqdmulhq_n_s16(tm12, tan2h), tm03), one);
	const int16x8_t tp65 = vorrq_s16(vqdmulhq_n_s16(sum, sqrt2h), one);
	const int16x8_t tm65 = vqdmulhq_n_s16(diff, sqrt2h);

	const int16x8_t tm465 = vsubq_s16(s3m4, tm65);
	const int16x8_t tm765 = vsubq_s16(s0m7, tp65);
	const int16x8_t tp765 = vaddq_s16(tp65, s0m7);
	const int16x8_t tp465 = vaddq_s16(tm65, s3m4);

	const int16x8_t tmp3 = vaddq_s16(vqdmulhq_n_s16(tm465, tan3h), tm465);
	const int16x8_t tmp4 = vqdmulhq_n_s16(tp465, tan1h);
	const int16x8_t tmp5 = vaddq_s16(vqdmulhq_n_s16(tm765, tan3h), tm765);
	const int16x8_t tmp6 = vqdmulhq_n_s16(tp765, tan1h);

	r[0] = r0; r[2] = r2; r[4] = r4; r[6] = r6;
	r[1] = vaddq_s16(tmp4, tp765);
	r[3] = vsubq_s16(tm765, tmp3);
	r[5] = vaddq_s16(tm465, tmp5);
	r[7] = vsubq_s16(tmp6, tp465);
}

template <int ShiftCol, int ShiftRow, int RoundRow, bool ScaleIsShift, bool Zig = true, bool Mag = false, bool Centered = false>
static VMX_FORCEINLINE void VMX_FDCT_8X8_QUANT_ZIG_NEON(int16x8_t x0, int16x8_t x1, int16x8_t x2, int16x8_t x3,
	int16x8_t x4, int16x8_t x5, int16x8_t x6, int16x8_t x7, const uint16_t* matrix, int16x8_t* out)
{
	int16x8_t r[8];
	VMX_FdctCol<ShiftCol>(x0, x1, x2, x3, x4, x5, x6, x7, r);
	VMX_FdctRowQuantZig<ShiftRow, RoundRow, ScaleIsShift, Zig, Mag, Centered>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], matrix, out);
}
static inline void VMX_StoreFdctOut(const int16x8_t* o, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7)
{
	*out0 = vreinterpretq_m128i_s16(o[0]);
	*out1 = vreinterpretq_m128i_s16(o[1]);
	*out2 = vreinterpretq_m128i_s16(o[2]);
	*out3 = vreinterpretq_m128i_s16(o[3]);
	*out4 = vreinterpretq_m128i_s16(o[4]);
	*out5 = vreinterpretq_m128i_s16(o[5]);
	*out6 = vreinterpretq_m128i_s16(o[6]);
	*out7 = vreinterpretq_m128i_s16(o[7]);
}

template <bool ScaleIsShift, bool Zig = true, bool Mag = false, bool Centered = false>
static VMX_FORCEINLINE void VMX_FdctQuantZig8(const BYTE* src, int stride, const uint16_t* matrix, short addVal, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7)
{
	const int16x8_t vadd = vdupq_n_s16(addVal);
#define VMX_LOAD8(i) int16x8_t x##i = vqaddq_s16(vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src + (i) * stride))), vadd)
	VMX_LOAD8(0); VMX_LOAD8(1); VMX_LOAD8(2); VMX_LOAD8(3); VMX_LOAD8(4); VMX_LOAD8(5); VMX_LOAD8(6); VMX_LOAD8(7);
#undef VMX_LOAD8
	int16x8_t o[8];
	VMX_FDCT_8X8_QUANT_ZIG_NEON<SHIFT_FRW_COL, SHIFT_FRW_ROW, RND_FRW_ROW, ScaleIsShift, Zig, Mag, Centered>(x0, x1, x2, x3, x4, x5, x6, x7, matrix, o);
	VMX_StoreFdctOut(o, out0, out1, out2, out3, out4, out5, out6, out7);
}

template <bool ScaleIsShift>
static VMX_FORCEINLINE void VMX_FdctQuantZig16(const BYTE* src, int stride, const uint16_t* matrix, short addVal, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7)
{
	const int16x8_t vadd = vdupq_n_s16(addVal);
	//Shift down by 6 bits, as actual DCT range is between -512 and +512
#define VMX_LOAD16(i) int16x8_t x##i = vqaddq_s16(vreinterpretq_s16_u16(vshrq_n_u16(vld1q_u16((const uint16_t*)(src + (i) * stride)), 6)), vadd)
	VMX_LOAD16(0); VMX_LOAD16(1); VMX_LOAD16(2); VMX_LOAD16(3); VMX_LOAD16(4); VMX_LOAD16(5); VMX_LOAD16(6); VMX_LOAD16(7);
#undef VMX_LOAD16
	int16x8_t o[8];
	VMX_FDCT_8X8_QUANT_ZIG_NEON<SHIFT_FRW_COL10, SHIFT_FRW_ROW10, RND_FRW_ROW10, ScaleIsShift>(x0, x1, x2, x3, x4, x5, x6, x7, matrix, o);
	VMX_StoreFdctOut(o, out0, out1, out2, out3, out4, out5, out6, out7);
}

//Forward DCT8x8 + Quantize + ZigZag. The encode loops prepare the matrix once
//per slice and call VMX_FdctQuantZig8 directly; this entry point prepares it
//per call.
void VMX_FDCT_8X8_QUANT_ZIG_128(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7) {
	VMX_FdctMatrixNeon prep;
	VMX_PrepareFdctMatrixNeon(matrix, prep);
	if (prep.scaleIsShift) VMX_FdctQuantZig8<true>(src, stride, prep.m, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
	else VMX_FdctQuantZig8<false>(src, stride, prep.m, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
}

//16-Bit Forward DCT8x8 + Quantize + ZigZag. Source is 16-bit unsigned values
void VMX_FDCT_8X8_QUANT_ZIG_128_16(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7) {
	VMX_FdctMatrixNeon prep;
	VMX_PrepareFdctMatrixNeon(matrix, prep);
	if (prep.scaleIsShift) VMX_FdctQuantZig16<true>(src, stride, prep.m, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
	else VMX_FdctQuantZig16<false>(src, stride, prep.m, addVal, out0, out1, out2, out3, out4, out5, out6, out7);
}

// Nonzero-coefficient bitmap of one zigzagged block, DC bit cleared.
static inline uint64_t VMX_AcMask(int16x8_t a0, int16x8_t a1, int16x8_t a2, int16x8_t a3,
	int16x8_t a4, int16x8_t a5, int16x8_t a6, int16x8_t a7)
{
	const uint8x16_t w = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL));
#define VMX_NZ(a, b) vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(a, a)), vreinterpretq_u8_u16(vtstq_s16(b, b))), w)
	uint8x16_t lo = vpaddq_u8(VMX_NZ(a0, a1), VMX_NZ(a2, a3));
	uint8x16_t hi = vpaddq_u8(VMX_NZ(a4, a5), VMX_NZ(a6, a7));
#undef VMX_NZ
	uint8x16_t v = vpaddq_u8(lo, hi);
	v = vpaddq_u8(v, v);
	return vgetq_lane_u64(vreinterpretq_u64_u8(v), 0) & ~1ULL;
}


// Nonzero bitmap in zigzag order of an unzigzagged block, DC bit cleared.
// zzStore and bitWeight: kZzStore and the weights 1, 2, 4 .. 128 twice, or null for the tables.
static inline uint64_t VMX_AcMaskNat(int16x8_t y0, int16x8_t y1, int16x8_t y2, int16x8_t y3,
	int16x8_t y4, int16x8_t y5, int16x8_t y6, int16x8_t y7, const uint8_t* zzStore = nullptr, const uint8_t* bitWeight = nullptr)
{
	const uint8x16_t w = bitWeight ? vld1q_u8(bitWeight) : vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL));
	if (!zzStore) zzStore = kZzStore;
#define VMX_NB(a, b) vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(a, a)), vreinterpretq_u8_u16(vtstq_s16(b, b)))
	const uint8x16x4_t nb = { { VMX_NB(y0, y1), VMX_NB(y2, y3), VMX_NB(y4, y5), VMX_NB(y6, y7) } };
#undef VMX_NB
	uint8x16_t z0 = vandq_u8(vqtbl4q_u8(nb, vld1q_u8(zzStore)), w);
	uint8x16_t z1 = vandq_u8(vqtbl4q_u8(nb, vld1q_u8(zzStore + 16)), w);
	uint8x16_t z2 = vandq_u8(vqtbl4q_u8(nb, vld1q_u8(zzStore + 32)), w);
	uint8x16_t z3 = vandq_u8(vqtbl4q_u8(nb, vld1q_u8(zzStore + 48)), w);
	uint8x16_t v = vpaddq_u8(vpaddq_u8(z0, z1), vpaddq_u8(z2, z3));
	v = vpaddq_u8(v, v);
	return vgetq_lane_u64(vreinterpretq_u64_u8(v), 0) & ~1ULL;
}

// Same from the 2 * |q| + (q >= 0) values of VMX_FdctQuantMag: nonzero where the value is above 1.
static inline uint64_t VMX_AcMaskMag(int16x8_t y0, int16x8_t y1, int16x8_t y2, int16x8_t y3,
	int16x8_t y4, int16x8_t y5, int16x8_t y6, int16x8_t y7, const uint8_t* zzStore = nullptr, const uint8_t* bitWeight = nullptr)
{
	const int16x8_t hiBits = vdupq_n_s16(-2);
	return VMX_AcMaskNat(vandq_s16(y0, hiBits), vandq_s16(y1, hiBits), vandq_s16(y2, hiBits), vandq_s16(y3, hiBits),
		vandq_s16(y4, hiBits), vandq_s16(y5, hiBits), vandq_s16(y6, hiBits), vandq_s16(y7, hiBits), zzStore, bitWeight);
}

static inline uint64_t VMX_BitReverse64(uint64_t v)
{
#if defined(__clang__)
	return __builtin_bitreverse64(v);
#else
	return VMX_BUFFERSWAP(vget_lane_u64(vreinterpret_u64_u8(vrbit_u8(vcreate_u8(v))), 0));
#endif
}

// EncodeDC + EmitBits32 with no branch: a zero difference is written as 11. The code is preceded
// by run (at most 12) more "11" codes for earlier blocks with a zero difference; run is cleared.
#define VMX_EncodeDCRun(data, dv, run) { \
	const int dv_ = (dv); \
	const uint32_t in_ = (uint32_t)(Get2MagSign(dv_) + 1); \
	const int len_ = dv_ ? 63 - 2 * (int)__lzcnt(in_) : 2; \
	const buffer_t code_ = dv_ ? (buffer_t)in_ : 3; \
	data.BitsLeft -= len_ + 2 * (int)(run); \
	data.Temp |= (code_ | ((((buffer_t)1 << (2 * (run))) - 1) << len_)) << (data.BitsLeft & 63); \
	run = 0; \
	EmitBitsMax(data); \
}

// One (zero run, value) pair in a single write.
#define EncodeRunValue(data, v) { \
	zeroLut = GolombZeroCodeLut[nz]; \
	const uint32_t vv = (uint16_t)(v); \
	const int vlen = 63 - 2 * (int)__lzcnt(vv); \
	data.BitsLeft -= zeroLut.length + vlen; \
	data.Temp |= (((buffer_t)zeroLut.value << vlen) | vv) << (data.BitsLeft & 63); \
}

// Flush whole bytes after every symbol. This has no branch to mispredict (EmitBits32 does, on busy
// content) and the bytes written are the same.
#define EmitBitsAC EmitBitsMax

// Column pass for 4:2:0 chroma whose rows are each repeated twice: [a,a,b,b,c,c,d,d].
// Same results as the generic 8-bit column pass, which cannot saturate for inputs 0..255.
static inline void VMX_FdctColDup(const BYTE* src, int stride, int16x8_t r[8])
{
	uint8x8_t a = vld1_u8(src), b = vld1_u8(src + stride), c = vld1_u8(src + 2 * stride), d = vld1_u8(src + 3 * stride);
	const int16x8_t one = vdupq_n_s16(1);
	int16x8_t e = vreinterpretq_s16_u16(vaddl_u8(a, d)), f = vreinterpretq_s16_u16(vaddl_u8(b, c));
	int16x8_t x = vreinterpretq_s16_u16(vsubl_u8(a, d)), y = vreinterpretq_s16_u16(vsubl_u8(b, c));
	int16x8_t m = vshlq_n_s16(vsubq_s16(e, f), 3);
	int16x8_t t = vqdmulhq_n_s16(m, (int16_t)FDCT_TAN2 / 2);
	r[0] = vshlq_n_s16(vaddq_s16(e, f), 4);
	r[2] = vorrq_s16(vaddq_s16(t, m), one);
	r[4] = vdupq_n_s16(0);
	r[6] = vorrq_s16(vsubq_s16(t, m), one);
	int16x8_t p = vorrq_s16(vqdmulhq_n_s16(vshlq_n_s16(vaddq_s16(x, y), 4), (int16_t)FDCT_SQRT2 / 2), one);
	int16x8_t q = vqdmulhq_n_s16(vshlq_n_s16(vsubq_s16(x, y), 4), (int16_t)FDCT_SQRT2 / 2);
	x = vshlq_n_s16(x, 3);
	y = vshlq_n_s16(y, 3);
	int16x8_t h = vsubq_s16(y, q), k = vsubq_s16(x, p), u = vaddq_s16(x, p), v = vaddq_s16(y, q);
	r[1] = vaddq_s16(vqdmulhq_n_s16(v, (int16_t)FDCT_TAN1 / 2), u);
	r[3] = vsubq_s16(k, vaddq_s16(vqdmulhq_n_s16(h, (int16_t)FDCT_TAN3 / 2), h));
	r[5] = vaddq_s16(h, vaddq_s16(vqdmulhq_n_s16(k, (int16_t)FDCT_TAN3 / 2), k));
	r[7] = vsubq_s16(vqdmulhq_n_s16(u, (int16_t)FDCT_TAN1 / 2), v);
}

template <bool ScaleIsShift, bool Zig = true, bool Mag = false>
static VMX_FORCEINLINE void VMX_FdctDup(const BYTE* src, int stride, const uint16_t* matrix, __m128i* out0, __m128i* out1, __m128i* out2, __m128i* out3, __m128i* out4, __m128i* out5, __m128i* out6, __m128i* out7)
{
	int16x8_t r[8], o[8];
	VMX_FdctColDup(src, stride, r);
	VMX_FdctRowQuantZig<SHIFT_FRW_ROW, RND_FRW_ROW, ScaleIsShift, Zig, Mag>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], matrix, o);
	VMX_StoreFdctOut(o, out0, out1, out2, out3, out4, out5, out6, out7);
}

// True when the bounds of VMX_PrepareFdctMatrixNeon show that the row pass would quantize every
// AC coefficient of the block to zero.
static VMX_FORCEINLINE bool VMX_AcIsZero(const int16x8_t* r, const VMX_FdctMatrixNeon& prep)
{
	const int16x8_t m = vmaxq_s16(vmaxq_s16(vmaxq_s16(vqabsq_s16(r[1]), vqabsq_s16(r[2])), vmaxq_s16(vqabsq_s16(r[3]), vqabsq_s16(r[4]))),
		vmaxq_s16(vmaxq_s16(vqabsq_s16(r[5]), vqabsq_s16(r[6])), vqabsq_s16(r[7])));
	const int range = (int)vmaxvq_s16(r[0]) - (int)vminvq_s16(r[0]);
	return ((int)vmaxvq_s16(m) <= prep.zeroM) & (range <= prep.zeroR);
}

// The row pass and quantizer (Mag, Centered) for a block whose column pass rows 4-7 quantize to
// zero in every column (see halfZ): lanes 4-7 of out are then 0. Rows 0-3 travel as half vectors
// and two outputs share each vector, so every instruction does the work of two in the full pass:
// a 4x8 transpose leaves [x0|x4], [x2|x6], [x1|x5] and [x3|x7] (x a column, lanes rows 0-3),
// 64-bit zips pair them as [x0|x1], [x7|x6], [x3|x2] and [x4|x5] for the butterflies, and the
// outputs come out as [y0|y4], [y2|y6], [y1|y3] and [y5|y7]. The sums are the full pass's.
template <bool ScaleIsShift, bool DcBias>
static VMX_FORCEINLINE void VMX_FdctRowQuantHalf(int16x8_t r0, int16x8_t r1, int16x8_t r2, int16x8_t r3,
	const uint16_t* mh, int16x8_t* out, const int16_t (*rowHalf)[8] = kFdctRowHalf)
{
	const int16x8_t t0 = vtrn1q_s16(r0, r1), t1 = vtrn2q_s16(r0, r1);
	const int16x8_t t2 = vtrn1q_s16(r2, r3), t3 = vtrn2q_s16(r2, r3);
	const int32x4_t q0 = vtrn1q_s32(vreinterpretq_s32_s16(t0), vreinterpretq_s32_s16(t2));
	const int32x4_t q2 = vtrn2q_s32(vreinterpretq_s32_s16(t0), vreinterpretq_s32_s16(t2));
	const int32x4_t q1 = vtrn1q_s32(vreinterpretq_s32_s16(t1), vreinterpretq_s32_s16(t3));
	const int32x4_t q3 = vtrn2q_s32(vreinterpretq_s32_s16(t1), vreinterpretq_s32_s16(t3));
	const int16x8_t x01 = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s32(q0), vreinterpretq_s64_s32(q1)));
	const int16x8_t x76 = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s32(q3), vreinterpretq_s64_s32(q2)));
	const int16x8_t x32 = vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s32(q3), vreinterpretq_s64_s32(q2)));
	const int16x8_t x45 = vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s32(q0), vreinterpretq_s64_s32(q1)));
	const int16x8_t s01 = vqaddq_s16(x01, x76), d01 = vqsubq_s16(x01, x76);
	const int16x8_t s32 = vqaddq_s16(x32, x45), d32 = vqsubq_s16(x32, x45);
	const int16x8_t e01 = vaddq_s16(s01, s32), f01 = vsubq_s16(s01, s32);

	const int32x4_t round = vdupq_n_s32(RND_FRW_ROW);
	const int16x8_t N = vld1q_s16(rowHalf[0]);
	const int16x8_t AB = vld1q_s16(rowHalf[1]), BA = vld1q_s16(rowHalf[2]);
	const int16x8_t K13 = vld1q_s16(rowHalf[3]), K75 = vld1q_s16(rowHalf[4]);
	const int16x8_t K37 = vld1q_s16(rowHalf[5]), K51 = vld1q_s16(rowHalf[6]);

	const int32x4_t p0 = vaddq_s32(vmull_s16(vget_low_s16(e01), vget_low_s16(N)), round);
	const int32x4_t p1 = vmull_high_s16(e01, N);
	int16x8_t y04 = vsubhn_high_s32(vaddhn_s32(p0, p1), p0, p1);
	if (DcBias) y04 = vaddq_s16(y04, vsetq_lane_s16(16384, vdupq_n_s16(0), 0));
	const int32x4_t a2 = vmlal_high_s16(vmull_s16(vget_low_s16(f01), vget_low_s16(AB)), f01, AB);
	const int32x4_t a6 = vmlsl_high_s16(vmull_s16(vget_low_s16(f01), vget_low_s16(BA)), f01, BA);
	const int16x8_t y26 = vaddhn_high_s32(vaddhn_s32(a2, round), a6, round);
	int32x4_t a1 = vmull_s16(vget_low_s16(d01), vget_low_s16(K13));
	int32x4_t a3 = vmull_s16(vget_low_s16(d01), vget_low_s16(K37));
	int32x4_t a5 = vmull_s16(vget_low_s16(d01), vget_low_s16(K51));
	int32x4_t a7 = vmull_s16(vget_low_s16(d01), vget_low_s16(K75));
	a1 = vmlal_high_s16(a1, d01, K13); a3 = vmlsl_high_s16(a3, d01, K37);
	a5 = vmlsl_high_s16(a5, d01, K51); a7 = vmlsl_high_s16(a7, d01, K75);
	a1 = vmlal_s16(a1, vget_low_s16(d32), vget_low_s16(K75)); a3 = vmlsl_s16(a3, vget_low_s16(d32), vget_low_s16(K51));
	a5 = vmlal_s16(a5, vget_low_s16(d32), vget_low_s16(K37)); a7 = vmlsl_s16(a7, vget_low_s16(d32), vget_low_s16(K13));
	a1 = vmlal_high_s16(a1, d32, K75); a3 = vmlsl_high_s16(a3, d32, K51);
	a5 = vmlal_high_s16(a5, d32, K37); a7 = vmlal_high_s16(a7, d32, K13);
	const int16x8_t y13 = vaddhn_high_s32(vaddhn_s32(a1, round), a3, round);
	const int16x8_t y57 = vaddhn_high_s32(vaddhn_s32(a5, round), a7, round);

	const int16x8_t q04 = VMX_FdctQuantMag<ScaleIsShift>(y04, mh + 0);
	const int16x8_t q26 = VMX_FdctQuantMag<ScaleIsShift>(y26, mh + 8);
	const int16x8_t q13 = VMX_FdctQuantMag<ScaleIsShift>(y13, mh + 16);
	const int16x8_t q57 = VMX_FdctQuantMag<ScaleIsShift>(y57, mh + 24);
	const int16x4_t z4 = vdup_n_s16(0);
	const int16x8_t z8 = vdupq_n_s16(0);
	out[0] = vcombine_s16(vget_low_s16(q04), z4); out[4] = vextq_s16(q04, z8, 4);
	out[2] = vcombine_s16(vget_low_s16(q26), z4); out[6] = vextq_s16(q26, z8, 4);
	out[1] = vcombine_s16(vget_low_s16(q13), z4); out[3] = vextq_s16(q13, z8, 4);
	out[5] = vcombine_s16(vget_low_s16(q57), z4); out[7] = vextq_s16(q57, z8, 4);
}

// True when rows 4-7 of the column pass pass the bounds of halfZ.
static VMX_FORCEINLINE bool VMX_RowsHighZero(const int16x8_t* r, const VMX_FdctMatrixNeon& prep)
{
	const uint16x8_t big = vorrq_u16(
		vorrq_u16(vcgtq_s16(vqabsq_s16(r[4]), vld1q_s16(prep.halfZ[0])), vcgtq_s16(vqabsq_s16(r[5]), vld1q_s16(prep.halfZ[1]))),
		vorrq_u16(vcgtq_s16(vqabsq_s16(r[6]), vld1q_s16(prep.halfZ[2])), vcgtq_s16(vqabsq_s16(r[7]), vld1q_s16(prep.halfZ[3]))));
	return vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(big, 4)), 0) == 0;
}

// The quantized DC alone, as the row pass computes it: y0 = (n * (s0 + s1 + s2 + s3) + round) >> 16
// with n = 16384 in row 0 and s the saturated pair sums of the column pass's first row.
template <bool ScaleIsShift>
static VMX_FORCEINLINE short VMX_DcOnly(int16x8_t r0, const uint16_t* matrix)
{
	int16x8_t rev = vrev64q_s16(r0);
	rev = vextq_s16(rev, rev, 4);
	const int32_t sum = vaddlv_s16(vget_low_s16(vqaddq_s16(r0, rev)));
	const int16_t y0 = (int16_t)((sum * 16384 + RND_FRW_ROW) >> 16);
	return vgetq_lane_s16(VMX_FdctQuant<ScaleIsShift>(vdupq_n_s16(y0), matrix), 0);
}

// Transform and quantize one 8-bit block for the encode loop. Returns true, with the quantized DC
// in dcq and out untouched, when every AC coefficient is zero.
// Chroma: 0..255 samples with no addVal (the U and V planes), centered here before the row pass.
template <bool DupRows, bool ScaleIsShift, bool Mag, bool Centered, bool Chroma>
static VMX_FORCEINLINE bool VMX_FdctEncode8(const BYTE* src, int stride, const VMX_FdctMatrixNeon& prep, int16x8_t* out, short& dcq, bool tryZero,
	bool tryHalf, bool& halfHit)
{
	int16x8_t r[8];
	if (DupRows) VMX_FdctColDup(src, stride, r);
	// Chroma planes have no addVal; luma and alpha are centered by -128.
	else VMX_FdctCol8<!Chroma>(src, stride, r);
	if (tryZero && VMX_AcIsZero(r, prep))
	{
		dcq = VMX_DcOnly<ScaleIsShift>(r[0], prep.m);
		return true;
	}
	// Chroma is 0..255 with no addVal. Centering it here, after the zero test and DcOnly that
	// want the plain r0, lets it use the 16-bit even sums of the luma row pass. Both column passes
	// are linear and cannot saturate on 8-bit input, and r0 is the sample sum << 3, so only r0
	// moves (by 8 * 128 * 8 = 8192 in every lane). In the row pass only lane 0 of the s sums moves,
	// by 16384 each. The even differences cancel it exactly, and out0 lane 0 drops by
	// (16384 * 4 * 16384) >> 16 = 16384 with no rounding change, which DcBias adds back.
	// r0 stays in -8192..8128, the range luma has, so the 16-bit sums cannot wrap.
	if (Chroma) r[0] = vsubq_s16(r[0], vdupq_n_s16(8192));
	if (Mag && (Centered || Chroma) && tryHalf && VMX_RowsHighZero(r, prep))
	{
		halfHit = true;
		VMX_FdctRowQuantHalf<ScaleIsShift, Chroma>(r[0], r[1], r[2], r[3], prep.mh, out, prep.rowHalf);
		return false;
	}
	VMX_FdctRowQuantZig<SHIFT_FRW_ROW, RND_FRW_ROW, ScaleIsShift, false, Mag, Centered || Chroma, Chroma>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], prep.m, out, prep.rowConst);
	return false;
}

#if defined(_MSC_VER) && !defined(__clang__)
#define VMX_PREFETCH(p) __prefetch(p)
#else
#define VMX_PREFETCH(p) __builtin_prefetch(p)
#endif

// The encode loops read 8 rows at once, more streams than a little core follows on its own, and an
// in-order core stops at the first miss. Ask for the next cache line of every row ahead of its use.
template <int Rows>
static VMX_FORCEINLINE void VMX_PrefetchRows(const BYTE* src, int stride)
{
	for (int i = 0; i < Rows; i++) VMX_PREFETCH(src + i * stride + 64);
}

// Flat blocks (one sample value in all 64 positions) are common in graphics and in opaque alpha. The
// quantizer matrix and addVal are fixed within one call of an encode loop, so the transform of a flat
// block depends only on its value. The loops keep the DC of the last flat block that had no AC
// coefficients, and write a block with the same value without transforming it. The first samples reject
// nearly every block of natural content. Returns the sample value of a flat block, or -1.
template <int Rows>
static VMX_FORCEINLINE int VMX_FlatBlockKey8(const BYTE* src, int stride)
{
	uint64_t first;
	memcpy(&first, src, 8);
	if (first != (first & 0xFF) * 0x0101010101010101ULL) return -1;
	uint64_t diff = 0;
	for (int i = 1; i < Rows; i++)
	{
		uint64_t r;
		memcpy(&r, src + i * stride, 8);
		diff |= r ^ first;
	}
	return diff ? -1 : (int)(first & 0xFF);
}

// Same for a 16-bit block (8 samples of 2 bytes per row).
static VMX_FORCEINLINE int VMX_FlatBlockKey16(const BYTE* src, int stride)
{
	uint64_t first;
	memcpy(&first, src, 8);
	if (first != (first & 0xFFFF) * 0x0001000100010001ULL) return -1;
	uint64_t diff = 0;
	for (int i = 0; i < 8; i++)
	{
		uint64_t a, b;
		memcpy(&a, src + i * stride, 8);
		memcpy(&b, src + i * stride + 8, 8);
		diff |= (a ^ first) | (b ^ first);
	}
	return diff ? -1 : (int)(first & 0xFFFF);
}

// Position helpers for VMX_EncodeAcValues: an index into zzStore for a natural block, a pointer
// into TempBlock for one already in zigzag order.
static VMX_FORCEINLINE short VMX_AcValue(const short* block, const uint8_t* zz, size_t i) { return block[zz[i]]; }
static VMX_FORCEINLINE short VMX_AcValue(const short*, const uint8_t*, const short* p) { return *p; }
template <bool Natural> static VMX_FORCEINLINE typename std::conditional<Natural, size_t, short*>::type VMX_AcStart(short* block);
template <> VMX_FORCEINLINE size_t VMX_AcStart<true>(short*) { return 0; }
template <> VMX_FORCEINLINE short* VMX_AcStart<false>(short* block) { return block; }
static VMX_FORCEINLINE short* VMX_AcEnd(short* block, size_t i) { return block + i; }
static VMX_FORCEINLINE short* VMX_AcEnd(short*, short* p) { return p; }

// Write the AC values of one block whose nonzero bitmap (zigzag order, DC bit clear) is mIndex.
// Natural: TempBlock is in row pass order and is read through zzStore; else in zigzag order.
// Returns the position after the last value written.
template <bool Natural>
static VMX_FORCEINLINE short* VMX_EncodeAcValues(VMX_SLICE_DATA& dataAC, uint32_t& numZeros, short* TempBlock, uint64_t mIndex,
	const uint8_t* zzStore = kZzStore)
{
	// A zigzag block is walked with a pointer, which folds into post-increment loads. A natural
	// block is walked by zigzag position instead: the pointer would need a subtract and a shift
	// per value to find its zzStore entry.
	using Pos = typename std::conditional<Natural, size_t, short*>::type;
#define VMX_AC_VALUE(p) VMX_AcValue(TempBlock, zzStore, (p))
	uint64_t nz;
	uint32_t bc;
	Pos pos = VMX_AcStart<Natural>(TempBlock);

	// Walk the bitmap from the top so each run is a single clz.
	mIndex = VMX_BitReverse64(mIndex);
	nz = __lzcnt64(mIndex);
	numZeros += nz;
	pos += nz;
	{
		// The pending zero run and the first value usually fit together in what the last
		// EmitBitsAC left free (at least 57 bits), so they go out with one emit. The value is
		// nonzero, so its code length 63 - 2 * clz is GolombLengthLut's.
		const uint32_t v0 = (uint16_t)VMX_AC_VALUE(pos);
		const int l0 = 63 - 2 * (int)__lzcnt(v0);
		if (numZeros)
		{
			bc = 32 - __lzcnt(numZeros);
			// BitsLeftLookup[b] is 1 << (b - 1); b is at least 57 here.
			dataAC.Temp |= (buffer_t)1 << ((dataAC.BitsLeft - 1) & 63);
			dataAC.BitsLeft -= bc + bc;
			dataAC.Temp |= (buffer_t)numZeros << (dataAC.BitsLeft & 63);
			numZeros = 0;
			if (l0 >= dataAC.BitsLeft) EmitBitsAC(dataAC);
		}
		dataAC.BitsLeft -= l0;
		dataAC.Temp |= (buffer_t)v0 << (dataAC.BitsLeft & 63);
	}
	pos++;
	mIndex <<= nz;
	mIndex <<= 1;
	EmitBitsAC(dataAC);
	while (mIndex)
	{
		nz = __lzcnt64(mIndex);
		pos += nz;
		// Two (zero run, value) pairs in one write when they fit in 56 bits; EmitBitsAC
		// always leaves at least 57 free.
		const GolombZeroCodeLookup z1 = GolombZeroCodeLut[nz];
		const uint32_t v1 = (uint16_t)VMX_AC_VALUE(pos);
		const int l1v = 63 - 2 * (int)__lzcnt(v1);
		const int len1 = z1.length + l1v;
		const uint64_t c1 = ((uint64_t)z1.value << l1v) | v1;
		pos++;
		mIndex <<= nz + 1;
		if (mIndex)
		{
			uint64_t nz2 = __lzcnt64(mIndex);
			const GolombZeroCodeLookup z2 = GolombZeroCodeLut[nz2];
			const uint32_t v2 = (uint16_t)VMX_AC_VALUE(pos + nz2);
			const int l2v = 63 - 2 * (int)__lzcnt(v2);
			const int len2 = z2.length + l2v;
			if (len1 + len2 <= 56)
			{
				const uint64_t c2 = ((uint64_t)z2.value << l2v) | v2;
				pos += nz2 + 1;
				mIndex <<= nz2 + 1;
				dataAC.BitsLeft -= len1 + len2;
				dataAC.Temp |= ((c1 << len2) | c2) << (dataAC.BitsLeft & 63);
				EmitBitsAC(dataAC);
				continue;
			}
		}
		dataAC.BitsLeft -= len1;
		dataAC.Temp |= c1 << (dataAC.BitsLeft & 63);
		EmitBitsAC(dataAC);
	}
#undef VMX_AC_VALUE
	return VMX_AcEnd(TempBlock, pos);
}

// Nonzero AC count above which a block is zigzagged in registers before the entropy pass.
#ifndef VMX_ZZ_DENSE
#define VMX_ZZ_DENSE 12
#endif

// Mag: the transform hands back value codes (VMX_FdctQuantMag) in place of coefficients.
// Centered: luma, where the row pass can use its 16-bit even sums. Chroma: see VMX_FdctEncode8.
// Kept out of line: with all eight variants inlined into VMX_EncodePlane8 the luma loop came out
// about 1% slower on Neoverse-N2.
template <bool DupRows, bool ScaleIsShift, bool Mag, bool Centered, bool Chroma>
static VMX_ARM_NOINLINE void VMX_EncodePlane8Blocks(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s, const VMX_FdctMatrixNeon& fdctMatrix)
{
	VMX_PLANE plane = *pPlane;

	//int width = plane.Size.width;
	int height = VMX_SLICE_HEIGHT;
	short dcPred = 0;
	short dc = 0;
	BYTE* src = plane.Data + s->Offset[plane.Index];
	int stride = plane.Stride;

	uint32_t numZeros = 0;
	uint64_t mIndex = 0;
	uint32_t input = 0;
	uint32_t bc = 0;

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;

	int dcshift = instance->DCShift;
	int dcround = 0;
	if (dcshift) dcround = 1 << (dcshift - 1);

	const uint16_t* matrix = fdctMatrix.m;

	uint64_t nz;
	short* pos = TempBlock;
	short* end;

	GolombZeroCodeLookup zeroLut;
	int flatKey = -1;
	short flatDc = 0;
	// Flat blocks that repeat the previous DC each code as the 2-bit "11". Up to 12 of them are
	// counted here and written in front of the next DC code: 24 + 31 bits fit in one write.
	uint32_t dcZeroRun = 0;
	int zeroScore = 0;
	unsigned zeroProbe = 0;
	int halfScore = 0;
	unsigned halfProbe = 0;

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 8)
		{
			__m128i a0, a1, a2, a3, a4, a5, a6, a7;
			if ((x & 63) == 0) VMX_PrefetchRows<DupRows ? 4 : 8>(src, stride);
			const int key = VMX_FlatBlockKey8<DupRows ? 4 : 8>(src, stride);
			src += 8;
			if (key >= 0 && key == flatKey)
			{
				if (flatDc == dcPred && dcZeroRun < 12)
				{
					dcZeroRun++;
					numZeros += 64;
					continue;
				}
				VMX_EncodeDCRun(dataDC, (flatDc - dcPred), dcZeroRun);
				dcPred = flatDc;
				numZeros += 64;
				continue;
			}
			int16x8_t o[8];
			short dcq;
			// The zero test pays off where blocks without AC are common (smooth or lower quality
			// images) and costs a little where they are rare. A score of recent outcomes decides
			// when to run it, and a probe every 32 blocks notices when they come back.
			const bool tryZero = zeroScore >= 0 || ++zeroProbe >= 32;
			if (tryZero) zeroProbe = 0;
			// The half row pass (rows 4-7 of the column pass quantize to zero) pays off where most
			// blocks pass its test. In noisy content, luma and 4:2:2 chroma, many fail, and the test
			// and its unpredictable branch then cost more than the passing blocks save, so a score
			// decides here too. A passing luma block saves more, so it counts twice.
			const bool tryHalf = halfScore >= 0 || ++halfProbe >= 32;
			if (tryHalf) halfProbe = 0;
			bool halfHit = false;
			const bool zeroAc = VMX_FdctEncode8<DupRows, ScaleIsShift, Mag, Centered, Chroma>(src - 8, stride, fdctMatrix, o, dcq, tryZero, tryHalf, halfHit);
			if (tryHalf && !zeroAc)
			{
				const int score = halfScore + (halfHit ? (Chroma ? 1 : 2) : -1);
				halfScore = score > 16 ? 16 : score < -16 ? -16 : score;
			}
			if (tryZero)
			{
				const int score = zeroScore + (zeroAc ? 3 : -1);
				zeroScore = score > 16 ? 16 : score < -16 ? -16 : score;
			}
			if (zeroAc)
			{
				dc = dcq;
				mIndex = 0;
			}
			else
			{
			a0 = vreinterpretq_m128i_s16(o[0]); a1 = vreinterpretq_m128i_s16(o[1]); a2 = vreinterpretq_m128i_s16(o[2]); a3 = vreinterpretq_m128i_s16(o[3]);
			a4 = vreinterpretq_m128i_s16(o[4]); a5 = vreinterpretq_m128i_s16(o[5]); a6 = vreinterpretq_m128i_s16(o[6]); a7 = vreinterpretq_m128i_s16(o[7]);
			if (Mag)
			{
				const int v0 = (uint16_t)_mm_extract_epi16(a0, 0);
				dc = (short)((v0 & 1) ? (v0 >> 1) : -(v0 >> 1));
				mIndex = VMX_AcMaskMag(vreinterpretq_s16_m128i(a0), vreinterpretq_s16_m128i(a1), vreinterpretq_s16_m128i(a2), vreinterpretq_s16_m128i(a3),
					vreinterpretq_s16_m128i(a4), vreinterpretq_s16_m128i(a5), vreinterpretq_s16_m128i(a6), vreinterpretq_s16_m128i(a7), fdctMatrix.zzStore, fdctMatrix.bitWeight);
			}
			else
			{
				dc = _mm_extract_epi16(a0, 0);
				mIndex = VMX_AcMaskNat(vreinterpretq_s16_m128i(a0), vreinterpretq_s16_m128i(a1), vreinterpretq_s16_m128i(a2), vreinterpretq_s16_m128i(a3),
					vreinterpretq_s16_m128i(a4), vreinterpretq_s16_m128i(a5), vreinterpretq_s16_m128i(a6), vreinterpretq_s16_m128i(a7), fdctMatrix.zzStore, fdctMatrix.bitWeight);
			}
			}
			dc += dcround;
			dc >>= dcshift;

			VMX_EncodeDCRun(dataDC, (dc - dcPred), dcZeroRun);
			dcPred = dc;

			if (mIndex == 0)
			{
				if (key >= 0)
				{
					flatKey = key;
					flatDc = dc;
				}
				numZeros += 64;
				continue;
			}

			if (!Mag)
			{
				Get2MagSignPlusOneV(a0);
				Get2MagSignPlusOneV(a1);
				Get2MagSignPlusOneV(a2);
				Get2MagSignPlusOneV(a3);
				Get2MagSignPlusOneV(a4);
				Get2MagSignPlusOneV(a5);
				Get2MagSignPlusOneV(a6);
				Get2MagSignPlusOneV(a7);
			}
			// The bitmap above is already in zigzag order. A sparse block stays in row pass order
			// (index column * 8 + row) and its few values are fetched through kZzStore. A dense one
			// is reordered here first: on in-order cores (Cortex-A55) the extra dependent load per
			// value costs more than the 14 table lookups.
			if (vaddv_u8(vcnt_u8(vcreate_u8(mIndex))) > VMX_ZZ_DENSE)
			{
				int16x8_t z[8];
				VMX_ZigzagBlock(vreinterpretq_s16_m128i(a0), vreinterpretq_s16_m128i(a1), vreinterpretq_s16_m128i(a2), vreinterpretq_s16_m128i(a3),
					vreinterpretq_s16_m128i(a4), vreinterpretq_s16_m128i(a5), vreinterpretq_s16_m128i(a6), vreinterpretq_s16_m128i(a7), z, fdctMatrix.zigzag);
				for (int i = 0; i < 8; i++) vst1q_s16(TempBlock + 8 * i, z[i]);
				pos = VMX_EncodeAcValues<false>(dataAC, numZeros, TempBlock, mIndex);
			}
			else
			{
				_mm_store_si128((__m128i*) & TempBlock[0], a0);
				_mm_store_si128((__m128i*) & TempBlock[8], a1);
				_mm_store_si128((__m128i*) & TempBlock[16], a2);
				_mm_store_si128((__m128i*) & TempBlock[24], a3);
				_mm_store_si128((__m128i*) & TempBlock[32], a4);
				_mm_store_si128((__m128i*) & TempBlock[40], a5);
				_mm_store_si128((__m128i*) & TempBlock[48], a6);
				_mm_store_si128((__m128i*) & TempBlock[56], a7);
				pos = VMX_EncodeAcValues<true>(dataAC, numZeros, TempBlock, mIndex, fdctMatrix.zzStore);
			}
			end = TempBlock + 64;
			numZeros = end - pos;

		}
		src += ((DupRows ? 3 : 7) * stride);
	}
	EncodeZeros(dataAC);
	EmitBits32(dataAC);
	FlushRemainingBits(dataAC);
	if (dcZeroRun)
	{
		dataDC.BitsLeft -= 2 * dcZeroRun;
		dataDC.Temp |= ((1ULL << (2 * dcZeroRun)) - 1) << (dataDC.BitsLeft & 63);
		EmitBitsMax(dataDC);
	}
	FlushRemainingBits(dataDC);
	s->DC = dataDC;
	s->AC = dataAC;
}

// The encode matrix changes only with the quality, yet every slice of every plane asks for its
// prepared form, and the zero thresholds alone take 63 divisions. Keep the last one per thread and
// reuse it while the matrix is unchanged.
static inline void VMX_PrepareFdctMatrixCached(const unsigned short* matrix, VMX_FdctMatrixNeon& prep)
{
	struct Cache
	{
		alignas(16) uint16_t key[192];
		VMX_FdctMatrixNeon prep;
		bool valid;
	};
	static thread_local Cache cache;
	if (cache.valid)
	{
		uint16x8_t diff = vdupq_n_u16(0);
		for (int i = 0; i < 192; i += 8) diff = vorrq_u16(diff, veorq_u16(vld1q_u16(cache.key + i), vld1q_u16(matrix + i)));
		if (vmaxvq_u16(diff) == 0)
		{
			prep = cache.prep;
			return;
		}
	}
	VMX_PrepareFdctMatrixNeon(matrix, prep);
	memcpy(cache.key, matrix, sizeof(cache.key));
	cache.prep = prep;
	cache.valid = true;
}

template <bool DupRows>
static void VMX_EncodePlane8(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_FdctMatrixNeon fdctMatrix;
	VMX_PrepareFdctMatrixCached(instance->EncodeMatrix, fdctMatrix);
	// Only the luma and alpha planes are centered (addVal -128). DupRows is chroma only.
	const bool chroma = DupRows || !(pPlane->Index == 0 || pPlane->Index == 3);
	if (chroma)
	{
		if (!fdctMatrix.magFits)
		{
			if (fdctMatrix.scaleIsShift) VMX_EncodePlane8Blocks<DupRows, true, false, false, true>(instance, pPlane, s, fdctMatrix);
			else VMX_EncodePlane8Blocks<DupRows, false, false, false, true>(instance, pPlane, s, fdctMatrix);
		}
		else if (fdctMatrix.scaleIsShift) VMX_EncodePlane8Blocks<DupRows, true, true, false, true>(instance, pPlane, s, fdctMatrix);
		else VMX_EncodePlane8Blocks<DupRows, false, true, false, true>(instance, pPlane, s, fdctMatrix);
	}
	else if (!DupRows)
	{
		if (!fdctMatrix.magFits)
		{
			if (fdctMatrix.scaleIsShift) VMX_EncodePlane8Blocks<false, true, false, false, false>(instance, pPlane, s, fdctMatrix);
			else VMX_EncodePlane8Blocks<false, false, false, false, false>(instance, pPlane, s, fdctMatrix);
		}
		else if (fdctMatrix.scaleIsShift) VMX_EncodePlane8Blocks<false, true, true, true, false>(instance, pPlane, s, fdctMatrix);
		else VMX_EncodePlane8Blocks<false, false, true, true, false>(instance, pPlane, s, fdctMatrix);
	}
}

void VMX_EncodePlaneInternal128(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_EncodePlane8<false>(instance, pPlane, s);
}

// Chroma of one full progressive NV12/NV21 slice. Each source row is stored once and the column
// pass accounts for the vertical repeat, so the doubled rows are never written or read back.
int VMX_EncodeSliceChromaFromNV12(VMX_INSTANCE* instance, VMX_SLICE_SET* s, const BYTE* srcUV, int srcStrideUV, bool swapUV)
{
	VMX_PLANE& u = instance->Planes[1];
	VMX_PLANE& v = instance->Planes[2];
	if (s->PixelSize.height != VMX_SLICE_HEIGHT || (s->PixelSize.width & 15)) return 0;
	BYTE* d0 = swapUV ? v.Data + s->Offset[2] : u.Data + s->Offset[1];
	BYTE* d1 = swapUV ? u.Data + s->Offset[1] : v.Data + s->Offset[2];
	const int s0 = swapUV ? v.Stride : u.Stride, s1 = swapUV ? u.Stride : v.Stride;
	const int cw = s->PixelSize.width >> 1;
	for (int y = 0; y < VMX_SLICE_HEIGHT / 2; y++)
	{
		for (int x = 0; x < cw; x += 8)
		{
			uint8x8x2_t p = vld2_u8(srcUV + x * 2);
			vst1_u8(d0 + x, p.val[0]);
			vst1_u8(d1 + x, p.val[1]);
		}
		srcUV += srcStrideUV; d0 += s0; d1 += s1;
	}
	VMX_EncodePlane8<true>(instance, &u, s);
	VMX_EncodePlane8<true>(instance, &v, s);
	return 1;
}

void VMX_EncodePlaneInternal128_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_PLANE plane = *pPlane;

	//int width = plane.Size.width;
	int height = VMX_SLICE_HEIGHT;
	short dcPred = 0;
	short dc = 0;
	BYTE* src = plane.Data + s->Offset16[plane.Index];
	int stride = plane.Stride * 2;

	uint32_t numZeros = 0;
	uint64_t mIndex = 0;
	uint32_t input = 0;
	uint32_t bc = 0;

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;

	int dcshift = instance->DCShift;
	int dcround = 0;
	if (dcshift) dcround = 1 << (dcshift - 1);
	int addVal = 0;
	if (plane.Index == 0 || plane.Index == 3) addVal = -512;

	VMX_FdctMatrixNeon fdctMatrix;
	VMX_PrepareFdctMatrixCached(instance->EncodeMatrix, fdctMatrix);
	const uint16_t* matrix = fdctMatrix.m;

	uint64_t nz;
	short* pos = TempBlock;
	short* end;

	GolombZeroCodeLookup zeroLut;
	int flatKey = -1;
	short flatDc = 0;

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 16)
		{
			__m128i a0, a1, a2, a3, a4, a5, a6, a7;
			if ((x & 63) == 0) VMX_PrefetchRows<8>(src, stride);
			const int key = VMX_FlatBlockKey16(src, stride);
			src += 16;
			if (key >= 0 && key == flatKey)
			{
				EncodeDC(dataDC, (flatDc - dcPred));
				EmitBits32(dataDC);
				dcPred = flatDc;
				numZeros += 64;
				continue;
			}
			if (fdctMatrix.scaleIsShift) VMX_FdctQuantZig16<true>(src - 16, stride, matrix, addVal, &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);
			else VMX_FdctQuantZig16<false>(src - 16, stride, matrix, addVal, &a0, &a1, &a2, &a3, &a4, &a5, &a6, &a7);

			dc = _mm_extract_epi16(a0, 0);
			dc += dcround;
			dc >>= dcshift;

			mIndex = VMX_AcMask(vreinterpretq_s16_m128i(a0), vreinterpretq_s16_m128i(a1), vreinterpretq_s16_m128i(a2), vreinterpretq_s16_m128i(a3),
				vreinterpretq_s16_m128i(a4), vreinterpretq_s16_m128i(a5), vreinterpretq_s16_m128i(a6), vreinterpretq_s16_m128i(a7));

			EncodeDC(dataDC, (dc - dcPred));
			EmitBits32(dataDC);
			dcPred = dc;

			if (mIndex == 0)
			{
				if (key >= 0)
				{
					flatKey = key;
					flatDc = dc;
				}
				numZeros += 64;
				continue;
			}

			Get2MagSignPlusOneV(a0);
			_mm_store_si128((__m128i*) & TempBlock[0], a0);

			if ((mIndex & 0x00000000FFFFFF00)) {
				Get2MagSignPlusOneV(a1);
				Get2MagSignPlusOneV(a2);
				Get2MagSignPlusOneV(a3);
				_mm_store_si128((__m128i*) & TempBlock[8], a1);
				_mm_store_si128((__m128i*) & TempBlock[16], a2);
				_mm_store_si128((__m128i*) & TempBlock[24], a3);
			}
			if ((mIndex & 0xFFFFFFFF00000000)) {
				Get2MagSignPlusOneV(a4);
				Get2MagSignPlusOneV(a5);
				Get2MagSignPlusOneV(a6);
				Get2MagSignPlusOneV(a7);
				_mm_store_si128((__m128i*) & TempBlock[32], a4);
				_mm_store_si128((__m128i*) & TempBlock[40], a5);
				_mm_store_si128((__m128i*) & TempBlock[48], a6);
				_mm_store_si128((__m128i*) & TempBlock[56], a7);
			}

			pos = TempBlock;
			end = pos + 64;

			// Walk the bitmap from the top so each run is a single clz.
			mIndex = VMX_BitReverse64(mIndex);
			nz = __lzcnt64(mIndex);
			numZeros += nz;
			EncodeZeros(dataAC);
			EmitBitsAC(dataAC);
			EncodeValue(dataAC, pos[0]);
			pos++;
			mIndex <<= nz;
			mIndex <<= 1;
			EmitBitsAC(dataAC);
			while (mIndex)
			{
				nz = __lzcnt64(mIndex);
				pos += nz;
				EncodeRunValue(dataAC, pos[0]);
				pos++;
				mIndex <<= nz + 1;
				EmitBitsAC(dataAC);
			}
			numZeros = end - pos;

		}
		src += (7 * stride);
	}
	EncodeZeros(dataAC);
	EmitBits32(dataAC);
	FlushRemainingBits(dataAC);
	FlushRemainingBits(dataDC);
	s->DC = dataDC;
	s->AC = dataAC;
}

//===========================
//Inverse quantize + inverse DCT8x8, native NEON
//===========================
//
// Bit-exact port of the SSE kernels in vmxcodec_x86.cpp, following the same rules as the forward
// transform above. The inverse row tables hold the same per-row constants as kFdctRowConst:
//   even part: e0 = n*x0 + n*x4, e1 = n*x0 - n*x4, f0 = A*x2 + B*x6, f1 = B*x2 - A*x6
//   odd part:  o0 = c1*x1 + c3*x3 + c5*x5 + c7*x7    o1 = c3*x1 - c7*x3 - c1*x5 - c5*x7
//              o2 = c5*x1 - c1*x3 + c7*x5 + c3*x7    o3 = c7*x1 - c5*x3 + c3*x5 - c1*x7
// Coefficients arrive transposed (coef[column * 8 + row]), so vector c already holds column c of every
// row and the row pass needs no transpose of its input. The entropy decoder stores through
// kScanTransposed, which makes the inverse zigzag free.
// tests/idct_ref_test.cpp checks this against a scalar model of the SSE code.
alignas(64) static const uint8_t kScanTransposed[64] = {
	0, 8, 1, 2, 9, 16, 24, 17, 10, 3, 4, 11, 18, 25, 32, 40, 33, 26, 19, 12, 5, 6, 13, 20, 27, 34, 41, 48, 56, 49, 42, 35,
	28, 21, 14, 7, 15, 22, 29, 36, 43, 50, 57, 58, 51, 44, 37, 30, 23, 31, 38, 45, 52, 59, 60, 53, 46, 39, 47, 54, 61, 62, 55, 63 };
// The first ten zigzag positions lie in the top left 4x4 corner.
static const unsigned int kCornerCoefs = 10;

static inline void VMX_TransposeMatrix(const unsigned short* matrix, unsigned short* transposed)
{
	int16x8_t r[8];
	for (int i = 0; i < 8; i++) r[i] = vreinterpretq_s16_u16(vld1q_u16(matrix + i * 8));
	VMX_Transpose8x8(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
	for (int i = 0; i < 8; i++) vst1q_u16(transposed + i * 8, vreinterpretq_u16_s16(r[i]));
}

// (x * c) >> 16 for an odd c, where vqdmulh with c / 2 is not exact.
static inline int16x8_t VMX_MulHiOdd(int16x8_t x, int16_t c)
{
	return vuzp2q_s16(vreinterpretq_s16_s32(vmull_n_s16(vget_low_s16(x), c)), vreinterpretq_s16_s32(vmull_high_n_s16(x, c)));
}

// Row pass for four rows. Corner: columns 4-7 are zero.
template <int Shift, bool Corner>
static VMX_FORCEINLINE void VMX_IdctRows4(const int16x4_t* x, const int16x4_t* c, int16x4_t* out)
{
	const int32x4_t round = vdupq_n_s32(1 << (Shift - 1));
	int32x4_t e0 = vmlal_s16(round, x[0], c[0]), e1 = e0;
	int32x4_t f0 = vmull_s16(x[2], c[1]), f1 = vmull_s16(x[2], c[2]);
	int32x4_t o0 = vmull_s16(x[1], c[3]), o1 = vmull_s16(x[1], c[4]);
	int32x4_t o2 = vmull_s16(x[1], c[5]), o3 = vmull_s16(x[1], c[6]);
	o0 = vmlal_s16(o0, x[3], c[4]);
	o1 = vmlsl_s16(o1, x[3], c[6]);
	o2 = vmlsl_s16(o2, x[3], c[3]);
	o3 = vmlsl_s16(o3, x[3], c[5]);
	if (!Corner)
	{
		e0 = vmlal_s16(e0, x[4], c[0]);
		e1 = vmlsl_s16(e1, x[4], c[0]);
		f0 = vmlal_s16(f0, x[6], c[2]);
		f1 = vmlsl_s16(f1, x[6], c[1]);
		o0 = vmlal_s16(vmlal_s16(o0, x[5], c[5]), x[7], c[6]);
		o1 = vmlsl_s16(vmlsl_s16(o1, x[5], c[3]), x[7], c[5]);
		o2 = vmlal_s16(vmlal_s16(o2, x[5], c[6]), x[7], c[4]);
		o3 = vmlsl_s16(vmlal_s16(o3, x[5], c[4]), x[7], c[3]);
	}
	const int32x4_t a0 = vaddq_s32(e0, f0), a3 = vsubq_s32(e0, f0), a1 = vaddq_s32(e1, f1), a2 = vsubq_s32(e1, f1);
	out[0] = vqshrn_n_s32(vaddq_s32(a0, o0), Shift);
	out[7] = vqshrn_n_s32(vsubq_s32(a0, o0), Shift);
	out[1] = vqshrn_n_s32(vaddq_s32(a1, o1), Shift);
	out[6] = vqshrn_n_s32(vsubq_s32(a1, o1), Shift);
	out[2] = vqshrn_n_s32(vaddq_s32(a2, o2), Shift);
	out[5] = vqshrn_n_s32(vsubq_s32(a2, o2), Shift);
	out[3] = vqshrn_n_s32(vaddq_s32(a3, o3), Shift);
	out[4] = vqshrn_n_s32(vsubq_s32(a3, o3), Shift);
}

// Corner: only coefficients in the top left 4x4 corner may be nonzero.
template <bool Is16, bool Corner>
static VMX_FORCEINLINE void VMX_IDCT_8X8_NEON(const short* coef, const unsigned short* matrixT, BYTE* dst, int stride, short addVal)
{
	const int shiftRow = Is16 ? SHIFT_INV_ROW10 : SHIFT_INV_ROW, shiftCol = Is16 ? SHIFT_INV_COL10 : SHIFT_INV_COL;
	const int16x8_t half = vdupq_n_s16(1);
	int16x8_t r0, r1, r2, r3, r4, r5, r6, r7;
	{
		const int columns = Corner ? 4 : 8;
		int16x4_t lo[8], hi[8], outLo[8], outHi[8], cLo[7], cHi[7];
		for (int i = 0; i < columns; i++)
		{
			if (Corner)
			{
				lo[i] = vshr_n_s16(vmul_s16(vld1_s16(coef + i * 8), vreinterpret_s16_u16(vld1_u16(matrixT + i * 8))), Is16 ? 2 : 4);
			}
			else
			{
				const int16x8_t v = vshrq_n_s16(vmulq_s16(vld1q_s16(coef + i * 8), vreinterpretq_s16_u16(vld1q_u16(matrixT + i * 8))), Is16 ? 2 : 4);
				lo[i] = vget_low_s16(v);
				hi[i] = vget_high_s16(v);
			}
		}
		for (int i = 0; i < 7; i++) { cLo[i] = vld1_s16(kFdctRowConst[i]); if (!Corner) cHi[i] = vld1_s16(kFdctRowConst[i] + 4); }
		VMX_IdctRows4<shiftRow, Corner>(lo, cLo, outLo);
		if (Corner)
		{
			const int16x8_t a0 = vcombine_s16(outLo[0], outLo[4]), a1 = vcombine_s16(outLo[1], outLo[5]);
			const int16x8_t a2 = vcombine_s16(outLo[2], outLo[6]), a3 = vcombine_s16(outLo[3], outLo[7]);
			const int32x4_t b0 = vreinterpretq_s32_s16(vtrn1q_s16(a0, a1)), b1 = vreinterpretq_s32_s16(vtrn2q_s16(a0, a1));
			const int32x4_t b2 = vreinterpretq_s32_s16(vtrn1q_s16(a2, a3)), b3 = vreinterpretq_s32_s16(vtrn2q_s16(a2, a3));
			r0 = vreinterpretq_s16_s32(vtrn1q_s32(b0, b2));
			r1 = vreinterpretq_s16_s32(vtrn1q_s32(b1, b3));
			r2 = vreinterpretq_s16_s32(vtrn2q_s32(b0, b2));
			r3 = vreinterpretq_s16_s32(vtrn2q_s32(b1, b3));
			r4 = r5 = r6 = r7 = vdupq_n_s16(0);
		}
		else
		{
			VMX_IdctRows4<shiftRow, Corner>(hi, cHi, outHi);
			r0 = vcombine_s16(outLo[0], outHi[0]); r1 = vcombine_s16(outLo[1], outHi[1]);
			r2 = vcombine_s16(outLo[2], outHi[2]); r3 = vcombine_s16(outLo[3], outHi[3]);
			r4 = vcombine_s16(outLo[4], outHi[4]); r5 = vcombine_s16(outLo[5], outHi[5]);
			r6 = vcombine_s16(outLo[6], outHi[6]); r7 = vcombine_s16(outLo[7], outHi[7]);
			VMX_Transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7);
		}
	}

	// Column pass: tan(1), tan(2) and tan(3) - 1 are even constants, cos(4) - 1 is odd.
	int16x8_t t35, t53, t71, t17, t26, t62, s04, d04;
	if (Corner)
	{
		t35 = r3;
		t53 = vqnegq_s16(vqaddq_s16(vqdmulhq_n_s16(r3, -21746 / 2), r3));
		t71 = r1;
		t17 = vqdmulhq_n_s16(r1, 13036 / 2);
		t26 = r2;
		t62 = vqdmulhq_n_s16(r2, 27146 / 2);
		s04 = d04 = r0;
	}
	else
	{
		t35 = vqaddq_s16(vqaddq_s16(vqdmulhq_n_s16(r5, -21746 / 2), r5), r3);
		t53 = vqsubq_s16(r5, vqaddq_s16(vqdmulhq_n_s16(r3, -21746 / 2), r3));
		t71 = vqaddq_s16(vqdmulhq_n_s16(r7, 13036 / 2), r1);
		t17 = vqsubq_s16(vqdmulhq_n_s16(r1, 13036 / 2), r7);
		t26 = vqaddq_s16(vqdmulhq_n_s16(r6, 27146 / 2), r2);
		t62 = vqsubq_s16(vqdmulhq_n_s16(r2, 27146 / 2), r6);
		s04 = vqaddq_s16(r4, r0);
		d04 = vqsubq_s16(r0, r4);
	}
	const int16x8_t b0 = vqaddq_s16(vqaddq_s16(t35, t71), half);
	const int16x8_t b3 = vqaddq_s16(t17, t53);
	const int16x8_t u = vqsubq_s16(t71, t35);
	const int16x8_t v = vqaddq_s16(vqsubq_s16(t17, t53), half);
	const int16x8_t p = vqaddq_s16(u, v), q = vqsubq_s16(u, v);
	const int16x8_t b1 = vorrq_s16(vqaddq_s16(p, VMX_MulHiOdd(p, -19195)), half);
	const int16x8_t b2 = vorrq_s16(vqaddq_s16(VMX_MulHiOdd(q, -19195), q), half);

	const int16x8_t round = vdupq_n_s16(Is16 ? IRND_INV_COL10 : IRND_INV_COL), corr = vdupq_n_s16(Is16 ? IRND_INV_CORR10 : IRND_INV_CORR);
	const int16x8_t a0 = vqaddq_s16(vqaddq_s16(s04, t26), round);
	const int16x8_t a1 = vqaddq_s16(vqaddq_s16(d04, t62), round);
	const int16x8_t a2 = vqaddq_s16(vqsubq_s16(d04, t62), corr);
	const int16x8_t a3 = vqaddq_s16(vqsubq_s16(s04, t26), corr);
	const int16x8_t rows[8] = { vqaddq_s16(b0, a0), vqaddq_s16(a1, b1), vqaddq_s16(a2, b2), vqaddq_s16(b3, a3),
		vqsubq_s16(a3, b3), vqsubq_s16(a2, b2), vqsubq_s16(a1, b1), vqsubq_s16(a0, b0) };
	const int16x8_t add = vdupq_n_s16(addVal);
	for (int i = 0; i < 8; i++, dst += stride)
	{
		const int16x8_t x = vqaddq_s16(vshrq_n_s16(rows[i], shiftCol), add);
		if (Is16) vst1q_s16((int16_t*)dst, vshlq_n_s16(vmaxq_s16(vminq_s16(x, vdupq_n_s16(1023)), vdupq_n_s16(0)), 6));
		else vst1_u8(dst, vqmovun_s16(x));
	}
}

// One block in zigzag order, for callers outside the decode loops.
template <bool Is16>
static void VMX_IdctZigZag(const short* src, const unsigned short* matrix, BYTE* dst, int stride, short addVal)
{
	alignas(16) short coef[64];
	alignas(16) unsigned short matrixT[64];
	VMX_TransposeMatrix(matrix, matrixT);
	bool corner = true;
	for (unsigned int i = 0; i < 64; i++)
	{
		coef[kScanTransposed[i]] = src[i];
		if (src[i] && i >= kCornerCoefs) corner = false;
	}
	if (corner) VMX_IDCT_8X8_NEON<Is16, true>(coef, matrixT, dst, stride, addVal);
	else VMX_IDCT_8X8_NEON<Is16, false>(coef, matrixT, dst, stride, addVal);
}

void VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(short* src, unsigned short* matrix, BYTE* dst, int stride, short addVal)
{
	VMX_IdctZigZag<false>(src, matrix, dst, stride, addVal);
}

void VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(short* src, unsigned short* matrix, BYTE* dst, int stride, short addVal)
{
	VMX_IdctZigZag<true>(src, matrix, dst, stride, addVal);
}

//===========================
//Bit reader for the decode loops
//===========================
//
// The unread bits sit at the top of Bits. Refill is branchless and leaves at least 56 valid bits, which
// covers four lookups or any single escape code. Same scheme as the AVX2 decoder.
struct VMX_BitReader
{
	const BYTE* Pos;	//next byte to load
	uint64_t Bits;
	uint32_t Left;		//valid bits in Bits, at most 63 after a refill

	VMX_FORCEINLINE explicit VMX_BitReader(const VMX_SLICE_DATA& d)
	{
		const uint32_t consumed = (uint32_t)(VMX_BITSSIZE - d.BitsLeft);
		Pos = d.StreamPos + (consumed >> 3);
		Bits = 0;
		Left = 0;
		Refill();
		Skip(consumed & 7U);
	}
	VMX_FORCEINLINE void Refill()
	{
		uint64_t next;
		memcpy(&next, Pos, sizeof(next));
		Bits |= VMX_BUFFERSWAP(next) >> Left;
		Pos += (63U - Left) >> 3;
		Left |= 56U;
	}
	VMX_FORCEINLINE void Skip(uint32_t n)
	{
		Bits <<= n;
		Left -= n;
	}
	// Exp-Golomb payload after its marker bits: bc zeros, then bc + 2 bits. Valid codes have bc <= 16; the
	// limit keeps corrupt streams inside the loaded bits.
	VMX_FORCEINLINE uint32_t Golomb(uint32_t marker)
	{
		const uint64_t rem = Bits << marker;
		uint32_t bc = (uint32_t)__lzcnt64(rem);
		if (bc > 24U) bc = 24U;
		const uint32_t val = (uint32_t)((rem << bc) >> (62U - bc));
		Skip(marker + bc + bc + 2U);
		return val;
	}
	// Moves to the byte boundary where the next plane starts, giving back any zero code read past this plane.
	VMX_FORCEINLINE void Finish(VMX_SLICE_DATA& d, buffer_t terms) const
	{
		const uint32_t rewind = (terms > 0 && terms < 64) ? (uint32_t)GolombZeroCodeLut[terms].length : 0U;
		const BYTE* next = Pos - ((Left + rewind) >> 3);
		if (next < d.Stream) next = d.Stream;
		d.StreamPos = const_cast<BYTE*>(next);
		d.BitsLeft = VMX_BITSSIZE;
		memcpy(&d.TempRead, d.StreamPos, sizeof(buffer_t));
		d.TempRead = VMX_BUFFERSWAP(d.TempRead);
	}
};

// Reads symbols until the block is complete. Returns the zigzag index of the last coefficient stored.
static VMX_FORCEINLINE buffer_t VMX_ReadAcBlock(VMX_BitReader& ac, buffer_t& terms, short* coef)
{
	buffer_t last = 0;
	while (terms < 64)
	{
		ac.Refill();
		for (int n = 0; n < 4 && terms < 64; n++)
		{
			const GolombLookup l = GolombLookupLut[ac.Bits >> 52];
			if (!l.length)
			{
				ac.Refill();
				if ((int64_t)ac.Bits >= 0)
				{
					const uint32_t val = ac.Golomb(1);
					last = terms;
					coef[kScanTransposed[terms]] = (short)GetIntFrom2MagSign(((int)val - 1));
					terms++;
				}
				else if ((int64_t)(ac.Bits << 1) < 0)
				{
					ac.Skip(2);
					terms++;
				}
				else
				{
					terms += ac.Golomb(2);
				}
				break;
			}
			ac.Skip(l.length);
			last = terms;
			coef[kScanTransposed[terms]] = l.value;
			terms += l.zeros;
		}
	}
	return last;
}

// DC difference: "1x" is zero, otherwise one Exp-Golomb code. No data-dependent branches.
static VMX_FORCEINLINE int VMX_ReadDc(VMX_BitReader& dc)
{
	dc.Refill();
	const bool zero = (int64_t)dc.Bits < 0;
	const uint64_t rem = dc.Bits << 1;
	uint32_t bc = (uint32_t)__lzcnt64(rem);
	if (bc > 24U) bc = 24U;
	const int val = (int)((rem << bc) >> (62U - bc));
	dc.Skip(zero ? 2U : 3U + bc + bc);
	const int sign = (val & 1) - 1, mag = val >> 1;
	return zero ? 0 : (mag ^ sign) - sign;
}

void VMX_DecodePlaneInternal128(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_PLANE plane = *pPlane;

	int height = VMX_SLICE_HEIGHT;
	int shift = 0;
	if (plane.Index == 0 || plane.Index == 3)
	{
		shift = 128;
	}
	char* pDst = (char*)(plane.Data + s->Offset[plane.Index]);
	int stride = plane.Stride;
	int dcPred = 0;
	buffer_t termsToDecode = 0;

	int dcshift = instance->DCShift;

	VMX_BitReader dc(s->DC), ac(s->AC);
	short* TempBlock = s->TempBlock;

	unsigned short* matrix = instance->DecodeMatrix;
	alignas(16) unsigned short matrixT[64];
	VMX_TransposeMatrix(matrix, matrixT);

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 8)
		{
			const bool hasAc = termsToDecode < 64;
			buffer_t last = 0;
			if (hasAc)
			{
				memset(TempBlock, 0, 128);
				last = VMX_ReadAcBlock(ac, termsToDecode, TempBlock);
			}
			termsToDecode -= 64;

			dcPred = (short)(dcPred + (short)(VMX_ReadDc(dc) * (1 << dcshift)));

			if (hasAc)
			{
				TempBlock[0] = (short)dcPred;
				if (last < kCornerCoefs) VMX_IDCT_8X8_NEON<false, true>(TempBlock, matrixT, (BYTE*)pDst, stride, shift);
				else VMX_IDCT_8X8_NEON<false, false>(TempBlock, matrixT, (BYTE*)pDst, stride, shift);
			}
			else {
				VMX_BROADCAST_DC_8X8_128((short)dcPred, (BYTE*)pDst, stride, shift);
			}

			pDst += 8;
		}
		pDst += (7 * stride);

	}

	ac.Finish(s->AC, termsToDecode);
	dc.Finish(s->DC, 0);
}

void VMX_DecodePlaneInternal128_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_PLANE plane = *pPlane;

	int height = VMX_SLICE_HEIGHT;
	int shift = 0;
	if (plane.Index == 0 || plane.Index == 3)
	{
		shift = 512;
	}
	char* pDst = (char*)(plane.Data + s->Offset16[plane.Index]);
	int stride = plane.Stride * 2;
	int dcPred = 0;
	buffer_t termsToDecode = 0;

	int dcshift = instance->DCShift;

	VMX_BitReader dc(s->DC), ac(s->AC);
	short* TempBlock = s->TempBlock;

	unsigned short* matrix = instance->DecodeMatrix;
	alignas(16) unsigned short matrixT[64];
	VMX_TransposeMatrix(matrix, matrixT);

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 16)
		{
			const bool hasAc = termsToDecode < 64;
			buffer_t last = 0;
			if (hasAc)
			{
				memset(TempBlock, 0, 128);
				last = VMX_ReadAcBlock(ac, termsToDecode, TempBlock);
			}
			termsToDecode -= 64;

			dcPred = (short)(dcPred + (short)(VMX_ReadDc(dc) * (1 << dcshift)));

			// A block without AC is filled by the broadcast, the rule every other decode path uses.
			if (hasAc)
			{
				TempBlock[0] = (short)dcPred;
				if (last < kCornerCoefs) VMX_IDCT_8X8_NEON<true, true>(TempBlock, matrixT, (BYTE*)pDst, stride, shift);
				else VMX_IDCT_8X8_NEON<true, false>(TempBlock, matrixT, (BYTE*)pDst, stride, shift);
			}
			else
			{
				VMX_BROADCAST_DC_8X8_128_16((short)dcPred, (BYTE*)pDst, stride, shift);
			}

			pDst += 16;
		}
		pDst += (7 * stride);

	}

	ac.Finish(s->AC, termsToDecode);
	dc.Finish(s->DC, 0);
}

void VMX_DecodePlanePreviewInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	buffer_t b = 0;
	buffer_t bc = 0;
	buffer_t val = 0;

	VMX_PLANE plane = *pPlane;

	int stride = plane.Stride;
	int width = plane.Stride >> 3; //We need to read the correct number of DC values per row, so we use stride here
	int height = VMX_SLICE_HEIGHT >> 3;
	int shift = 0;
	if (plane.Index == 0 || plane.Index == 3)
	{
		shift = 128;
	}

	char* pDst = (char*)(plane.Data + (s->Offset[plane.Index] >> 3));
	int dcPred = 0;
	int dcshift = instance->DCShift;

	VMX_SLICE_DATA dataDC = s->DC;

	for (int y = 0; y < height; y++)
	{
		char* dst = pDst;
		for (int x = 0; x < width; x++)
		{
			short dc = 0;
			//Read DC
			GETBIT(dataDC, b);
			if (b)
			{
				GETBIT(dataDC, b);
			}
			else {
				GETZEROS(dataDC, bc);
				bc += 2;
				GETBITS(dataDC, bc, val);
				dc = GetIntFrom2MagSign((val - 1));
				dc = static_cast<short>(static_cast<int>(dc) * (1 << dcshift));
			}

			dc += dcPred;
			dcPred = dc;

			dc += 4;
			dc >>= 3;
			dc += shift;

			dst[0] = dc;
			dst += 1;
		}
		pDst += stride;
	}
	FLUSHREMAININGREADBITS(dataDC);
	s->DC = dataDC;
}

void VMX_DecodePlaneInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);
void VMX_DecodePlanePairInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* sA, VMX_SLICE_SET* sB)
{
	VMX_DecodePlaneInternal(instance, pPlane, sA);
	VMX_DecodePlaneInternal(instance, pPlane, sB);
}

void VMX_DecodePlaneInternal16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s);
void VMX_DecodePlanePairInternal16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* sA, VMX_SLICE_SET* sB)
{
	VMX_DecodePlaneInternal16(instance, pPlane, sA);
	VMX_DecodePlaneInternal16(instance, pPlane, sB);
}

void VMX_DecodePlaneInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
#if defined(AVX2)
	if (instance->avx2)
	{
		VMX_DecodePlaneInternal256(instance, pPlane, s);
	}
	else
	{
		VMX_DecodePlaneInternal128(instance, pPlane, s);
	}
#else
	VMX_DecodePlaneInternal128(instance, pPlane, s);
#endif
}

void VMX_DecodePlaneInternal16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
#if defined(AVX2)
	if (instance->avx2)
	{
		VMX_DecodePlaneInternal256_16(instance, pPlane, s);
	}
	else
	{
		VMX_DecodePlaneInternal128_16(instance, pPlane, s);
	}
#else
	VMX_DecodePlaneInternal128_16(instance, pPlane, s);
#endif
}

void VMX_EncodePlaneInternal(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
#if defined(AVX2)
	if (instance->avx2)
	{
		VMX_EncodePlaneInternal256(instance, pPlane, s);
	}
	else
	{
		VMX_EncodePlaneInternal128(instance, pPlane, s);
	}
#else
	VMX_EncodePlaneInternal128(instance, pPlane, s);
#endif
}

int VMX_EncodeSliceFromUYVY(VMX_INSTANCE* instance, VMX_SLICE_SET* s, BYTE* src, int srcStride, VMX_SIZE size)
{
	(void)instance; (void)s; (void)src; (void)srcStride; (void)size;
	return 0;
}

int VMX_EncodeSliceFromYUY2(VMX_INSTANCE* instance, VMX_SLICE_SET* s, BYTE* src, int srcStride, VMX_SIZE size)
{
	(void)instance; (void)s; (void)src; (void)srcStride; (void)size;
	return 0;
}

void VMX_EncodePlaneInternal16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
#if defined(AVX2)
	if (instance->avx2)
	{
		VMX_EncodePlaneInternal256_16(instance, pPlane, s);
	}
	else
	{
		VMX_EncodePlaneInternal128_16(instance, pPlane, s);
	}
#else
	VMX_EncodePlaneInternal128_16(instance, pPlane, s);
#endif
}

//Deinterleaves 32 pixels (64 bytes) of YUY2 or UYVY into 32 Y, 16 U and 16 V bytes.
static inline void VMX_Deinterleave422Block(const __m128i shuffle, const BYTE* pSrc, BYTE* pY, BYTE* pU, BYTE* pV)
{
	__m128i uyvy1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(pSrc)), shuffle); //yyyyyyyy uuuuvvvv
	__m128i uyvy2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(pSrc + 16)), shuffle);
	__m128i uyvy3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(pSrc + 32)), shuffle);
	__m128i uyvy4 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i*)(pSrc + 48)), shuffle);

	_mm_storeu_si128((__m128i*)pY, _mm_unpacklo_epi64(uyvy1, uyvy2));
	_mm_storeu_si128((__m128i*)(pY + 16), _mm_unpacklo_epi64(uyvy3, uyvy4));

	__m128i uv1 = _mm_unpackhi_epi32(uyvy1, uyvy2); //uuuuuuuuvvvvvvvv
	__m128i uv2 = _mm_unpackhi_epi32(uyvy3, uyvy4); //uuuuuuuuvvvvvvvv
	_mm_storeu_si128((__m128i*)pU, _mm_unpacklo_epi64(uv1, uv2));
	_mm_storeu_si128((__m128i*)pV, _mm_unpackhi_epi64(uv1, uv2));
}

// Same row-tail handling as the x86 128-bit path: the last partial 32-pixel block
// is deinterleaved from a zero-padded copy and written only up to each
// destination stride, so it never crosses into the next row (which another
// thread's slice may own).
static void VMX_Deinterleave422(bool isYUY2, const BYTE* src, int srcStride,
                                BYTE* ydst, int ystride, BYTE* udst, int ustride,
                                BYTE* vdst, int vstride, VMX_SIZE size)
{
	const int width = size.width;
	const int fullPixels = width & ~31;
	const __m128i shuffle = isYUY2
		? _mm_set_epi8(15, 11, 7, 3, 13, 9, 5, 1, 14, 12, 10, 8, 6, 4, 2, 0)
		: _mm_set_epi8(14, 10, 6, 2, 12, 8, 4, 0, 15, 13, 11, 9, 7, 5, 3, 1);

	for (int y = 0; y < size.height; y++)
	{
		const BYTE* rowSrc = src + static_cast<size_t>(y) * srcStride;
		BYTE* pY = ydst + static_cast<size_t>(y) * ystride;
		BYTE* pU = udst + static_cast<size_t>(y) * ustride;
		BYTE* pV = vdst + static_cast<size_t>(y) * vstride;

		for (int x = 0; x < fullPixels; x += 32)
			VMX_Deinterleave422Block(shuffle, rowSrc + x * 2, pY + x, pU + (x >> 1), pV + (x >> 1));

		const int rem = width - fullPixels;
		if (rem > 0)
		{
			alignas(16) BYTE tailIn[64] = {};
			alignas(16) BYTE tY[32] = {}, tU[16] = {}, tV[16] = {};
			std::memcpy(tailIn, rowSrc + fullPixels * 2, static_cast<size_t>(rem) * 2);
			VMX_Deinterleave422Block(shuffle, tailIn, tY, tU, tV);
			int yAvail = ystride - fullPixels;
			if (yAvail > 32) yAvail = 32;
			if (yAvail > 0) std::memcpy(pY + fullPixels, tY, static_cast<size_t>(yAvail));
			int uAvail = ustride - (fullPixels >> 1);
			if (uAvail > 16) uAvail = 16;
			if (uAvail > 0) std::memcpy(pU + (fullPixels >> 1), tU, static_cast<size_t>(uAvail));
			int vAvail = vstride - (fullPixels >> 1);
			if (vAvail > 16) vAvail = 16;
			if (vAvail > 0) std::memcpy(pV + (fullPixels >> 1), tV, static_cast<size_t>(vAvail));
		}
	}
}

void VMX_YUY2ToPlanar(BYTE* src, int srcStride, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	VMX_Deinterleave422(true, src, srcStride, ydst, ystride, udst, ustride, vdst, vstride, size);
}


void VMX_AToPlanar(BYTE* src, int srcStride, BYTE* adst, int astride, VMX_SIZE size) {
	for (int y = 0; y < size.height; y++) {
		memcpy(adst, src, size.width);
		src += srcStride;
		adst += astride;
	}
}

void VMX_A16ToPlanar(BYTE* src, int srcStride, BYTE* adst, int astride, VMX_SIZE size) {
	for (int y = 0; y < size.height; y++) {
		memcpy(adst, src, size.width * 2);
		src += srcStride;
		adst += astride;
	}
}

void VMX_UYVYToPlanar(BYTE* src, int srcStride, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	VMX_Deinterleave422(false, src, srcStride, ydst, ystride, udst, ustride, vdst, vstride, size);
}


void VMX_P216ToPlanar(BYTE* srcY, int srcStrideY, BYTE* srcUV, int srcStrideUV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	//Y Plane (ydst is null when the Y plane is encoded straight from srcY)
	if (ydst) for (int y = 0; y < size.height; y++) {
		memcpy(ydst, srcY, size.width * 2);
		srcY += srcStrideY;
		ydst += ystride;
	}

	//UV Plane
	BYTE* alignedSrc;
	int alignedStride;
	VMX_CreateAlignedStrideBuffer(srcUV, srcStrideUV, size, &alignedSrc, &alignedStride, 32, 2);
	VMX_CopyToAlignedStrideBuffer(alignedSrc, alignedStride, srcUV, srcStrideUV, size, 2);

	BYTE* pSrc = alignedSrc;
	BYTE* pU = udst;
	BYTE* pV = vdst;

	__m128i uShuffle = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 13, 12, 9, 8, 5, 4, 1, 0);
	__m128i vShuffle = _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 15, 14, 11, 10, 7, 6, 3, 2);

	for (int y = 0; y < size.height; y++)
	{
		for (int x = 0; x < (size.width * 2); x += 32)
		{
			__m128i uv1 = _mm_loadu_si128((__m128i*) & pSrc[x]); //uuvvuuvvuuvvuuvv
			__m128i uv2 = _mm_loadu_si128((__m128i*) & pSrc[x + 16]);

			__m128i u1 = _mm_shuffle_epi8(uv1, uShuffle);
			__m128i u2 = _mm_slli_si128(_mm_shuffle_epi8(uv2, uShuffle), 8);

			__m128i v1 = _mm_shuffle_epi8(uv1, vShuffle);
			__m128i v2 = _mm_slli_si128(_mm_shuffle_epi8(uv2, vShuffle), 8);

			__m128i u = _mm_or_si128(u1, u2);
			__m128i v = _mm_or_si128(v1, v2);

			_mm_storeu_si128((__m128i*) & pU[0], u);
			_mm_storeu_si128((__m128i*) & pV[0], v);

			pU += 16;
			pV += 16;
		}
		udst += ustride;
		vdst += vstride;
		pSrc += alignedStride;
		pU = udst;
		pV = vdst;
	}
	VMX_FreeAlignedStrideBuffer(alignedSrc, alignedStride, srcUV);
}


void VMX_PlanarToA(BYTE* asrc, int astride, BYTE* dst, int dstStride, VMX_SIZE size) {
	for (int y = 0; y < size.height; y++) {
		memcpy(dst, asrc, size.width);
		dst += dstStride;
		asrc += astride;
	}
}

void VMX_PlanarToA16(BYTE* asrc, int astride, BYTE* dst, int dstStride, VMX_SIZE size) {
	for (int y = 0; y < size.height; y++) {
		memcpy(dst, asrc, size.width * 2);
		dst += dstStride;
		asrc += astride;
	}
}

void VMX_PlanarToUYVY(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dst, int dstStride, VMX_SIZE size)
{
	BYTE* alignedDst;
	int alignedStride;
	VMX_CreateAlignedStrideBuffer(dst, dstStride, size, &alignedDst, &alignedStride, 64, 2);

	BYTE* pDst = alignedDst;
	BYTE* pY = ysrc;
	BYTE* pU = usrc;
	BYTE* pV = vsrc;

	for (int y = 0; y < size.height; y++)
	{
		for (int x = 0; x < (size.width * 2); x += 64)
		{
			__m128i y1 = _mm_loadu_si128((__m128i*) & pY[0]);
			pY += 16;
			__m128i y2 = _mm_loadu_si128((__m128i*) & pY[0]);
			pY += 16;

			__m128i u1 = _mm_loadu_si128((__m128i*) & pU[0]);
			__m128i v1 = _mm_loadu_si128((__m128i*) & pV[0]);
			pU += 16;
			pV += 16;

			__m128i uv1 = _mm_unpacklo_epi8(u1, v1);
			__m128i uv2 = _mm_unpackhi_epi8(u1, v1);

			__m128i y3 = _mm_unpacklo_epi8(uv1, y1);
			__m128i y4 = _mm_unpackhi_epi8(uv1, y1);
			__m128i y5 = _mm_unpacklo_epi8(uv2, y2);
			__m128i y6 = _mm_unpackhi_epi8(uv2, y2);

			_mm_storeu_si128((__m128i*) & pDst[x], y3);
			_mm_storeu_si128((__m128i*) & pDst[x + 16], y4);
			_mm_storeu_si128((__m128i*) & pDst[x + 32], y5);
			_mm_storeu_si128((__m128i*) & pDst[x + 48], y6);
		}
		ysrc += ystride;
		usrc += ustride;
		vsrc += vstride;
		pY = ysrc;
		pU = usrc;
		pV = vsrc;
		pDst += alignedStride;
	}
	VMX_CopyFromAlignedStrideBufferAndFree(alignedDst, alignedStride, dst, dstStride, size, 2);
}


void VMX_PlanarToP216(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dstY, int dstStrideY, BYTE* dstUV, int dstStrideUV, VMX_SIZE size)
{
	//Y Plane (ysrc is null when the Y plane was decoded straight into dstY)
	if (ysrc) for (int y = 0; y < size.height; y++) {
		memcpy(dstY, ysrc, size.width * 2);
		ysrc += ystride;
		dstY += dstStrideY;
	}

	//UV Plane
	BYTE* alignedDst;
	int alignedStride;
	VMX_CreateAlignedStrideBuffer(dstUV, dstStrideUV, size, &alignedDst, &alignedStride, 32, 2);

	BYTE* pDst = alignedDst;
	BYTE* pU = usrc;
	BYTE* pV = vsrc;

	for (int y = 0; y < size.height; y++)
	{
		for (int x = 0; x < (size.width * 2); x += 32)
		{
			__m128i u = _mm_loadu_si128((__m128i*) & pU[0]);
			__m128i v = _mm_loadu_si128((__m128i*) & pV[0]);

			__m128i uv1 = _mm_unpacklo_epi16(u, v);
			__m128i uv2 = _mm_unpackhi_epi16(u, v);

			_mm_storeu_si128((__m128i*) & pDst[x], uv1);
			_mm_storeu_si128((__m128i*) & pDst[x + 16], uv2);
			pU += 16;
			pV += 16;
		}
		usrc += ustride;
		vsrc += vstride;
		pDst += alignedStride;
		pU = usrc;
		pV = vsrc;
	}
	VMX_CopyFromAlignedStrideBufferAndFree(alignedDst, alignedStride, dstUV, dstStrideUV, size, 2);
}

void VMX_NV12ToPlanar(BYTE* srcY, int srcStrideY, BYTE* srcUV, int srcStrideUV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	//Y Plane (ydst is null when the Y plane is encoded straight from srcY)
	if (ydst) for (int y = 0; y < size.height; y++) {
		memcpy(ydst, srcY, size.width);
		srcY += srcStrideY;
		ydst += ystride;
	}

	BYTE* alignedSrc;
	int alignedStride;
	VMX_SIZE uvSize = { size.width, size.height >> 1 };
	VMX_CreateAlignedStrideBuffer(srcUV, srcStrideUV, uvSize, &alignedSrc, &alignedStride, 16, 1);
	VMX_CopyToAlignedStrideBuffer(alignedSrc, alignedStride, srcUV, srcStrideUV, uvSize, 1);

	BYTE* pU = udst;
	BYTE* pV = vdst;

	BYTE* pSrc = alignedSrc;

	//UV Plane
	int height = uvSize.height;
	int width = uvSize.width;
	for (int y = 0; y < height; y++) {
		for (int x = 0; x < width; x += 16) {
			__m128i uv = _mm_loadu_si128((__m128i*) & pSrc[x]); //uvuvuvuvuvuvuvuv
			uv = _mm_shuffle_epi8(uv, _mm_set_epi8(15, 13, 11, 9, 7, 5, 3, 1, 14, 12, 10, 8, 6, 4, 2, 0)); //uuuuuuuuvvvvvvvv
			_mm_storel_epi64((__m128i*) & pU[0], uv);
			_mm_storel_epi64((__m128i*) & pU[ustride], uv);
			uv = _mm_srli_si128(uv, 8);
			_mm_storel_epi64((__m128i*) & pV[0], uv);
			_mm_storel_epi64((__m128i*) & pV[vstride], uv);
			pU += 8;
			pV += 8;
		}
		pSrc += alignedStride;
		udst += ustride;
		udst += ustride;
		vdst += vstride;
		vdst += vstride;
		pU = udst;
		pV = vdst;
	}

	VMX_FreeAlignedStrideBuffer(alignedSrc, alignedStride, srcUV);
}


void VMX_YV12ToPlanar(BYTE* srcY, int srcStrideY, BYTE* srcU, int srcStrideU, BYTE* srcV, int srcStrideV, BYTE* ydst, int ystride, BYTE* udst, int ustride, BYTE* vdst, int vstride, VMX_SIZE size)
{
	BYTE* pY = ydst;
	BYTE* pU = udst;
	BYTE* pV = vdst;

	//Y Plane (ydst is null when the Y plane is encoded straight from srcY)
	if (ydst) for (int y = 0; y < size.height; y++) {
		memcpy(pY, srcY, size.width);
		srcY += srcStrideY;
		pY += ystride;
	}

	int height = size.height >> 1;
	int width = size.width >> 1;

	//V Plane
	for (int y = 0; y < height; y++) {
		memcpy(pV, srcV, width);
		pV += vstride;
		memcpy(pV, srcV, width);
		pV += vstride;
		srcV += srcStrideV;
	}

	//U Plane
	for (int y = 0; y < height; y++) {
		memcpy(pU, srcU, width);
		pU += ustride;
		memcpy(pU, srcU, width);
		pU += ustride;
		srcU += srcStrideU;
	}
}

void VMX_PlanarToYUY2(BYTE* ysrc, int ystride, BYTE* usrc, int ustride, BYTE* vsrc, int vstride, BYTE* dst, int dstStride, VMX_SIZE size)
{
	BYTE* alignedDst;
	int alignedStride;
	VMX_CreateAlignedStrideBuffer(dst, dstStride, size, &alignedDst, &alignedStride, 64, 2);

	BYTE* pDst = alignedDst;
	BYTE* pY = ysrc;
	BYTE* pU = usrc;
	BYTE* pV = vsrc;

	for (int y = 0; y < size.height; y++)
	{
		for (int x = 0; x < (size.width * 2); x += 64)
		{
			__m128i y1 = _mm_loadu_si128((__m128i*) & pY[0]);
			pY += 16;
			__m128i y2 = _mm_loadu_si128((__m128i*) & pY[0]);
			pY += 16;

			__m128i u1 = _mm_loadu_si128((__m128i*) & pU[0]);
			__m128i v1 = _mm_loadu_si128((__m128i*) & pV[0]);
			pU += 16;
			pV += 16;

			__m128i uv1 = _mm_unpacklo_epi8(u1, v1);
			__m128i uv2 = _mm_unpackhi_epi8(u1, v1);

			__m128i y3 = _mm_unpacklo_epi8(y1, uv1);
			__m128i y4 = _mm_unpackhi_epi8(y1, uv1);
			__m128i y5 = _mm_unpacklo_epi8(y2, uv2);
			__m128i y6 = _mm_unpackhi_epi8(y2, uv2);

			_mm_storeu_si128((__m128i*) & pDst[x], y3);
			_mm_storeu_si128((__m128i*) & pDst[x + 16], y4);
			_mm_storeu_si128((__m128i*) & pDst[x + 32], y5);
			_mm_storeu_si128((__m128i*) & pDst[x + 48], y6);
		}
		ysrc += ystride;
		usrc += ustride;
		vsrc += vstride;
		pY = ysrc;
		pU = usrc;
		pV = vsrc;
		pDst += alignedStride;
	}
	VMX_CopyFromAlignedStrideBufferAndFree(alignedDst, alignedStride, dst, dstStride, size, 2);
}

inline void GetIntFrom2MagSignMinus1V_128(__m128i* input)
{
	__m128i one = _mm_set1_epi16(1);
	*input = _mm_sub_epi16(*input, one);
	__m128i mask = _mm_and_si128(*input, one);
	__m128i x = _mm_adds_epi16(*input, mask);
	__m128i a = _mm_srli_epi16(x, 1);
	__m128i b = _mm_mullo_epi16(x, mask);
	*input = _mm_subs_epi16(a, b);
}

void VMX_BROADCAST_DC_8X8_128(short src, BYTE* dst, int stride, short addVal)
{
	src += 4;
	src >>= 3;
	src += addVal;

	__m128i b = _mm_set1_epi16(src);
	__m128i a = _mm_packus_epi16(b, b);

	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storel_epi64((__m128i*) & dst[0], a);
	dst += stride;
}

void VMX_BROADCAST_DC_8X8_128_16(short src, BYTE* dst, int stride, short addVal)
{
	src >>= 1;
	src += addVal;
	__m128i a = _mm_set1_epi16(src);

	__m128i mmax = _mm_set1_epi16(1023);
	__m128i mmin = _mm_setzero_si128();
	a = _mm_min_epi16(a, mmax);
	a = _mm_max_epi16(a, mmin);
	a = _mm_slli_epi16(a, 6);

	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
	_mm_storeu_si128((__m128i*) & dst[0], a);
	dst += stride;
}

static inline __m128i VMX_ConvertRGBVecY(__m128i m1, __m128i m2, __m128i mulVec) {
	__m128i signBit = _mm_set1_epi8(-128);
	m1 = _mm_xor_si128(m1, signBit);
	m2 = _mm_xor_si128(m2, signBit);
	m1 = _mm_maddubs_epi16(mulVec, m1);
	m2 = _mm_maddubs_epi16(mulVec, m2);
	m1 = _mm_hadd_epi16(m1, m2);
	//32384 includes 8-bit rounding, the Y offset, and the 128*220 centering correction.
	m1 = _mm_add_epi16(m1, _mm_set1_epi16(32384));
	return _mm_srli_epi16(m1, 8);
}

static inline __m128i VMX_ConvertRGBVecUV(__m128i m1, __m128i m2, __m128i mulVec) {
	m1 = _mm_maddubs_epi16(m1, mulVec);
	m2 = _mm_maddubs_epi16(m2, mulVec);
	m1 = _mm_hadd_epi16(m1, m2);
	m1 = _mm_add_epi16(m1, _mm_set1_epi16(128));
	return _mm_srai_epi16(m1, 8);
}

// Native NEON BGRA -> planar 4:2:2 + A, bit-exact with VMX_ConvertBGRABlock in vmxcodec_x86.cpp.
// vld4 splits B, G, R and A. Each 16-bit step keeps the SSE semantics: _mm_mullo_epi16 wraps
// (vmulq), _mm_adds_epi16/_epu16 saturate (vqaddq), _mm_hadd_epi16 is vpaddq, and the Y green
// term is the 32-bit product saturated to 0..65535 as _mm_packus_epi32 does (vqmovun_s32).
static inline uint16x8_t VMX_ConvertY8(uint16x8_t r, uint16x8_t g, uint16x8_t b, uint16x8_t cR, int16x8_t cG, uint16x8_t cB)
{
	int16x8_t gs = vreinterpretq_s16_u16(g);
	uint16x8_t tg = vqmovun_high_s32(vqmovun_s32(vmull_s16(vget_low_s16(gs), vget_low_s16(cG))), vmull_high_s16(gs, cG));
	uint16x8_t y = vqaddq_u16(vmulq_u16(r, cR), tg);
	y = vqaddq_u16(y, vmulq_u16(b, cB));
	y = vqaddq_u16(y, vdupq_n_u16(128));
	y = vshrq_n_u16(y, 8);
	return vqaddq_u16(y, vdupq_n_u16(16));
}

static inline int16x8_t VMX_ConvertUV8(int16x8_t r, int16x8_t g, int16x8_t b, int16x8_t cR, int16x8_t cG, int16x8_t cB)
{
	int16x8_t c = vqaddq_s16(vmulq_s16(r, cR), vmulq_s16(g, cG));
	c = vqaddq_s16(c, vmulq_s16(b, cB));
	c = vqaddq_s16(c, vdupq_n_s16(128));
	c = vshrq_n_s16(c, 8);
	return vqaddq_s16(c, vdupq_n_s16(128));
}

// The table as vectors, built once per call: the converters write through BYTE pointers,
// which may alias the table, so passing ShortRGB values would reload it every block.
struct VMX_RgbToYuvConst
{
	uint16x8_t yR, yB;
	int16x8_t yG, uR, uG, uB, vR, vG, vB;
	explicit VMX_RgbToYuvConst(const ShortRGB* t)
		: yR(vdupq_n_u16(static_cast<uint16_t>(t[0].R))), yB(vdupq_n_u16(static_cast<uint16_t>(t[0].B))), yG(vdupq_n_s16(t[0].G)),
		  uR(vdupq_n_s16(t[1].R)), uG(vdupq_n_s16(t[1].G)), uB(vdupq_n_s16(t[1].B)),
		  vR(vdupq_n_s16(t[2].R)), vG(vdupq_n_s16(t[2].G)), vB(vdupq_n_s16(t[2].B)) {}
};

//Converts a line of 16 pixels into the planar outputs in the following layout: YYYYYYYYYYYYYYYY,UUUUUUUU,VVVVVVVV,AAAAAAAAAAAAAAAA
static inline void VMX_ConvertBGRABlock(const BYTE* mInput, BYTE* pY, BYTE* pU, BYTE* pV, BYTE* pA, const VMX_RgbToYuvConst& k)
{
	const uint8x16x4_t px = vld4q_u8(mInput);
	const uint16x8_t b1 = vmovl_u8(vget_low_u8(px.val[0])), b2 = vmovl_high_u8(px.val[0]);
	const uint16x8_t g1 = vmovl_u8(vget_low_u8(px.val[1])), g2 = vmovl_high_u8(px.val[1]);
	const uint16x8_t r1 = vmovl_u8(vget_low_u8(px.val[2])), r2 = vmovl_high_u8(px.val[2]);

	const uint16x8_t y1 = VMX_ConvertY8(r1, g1, b1, k.yR, k.yG, k.yB);
	const uint16x8_t y2 = VMX_ConvertY8(r2, g2, b2, k.yR, k.yG, k.yB);

	const int16x8_t sr1 = vreinterpretq_s16_u16(r1), sg1 = vreinterpretq_s16_u16(g1), sb1 = vreinterpretq_s16_u16(b1);
	const int16x8_t sr2 = vreinterpretq_s16_u16(r2), sg2 = vreinterpretq_s16_u16(g2), sb2 = vreinterpretq_s16_u16(b2);
	int16x8_t u = vpaddq_s16(VMX_ConvertUV8(sr1, sg1, sb1, k.uR, k.uG, k.uB), VMX_ConvertUV8(sr2, sg2, sb2, k.uR, k.uG, k.uB));
	int16x8_t v = vpaddq_s16(VMX_ConvertUV8(sr1, sg1, sb1, k.vR, k.vG, k.vB), VMX_ConvertUV8(sr2, sg2, sb2, k.vR, k.vG, k.vB));
	u = vshrq_n_s16(u, 1);
	v = vshrq_n_s16(v, 1);

	vst1q_u8(pY, vqmovun_high_s16(vqmovun_s16(vreinterpretq_s16_u16(y1)), vreinterpretq_s16_u16(y2)));
	vst1_u8(pU, vqmovun_s16(u));
	vst1_u8(pV, vqmovun_s16(v));
	vst1q_u8(pA, px.val[3]);
}

//Converts a line of 16 pixels into UYVY output
static inline int VMX_ConvertBGRXBlockUYVYConditional(__m128i* mInput, __m128i* mInputPrev, BYTE* pDst, const ByteBGRXVec cY, const ByteBGRXVec cU, const ByteBGRXVec cV)
{
	//Input = BGRA,BGRA,BGRA,BGRA x 4
	__m128i m1 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m2 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m3 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m4 = _mm_loadu_si128(mInput);

	__m128i m1p = _mm_loadu_si128(mInputPrev);
	mInputPrev++;
	__m128i m2p = _mm_loadu_si128(mInputPrev);
	mInputPrev++;
	__m128i m3p = _mm_loadu_si128(mInputPrev);
	mInputPrev++;
	__m128i m4p = _mm_loadu_si128(mInputPrev);

	__m128i cmp1 = _mm_xor_si128(m1, m1p);
	__m128i cmp2 = _mm_xor_si128(m2, m2p);
	__m128i cmp3 = _mm_xor_si128(m3, m3p);
	__m128i cmp4 = _mm_xor_si128(m4, m4p);
	cmp1 = _mm_or_si128(cmp1, cmp2);
	cmp2 = _mm_or_si128(cmp3, cmp4);
	cmp1 = _mm_or_si128(cmp1, cmp2);
	int c1 = _mm_testz_si128(cmp1, cmp1); //1 if equal
	if (c1) return 0;

	__m128i y1 = VMX_ConvertRGBVecY(m1, m2, *((__m128i*) & cY));
	__m128i u1 = VMX_ConvertRGBVecUV(m1, m2, *((__m128i*) & cU));
	__m128i v1 = VMX_ConvertRGBVecUV(m1, m2, *((__m128i*) & cV));

	__m128i y2 = VMX_ConvertRGBVecY(m3, m4, *((__m128i*) & cY));
	__m128i u2 = VMX_ConvertRGBVecUV(m3, m4, *((__m128i*) & cU));
	__m128i v2 = VMX_ConvertRGBVecUV(m3, m4, *((__m128i*) & cV));

	u1 = _mm_hadd_epi16(u1, u2);
	u1 = _mm_srai_epi16(u1, 1);
	u1 = _mm_add_epi16(u1, _mm_set1_epi16(128));

	v1 = _mm_hadd_epi16(v1, v2);
	v1 = _mm_srai_epi16(v1, 1);
	v1 = _mm_add_epi16(v1, _mm_set1_epi16(128));

	__m128i uv1 = _mm_unpacklo_epi16(u1, v1);
	__m128i uv2 = _mm_unpackhi_epi16(u1, v1);

	y1 = _mm_slli_si128(y1, 1);
	y2 = _mm_slli_si128(y2, 1);
	y1 = _mm_or_si128(y1, uv1);
	y2 = _mm_or_si128(y2, uv2);

	_mm_storeu_si128((__m128i*) & pDst[0], y1);
	_mm_storeu_si128((__m128i*) & pDst[16], y2);

	return 1;
}

//Converts a line of 16 pixels into UYVY output
static inline void VMX_ConvertBGRXBlockUYVY(__m128i* mInput, BYTE* pDst, const ByteBGRXVec cY, const ByteBGRXVec cU, const ByteBGRXVec cV)
{
	//Input = BGRA,BGRA,BGRA,BGRA x 4
	__m128i m1 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m2 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m3 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m4 = _mm_loadu_si128(mInput);

	__m128i y1 = VMX_ConvertRGBVecY(m1, m2, *((__m128i*) & cY));
	__m128i u1 = VMX_ConvertRGBVecUV(m1, m2, *((__m128i*) & cU));
	__m128i v1 = VMX_ConvertRGBVecUV(m1, m2, *((__m128i*) & cV));

	__m128i y2 = VMX_ConvertRGBVecY(m3, m4, *((__m128i*) & cY));
	__m128i u2 = VMX_ConvertRGBVecUV(m3, m4, *((__m128i*) & cU));
	__m128i v2 = VMX_ConvertRGBVecUV(m3, m4, *((__m128i*) & cV));

	u1 = _mm_hadd_epi16(u1, u2);
	u1 = _mm_srai_epi16(u1, 1);
	u1 = _mm_add_epi16(u1, _mm_set1_epi16(128));

	v1 = _mm_hadd_epi16(v1, v2);
	v1 = _mm_srai_epi16(v1, 1);
	v1 = _mm_add_epi16(v1, _mm_set1_epi16(128));

	__m128i uv1 = _mm_unpacklo_epi16(u1, v1);
	__m128i uv2 = _mm_unpackhi_epi16(u1, v1);

	y1 = _mm_slli_si128(y1, 1);
	y2 = _mm_slli_si128(y2, 1);
	y1 = _mm_or_si128(y1, uv1);
	y2 = _mm_or_si128(y2, uv2);

	_mm_storeu_si128((__m128i*) & pDst[0], y1);
	_mm_storeu_si128((__m128i*) & pDst[16], y2);
}
int VMX_BGRXToUYVYConditionalInternal(BYTE* pSrc, BYTE* pSrcPrev, int srcStride, BYTE* pDst, int iStride, VMX_SIZE sz, const ByteBGRXVec* colorTables)
{
	__m128i* mInput = (__m128i*)pSrc;
	__m128i* mInputPrev = (__m128i*)pSrcPrev;

	int width = sz.width;
	int height = sz.height;
	int changed = 0;

	__m128i srcScratch[4]{};
	__m128i prevScratch[4]{};
	BYTE dstScratch[32]{};
	int truncWidth = (width & ~15);
	int tailWidth = width - truncWidth;

	BYTE* pDstUYVY = pDst;
	for (int y = 0; y < height; y++)
	{
		for (int x = 0; x < truncWidth; x += 16)
		{
			changed += VMX_ConvertBGRXBlockUYVYConditional(mInput, mInputPrev, pDstUYVY, colorTables[0], colorTables[1], colorTables[2]);
			mInput += 4;
			mInputPrev += 4;
			pDstUYVY += 32;
		}
		if (tailWidth) {
			memcpy(srcScratch, mInput, tailWidth << 2);
			memcpy(prevScratch, mInputPrev, tailWidth << 2);
			int tailChanged = VMX_ConvertBGRXBlockUYVYConditional(srcScratch, prevScratch, dstScratch, colorTables[0], colorTables[1], colorTables[2]);
			if (tailChanged) {
				memcpy(pDstUYVY, dstScratch, tailWidth << 1);
				changed += tailChanged;
			}
		}
		pSrc += srcStride;
		pSrcPrev += srcStride;
		mInput = (__m128i*)pSrc;
		mInputPrev = (__m128i*)pSrcPrev;

		pDst += iStride;
		pDstUYVY = pDst;
	}
	if (changed) return 1;
	return 0;
}
void VMX_BGRXToUYVYInternal(BYTE* pSrc, int srcStride, BYTE* pDst, int iStride, VMX_SIZE sz, const ByteBGRXVec* colorTables)
{
	__m128i* mInput = (__m128i*)pSrc;
	int width = sz.width;
	int height = sz.height;

	__m128i srcScratch[4]{};
	BYTE dstScratch[32]{};
	int truncWidth = (width & ~15);
	int tailWidth = width - truncWidth;

	BYTE* pDstUYVY = pDst;
	for (int y = 0; y < height; y++)
	{
		for (int x = 0; x < truncWidth; x += 16)
		{
			VMX_ConvertBGRXBlockUYVY(mInput, pDstUYVY, colorTables[0], colorTables[1], colorTables[2]);
			mInput += 4;
			pDstUYVY += 32;
		}
		if (tailWidth) {
			memcpy(srcScratch, mInput, tailWidth << 2);
			VMX_ConvertBGRXBlockUYVY(srcScratch, dstScratch, colorTables[0], colorTables[1], colorTables[2]);
			memcpy(pDstUYVY, dstScratch, tailWidth << 1);
		}
		pSrc += srcStride;
		mInput = (__m128i*)pSrc;

		pDst += iStride;
		pDstUYVY = pDst;
	}
}

void VMX_BGRAToYUV4224(BYTE* pSrc, int srcStride, BYTE* pDstY, int iStrideY, BYTE* pDstU, int iStrideU, BYTE* pDstV, int iStrideV, BYTE* pDstA, int iStrideA, VMX_SIZE sz, const ShortRGB* colorTables)
{
	// Same row-tail handling as the x86 128-bit path: full 16-pixel blocks are
	// converted in place, and the last partial block is converted from a
	// zero-padded copy and written only up to each destination stride. Writing
	// a whole block there would cross into the next row, which belongs to a
	// slice that another thread may be converting at the same time.
	const int width = sz.width;
	const int height = sz.height;
	const int fullPixels = width & ~15;
	const int rem = width - fullPixels;
	const VMX_RgbToYuvConst k(colorTables);

	for (int y = 0; y < height; y++)
	{
		BYTE* s = pSrc + static_cast<size_t>(y) * srcStride;
		BYTE* pY = pDstY + static_cast<size_t>(y) * iStrideY;
		BYTE* pU = pDstU + static_cast<size_t>(y) * iStrideU;
		BYTE* pV = pDstV + static_cast<size_t>(y) * iStrideV;
		// BGRX encode passes pDstA == nullptr (no alpha plane). The block converter always
		// stores 16 alpha bytes, so send them to a scratch block instead.
		BYTE* pA = pDstA ? pDstA + static_cast<size_t>(y) * iStrideA : nullptr;
		alignas(16) BYTE dummyA[16] = {};

		for (int x = 0; x < fullPixels; x += 16)
			VMX_ConvertBGRABlock(s + x * 4, pY + x, pU + (x >> 1), pV + (x >> 1), pA ? pA + x : dummyA, k);

		if (rem > 0)
		{
			alignas(16) BYTE tailIn[64] = {};
			std::memcpy(tailIn, s + fullPixels * 4, static_cast<size_t>(rem) * 4);
			alignas(16) BYTE tY[16] = {}, tU[16] = {}, tV[16] = {}, tA[16] = {};
			VMX_ConvertBGRABlock(tailIn, tY, tU, tV, tA, k);
			int yAvail = iStrideY - fullPixels;
			if (yAvail > 16) yAvail = 16;
			if (yAvail > 0) std::memcpy(pY + fullPixels, tY, static_cast<size_t>(yAvail));
			int uAvail = iStrideU - (fullPixels >> 1);
			if (uAvail > 8) uAvail = 8;
			if (uAvail > 0) std::memcpy(pU + (fullPixels >> 1), tU, static_cast<size_t>(uAvail));
			int vAvail = iStrideV - (fullPixels >> 1);
			if (vAvail > 8) vAvail = 8;
			if (vAvail > 0) std::memcpy(pV + (fullPixels >> 1), tV, static_cast<size_t>(vAvail));
			if (pA) {
				int aAvail = iStrideA - fullPixels;
				if (aAvail > 16) aAvail = 16;
				if (aAvail > 0) std::memcpy(pA + fullPixels, tA, static_cast<size_t>(aAvail));
			}
		}
	}
}

// Native NEON planar 4:2:2 + A -> BGRA, bit-exact with VMX_ConvertYUV16ToBGRA_128 in vmxcodec_x86.cpp.
// _mm_mulhi_epi16 is vmull + vuzp2 (the colour constants can be odd, so vqdmulh would round
// differently). The chroma products are taken once for the 8 U/V samples and then duplicated,
// which equals duplicating first because every step is per lane. vqshrun = srai + packus.
static inline int16x8_t VMX_MulHiS16(int16x8_t a, int16x8_t c)
{
	const int32x4_t lo = vmull_s16(vget_low_s16(a), vget_low_s16(c));
	const int32x4_t hi = vmull_high_s16(a, c);
	return vuzp2q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi));
}

struct VMX_YuvToRgbConst
{
	int16x8_t y, r, gu, gv, b;
	explicit VMX_YuvToRgbConst(const short* t)
		: y(vdupq_n_s16(t[0])), r(vdupq_n_s16(t[1])), gu(vdupq_n_s16(t[2])), gv(vdupq_n_s16(t[3])), b(vdupq_n_s16(t[4])) {}
};

static inline void VMX_ConvertYUV16ToBGRA_NEON(uint8x16_t yLine, uint8x8_t u8, uint8x8_t v8, uint8x16_t aLine, const VMX_YuvToRgbConst& k, BYTE* d)
{
	yLine = vqsubq_u8(yLine, vdupq_n_u8(16));
	const int16x8_t y0 = VMX_MulHiS16(vreinterpretq_s16_u16(vshll_n_u8(vget_low_u8(yLine), 6)), k.y);
	const int16x8_t y1 = VMX_MulHiS16(vreinterpretq_s16_u16(vshll_high_n_u8(yLine, 6)), k.y);

	const int16x8_t u = vreinterpretq_s16_u16(vsubl_u8(u8, vdup_n_u8(128)));
	const int16x8_t v = vreinterpretq_s16_u16(vsubl_u8(v8, vdup_n_u8(128)));
	const int16x8_t v6 = vshlq_n_s16(v, 6);
	const int16x8_t u6 = vshlq_n_s16(u, 6);
	const int16x8_t rc = VMX_MulHiS16(v6, k.r);
	const int16x8_t bc = VMX_MulHiS16(vshlq_n_s16(u, 7), k.b);
	const int16x8_t gu = VMX_MulHiS16(u6, k.gu);
	const int16x8_t gv = VMX_MulHiS16(v6, k.gv);

	const int16x8_t rnd = vdupq_n_s16(8);
	const int16x8_t r0 = vqaddq_s16(vqaddq_s16(vzip1q_s16(rc, rc), y0), rnd);
	const int16x8_t r1 = vqaddq_s16(vqaddq_s16(vzip2q_s16(rc, rc), y1), rnd);
	const int16x8_t b0 = vqaddq_s16(vqaddq_s16(vzip1q_s16(bc, bc), y0), rnd);
	const int16x8_t b1 = vqaddq_s16(vqaddq_s16(vzip2q_s16(bc, bc), y1), rnd);
	const int16x8_t g0 = vqaddq_s16(vqsubq_s16(vqsubq_s16(y0, vzip1q_s16(gu, gu)), vzip1q_s16(gv, gv)), rnd);
	const int16x8_t g1 = vqaddq_s16(vqsubq_s16(vqsubq_s16(y1, vzip2q_s16(gu, gu)), vzip2q_s16(gv, gv)), rnd);

	uint8x16x4_t out;
	out.val[0] = vqshrun_high_n_s16(vqshrun_n_s16(b0, 4), b1, 4);
	out.val[1] = vqshrun_high_n_s16(vqshrun_n_s16(g0, 4), g1, 4);
	out.val[2] = vqshrun_high_n_s16(vqshrun_n_s16(r0, 4), r1, 4);
	out.val[3] = aLine;
	vst4q_u8(d, out);
}

// Full 16-pixel blocks are converted in place; the last partial block goes through a
// zero-padded copy, as in VMX_YUV4224ToBGRA_128. pSrcA == nullptr means opaque (BGRX).
static void VMX_YUV4224ToBGRA_NEON(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pSrcA, int iStrideA, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	const int width = sz.width;
	const int height = sz.height;
	const int fullPixels = width & ~15;
	const int rem = width - fullPixels;
	const VMX_YuvToRgbConst k(colorTable);
	const uint8x16_t opaque = vdupq_n_u8(255);

	for (int y = 0; y < height; y++)
	{
		const BYTE* pY = pSrcY + static_cast<size_t>(y) * iStrideY;
		const BYTE* pU = pSrcU + static_cast<size_t>(y) * iStrideU;
		const BYTE* pV = pSrcV + static_cast<size_t>(y) * iStrideV;
		const BYTE* pA = pSrcA ? pSrcA + static_cast<size_t>(y) * iStrideA : nullptr;
		BYTE* d = pDst + static_cast<size_t>(y) * dstStride;

		for (int x = 0; x < fullPixels; x += 16)
		{
			VMX_ConvertYUV16ToBGRA_NEON(vld1q_u8(pY + x), vld1_u8(pU + (x >> 1)), vld1_u8(pV + (x >> 1)),
			                            pA ? vld1q_u8(pA + x) : opaque, k, d + x * 4);
		}

		if (rem > 0)
		{
			alignas(16) BYTE tY[16] = {}, tU[16] = {}, tV[16] = {}, tA[16] = {};
			alignas(16) BYTE tD[64] = {};
			std::memcpy(tY, pY + fullPixels, static_cast<size_t>(rem));
			std::memcpy(tU, pU + (fullPixels >> 1), static_cast<size_t>(rem >> 1));
			std::memcpy(tV, pV + (fullPixels >> 1), static_cast<size_t>(rem >> 1));
			if (pA) std::memcpy(tA, pA + fullPixels, static_cast<size_t>(rem));
			VMX_ConvertYUV16ToBGRA_NEON(vld1q_u8(tY), vld1_u8(tU), vld1_u8(tV), pA ? vld1q_u8(tA) : opaque, k, tD);
			std::memcpy(d + fullPixels * 4, tD, static_cast<size_t>(rem) * 4);
		}
	}
}

void VMX_YUV4224ToBGRA(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pSrcA, int iStrideA, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	VMX_YUV4224ToBGRA_NEON(pSrcY, iStrideY, pSrcU, iStrideU, pSrcV, iStrideV, pSrcA, iStrideA, pDst, dstStride, sz, colorTable);
}

void VMX_YUV4224ToBGRX(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	VMX_YUV4224ToBGRA_NEON(pSrcY, iStrideY, pSrcU, iStrideU, pSrcV, iStrideV, nullptr, 0, pDst, dstStride, sz, colorTable);
}

float VMX_CalculatePSNR_128(BYTE* pImage1, BYTE* pImage2, int stride, int bytesPerPixel, VMX_SIZE sz)
{
	if (!pImage1) return 0;
	if (!pImage2) return 0;
	if (!bytesPerPixel) return 0;
	if (stride < sz.width * bytesPerPixel) return 0;

	BYTE* p1 = pImage1;
	BYTE* p2 = pImage2;

	int64_t sums = 0;
	int pixels = sz.width * sz.height * bytesPerPixel;
	int block = 16 / bytesPerPixel;

	for (int y = 0; y < sz.height; y++) {
		for (int x = 0; x < sz.width; x += block) {

			__m128i a = _mm_loadu_si128((__m128i*)p1);
			__m128i b = _mm_loadu_si128((__m128i*)p2);

			__m128i a1 = _mm_cvtepu8_epi32(a);
			__m128i b1 = _mm_cvtepu8_epi32(b);
			a = _mm_srli_si128(a, 4);
			b = _mm_srli_si128(b, 4);
			__m128i a2 = _mm_cvtepu8_epi32(a);
			__m128i b2 = _mm_cvtepu8_epi32(b);
			a = _mm_srli_si128(a, 4);
			b = _mm_srli_si128(b, 4);
			__m128i a3 = _mm_cvtepu8_epi32(a);
			__m128i b3 = _mm_cvtepu8_epi32(b);
			a = _mm_srli_si128(a, 4);
			b = _mm_srli_si128(b, 4);
			__m128i a4 = _mm_cvtepu8_epi32(a);
			__m128i b4 = _mm_cvtepu8_epi32(b);

			a1 = _mm_sub_epi32(a1, b1);
			a1 = _mm_mullo_epi32(a1, a1);

			a2 = _mm_sub_epi32(a2, b2);
			a2 = _mm_mullo_epi32(a2, a2);

			a3 = _mm_sub_epi32(a3, b3);
			a3 = _mm_mullo_epi32(a3, a3);

			a4 = _mm_sub_epi32(a4, b4);
			a4 = _mm_mullo_epi32(a4, a4);

			a1 = _mm_add_epi32(a1, a2);
			a1 = _mm_add_epi32(a1, a3);
			a1 = _mm_add_epi32(a1, a4);

			sums += _mm_extract_epi32(a1, 0);
			sums += _mm_extract_epi32(a1, 1);
			sums += _mm_extract_epi32(a1, 2);
			sums += _mm_extract_epi32(a1, 3);

			p1 += 16;
			p2 += 16;
		}
		pImage1 += stride;
		pImage2 += stride;
		p1 = pImage1;
		p2 = pImage2;
	}

	double mse = (double)sums / (double)pixels;
	double max = 224 * 224;
	double result = 10.0 * log10(max / mse);

	return (float)result;
}


#endif