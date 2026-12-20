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
//IDCT Tables for 128bit SIMD
//===========================
alignas(16) const short one_corr_128[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
alignas(16) const short round_inv_row_128[8] = { IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0, IRND_INV_ROW, 0 };
alignas(16) const short round_inv_col_128[8] = { IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL, IRND_INV_COL };
alignas(16) const short round_inv_corr_128[8] = { IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR, IRND_INV_CORR };

alignas(16) const short round_inv_row_128_10[8] = { IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0, IRND_INV_ROW10, 0 };
alignas(16) const short round_inv_col_128_10[8] = { IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10, IRND_INV_COL10 };
alignas(16) const short round_inv_corr_128_10[8] = { IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10, IRND_INV_CORR10 };

alignas(16) const short tg_1_16_128[8] = { 13036, 13036, 13036, 13036, 13036, 13036, 13036, 13036 }; // tg * (2<<16) + 0.5
alignas(16) const short tg_2_16_128[8] = { 27146, 27146, 27146, 27146, 27146, 27146, 27146, 27146 }; // tg * (2<<16) + 0.5
alignas(16) const short tg_3_16_128[8] = { -21746, -21746, -21746, -21746, -21746, -21746, -21746, -21746 }; // tg * (2<<16) + 0.5
alignas(16) const short cos_4_16_128[8] = { -19195, -19195, -19195, -19195, -19195, -19195, -19195, -19195 };// cos * (2<<16) + 0.5

alignas(16) const short tab_i_04_128[] = {
	16384, 21407, 16384, 8867,
	16384, -8867, 16384, -21407,
	16384, 8867, -16384, -21407,
	-16384, 21407, 16384, -8867,
	22725, 19266, 19266, -4520,
	12873, -22725, 4520, -12873,
	12873, 4520, -22725, -12873,
	4520, 19266, 19266, -22725 };

alignas(16) const short tab_i_17_128[] = {
	22725, 29692, 22725, 12299,
	22725, -12299, 22725, -29692,
	22725, 12299, -22725, -29692,
	-22725, 29692, 22725, -12299,
	31521, 26722, 26722, -6270,
	17855, -31521, 6270, -17855,
	17855, 6270, -31521, -17855,
	6270, 26722, 26722, -31521 };

alignas(16) const short tab_i_26_128[] = {
	21407, 27969, 21407, 11585,
	21407, -11585, 21407, -27969,
	21407, 11585, -21407, -27969,
	-21407, 27969, 21407, -11585,
	29692, 25172, 25172, -5906,
	16819, -29692, 5906, -16819,
	16819, 5906, -29692, -16819,
	5906, 25172, 25172, -29692 };

alignas(16) const short tab_i_35_128[] = {
	19266, 25172, 19266, 10426,
	19266, -10426, 19266, -25172,
	19266, 10426, -19266, -25172,
	-19266, 25172, 19266, -10426,
	26722, 22654, 22654, -5315,
	15137, -26722, 5315, -15137,
	15137, 5315, -26722, -15137,
	5315, 22654, 22654, -26722 };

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
	prep.zeroM = T > 0 ? (int)(((int64_t)T * 65536 - 1) / 181800) : -1;
	prep.zeroR = T > 0 ? T - 1 : -1;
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
	int16x8_t y4, int16x8_t y5, int16x8_t y6, int16x8_t y7, int16x8_t* out)
{
	int8x16x4_t lo = { { vreinterpretq_s8_s16(y0), vreinterpretq_s8_s16(y1), vreinterpretq_s8_s16(y2), vreinterpretq_s8_s16(y3) } };
	int8x16x4_t hi = { { vreinterpretq_s8_s16(y4), vreinterpretq_s8_s16(y5), vreinterpretq_s8_s16(y6), vreinterpretq_s8_s16(y7) } };
	out[0] = vreinterpretq_s16_s8(vqtbl4q_s8(lo, vld1q_u8(kZigZag[0])));
	for (int i = 1; i < 7; i++)
		out[i] = vreinterpretq_s16_s8(vqtbx4q_s8(vqtbl4q_s8(lo, vld1q_u8(kZigZag[i])), hi, vld1q_u8(kZigZag[i + 8])));
	out[7] = vreinterpretq_s16_s8(vqtbl4q_s8(hi, vld1q_u8(kZigZag[15])));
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
	int16x8_t r4, int16x8_t r5, int16x8_t r6, int16x8_t r7, const uint16_t* matrix, int16x8_t* out)
{
	static_assert(ShiftRow == 16, "vaddhn narrows by exactly 16 bits");
	// Row pass. After the transpose, vector c holds column c of every row.
	VMX_Transpose8x8(r0, r1, r2, r3, r4, r5, r6, r7);
	int16x8_t s0 = vqaddq_s16(r0, r7), d0 = vqsubq_s16(r0, r7);
	int16x8_t s1 = vqaddq_s16(r1, r6), d1 = vqsubq_s16(r1, r6);
	int16x8_t s2 = vqaddq_s16(r2, r5), d2 = vqsubq_s16(r2, r5);
	int16x8_t s3 = vqaddq_s16(r3, r4), d3 = vqsubq_s16(r3, r4);

	const int32x4_t round = vdupq_n_s32(RoundRow);
	const int16x8_t n = vld1q_s16(kFdctRowConst[0]);
	const int16x8_t A = vld1q_s16(kFdctRowConst[1]);
	const int16x8_t B = vld1q_s16(kFdctRowConst[2]);
	const int16x8_t c1 = vld1q_s16(kFdctRowConst[3]);
	const int16x8_t c3 = vld1q_s16(kFdctRowConst[4]);
	const int16x8_t c5 = vld1q_s16(kFdctRowConst[5]);
	const int16x8_t c7 = vld1q_s16(kFdctRowConst[6]);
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

// Zigzag position -> index of that coefficient in the unzigzagged row pass output
// (vector c = column c, lane r = row r, so index c * 8 + r).
alignas(16) static const uint8_t kZzStore[64] = { 0, 8, 1, 2, 9, 16, 24, 17, 10, 3, 4, 11, 18, 25, 32, 40, 33, 26, 19, 12, 5, 6, 13, 20, 27, 34, 41, 48, 56, 49, 42, 35, 28, 21, 14, 7, 15, 22, 29, 36, 43, 50, 57, 58, 51, 44, 37, 30, 23, 31, 38, 45, 52, 59, 60, 53, 46, 39, 47, 54, 61, 62, 55, 63 };
// Value at zigzag position p (a pointer that walks TempBlock in zigzag positions).
#define VMX_ZZ(p) TempBlock[kZzStore[(p) - TempBlock]]

// Nonzero bitmap in zigzag order of an unzigzagged block, DC bit cleared.
static inline uint64_t VMX_AcMaskNat(int16x8_t y0, int16x8_t y1, int16x8_t y2, int16x8_t y3,
	int16x8_t y4, int16x8_t y5, int16x8_t y6, int16x8_t y7)
{
	const uint8x16_t w = vreinterpretq_u8_u64(vdupq_n_u64(0x8040201008040201ULL));
#define VMX_NB(a, b) vuzp1q_u8(vreinterpretq_u8_u16(vtstq_s16(a, a)), vreinterpretq_u8_u16(vtstq_s16(b, b)))
	const uint8x16x4_t nb = { { VMX_NB(y0, y1), VMX_NB(y2, y3), VMX_NB(y4, y5), VMX_NB(y6, y7) } };
#undef VMX_NB
	uint8x16_t z0 = vandq_u8(vqtbl4q_u8(nb, vld1q_u8(kZzStore)), w);
	uint8x16_t z1 = vandq_u8(vqtbl4q_u8(nb, vld1q_u8(kZzStore + 16)), w);
	uint8x16_t z2 = vandq_u8(vqtbl4q_u8(nb, vld1q_u8(kZzStore + 32)), w);
	uint8x16_t z3 = vandq_u8(vqtbl4q_u8(nb, vld1q_u8(kZzStore + 48)), w);
	uint8x16_t v = vpaddq_u8(vpaddq_u8(z0, z1), vpaddq_u8(z2, z3));
	v = vpaddq_u8(v, v);
	return vgetq_lane_u64(vreinterpretq_u64_u8(v), 0) & ~1ULL;
}

// Same from the 2 * |q| + (q >= 0) values of VMX_FdctQuantMag: nonzero where the value is above 1.
static inline uint64_t VMX_AcMaskMag(int16x8_t y0, int16x8_t y1, int16x8_t y2, int16x8_t y3,
	int16x8_t y4, int16x8_t y5, int16x8_t y6, int16x8_t y7)
{
	const int16x8_t hiBits = vdupq_n_s16(-2);
	return VMX_AcMaskNat(vandq_s16(y0, hiBits), vandq_s16(y1, hiBits), vandq_s16(y2, hiBits), vandq_s16(y3, hiBits),
		vandq_s16(y4, hiBits), vandq_s16(y5, hiBits), vandq_s16(y6, hiBits), vandq_s16(y7, hiBits));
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
static VMX_FORCEINLINE bool VMX_FdctEncode8(const BYTE* src, int stride, const VMX_FdctMatrixNeon& prep, int16x8_t* out, short& dcq, bool tryZero)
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
	VMX_FdctRowQuantZig<SHIFT_FRW_ROW, RND_FRW_ROW, ScaleIsShift, false, Mag, Centered || Chroma, Chroma>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], prep.m, out);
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

// Write the AC values of one block whose nonzero bitmap (zigzag order, DC bit clear) is mIndex.
// Natural: TempBlock is in row pass order and is read through kZzStore; else in zigzag order.
// Returns the position after the last value written.
template <bool Natural>
static VMX_FORCEINLINE short* VMX_EncodeAcValues(VMX_SLICE_DATA& dataAC, uint32_t& numZeros, short* TempBlock, uint64_t mIndex)
{
#define VMX_AC_VALUE(p) (Natural ? VMX_ZZ(p) : *(p))
	uint64_t nz;
	uint32_t bc;
	short* pos = TempBlock;

	// Walk the bitmap from the top so each run is a single clz.
	mIndex = VMX_BitReverse64(mIndex);
	nz = __lzcnt64(mIndex);
	numZeros += nz;
	EncodeZeros(dataAC);
	EmitBitsAC(dataAC);
	EncodeValue(dataAC, VMX_AC_VALUE(pos));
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
	return pos;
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
			const bool zeroAc = VMX_FdctEncode8<DupRows, ScaleIsShift, Mag, Centered, Chroma>(src - 8, stride, fdctMatrix, o, dcq, tryZero);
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
					vreinterpretq_s16_m128i(a4), vreinterpretq_s16_m128i(a5), vreinterpretq_s16_m128i(a6), vreinterpretq_s16_m128i(a7));
			}
			else
			{
				dc = _mm_extract_epi16(a0, 0);
				mIndex = VMX_AcMaskNat(vreinterpretq_s16_m128i(a0), vreinterpretq_s16_m128i(a1), vreinterpretq_s16_m128i(a2), vreinterpretq_s16_m128i(a3),
					vreinterpretq_s16_m128i(a4), vreinterpretq_s16_m128i(a5), vreinterpretq_s16_m128i(a6), vreinterpretq_s16_m128i(a7));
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
					vreinterpretq_s16_m128i(a4), vreinterpretq_s16_m128i(a5), vreinterpretq_s16_m128i(a6), vreinterpretq_s16_m128i(a7), z);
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
				pos = VMX_EncodeAcValues<true>(dataAC, numZeros, TempBlock, mIndex);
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

void VMX_DecodePlaneInternal128(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	buffer_t b = 0;
	buffer_t bc = 0;
	buffer_t val = 0;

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

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;
	short* TempBlock2 = s->TempBlock2;

	unsigned short* matrix = instance->DecodeMatrix;

	int validCount = 0;

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 8)
		{
			memset(TempBlock2, 0, 128);
			//Decode 64 values		
			validCount = 0;
			if (termsToDecode < 64)
			{
				validCount = 1;
			}
			while (termsToDecode < 64)
			{
				GolombLookup l = GolombLookupLut[(dataAC.TempRead >> (dataAC.BitsLeft - 12)) & 0xFFF];
				if (l.length)
				{
					dataAC.BitsLeft -= l.length;
					TempBlock2[termsToDecode] = l.value;
					termsToDecode += l.zeros;
				}
				else {
					bc = 0;
					GETBITB(dataAC, b);
					if (b)
					{
						GETBITB(dataAC, b);
						if (b)
						{
							termsToDecode++;
						}
						else {
							GETZEROSB(dataAC, bc);
							RELOADBITS(dataAC);
							bc += 2;
							GETBITSB(dataAC, bc, val);
							termsToDecode += val;
							bc = 0;
						}
					}
					else {
						GETZEROSB(dataAC, bc);
						RELOADBITS(dataAC);
						bc += 2;
						GETBITSB(dataAC, bc, val);
						TempBlock2[termsToDecode] = GetIntFrom2MagSign((val - 1));
						termsToDecode++;
					}
				}

				RELOADBITS(dataAC);
			}
			termsToDecode -= 64;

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
				TempBlock2[0] = GetIntFrom2MagSign((val - 1));
				TempBlock2[0] = static_cast<short>(static_cast<int>(TempBlock2[0]) * (1 << dcshift));
			}

			TempBlock = TempBlock2;
			TempBlock[0] += dcPred;
			dcPred = TempBlock[0];

			if (validCount)
			{
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(TempBlock, matrix, (BYTE*)pDst, stride, shift);
			}
			else {
				VMX_BROADCAST_DC_8X8_128(TempBlock[0], (BYTE*)pDst, stride, shift);
			}

			pDst += 8;
		}
		pDst += (7 * stride);

	}

	REWINDOVERREAD(dataAC);

	FLUSHREMAININGREADBITS(dataDC);
	FLUSHREMAININGREADBITS(dataAC);
	s->AC = dataAC;
	s->DC = dataDC;
}

void VMX_DecodePlaneInternal128_16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	buffer_t b = 0;
	buffer_t bc = 0;
	buffer_t val = 0;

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

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short* TempBlock = s->TempBlock;
	short* TempBlock2 = s->TempBlock2;

	unsigned short* matrix = instance->DecodeMatrix;

	int validCount = 0;

	for (int y = 0; y < height; y += 8)
	{
		for (int x = 0; x < stride; x += 16)
		{
			memset(TempBlock2, 0, 128);
			//Decode 64 values		
			validCount = 0;
			if (termsToDecode < 64)
			{
				validCount = 1;
			}
			while (termsToDecode < 64)
			{
				GolombLookup l = GolombLookupLut[(dataAC.TempRead >> (dataAC.BitsLeft - 12)) & 0xFFF];
				if (l.length)
				{
					dataAC.BitsLeft -= l.length;
					TempBlock2[termsToDecode] = l.value;
					termsToDecode += l.zeros;
				}
				else {
					bc = 0;
					GETBITB(dataAC, b);
					if (b)
					{
						GETBITB(dataAC, b);
						if (b)
						{
							termsToDecode++;
						}
						else {
							GETZEROSB(dataAC, bc);
							RELOADBITS(dataAC);
							bc += 2;
							GETBITSB(dataAC, bc, val);
							termsToDecode += val;
							bc = 0;
						}
					}
					else {
						GETZEROSB(dataAC, bc);
						RELOADBITS(dataAC);
						bc += 2;
						GETBITSB(dataAC, bc, val);
						TempBlock2[termsToDecode] = GetIntFrom2MagSign((val - 1));
						termsToDecode++;
					}
				}

				RELOADBITS(dataAC);
			}
			termsToDecode -= 64;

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
				TempBlock2[0] = GetIntFrom2MagSign((val - 1));
				TempBlock2[0] = static_cast<short>(static_cast<int>(TempBlock2[0]) * (1 << dcshift));
			}

			TempBlock = TempBlock2;
			TempBlock[0] += dcPred;
			dcPred = TempBlock[0];

			validCount = 1;
			if (validCount)
			{
				VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(TempBlock, matrix, (BYTE*)pDst, stride, shift);
			}
			else {
				VMX_BROADCAST_DC_8X8_128_16(TempBlock[0], (BYTE*)pDst, stride, shift);
			}

			pDst += 16;
		}
		pDst += (7 * stride);

	}

	REWINDOVERREAD(dataAC);

	FLUSHREMAININGREADBITS(dataDC);
	FLUSHREMAININGREADBITS(dataAC);
	s->AC = dataAC;
	s->DC = dataDC;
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

void VMX_ZIG_INVQUANTIZE_IDCT_8X8_128(short* src, unsigned short* matrix, BYTE* dst, int stride, short addVal) {

	//load 8x8x16
	__m128i a0 = _mm_load_si128((__m128i*) & src[0]);
	__m128i a1 = _mm_load_si128((__m128i*) & src[8]);
	__m128i a2 = _mm_load_si128((__m128i*) & src[16]);
	__m128i a3 = _mm_load_si128((__m128i*) & src[24]);
	__m128i a4 = _mm_load_si128((__m128i*) & src[32]);
	__m128i a5 = _mm_load_si128((__m128i*) & src[40]);
	__m128i a6 = _mm_load_si128((__m128i*) & src[48]);
	__m128i a7 = _mm_load_si128((__m128i*) & src[56]);

	//Inverse Zig Zag ~47 instructions. Around 40% faster than a loop
	__m128i v0 = _mm_shuffle_epi8(a0, _mm_set_epi8(7, 6, 15, 14, 9, 8, 5, 4, 13, 12, 11, 10, 3, 2, 1, 0)); //0,1,5,6,2,4,7,3
	__m128i v1 = _mm_shuffle_epi8(a1, _mm_set_epi8(7, 6, 3, 2, 15, 14, 13, 12, 11, 10, 9, 8, 1, 0, 5, 4)); //10,8,12,13,14,15,9,11
	__m128i v3 = _mm_shuffle_epi8(a3, _mm_set_epi8(9, 8, 7, 6, 13, 12, 3, 2, 11, 10, 5, 4, 15, 14, 1, 0)); //24,31,26,29,25,30,27,28

	//a0 0, 1, 5, 6, 14, 15, 27, 28, 
	a0 = _mm_blend_epi16(v0, v1, 0x30); //-,0,0,0,14,15,-,-
	a0 = _mm_blend_epi16(a0, v3, 0xC0); //-,-,-,-,-,-,27,28

	__m128i v2 = _mm_shuffle_epi8(a2, _mm_set_epi8(5, 4, 13, 12, 9, 8, 1, 0, 3, 2, 15, 14, 7, 6, 11, 10)); //21,19,23,17,16,20,22,18
	__m128i v5 = _mm_shuffle_epi8(a5, _mm_set_epi8(7, 6, 3, 2, 11, 10, 13, 12, 15, 14, 5, 4, 9, 8, 1, 0)); //40,44,42,47,46,45,41,43

	//a2 3, 8, 12, 17, 25, 30, 41, 43,
	a2 = _mm_srli_si128(v0, 14); //3
	a2 = _mm_blend_epi16(a2, v3, 0x30); //25,30
	a2 = _mm_blend_epi16(a2, v1, 0x6); //8,12
	a2 = _mm_blend_epi16(a2, v2, 0x8); //-,-,-,17,-,-,-,-
	a2 = _mm_blend_epi16(a2, v5, 0xC0); //-,-,-,-,-,-,41,43

	//v3 = _mm_shuffle_epi8(a3, _mm_set_epi8(-1, -1, 11, 10, 5, 4, 15, 14, 1, 0, -1, -1, -1, -1, -1, -1)); //-,-,-,24,31,26,29,-
	v3 = _mm_slli_si128(v3, 6);
	__m128i v4 = _mm_shuffle_epi8(a4, _mm_set_epi8(13, 12, 3, 2, 5, 4, 15, 14, 1, 0, 11, 10, 9, 8, 7, 6)); //35,36,37,32,39,34,33,38

	//a1 2, 4, 7, 13, 16, 26, 29, 42,
	v0 = _mm_srli_si128(v0, 8); //2,4,7,3,0,0,0,0
	a1 = _mm_blend_epi16(v0, v1, 0x8); //13
	a1 = _mm_blend_epi16(a1, v2, 0x10); //-,-,-,-,16,-,-,-
	a1 = _mm_blend_epi16(a1, v3, 0x60); //-,-,-,-,-,26,29,-

	__m128i v6 = _mm_shuffle_epi8(a6, _mm_set_epi8(13, 12, 9, 8, -1, -1, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1)); //-,-,48,49,50,-,52,54
	__m128i v7 = _mm_shuffle_epi8(a7, _mm_set_epi8(15, 14, 13, 12, 5, 4, 3, 2, 11, 10, 7, 6, 1, 0, 9, 8)); //60,56,59,61,57,58,62,63

	//a4 10, 19, 23, 32, 39, 45, 52, 54, 
	a4 = _mm_blend_epi16(v1, v6, 0xC0); //10 + 52,54
	a4 = _mm_blend_epi16(a4, v2, 0x6); //-,19,23,-,-,-,-,-
	a4 = _mm_blend_epi16(a4, v4, 0x18); //32,39
	a4 = _mm_blend_epi16(a4, v5, 0x20); //45

	__m128i x6 = _mm_shuffle_epi8(a6, _mm_set_epi8(11, 10, 15, 14, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)); //-,-,-,-,-,51,55,53

	//a3 9, 11, 18, 24, 31, 40, 44, 53, 
	a3 = _mm_srli_si128(v1, 12); //9,11,-,-,-,-,-,-
	a3 = _mm_blend_epi16(a3, v3, 0x18); //-,-,-,24,31,-,-,-
	a3 = _mm_blend_epi16(a3, x6, 0x80); //53

	//a7 35, 36, 48, 49, 57, 58, 62, 63 
	a7 = _mm_blend_epi16(v7, v4, 0x3); //-,-,-,-,57,58,62,63 + //35,36
	a7 = _mm_blend_epi16(a7, v6, 0xC); //48,49

	//a6 21, 34, 37, 47, 50, 56, 59, 61,
	a6 = _mm_slli_si128(v7, 8); //-,-,-,-,56,59,61
	a6 = _mm_blend_epi16(a6, v4, 0x4); //-,-,37,-,-,-,-,-
	a6 = _mm_blend_epi16(a6, v6, 0x10); //50
	a6 = _mm_blend_epi16(a6, v5, 0x8); //47
	a6 = _mm_blend_epi16(a6, v2, 0x1); //21

	v4 = _mm_srli_si128(v4, 8); //-,34,33,38,-,-,-,-

	//a5 20, 22, 33, 38, 46, 51, 55, 60,
	v2 = _mm_srli_si128(v2, 10);
	a5 = _mm_slli_si128(v7, 14); //-,-,-,-,-,-,60
	a5 = _mm_blend_epi16(a5, v4, 0xC); //33,38
	a5 = _mm_blend_epi16(a5, v2, 0x3); //20,22
	a5 = _mm_blend_epi16(a5, v5, 0x10); //46
	a5 = _mm_blend_epi16(a5, x6, 0x60); //51,55

	a6 = _mm_blend_epi16(a6, v4, 0x2); //34
	a3 = _mm_blend_epi16(a3, v2, 0x4); //18

	v5 = _mm_slli_si128(v5, 10); //-,-,-,-,-,40,44,42
	a3 = _mm_blend_epi16(a3, v5, 0x60); //40,44
	a1 = _mm_blend_epi16(a1, v5, 0x80); //42


	//load quant
	__m128i c0 = _mm_load_si128((__m128i*) & matrix[0]);
	__m128i c1 = _mm_load_si128((__m128i*) & matrix[8]);
	__m128i c2 = _mm_load_si128((__m128i*) & matrix[16]);
	__m128i c3 = _mm_load_si128((__m128i*) & matrix[24]);
	__m128i c4 = _mm_load_si128((__m128i*) & matrix[32]);
	__m128i c5 = _mm_load_si128((__m128i*) & matrix[40]);
	__m128i c6 = _mm_load_si128((__m128i*) & matrix[48]);
	__m128i c7 = _mm_load_si128((__m128i*) & matrix[56]);

	//multiply
	a0 = _mm_mullo_epi16(a0, c0);
	a1 = _mm_mullo_epi16(a1, c1);
	a2 = _mm_mullo_epi16(a2, c2);
	a3 = _mm_mullo_epi16(a3, c3);
	a4 = _mm_mullo_epi16(a4, c4);
	a5 = _mm_mullo_epi16(a5, c5);
	a6 = _mm_mullo_epi16(a6, c6);
	a7 = _mm_mullo_epi16(a7, c7);

	//shift
	a0 = _mm_srai_epi16(a0, 4);
	a1 = _mm_srai_epi16(a1, 4);
	a2 = _mm_srai_epi16(a2, 4);
	a3 = _mm_srai_epi16(a3, 4);
	a4 = _mm_srai_epi16(a4, 4);
	a5 = _mm_srai_epi16(a5, 4);
	a6 = _mm_srai_epi16(a6, 4);
	a7 = _mm_srai_epi16(a7, 4);

	// /////////////////////////////
	// //////////Row 1 And row 3
	// ////////////////////////////
	__m128i r_xmm0 = a0;
	__m128i r_xmm4 = a2;
	r_xmm0 = _mm_shufflelo_epi16(r_xmm0, 0xd8);
	__m128i r_xmm1 = _mm_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm_madd_epi16(r_xmm1, *((__m128i*) & tab_i_04_128[0]));
	__m128i r_xmm3 = _mm_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm_madd_epi16(r_xmm3, *((__m128i*) & tab_i_04_128[16]));
	__m128i r_xmm2 = _mm_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm_madd_epi16(r_xmm2, *((__m128i*) & tab_i_04_128[8]));
	r_xmm4 = _mm_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm_add_epi32(r_xmm1, *((__m128i*) round_inv_row_128));
	r_xmm4 = _mm_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm_madd_epi16(r_xmm0, *((__m128i*) & tab_i_04_128[24]));
	__m128i r_xmm5 = _mm_shuffle_epi32(r_xmm4, 0);
	__m128i r_xmm6 = _mm_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm_madd_epi16(r_xmm5, *((__m128i*) & tab_i_26_128[0]));
	r_xmm1 = _mm_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	__m128i r_xmm7 = _mm_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm_madd_epi16(r_xmm6, *((__m128i*) & tab_i_26_128[8]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm_madd_epi16(r_xmm7, *((__m128i*) & tab_i_26_128[16]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm_add_epi32(r_xmm5, *((__m128i*) round_inv_row_128));
	r_xmm4 = _mm_madd_epi16(r_xmm4, *((__m128i*) & tab_i_26_128[24]));
	r_xmm5 = _mm_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm_shuffle_epi32(r_xmm2, 0x1b);
	__m128i row0 = _mm_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm_shuffle_epi32(r_xmm6, 0x1b);
	__m128i row2 = _mm_packs_epi32(r_xmm4, r_xmm6);
	// /////////////////////////////
	// //////////Row 5 And row 7
	// ////////////////////////////
	r_xmm0 = a4;
	r_xmm4 = a6;
	r_xmm0 = _mm_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm_madd_epi16(r_xmm1, *((__m128i*) & tab_i_04_128[0]));
	r_xmm3 = _mm_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm_madd_epi16(r_xmm3, *((__m128i*) & tab_i_04_128[16]));
	r_xmm2 = _mm_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm_madd_epi16(r_xmm2, *((__m128i*) & tab_i_04_128[8]));
	r_xmm4 = _mm_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm_add_epi32(r_xmm1, *((__m128i*) round_inv_row_128));
	r_xmm4 = _mm_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm_madd_epi16(r_xmm0, *((__m128i*) & tab_i_04_128[24]));
	r_xmm5 = _mm_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm_madd_epi16(r_xmm5, *((__m128i*) & tab_i_26_128[0]));
	r_xmm1 = _mm_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm_madd_epi16(r_xmm6, *((__m128i*) & tab_i_26_128[8]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm_madd_epi16(r_xmm7, *((__m128i*) & tab_i_26_128[16]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm_add_epi32(r_xmm5, *((__m128i*) round_inv_row_128));
	r_xmm4 = _mm_madd_epi16(r_xmm4, *((__m128i*) & tab_i_26_128[24]));
	r_xmm5 = _mm_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm_shuffle_epi32(r_xmm2, 0x1b);
	__m128i row4 = _mm_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm_shuffle_epi32(r_xmm6, 0x1b);
	__m128i row6 = _mm_packs_epi32(r_xmm4, r_xmm6);
	// /////////////////////////////
	// //////////Row 4 And row 2
	// ////////////////////////////
	r_xmm0 = a3;
	r_xmm4 = a1;
	r_xmm0 = _mm_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm_madd_epi16(r_xmm1, *((__m128i*) & tab_i_35_128[0]));
	r_xmm3 = _mm_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm_madd_epi16(r_xmm3, *((__m128i*) & tab_i_35_128[16]));
	r_xmm2 = _mm_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm_madd_epi16(r_xmm2, *((__m128i*) & tab_i_35_128[8]));
	r_xmm4 = _mm_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm_add_epi32(r_xmm1, *((__m128i*) round_inv_row_128));
	r_xmm4 = _mm_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm_madd_epi16(r_xmm0, *((__m128i*) & tab_i_35_128[24]));
	r_xmm5 = _mm_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm_madd_epi16(r_xmm5, *((__m128i*) & tab_i_17_128[0]));
	r_xmm1 = _mm_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm_madd_epi16(r_xmm6, *((__m128i*) & tab_i_17_128[8]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm_madd_epi16(r_xmm7, *((__m128i*) & tab_i_17_128[16]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm_add_epi32(r_xmm5, *((__m128i*) round_inv_row_128));
	r_xmm4 = _mm_madd_epi16(r_xmm4, *((__m128i*) & tab_i_17_128[24]));
	r_xmm5 = _mm_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm_shuffle_epi32(r_xmm2, 0x1b);
	__m128i row3 = _mm_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm_shuffle_epi32(r_xmm6, 0x1b);
	__m128i row1 = _mm_packs_epi32(r_xmm4, r_xmm6);
	// /////////////////////////////
	// //////////Row 6 And row 8
	// ////////////////////////////
	r_xmm0 = a5;
	r_xmm4 = a7;
	r_xmm0 = _mm_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm_madd_epi16(r_xmm1, *((__m128i*) & tab_i_35_128[0]));
	r_xmm3 = _mm_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm_madd_epi16(r_xmm3, *((__m128i*) & tab_i_35_128[16]));
	r_xmm2 = _mm_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm_madd_epi16(r_xmm2, *((__m128i*) & tab_i_35_128[8]));
	r_xmm4 = _mm_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm_add_epi32(r_xmm1, *((__m128i*) round_inv_row_128));
	r_xmm4 = _mm_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm_madd_epi16(r_xmm0, *((__m128i*) & tab_i_35_128[24]));
	r_xmm5 = _mm_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm_madd_epi16(r_xmm5, *((__m128i*) & tab_i_17_128[0]));
	r_xmm1 = _mm_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm_madd_epi16(r_xmm6, *((__m128i*) & tab_i_17_128[8]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm_madd_epi16(r_xmm7, *((__m128i*) & tab_i_17_128[16]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm_srai_epi32(r_xmm2, SHIFT_INV_ROW);
	r_xmm5 = _mm_add_epi32(r_xmm5, *((__m128i*) round_inv_row_128));
	r_xmm4 = _mm_madd_epi16(r_xmm4, *((__m128i*) & tab_i_17_128[24]));
	r_xmm5 = _mm_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm_srai_epi32(r_xmm0, SHIFT_INV_ROW);
	r_xmm2 = _mm_shuffle_epi32(r_xmm2, 0x1b);
	__m128i row5 = _mm_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm_srai_epi32(r_xmm6, SHIFT_INV_ROW);
	r_xmm4 = _mm_srai_epi32(r_xmm4, SHIFT_INV_ROW);
	r_xmm6 = _mm_shuffle_epi32(r_xmm6, 0x1b);
	__m128i row7 = _mm_packs_epi32(r_xmm4, r_xmm6);
	r_xmm1 = _mm_loadu_si128((__m128i*) tg_3_16_128);
	r_xmm2 = row5;
	r_xmm3 = row3;
	r_xmm0 = _mm_mulhi_epi16(row5, r_xmm1);
	r_xmm1 = _mm_mulhi_epi16(r_xmm1, r_xmm3);
	r_xmm5 = _mm_loadu_si128((__m128i*) tg_1_16_128);
	r_xmm6 = row7;
	r_xmm4 = _mm_mulhi_epi16(row7, r_xmm5);
	r_xmm0 = _mm_adds_epi16(r_xmm0, r_xmm2);
	r_xmm5 = _mm_mulhi_epi16(r_xmm5, row1);
	r_xmm1 = _mm_adds_epi16(r_xmm1, r_xmm3);
	r_xmm7 = row6;
	r_xmm0 = _mm_adds_epi16(r_xmm0, r_xmm3);
	r_xmm3 = _mm_loadu_si128((__m128i*) tg_2_16_128);
	r_xmm2 = _mm_subs_epi16(r_xmm2, r_xmm1);
	r_xmm7 = _mm_mulhi_epi16(r_xmm7, r_xmm3);
	r_xmm1 = r_xmm0;
	r_xmm3 = _mm_mulhi_epi16(r_xmm3, row2);
	r_xmm5 = _mm_subs_epi16(r_xmm5, r_xmm6);
	r_xmm4 = _mm_adds_epi16(r_xmm4, row1);
	r_xmm0 = _mm_adds_epi16(r_xmm0, r_xmm4);
	r_xmm0 = _mm_adds_epi16(r_xmm0, *((__m128i*) one_corr_128));
	r_xmm4 = _mm_subs_epi16(r_xmm4, r_xmm1);
	r_xmm6 = r_xmm5;
	r_xmm5 = _mm_subs_epi16(r_xmm5, r_xmm2);
	r_xmm5 = _mm_adds_epi16(r_xmm5, *((__m128i*) one_corr_128));
	r_xmm6 = _mm_adds_epi16(r_xmm6, r_xmm2);
	__m128i temp7 = r_xmm0;
	r_xmm1 = r_xmm4;
	r_xmm0 = _mm_load_si128((__m128i*) cos_4_16_128);
	r_xmm4 = _mm_adds_epi16(r_xmm4, r_xmm5);
	r_xmm2 = _mm_load_si128((__m128i*) cos_4_16_128);
	r_xmm2 = _mm_mulhi_epi16(r_xmm2, r_xmm4);
	__m128i temp3 = r_xmm6;
	r_xmm1 = _mm_subs_epi16(r_xmm1, r_xmm5);
	r_xmm7 = _mm_adds_epi16(r_xmm7, row2);
	r_xmm3 = _mm_subs_epi16(r_xmm3, row6);
	r_xmm6 = row0;
	r_xmm0 = _mm_mulhi_epi16(r_xmm0, r_xmm1);
	r_xmm5 = row4;
	r_xmm5 = _mm_adds_epi16(r_xmm5, r_xmm6);
	r_xmm6 = _mm_subs_epi16(r_xmm6, row4);
	r_xmm4 = _mm_adds_epi16(r_xmm4, r_xmm2);
	r_xmm4 = _mm_or_si128(r_xmm4, *((__m128i*) one_corr_128));
	r_xmm0 = _mm_adds_epi16(r_xmm0, r_xmm1);
	r_xmm0 = _mm_or_si128(r_xmm0, *((__m128i*) one_corr_128));
	r_xmm2 = r_xmm5;
	r_xmm5 = _mm_adds_epi16(r_xmm5, r_xmm7);
	r_xmm1 = r_xmm6;
	r_xmm5 = _mm_adds_epi16(r_xmm5, *((__m128i*) round_inv_col_128));
	r_xmm2 = _mm_subs_epi16(r_xmm2, r_xmm7);
	r_xmm7 = temp7;
	r_xmm6 = _mm_adds_epi16(r_xmm6, r_xmm3);
	r_xmm6 = _mm_adds_epi16(r_xmm6, *((__m128i*) round_inv_col_128));
	r_xmm7 = _mm_adds_epi16(r_xmm7, r_xmm5);
	r_xmm7 = _mm_srai_epi16(r_xmm7, SHIFT_INV_COL);
	r_xmm1 = _mm_subs_epi16(r_xmm1, r_xmm3);
	r_xmm1 = _mm_adds_epi16(r_xmm1, *((__m128i*) round_inv_corr_128));
	r_xmm3 = r_xmm6;
	r_xmm2 = _mm_adds_epi16(r_xmm2, *((__m128i*) round_inv_corr_128));
	r_xmm6 = _mm_adds_epi16(r_xmm6, r_xmm4);

	__m128i vadd = _mm_set1_epi16(addVal);
	r_xmm7 = _mm_adds_epi16(r_xmm7, vadd);

	r_xmm6 = _mm_srai_epi16(r_xmm6, SHIFT_INV_COL);

	r_xmm6 = _mm_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm_packus_epi16(r_xmm7, r_xmm6);

	BYTE itemp[16];
	_mm_storeu_si128((__m128i*) (&itemp[0]), r_xmm6);
	memcpy(dst, &itemp[0], 8);
	dst += stride;
	memcpy(dst, &itemp[8], 8);
	dst += stride;

	r_xmm7 = r_xmm1;
	r_xmm1 = _mm_adds_epi16(r_xmm1, r_xmm0);

	r_xmm1 = _mm_srai_epi16(r_xmm1, SHIFT_INV_COL);
	r_xmm6 = temp3;
	r_xmm7 = _mm_subs_epi16(r_xmm7, r_xmm0);
	r_xmm7 = _mm_srai_epi16(r_xmm7, SHIFT_INV_COL);

	r_xmm1 = _mm_adds_epi16(r_xmm1, vadd);

	r_xmm5 = _mm_subs_epi16(r_xmm5, temp7);
	r_xmm5 = _mm_srai_epi16(r_xmm5, SHIFT_INV_COL);

	r_xmm5 = _mm_adds_epi16(r_xmm5, vadd);

	r_xmm3 = _mm_subs_epi16(r_xmm3, r_xmm4);
	r_xmm6 = _mm_adds_epi16(r_xmm6, r_xmm2);
	r_xmm2 = _mm_subs_epi16(r_xmm2, temp3);
	r_xmm6 = _mm_srai_epi16(r_xmm6, SHIFT_INV_COL);
	r_xmm2 = _mm_srai_epi16(r_xmm2, SHIFT_INV_COL);

	r_xmm6 = _mm_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm_packus_epi16(r_xmm1, r_xmm6);

	_mm_storeu_si128((__m128i*) (&itemp[0]), r_xmm6);
	memcpy(dst, &itemp[0], 8);
	dst += stride;
	memcpy(dst, &itemp[8], 8);
	dst += stride;

	r_xmm3 = _mm_srai_epi16(r_xmm3, SHIFT_INV_COL);

	r_xmm2 = _mm_adds_epi16(r_xmm2, vadd);

	r_xmm7 = _mm_adds_epi16(r_xmm7, vadd);
	r_xmm7 = _mm_packus_epi16(r_xmm2, r_xmm7);

	_mm_storeu_si128((__m128i*) (&itemp[0]), r_xmm7);
	memcpy(dst, &itemp[0], 8);
	dst += stride;
	memcpy(dst, &itemp[8], 8);
	dst += stride;

	r_xmm3 = _mm_adds_epi16(r_xmm3, vadd);
	r_xmm3 = _mm_packus_epi16(r_xmm3, r_xmm5);

	_mm_storeu_si128((__m128i*) (&itemp[0]), r_xmm3);
	memcpy(dst, &itemp[0], 8);
	dst += stride;
	memcpy(dst, &itemp[8], 8);
	dst += stride;

}


void VMX_ZIG_INVQUANTIZE_IDCT_8X8_128_16(short* src, unsigned short* matrix, BYTE* dst, int stride, short addVal) {

	//load 8x8x16
	__m128i a0 = _mm_load_si128((__m128i*) & src[0]);
	__m128i a1 = _mm_load_si128((__m128i*) & src[8]);
	__m128i a2 = _mm_load_si128((__m128i*) & src[16]);
	__m128i a3 = _mm_load_si128((__m128i*) & src[24]);
	__m128i a4 = _mm_load_si128((__m128i*) & src[32]);
	__m128i a5 = _mm_load_si128((__m128i*) & src[40]);
	__m128i a6 = _mm_load_si128((__m128i*) & src[48]);
	__m128i a7 = _mm_load_si128((__m128i*) & src[56]);

	//Inverse Zig Zag ~47 instructions. Around 40% faster than a loop
	__m128i v0 = _mm_shuffle_epi8(a0, _mm_set_epi8(7, 6, 15, 14, 9, 8, 5, 4, 13, 12, 11, 10, 3, 2, 1, 0)); //0,1,5,6,2,4,7,3
	__m128i v1 = _mm_shuffle_epi8(a1, _mm_set_epi8(7, 6, 3, 2, 15, 14, 13, 12, 11, 10, 9, 8, 1, 0, 5, 4)); //10,8,12,13,14,15,9,11
	__m128i v3 = _mm_shuffle_epi8(a3, _mm_set_epi8(9, 8, 7, 6, 13, 12, 3, 2, 11, 10, 5, 4, 15, 14, 1, 0)); //24,31,26,29,25,30,27,28

	//a0 0, 1, 5, 6, 14, 15, 27, 28, 
	a0 = _mm_blend_epi16(v0, v1, 0x30); //-,0,0,0,14,15,-,-
	a0 = _mm_blend_epi16(a0, v3, 0xC0); //-,-,-,-,-,-,27,28

	__m128i v2 = _mm_shuffle_epi8(a2, _mm_set_epi8(5, 4, 13, 12, 9, 8, 1, 0, 3, 2, 15, 14, 7, 6, 11, 10)); //21,19,23,17,16,20,22,18
	__m128i v5 = _mm_shuffle_epi8(a5, _mm_set_epi8(7, 6, 3, 2, 11, 10, 13, 12, 15, 14, 5, 4, 9, 8, 1, 0)); //40,44,42,47,46,45,41,43

	//a2 3, 8, 12, 17, 25, 30, 41, 43,
	a2 = _mm_srli_si128(v0, 14); //3
	a2 = _mm_blend_epi16(a2, v3, 0x30); //25,30
	a2 = _mm_blend_epi16(a2, v1, 0x6); //8,12
	a2 = _mm_blend_epi16(a2, v2, 0x8); //-,-,-,17,-,-,-,-
	a2 = _mm_blend_epi16(a2, v5, 0xC0); //-,-,-,-,-,-,41,43

	//v3 = _mm_shuffle_epi8(a3, _mm_set_epi8(-1, -1, 11, 10, 5, 4, 15, 14, 1, 0, -1, -1, -1, -1, -1, -1)); //-,-,-,24,31,26,29,-
	v3 = _mm_slli_si128(v3, 6);
	__m128i v4 = _mm_shuffle_epi8(a4, _mm_set_epi8(13, 12, 3, 2, 5, 4, 15, 14, 1, 0, 11, 10, 9, 8, 7, 6)); //35,36,37,32,39,34,33,38

	//a1 2, 4, 7, 13, 16, 26, 29, 42,
	v0 = _mm_srli_si128(v0, 8); //2,4,7,3,0,0,0,0
	a1 = _mm_blend_epi16(v0, v1, 0x8); //13
	a1 = _mm_blend_epi16(a1, v2, 0x10); //-,-,-,-,16,-,-,-
	a1 = _mm_blend_epi16(a1, v3, 0x60); //-,-,-,-,-,26,29,-

	__m128i v6 = _mm_shuffle_epi8(a6, _mm_set_epi8(13, 12, 9, 8, -1, -1, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1)); //-,-,48,49,50,-,52,54
	__m128i v7 = _mm_shuffle_epi8(a7, _mm_set_epi8(15, 14, 13, 12, 5, 4, 3, 2, 11, 10, 7, 6, 1, 0, 9, 8)); //60,56,59,61,57,58,62,63

	//a4 10, 19, 23, 32, 39, 45, 52, 54, 
	a4 = _mm_blend_epi16(v1, v6, 0xC0); //10 + 52,54
	a4 = _mm_blend_epi16(a4, v2, 0x6); //-,19,23,-,-,-,-,-
	a4 = _mm_blend_epi16(a4, v4, 0x18); //32,39
	a4 = _mm_blend_epi16(a4, v5, 0x20); //45

	__m128i x6 = _mm_shuffle_epi8(a6, _mm_set_epi8(11, 10, 15, 14, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)); //-,-,-,-,-,51,55,53

	//a3 9, 11, 18, 24, 31, 40, 44, 53, 
	a3 = _mm_srli_si128(v1, 12); //9,11,-,-,-,-,-,-
	a3 = _mm_blend_epi16(a3, v3, 0x18); //-,-,-,24,31,-,-,-
	a3 = _mm_blend_epi16(a3, x6, 0x80); //53

	//a7 35, 36, 48, 49, 57, 58, 62, 63 
	a7 = _mm_blend_epi16(v7, v4, 0x3); //-,-,-,-,57,58,62,63 + //35,36
	a7 = _mm_blend_epi16(a7, v6, 0xC); //48,49

	//a6 21, 34, 37, 47, 50, 56, 59, 61,
	a6 = _mm_slli_si128(v7, 8); //-,-,-,-,56,59,61
	a6 = _mm_blend_epi16(a6, v4, 0x4); //-,-,37,-,-,-,-,-
	a6 = _mm_blend_epi16(a6, v6, 0x10); //50
	a6 = _mm_blend_epi16(a6, v5, 0x8); //47
	a6 = _mm_blend_epi16(a6, v2, 0x1); //21

	v4 = _mm_srli_si128(v4, 8); //-,34,33,38,-,-,-,-

	//a5 20, 22, 33, 38, 46, 51, 55, 60,
	v2 = _mm_srli_si128(v2, 10);
	a5 = _mm_slli_si128(v7, 14); //-,-,-,-,-,-,60
	a5 = _mm_blend_epi16(a5, v4, 0xC); //33,38
	a5 = _mm_blend_epi16(a5, v2, 0x3); //20,22
	a5 = _mm_blend_epi16(a5, v5, 0x10); //46
	a5 = _mm_blend_epi16(a5, x6, 0x60); //51,55

	a6 = _mm_blend_epi16(a6, v4, 0x2); //34
	a3 = _mm_blend_epi16(a3, v2, 0x4); //18

	v5 = _mm_slli_si128(v5, 10); //-,-,-,-,-,40,44,42
	a3 = _mm_blend_epi16(a3, v5, 0x60); //40,44
	a1 = _mm_blend_epi16(a1, v5, 0x80); //42


	//load quant
	__m128i c0 = _mm_load_si128((__m128i*) & matrix[0]);
	__m128i c1 = _mm_load_si128((__m128i*) & matrix[8]);
	__m128i c2 = _mm_load_si128((__m128i*) & matrix[16]);
	__m128i c3 = _mm_load_si128((__m128i*) & matrix[24]);
	__m128i c4 = _mm_load_si128((__m128i*) & matrix[32]);
	__m128i c5 = _mm_load_si128((__m128i*) & matrix[40]);
	__m128i c6 = _mm_load_si128((__m128i*) & matrix[48]);
	__m128i c7 = _mm_load_si128((__m128i*) & matrix[56]);

	//multiply
	a0 = _mm_mullo_epi16(a0, c0);
	a1 = _mm_mullo_epi16(a1, c1);
	a2 = _mm_mullo_epi16(a2, c2);
	a3 = _mm_mullo_epi16(a3, c3);
	a4 = _mm_mullo_epi16(a4, c4);
	a5 = _mm_mullo_epi16(a5, c5);
	a6 = _mm_mullo_epi16(a6, c6);
	a7 = _mm_mullo_epi16(a7, c7);

	//shift
	a0 = _mm_srai_epi16(a0, 2);
	a1 = _mm_srai_epi16(a1, 2);
	a2 = _mm_srai_epi16(a2, 2);
	a3 = _mm_srai_epi16(a3, 2);
	a4 = _mm_srai_epi16(a4, 2);
	a5 = _mm_srai_epi16(a5, 2);
	a6 = _mm_srai_epi16(a6, 2);
	a7 = _mm_srai_epi16(a7, 2);

	// /////////////////////////////
	// //////////Row 1 And row 3
	// ////////////////////////////
	__m128i r_xmm0 = a0;
	__m128i r_xmm4 = a2;
	r_xmm0 = _mm_shufflelo_epi16(r_xmm0, 0xd8);
	__m128i r_xmm1 = _mm_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm_madd_epi16(r_xmm1, *((__m128i*) & tab_i_04_128[0]));
	__m128i r_xmm3 = _mm_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm_madd_epi16(r_xmm3, *((__m128i*) & tab_i_04_128[16]));
	__m128i r_xmm2 = _mm_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm_madd_epi16(r_xmm2, *((__m128i*) & tab_i_04_128[8]));
	r_xmm4 = _mm_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm_add_epi32(r_xmm1, *((__m128i*) round_inv_row_128_10));
	r_xmm4 = _mm_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm_madd_epi16(r_xmm0, *((__m128i*) & tab_i_04_128[24]));
	__m128i r_xmm5 = _mm_shuffle_epi32(r_xmm4, 0);
	__m128i r_xmm6 = _mm_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm_madd_epi16(r_xmm5, *((__m128i*) & tab_i_26_128[0]));
	r_xmm1 = _mm_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	__m128i r_xmm7 = _mm_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm_madd_epi16(r_xmm6, *((__m128i*) & tab_i_26_128[8]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm_madd_epi16(r_xmm7, *((__m128i*) & tab_i_26_128[16]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm_add_epi32(r_xmm5, *((__m128i*) round_inv_row_128_10));
	r_xmm4 = _mm_madd_epi16(r_xmm4, *((__m128i*) & tab_i_26_128[24]));
	r_xmm5 = _mm_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm_shuffle_epi32(r_xmm2, 0x1b);
	__m128i row0 = _mm_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm_shuffle_epi32(r_xmm6, 0x1b);
	__m128i row2 = _mm_packs_epi32(r_xmm4, r_xmm6);
	// /////////////////////////////
	// //////////Row 5 And row 7
	// ////////////////////////////
	r_xmm0 = a4;
	r_xmm4 = a6;
	r_xmm0 = _mm_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm_madd_epi16(r_xmm1, *((__m128i*) & tab_i_04_128[0]));
	r_xmm3 = _mm_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm_madd_epi16(r_xmm3, *((__m128i*) & tab_i_04_128[16]));
	r_xmm2 = _mm_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm_madd_epi16(r_xmm2, *((__m128i*) & tab_i_04_128[8]));
	r_xmm4 = _mm_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm_add_epi32(r_xmm1, *((__m128i*) round_inv_row_128_10));
	r_xmm4 = _mm_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm_madd_epi16(r_xmm0, *((__m128i*) & tab_i_04_128[24]));
	r_xmm5 = _mm_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm_madd_epi16(r_xmm5, *((__m128i*) & tab_i_26_128[0]));
	r_xmm1 = _mm_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm_madd_epi16(r_xmm6, *((__m128i*) & tab_i_26_128[8]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm_madd_epi16(r_xmm7, *((__m128i*) & tab_i_26_128[16]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm_add_epi32(r_xmm5, *((__m128i*) round_inv_row_128_10));
	r_xmm4 = _mm_madd_epi16(r_xmm4, *((__m128i*) & tab_i_26_128[24]));
	r_xmm5 = _mm_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm_shuffle_epi32(r_xmm2, 0x1b);
	__m128i row4 = _mm_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm_shuffle_epi32(r_xmm6, 0x1b);
	__m128i row6 = _mm_packs_epi32(r_xmm4, r_xmm6);
	// /////////////////////////////
	// //////////Row 4 And row 2
	// ////////////////////////////
	r_xmm0 = a3;
	r_xmm4 = a1;
	r_xmm0 = _mm_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm_madd_epi16(r_xmm1, *((__m128i*) & tab_i_35_128[0]));
	r_xmm3 = _mm_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm_madd_epi16(r_xmm3, *((__m128i*) & tab_i_35_128[16]));
	r_xmm2 = _mm_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm_madd_epi16(r_xmm2, *((__m128i*) & tab_i_35_128[8]));
	r_xmm4 = _mm_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm_add_epi32(r_xmm1, *((__m128i*) round_inv_row_128_10));
	r_xmm4 = _mm_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm_madd_epi16(r_xmm0, *((__m128i*) & tab_i_35_128[24]));
	r_xmm5 = _mm_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm_madd_epi16(r_xmm5, *((__m128i*) & tab_i_17_128[0]));
	r_xmm1 = _mm_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm_madd_epi16(r_xmm6, *((__m128i*) & tab_i_17_128[8]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm_madd_epi16(r_xmm7, *((__m128i*) & tab_i_17_128[16]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm_add_epi32(r_xmm5, *((__m128i*) round_inv_row_128_10));
	r_xmm4 = _mm_madd_epi16(r_xmm4, *((__m128i*) & tab_i_17_128[24]));
	r_xmm5 = _mm_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm_shuffle_epi32(r_xmm2, 0x1b);
	__m128i row3 = _mm_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm_shuffle_epi32(r_xmm6, 0x1b);
	__m128i row1 = _mm_packs_epi32(r_xmm4, r_xmm6);
	// /////////////////////////////
	// //////////Row 6 And row 8
	// ////////////////////////////
	r_xmm0 = a5;
	r_xmm4 = a7;
	r_xmm0 = _mm_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm_shuffle_epi32(r_xmm0, 0);
	r_xmm1 = _mm_madd_epi16(r_xmm1, *((__m128i*) & tab_i_35_128[0]));
	r_xmm3 = _mm_shuffle_epi32(r_xmm0, 0x55);
	r_xmm0 = _mm_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm_madd_epi16(r_xmm3, *((__m128i*) & tab_i_35_128[16]));
	r_xmm2 = _mm_shuffle_epi32(r_xmm0, 0xaa);
	r_xmm0 = _mm_shuffle_epi32(r_xmm0, 0xff);
	r_xmm2 = _mm_madd_epi16(r_xmm2, *((__m128i*) & tab_i_35_128[8]));
	r_xmm4 = _mm_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm_add_epi32(r_xmm1, *((__m128i*) round_inv_row_128_10));
	r_xmm4 = _mm_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm_madd_epi16(r_xmm0, *((__m128i*) & tab_i_35_128[24]));
	r_xmm5 = _mm_shuffle_epi32(r_xmm4, 0);
	r_xmm6 = _mm_shuffle_epi32(r_xmm4, 0xaa);
	r_xmm5 = _mm_madd_epi16(r_xmm5, *((__m128i*) & tab_i_17_128[0]));
	r_xmm1 = _mm_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm_shuffle_epi32(r_xmm4, 0x55);
	r_xmm6 = _mm_madd_epi16(r_xmm6, *((__m128i*) & tab_i_17_128[8]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm_shuffle_epi32(r_xmm4, 0xff);
	r_xmm2 = _mm_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm_madd_epi16(r_xmm7, *((__m128i*) & tab_i_17_128[16]));
	r_xmm0 = _mm_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm_add_epi32(r_xmm5, *((__m128i*) round_inv_row_128_10));
	r_xmm4 = _mm_madd_epi16(r_xmm4, *((__m128i*) & tab_i_17_128[24]));
	r_xmm5 = _mm_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm_shuffle_epi32(r_xmm2, 0x1b);
	__m128i row5 = _mm_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm_shuffle_epi32(r_xmm6, 0x1b);
	__m128i row7 = _mm_packs_epi32(r_xmm4, r_xmm6);
	r_xmm1 = _mm_loadu_si128((__m128i*) tg_3_16_128);
	r_xmm2 = row5;
	r_xmm3 = row3;
	r_xmm0 = _mm_mulhi_epi16(row5, r_xmm1);
	r_xmm1 = _mm_mulhi_epi16(r_xmm1, r_xmm3);
	r_xmm5 = _mm_loadu_si128((__m128i*) tg_1_16_128);
	r_xmm6 = row7;
	r_xmm4 = _mm_mulhi_epi16(row7, r_xmm5);
	r_xmm0 = _mm_adds_epi16(r_xmm0, r_xmm2);
	r_xmm5 = _mm_mulhi_epi16(r_xmm5, row1);
	r_xmm1 = _mm_adds_epi16(r_xmm1, r_xmm3);
	r_xmm7 = row6;
	r_xmm0 = _mm_adds_epi16(r_xmm0, r_xmm3);
	r_xmm3 = _mm_loadu_si128((__m128i*) tg_2_16_128);
	r_xmm2 = _mm_subs_epi16(r_xmm2, r_xmm1);
	r_xmm7 = _mm_mulhi_epi16(r_xmm7, r_xmm3);
	r_xmm1 = r_xmm0;
	r_xmm3 = _mm_mulhi_epi16(r_xmm3, row2);
	r_xmm5 = _mm_subs_epi16(r_xmm5, r_xmm6);
	r_xmm4 = _mm_adds_epi16(r_xmm4, row1);
	r_xmm0 = _mm_adds_epi16(r_xmm0, r_xmm4);
	r_xmm0 = _mm_adds_epi16(r_xmm0, *((__m128i*) one_corr_128));
	r_xmm4 = _mm_subs_epi16(r_xmm4, r_xmm1);
	r_xmm6 = r_xmm5;
	r_xmm5 = _mm_subs_epi16(r_xmm5, r_xmm2);
	r_xmm5 = _mm_adds_epi16(r_xmm5, *((__m128i*) one_corr_128));
	r_xmm6 = _mm_adds_epi16(r_xmm6, r_xmm2);
	__m128i temp7 = r_xmm0;
	r_xmm1 = r_xmm4;
	r_xmm0 = _mm_load_si128((__m128i*) cos_4_16_128);
	r_xmm4 = _mm_adds_epi16(r_xmm4, r_xmm5);
	r_xmm2 = _mm_load_si128((__m128i*) cos_4_16_128);
	r_xmm2 = _mm_mulhi_epi16(r_xmm2, r_xmm4);
	__m128i temp3 = r_xmm6;
	r_xmm1 = _mm_subs_epi16(r_xmm1, r_xmm5);
	r_xmm7 = _mm_adds_epi16(r_xmm7, row2);
	r_xmm3 = _mm_subs_epi16(r_xmm3, row6);
	r_xmm6 = row0;
	r_xmm0 = _mm_mulhi_epi16(r_xmm0, r_xmm1);
	r_xmm5 = row4;
	r_xmm5 = _mm_adds_epi16(r_xmm5, r_xmm6);
	r_xmm6 = _mm_subs_epi16(r_xmm6, row4);
	r_xmm4 = _mm_adds_epi16(r_xmm4, r_xmm2);
	r_xmm4 = _mm_or_si128(r_xmm4, *((__m128i*) one_corr_128));
	r_xmm0 = _mm_adds_epi16(r_xmm0, r_xmm1);
	r_xmm0 = _mm_or_si128(r_xmm0, *((__m128i*) one_corr_128));
	r_xmm2 = r_xmm5;
	r_xmm5 = _mm_adds_epi16(r_xmm5, r_xmm7);
	r_xmm1 = r_xmm6;
	r_xmm5 = _mm_adds_epi16(r_xmm5, *((__m128i*) round_inv_col_128_10));
	r_xmm2 = _mm_subs_epi16(r_xmm2, r_xmm7);
	r_xmm7 = temp7;
	r_xmm6 = _mm_adds_epi16(r_xmm6, r_xmm3);
	r_xmm6 = _mm_adds_epi16(r_xmm6, *((__m128i*) round_inv_col_128_10));
	r_xmm7 = _mm_adds_epi16(r_xmm7, r_xmm5);
	r_xmm7 = _mm_srai_epi16(r_xmm7, SHIFT_INV_COL10);
	r_xmm1 = _mm_subs_epi16(r_xmm1, r_xmm3);
	r_xmm1 = _mm_adds_epi16(r_xmm1, *((__m128i*) round_inv_corr_128_10));
	r_xmm3 = r_xmm6;
	r_xmm2 = _mm_adds_epi16(r_xmm2, *((__m128i*) round_inv_corr_128_10));
	r_xmm6 = _mm_adds_epi16(r_xmm6, r_xmm4);

	__m128i vadd = _mm_set1_epi16(addVal);
	__m128i mmax = _mm_set1_epi16(1023);
	__m128i mmin = _mm_setzero_si128();

	r_xmm7 = _mm_adds_epi16(r_xmm7, vadd);
	r_xmm7 = _mm_min_epi16(r_xmm7, mmax);
	r_xmm7 = _mm_max_epi16(r_xmm7, mmin);
	r_xmm7 = _mm_slli_epi16(r_xmm7, 6);

	r_xmm6 = _mm_srai_epi16(r_xmm6, SHIFT_INV_COL10);

	r_xmm6 = _mm_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm_min_epi16(r_xmm6, mmax);
	r_xmm6 = _mm_max_epi16(r_xmm6, mmin);
	r_xmm6 = _mm_slli_epi16(r_xmm6, 6);

	_mm_storeu_si128((__m128i*) (&dst[0]), r_xmm7);
	dst += stride;
	_mm_storeu_si128((__m128i*) (&dst[0]), r_xmm6);
	dst += stride;

	r_xmm7 = r_xmm1;
	r_xmm1 = _mm_adds_epi16(r_xmm1, r_xmm0);

	r_xmm1 = _mm_srai_epi16(r_xmm1, SHIFT_INV_COL10);
	r_xmm6 = temp3;
	r_xmm7 = _mm_subs_epi16(r_xmm7, r_xmm0);
	r_xmm7 = _mm_srai_epi16(r_xmm7, SHIFT_INV_COL10);

	r_xmm1 = _mm_adds_epi16(r_xmm1, vadd);
	r_xmm1 = _mm_min_epi16(r_xmm1, mmax);
	r_xmm1 = _mm_max_epi16(r_xmm1, mmin);
	r_xmm1 = _mm_slli_epi16(r_xmm1, 6);

	r_xmm5 = _mm_subs_epi16(r_xmm5, temp7);
	r_xmm5 = _mm_srai_epi16(r_xmm5, SHIFT_INV_COL10);

	r_xmm5 = _mm_adds_epi16(r_xmm5, vadd);
	r_xmm5 = _mm_min_epi16(r_xmm5, mmax);
	r_xmm5 = _mm_max_epi16(r_xmm5, mmin);
	r_xmm5 = _mm_slli_epi16(r_xmm5, 6);

	r_xmm3 = _mm_subs_epi16(r_xmm3, r_xmm4);
	r_xmm6 = _mm_adds_epi16(r_xmm6, r_xmm2);
	r_xmm2 = _mm_subs_epi16(r_xmm2, temp3);
	r_xmm6 = _mm_srai_epi16(r_xmm6, SHIFT_INV_COL10);
	r_xmm2 = _mm_srai_epi16(r_xmm2, SHIFT_INV_COL10);

	r_xmm6 = _mm_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm_min_epi16(r_xmm6, mmax);
	r_xmm6 = _mm_max_epi16(r_xmm6, mmin);
	r_xmm6 = _mm_slli_epi16(r_xmm6, 6);

	_mm_storeu_si128((__m128i*) (&dst[0]), r_xmm1);
	dst += stride;
	_mm_storeu_si128((__m128i*) (&dst[0]), r_xmm6);
	dst += stride;

	r_xmm3 = _mm_srai_epi16(r_xmm3, SHIFT_INV_COL10);

	r_xmm2 = _mm_adds_epi16(r_xmm2, vadd);
	r_xmm2 = _mm_min_epi16(r_xmm2, mmax);
	r_xmm2 = _mm_max_epi16(r_xmm2, mmin);
	r_xmm2 = _mm_slli_epi16(r_xmm2, 6);

	r_xmm7 = _mm_adds_epi16(r_xmm7, vadd);
	r_xmm7 = _mm_min_epi16(r_xmm7, mmax);
	r_xmm7 = _mm_max_epi16(r_xmm7, mmin);
	r_xmm7 = _mm_slli_epi16(r_xmm7, 6);

	_mm_storeu_si128((__m128i*) (&dst[0]), r_xmm2);
	dst += stride;
	_mm_storeu_si128((__m128i*) (&dst[0]), r_xmm7);
	dst += stride;

	r_xmm3 = _mm_adds_epi16(r_xmm3, vadd);
	r_xmm3 = _mm_min_epi16(r_xmm3, mmax);
	r_xmm3 = _mm_max_epi16(r_xmm3, mmin);
	r_xmm3 = _mm_slli_epi16(r_xmm3, 6);

	_mm_storeu_si128((__m128i*) (&dst[0]), r_xmm3);
	dst += stride;
	_mm_storeu_si128((__m128i*) (&dst[0]), r_xmm5);
	dst += stride;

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

//Convert 8 16Bit pixels into 8 16Bit U or V values
static inline __m128i VMX_ConvertRGBVec(__m128i r, __m128i g, __m128i b, short mulR, short mulG, short mulB, short add)
{
	__m128i y = _mm_mullo_epi16(r, _mm_set1_epi16(mulR));
	__m128i tmp = _mm_mullo_epi16(g, _mm_set1_epi16(mulG));
	y = _mm_adds_epi16(y, tmp);
	tmp = _mm_mullo_epi16(b, _mm_set1_epi16(mulB));
	y = _mm_adds_epi16(y, tmp);
	y = _mm_adds_epi16(y, _mm_set1_epi16(128));
	y = _mm_srai_epi16(y, 8);
	y = _mm_adds_epi16(y, _mm_set1_epi16(add));
	return y;
}
//Same as above, except that the G channel result can be > 32767, so we need to upscale to 32bit for all calculations
//as there is no _mm_mullo_ for unsigned 16bit.
static inline __m128i VMX_ConvertRGBVecU(__m128i r, __m128i g, __m128i b, short mulR, short mulG, short mulB, short add)
{
	__m128i y = _mm_mullo_epi16(r, _mm_set1_epi16(mulR));

	//Convert G to 32bit
	__m128i tmp = _mm_cvtepu16_epi32(g);
	tmp = _mm_mullo_epi32(tmp, _mm_set1_epi32(mulG));
	__m128i tmp2 = _mm_srli_si128(g, 8);
	tmp2 = _mm_cvtepi16_epi32(tmp2);
	tmp2 = _mm_mullo_epi32(tmp2, _mm_set1_epi32(mulG));
	tmp = _mm_packus_epi32(tmp, tmp2);
	y = _mm_adds_epu16(y, tmp);

	tmp = _mm_mullo_epi16(b, _mm_set1_epi16(mulB));
	y = _mm_adds_epu16(y, tmp);

	y = _mm_adds_epu16(y, _mm_set1_epi16(128));
	y = _mm_srli_epi16(y, 8);
	y = _mm_adds_epu16(y, _mm_set1_epi16(add));
	return y;
}
//Create 16BPP single channel vector from 8BPP source, I.E R0R0R0R0R0R0R0R0
static inline __m128i VMX_CreateRGBVec(__m128i m1, __m128i m2, char pos)
{
	__m128i r = _mm_shuffle_epi8(m1, _mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, pos + 12, -1, pos + 8, -1, pos + 4, -1, pos));
	__m128i tmp = _mm_shuffle_epi8(m2, _mm_set_epi8(-1, pos + 12, -1, pos + 8, -1, pos + 4, -1, pos, -1, -1, -1, -1, -1, -1, -1, -1));
	r = _mm_or_si128(r, tmp);
	return r;
}
//Converts a line of 16 pixels into the planar outputs in the following layout: YYYYYYYYYYYYYYYY,UUUUUUUU,VVVVVVVV,AAAAAAAAAAAAAAAA
static inline void VMX_ConvertBGRABlock(__m128i* mInput, BYTE* pY, BYTE* pU, BYTE* pV, BYTE* pA, ShortRGB cY, ShortRGB cU, ShortRGB cV)
{
	//Input = BGRA,BGRA,BGRA,BGRA x 4
	__m128i m1 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m2 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m3 = _mm_loadu_si128(mInput);
	mInput++;
	__m128i m4 = _mm_loadu_si128(mInput);

	__m128i a1 = VMX_CreateRGBVec(m1, m2, 3);
	__m128i r1 = VMX_CreateRGBVec(m1, m2, 2);
	__m128i g1 = VMX_CreateRGBVec(m1, m2, 1);
	__m128i b1 = VMX_CreateRGBVec(m1, m2, 0);

	__m128i a2 = VMX_CreateRGBVec(m3, m4, 3);
	__m128i r2 = VMX_CreateRGBVec(m3, m4, 2);
	__m128i g2 = VMX_CreateRGBVec(m3, m4, 1);
	__m128i b2 = VMX_CreateRGBVec(m3, m4, 0);

	__m128i y1 = VMX_ConvertRGBVecU(r1, g1, b1, cY.R, cY.G, cY.B, 16);
	__m128i u1 = VMX_ConvertRGBVec(r1, g1, b1, cU.R, cU.G, cU.B, 128);
	__m128i v1 = VMX_ConvertRGBVec(r1, g1, b1, cV.R, cV.G, cV.B, 128);

	__m128i y2 = VMX_ConvertRGBVecU(r2, g2, b2, cY.R, cY.G, cY.B, 16);
	__m128i u2 = VMX_ConvertRGBVec(r2, g2, b2, cU.R, cU.G, cU.B, 128);
	__m128i v2 = VMX_ConvertRGBVec(r2, g2, b2, cV.R, cV.G, cV.B, 128);

	u1 = _mm_hadd_epi16(u1, u2);
	u1 = _mm_srai_epi16(u1, 1);

	v1 = _mm_hadd_epi16(v1, v2);
	v1 = _mm_srai_epi16(v1, 1);

	y1 = _mm_packus_epi16(y1, y2);
	u1 = _mm_packus_epi16(u1, u1);
	v1 = _mm_packus_epi16(v1, v1);
	a1 = _mm_packus_epi16(a1, a2);

	_mm_storeu_si128((__m128i*) & pY[0], y1);
	_mm_storel_epi64((__m128i*) & pU[0], u1);
	_mm_storel_epi64((__m128i*) & pV[0], v1);
	_mm_storeu_si128((__m128i*) & pA[0], a1);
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
			VMX_ConvertBGRABlock(reinterpret_cast<__m128i*>(s + x * 4),
			                     pY + x, pU + (x >> 1), pV + (x >> 1), pA ? pA + x : dummyA,
			                     colorTables[0], colorTables[1], colorTables[2]);

		if (rem > 0)
		{
			alignas(16) BYTE tailIn[64] = {};
			std::memcpy(tailIn, s + fullPixels * 4, static_cast<size_t>(rem) * 4);
			alignas(16) BYTE tY[16] = {}, tU[16] = {}, tV[16] = {}, tA[16] = {};
			VMX_ConvertBGRABlock(reinterpret_cast<__m128i*>(tailIn), tY, tU, tV, tA,
			                     colorTables[0], colorTables[1], colorTables[2]);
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

void VMX_YUV4224ToBGRA(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pSrcA, int iStrideA, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	BYTE* alignedDst;
	int alignedStride;
	VMX_CreateAlignedStrideBuffer(pDst, dstStride, sz, &alignedDst, &alignedStride, 64, 4);

	int width = sz.width;
	int height = sz.height;

	BYTE* aDst = alignedDst;

	BYTE* pY = pSrcY;
	BYTE* pU = pSrcU;
	BYTE* pV = pSrcV;
	BYTE* pA = pSrcA;

	__m128i rounding = _mm_set1_epi16(8);

	for (int y = 0; y < height; y++)
	{
		BYTE* d = aDst;
		for (int x = 0; x < width; x += 16)
		{

			//Load 16 pixels from Y plane, 8 pixels each from U and V
			__m128i yLine = _mm_loadu_si128((__m128i*)pY);
			__m128i u = _mm_loadl_epi64((__m128i*)pU);
			__m128i v = _mm_loadl_epi64((__m128i*)pV);
			__m128i aLine = _mm_loadu_si128((__m128i*)pA);

			yLine = _mm_subs_epu8(yLine, _mm_set1_epi8(16));

			//Convert all planes to 16bit ready for multiplication
			__m128i y0 = _mm_cvtepu8_epi16(yLine);
			__m128i y1 = _mm_cvtepu8_epi16(_mm_srli_si128(yLine, 8));

			__m128i a0 = _mm_cvtepu8_epi16(aLine);
			__m128i a1 = _mm_cvtepu8_epi16(_mm_srli_si128(aLine, 8));

			u = _mm_cvtepu8_epi16(u);
			v = _mm_cvtepu8_epi16(v);
			u = _mm_sub_epi16(u, _mm_set1_epi16(128));
			v = _mm_sub_epi16(v, _mm_set1_epi16(128));

			//Duplicate U and V into pairs of the same value
			__m128i u0 = _mm_unpacklo_epi16(u, u);
			__m128i u1 = _mm_unpackhi_epi16(u, u);
			__m128i v0 = _mm_unpacklo_epi16(v, v);
			__m128i v1 = _mm_unpackhi_epi16(v, v);

			/////////////////
			//Pixel Group A
			/////////////////
			y0 = _mm_slli_epi16(y0, 6);
			y0 = _mm_mulhi_epi16(y0, _mm_set1_epi16(colorTable[0])); //19076

			v0 = _mm_slli_epi16(v0, 6);
			__m128i r = _mm_mulhi_epi16(v0, _mm_set1_epi16(colorTable[1])); //29372
			r = _mm_adds_epi16(r, y0);

			__m128i b = _mm_slli_epi16(u0, 7);
			b = _mm_mulhi_epi16(b, _mm_set1_epi16(colorTable[4])); //17304
			b = _mm_adds_epi16(b, y0);

			u0 = _mm_slli_epi16(u0, 6);
			__m128i g = _mm_mulhi_epi16(u0, _mm_set1_epi16(colorTable[2])); //3494
			__m128i tmp = _mm_mulhi_epi16(v0, _mm_set1_epi16(colorTable[3])); //8731
			g = _mm_subs_epi16(y0, g);
			g = _mm_subs_epi16(g, tmp);

			r = _mm_adds_epi16(r, rounding);
			g = _mm_adds_epi16(g, rounding);
			b = _mm_adds_epi16(b, rounding);
			r = _mm_srai_epi16(r, 4);
			g = _mm_srai_epi16(g, 4);
			b = _mm_srai_epi16(b, 4);

			//b g b g b g b g
			__m128i bg0 = _mm_unpacklo_epi16(b, g);
			__m128i bg1 = _mm_unpackhi_epi16(b, g);

			//r a r a r a r a
			__m128i ra0 = _mm_unpacklo_epi16(r, a0);
			__m128i ra1 = _mm_unpackhi_epi16(r, a0);

			//bgbgbgbgbgbgbgbg
			bg0 = _mm_packus_epi16(bg0, bg1);
			//rararararararara
			ra1 = _mm_packus_epi16(ra0, ra1);

			__m128i bgra0 = _mm_unpacklo_epi16(bg0, ra1);
			__m128i bgra1 = _mm_unpackhi_epi16(bg0, ra1);

			_mm_storeu_si128((__m128i*)d, bgra0);
			d += 16;
			_mm_storeu_si128((__m128i*)d, bgra1);
			d += 16;

			/////////////////
			//Pixel Group B
			/////////////////
			y1 = _mm_slli_epi16(y1, 6);
			y1 = _mm_mulhi_epi16(y1, _mm_set1_epi16(colorTable[0])); //19076

			v1 = _mm_slli_epi16(v1, 6);
			r = _mm_mulhi_epi16(v1, _mm_set1_epi16(colorTable[1])); //29372
			r = _mm_adds_epi16(r, y1);

			b = _mm_slli_epi16(u1, 7);
			b = _mm_mulhi_epi16(b, _mm_set1_epi16(colorTable[4])); //17304
			b = _mm_adds_epi16(b, y1);

			u1 = _mm_slli_epi16(u1, 6);
			g = _mm_mulhi_epi16(u1, _mm_set1_epi16(colorTable[2])); //3494
			tmp = _mm_mulhi_epi16(v1, _mm_set1_epi16(colorTable[3])); //8731
			g = _mm_subs_epi16(y1, g);
			g = _mm_subs_epi16(g, tmp);

			r = _mm_adds_epi16(r, rounding);
			g = _mm_adds_epi16(g, rounding);
			b = _mm_adds_epi16(b, rounding);
			r = _mm_srai_epi16(r, 4);
			g = _mm_srai_epi16(g, 4);
			b = _mm_srai_epi16(b, 4);

			//b g b g b g b g
			bg0 = _mm_unpacklo_epi16(b, g);
			bg1 = _mm_unpackhi_epi16(b, g);

			//r a r a r a r a
			ra0 = _mm_unpacklo_epi16(r, a1);
			ra1 = _mm_unpackhi_epi16(r, a1);

			//bgbgbgbgbgbgbgbg
			bg0 = _mm_packus_epi16(bg0, bg1);
			//rararararararara
			ra1 = _mm_packus_epi16(ra0, ra1);

			bgra0 = _mm_unpacklo_epi16(bg0, ra1);
			bgra1 = _mm_unpackhi_epi16(bg0, ra1);

			_mm_storeu_si128((__m128i*)d, bgra0);
			d += 16;
			_mm_storeu_si128((__m128i*)d, bgra1);
			d += 16;

			//Output = [BGRA BGRA BGRA BGRA] [BGRA BGRA BGRA BGRA]
			pY += 16;
			pU += 8;
			pV += 8;
			pA += 16;

		}
		pSrcY += iStrideY;
		pSrcU += iStrideU;
		pSrcV += iStrideV;
		pSrcA += iStrideA;
		pY = pSrcY;
		pU = pSrcU;
		pV = pSrcV;
		pA = pSrcA;
		aDst += alignedStride;
	}
	VMX_CopyFromAlignedStrideBufferAndFree(alignedDst, alignedStride, pDst, dstStride, sz, 4);
}

void VMX_YUV4224ToBGRX(BYTE* pSrcY, int iStrideY, BYTE* pSrcU, int iStrideU, BYTE* pSrcV, int iStrideV, BYTE* pDst, int dstStride, VMX_SIZE sz, const short* colorTable)
{
	//BGRX has no alpha plane. The BGRA converter reads 16 alpha bytes per 16 pixels and resets
	//to the row start every line, so one opaque row with stride 0 makes every alpha 255.
	BYTE* opaque = (BYTE*)malloc((size_t)sz.width + 64);
	memset(opaque, 0xFF, (size_t)sz.width + 64);
	VMX_YUV4224ToBGRA(pSrcY, iStrideY, pSrcU, iStrideU, pSrcV, iStrideV, opaque, 0, pDst, dstStride, sz, colorTable);
	free(opaque);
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