//AVX-512 (F+BW) four-block forward DCT + quantization, generated from the AVX2 two-block kernels.
//Every AVX2 operation works inside 128-bit lanes (one block per lane), so widening to 512 bits
//processes four horizontally adjacent blocks with bit-identical arithmetic.
#if defined(__GNUC__) || defined(__clang__)
VMX_AVX512_FN static inline __attribute__((always_inline)) __m512i VMX_SIGN_EPI16_512(__m512i a, __m512i b)
{
	const __mmask32 neg = (__mmask32)_mm512_movepi16_mask(b);
	const __mmask32 zero = (__mmask32)_mm512_cmpeq_epi16_mask(b, _mm512_setzero_si512());
	const __m512i negated = _mm512_sub_epi16(_mm512_setzero_si512(), a);
	const __m512i r = _mm512_mask_blend_epi16(neg, a, negated);
	return _mm512_maskz_mov_epi16((__mmask32)~zero, r);
}

VMX_AVX512_FN static VMX_ALWAYS_INLINE void VMX_FDCT_8X8_QUANT_ZIG_512_8(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m512i* out0, __m512i* out1, __m512i* out2, __m512i* out3, __m512i* out4, __m512i* out5, __m512i* out6, __m512i* out7)
{
	// Load four horizontally adjacent 8x8 blocks (32 bytes per row) and widen each byte to a word.
	__m256i iin0 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin1 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin2 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin3 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin4 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin5 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin6 = _mm256_loadu_si256((const __m256i*)&src[0]); src += stride;
	__m256i iin7 = _mm256_loadu_si256((const __m256i*)&src[0]);
	__m512i in0 = _mm512_cvtepu8_epi16(iin0);
	__m512i in1 = _mm512_cvtepu8_epi16(iin1);
	__m512i in2 = _mm512_cvtepu8_epi16(iin2);
	__m512i in3 = _mm512_cvtepu8_epi16(iin3);
	__m512i in4 = _mm512_cvtepu8_epi16(iin4);
	__m512i in5 = _mm512_cvtepu8_epi16(iin5);
	__m512i in6 = _mm512_cvtepu8_epi16(iin6);
	__m512i in7 = _mm512_cvtepu8_epi16(iin7);
	__m512i vadd = _mm512_set1_epi16(addVal);
	in0 = _mm512_adds_epi16(in0, vadd);
	in1 = _mm512_adds_epi16(in1, vadd);
	in2 = _mm512_adds_epi16(in2, vadd);
	in3 = _mm512_adds_epi16(in3, vadd);
	in4 = _mm512_adds_epi16(in4, vadd);
	in5 = _mm512_adds_epi16(in5, vadd);
	in6 = _mm512_adds_epi16(in6, vadd);
	in7 = _mm512_adds_epi16(in7, vadd);


	// Load input data
	__m512i xmm0 = in0; 
	__m512i xmm2 = in2;
	__m512i xmm3 = xmm0;
	__m512i xmm4 = xmm2;
	__m512i xmm7 = in7;
	__m512i xmm5 = in5;

	// First stage
	xmm0 = _mm512_subs_epi16(xmm0, xmm7); 
	xmm7 = _mm512_adds_epi16(xmm7, xmm3);         
	xmm2 = _mm512_subs_epi16(xmm2, xmm5);        
	xmm5 = _mm512_adds_epi16(xmm5, xmm4); 

	xmm3 = in3;
	xmm4 = in4;
	__m512i xmm1 = xmm3;
	xmm3 = _mm512_subs_epi16(xmm3, xmm4);
	xmm4 = _mm512_adds_epi16(xmm4, xmm1);

	__m512i xmm6 = in6;
	xmm1 = in1;
	__m512i tmp = xmm1;
	xmm1 = _mm512_subs_epi16(xmm1, xmm6);
	xmm6 = _mm512_adds_epi16(xmm6, tmp);

	// Second stage
	__m512i tm03 = _mm512_subs_epi16(xmm7, xmm4);
	__m512i tm12 = _mm512_subs_epi16(xmm6, xmm5);
	xmm4 = _mm512_adds_epi16(xmm4, xmm4);
	xmm5 = _mm512_adds_epi16(xmm5, xmm5);

	__m512i tp03 = _mm512_adds_epi16(xmm4, tm03);
	__m512i tp12 = _mm512_adds_epi16(xmm5, tm12);

	// Shift operations
	xmm2 = _mm512_slli_epi16(xmm2, SHIFT_FRW_COL + 1);  
	xmm1 = _mm512_slli_epi16(xmm1, SHIFT_FRW_COL + 1);    
	tp03 = _mm512_slli_epi16(tp03, SHIFT_FRW_COL);        
	tp12 = _mm512_slli_epi16(tp12, SHIFT_FRW_COL);   
	tm03 = _mm512_slli_epi16(tm03, SHIFT_FRW_COL);  
	tm12 = _mm512_slli_epi16(tm12, SHIFT_FRW_COL);  
	xmm3 = _mm512_slli_epi16(xmm3, SHIFT_FRW_COL); 
	xmm0 = _mm512_slli_epi16(xmm0, SHIFT_FRW_COL);  

	// Output calculations
	in4 = _mm512_subs_epi16(tp03, tp12); 
	__m512i diff = _mm512_subs_epi16(xmm1, xmm2); 
	tp12 = _mm512_adds_epi16(tp12, tp12);
	xmm2 = _mm512_adds_epi16(xmm2, xmm2);
	in0 = _mm512_adds_epi16(tp12, in4); 

	__m512i sum = _mm512_adds_epi16(xmm2, diff); 

	// Tan2
	__m512i tan2v = _mm512_set1_epi16(FDCT_TAN2);
	__m512i tmp1 = _mm512_mulhi_epi16(tan2v, tm03);
	in6 = _mm512_subs_epi16(tmp1, tm12); 
	__m512i tmp2 = _mm512_mulhi_epi16(tan2v, tm12);
	in2 = _mm512_adds_epi16(tmp2, tm03); 

	// Sqrt2
	__m512i sqrt2v = _mm512_set1_epi16(FDCT_SQRT2);
	__m512i rounder = _mm512_set1_epi16(FDCT_ROUND1);

	__m512i tp65 = _mm512_mulhi_epi16(sum, sqrt2v);
	in2 = _mm512_or_si512(in2, rounder);
	in6 = _mm512_or_si512(in6, rounder);
	__m512i tm65 = _mm512_mulhi_epi16(diff, sqrt2v);
	tp65 = _mm512_or_si512(tp65, rounder);

	// Final calculations
	__m512i tm465 = _mm512_subs_epi16(xmm3, tm65);
	__m512i tm765 = _mm512_subs_epi16(xmm0, tp65);
	__m512i tp765 = _mm512_adds_epi16(tp65, xmm0);
	__m512i tp465 = _mm512_adds_epi16(tm65, xmm3);

	__m512i tan3v = _mm512_set1_epi16(FDCT_TAN3);
	__m512i tan1v = _mm512_set1_epi16(FDCT_TAN1);

	__m512i tmp3 = _mm512_mulhi_epi16(tm465, tan3v);
	__m512i tmp4 = _mm512_mulhi_epi16(tp465, tan1v);
	tmp3 = _mm512_adds_epi16(tmp3, tm465);

	__m512i tmp5 = _mm512_mulhi_epi16(tm765, tan3v);
	tmp5 = _mm512_adds_epi16(tmp5, tm765);
	__m512i tmp6 = _mm512_mulhi_epi16(tp765, tan1v);

	in1 = _mm512_adds_epi16(tmp4, tp765);
	in3 = _mm512_subs_epi16(tm765, tmp3);
	in5 = _mm512_adds_epi16(tm465, tmp5);
	in7 = _mm512_subs_epi16(tmp6, tp465);

	__m512i round = _mm512_set1_epi32(RND_FRW_ROW);

	/////////////////////
	//ROW 0
	/////////////////////
	xmm0 = in0;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	__m512i temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab1_256[16]));
	__m512i temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab1_256[32]));
	__m512i temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab1_256[48]));
	__m512i temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab1_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in0 = xmm0;

	/////////////////////
	//ROW 1
	/////////////////////
	xmm0 = in1;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab2_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab2_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab2_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab2_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in1 = xmm0;

	/////////////////////
	//ROW 2
	/////////////////////
	xmm0 = in2;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab3_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab3_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab3_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab3_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in2 = xmm0;

	/////////////////////
	//ROW 3
	/////////////////////
	xmm0 = in3;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab4_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab4_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab4_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab4_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in3 = xmm0;

	/////////////////////
	//ROW 4
	/////////////////////
	xmm0 = in4;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab1_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab1_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab1_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab1_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in4 = xmm0;

	/////////////////////
	//ROW 5
	/////////////////////
	xmm0 = in5;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab4_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab4_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab4_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab4_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in5 = xmm0;

	/////////////////////
	//ROW 6
	/////////////////////
	xmm0 = in6;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab3_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab3_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab3_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab3_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in6 = xmm0;

	/////////////////////
	//ROW 7
	/////////////////////
	xmm0 = in7;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011 );
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab2_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab2_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab2_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab2_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in7 = xmm0;

	//===================
	//BEGIN QUANTIZATION. We eliminate the 4 shift back and forth by doing DCT and QUANTIZE together! 
	// This also improves the quality slightly due to less rounding errors...
	//===================

	//abs source
	__m512i b0 = _mm512_abs_epi16(in0);
	__m512i b1 = _mm512_abs_epi16(in1);
	__m512i b2 = _mm512_abs_epi16(in2);
	__m512i b3 = _mm512_abs_epi16(in3);
	__m512i b4 = _mm512_abs_epi16(in4);
	__m512i b5 = _mm512_abs_epi16(in5);
	__m512i b6 = _mm512_abs_epi16(in6);
	__m512i b7 = _mm512_abs_epi16(in7);

	//////shift 4 bits
	//b0 = _mm512_slli_epi16(b0, 4);
	//b1 = _mm512_slli_epi16(b1, 4);
	//b2 = _mm512_slli_epi16(b2, 4);
	//b3 = _mm512_slli_epi16(b3, 4);
	//b4 = _mm512_slli_epi16(b4, 4);
	//b5 = _mm512_slli_epi16(b5, 4);
	//b6 = _mm512_slli_epi16(b6, 4);
	//b7 = _mm512_slli_epi16(b7, 4);

	//load correction
	__m512i c0 = VMX_B4(&matrix[0]);
	__m512i c1 = VMX_B4(&matrix[16]);
	__m512i c2 = VMX_B4(&matrix[32]);
	__m512i c3 = VMX_B4(&matrix[48]);
	__m512i c4 = VMX_B4(&matrix[64]);
	__m512i c5 = VMX_B4(&matrix[80]);
	__m512i c6 = VMX_B4(&matrix[96]);
	__m512i c7 = VMX_B4(&matrix[112]);

	//add correction
	b0 = _mm512_add_epi16(b0, c0);
	b1 = _mm512_add_epi16(b1, c1);
	b2 = _mm512_add_epi16(b2, c2);
	b3 = _mm512_add_epi16(b3, c3);
	b4 = _mm512_add_epi16(b4, c4);
	b5 = _mm512_add_epi16(b5, c5);
	b6 = _mm512_add_epi16(b6, c6);
	b7 = _mm512_add_epi16(b7, c7);

	//load reciprocal
	c0 = VMX_B4(&matrix[128]);
	c1 = VMX_B4(&matrix[144]);
	c2 = VMX_B4(&matrix[160]);
	c3 = VMX_B4(&matrix[176]);
	c4 = VMX_B4(&matrix[192]);
	c5 = VMX_B4(&matrix[208]);
	c6 = VMX_B4(&matrix[224]);
	c7 = VMX_B4(&matrix[240]);


	//multiply reciprocal
	b0 = _mm512_mulhi_epu16(b0, c0);
	b1 = _mm512_mulhi_epu16(b1, c1);
	b2 = _mm512_mulhi_epu16(b2, c2);
	b3 = _mm512_mulhi_epu16(b3, c3);
	b4 = _mm512_mulhi_epu16(b4, c4);
	b5 = _mm512_mulhi_epu16(b5, c5);
	b6 = _mm512_mulhi_epu16(b6, c6);
	b7 = _mm512_mulhi_epu16(b7, c7);

	//load scale
	c0 = VMX_B4(&matrix[256]);
	c1 = VMX_B4(&matrix[272]);
	c2 = VMX_B4(&matrix[288]);
	c3 = VMX_B4(&matrix[304]);
	c4 = VMX_B4(&matrix[320]);
	c5 = VMX_B4(&matrix[336]);
	c6 = VMX_B4(&matrix[352]);
	c7 = VMX_B4(&matrix[368]);

	//multiply scale
	b0 = _mm512_mulhi_epu16(b0, c0);
	b1 = _mm512_mulhi_epu16(b1, c1);
	b2 = _mm512_mulhi_epu16(b2, c2);
	b3 = _mm512_mulhi_epu16(b3, c3);
	b4 = _mm512_mulhi_epu16(b4, c4);
	b5 = _mm512_mulhi_epu16(b5, c5);
	b6 = _mm512_mulhi_epu16(b6, c6);
	b7 = _mm512_mulhi_epu16(b7, c7);

	//sign
	in0 = VMX_SIGN_EPI16_512(b0, in0);
	in1 = VMX_SIGN_EPI16_512(b1, in1);
	in2 = VMX_SIGN_EPI16_512(b2, in2);
	in3 = VMX_SIGN_EPI16_512(b3, in3);
	in4 = VMX_SIGN_EPI16_512(b4, in4);
	in5 = VMX_SIGN_EPI16_512(b5, in5);
	in6 = VMX_SIGN_EPI16_512(b6, in6);
	in7 = VMX_SIGN_EPI16_512(b7, in7);

	//===================
	//BEGIN ZIG ZAG. ~38 instructions. Probably not optimal, but sure beats using a loop!
	//===================

	__m512i r0 = _mm512_unpacklo_epi16(in0, in1); 	//0	8	1	9	2	10	3	11
	__m512i r1 = _mm512_unpackhi_epi16(in0, in1); 	//4	12	5	13	6	14	7	15
	__m512i r2 = _mm512_unpacklo_epi16(in2, in3); 	// 16	24	17	25	18	26	19	27
	__m512i r3 = _mm512_unpackhi_epi16(in2, in3); 	//20	28	21	29	22	30	23	31
	__m512i r4 = _mm512_unpacklo_epi16(in4, in5); 	//32	40	33	41	34	42	35	43
	__m512i r5 = _mm512_unpackhi_epi16(in4, in5); 	//36	44	37	45	38	46	39	47
	__m512i r6 = _mm512_unpacklo_epi16(in6, in7); 	//48	56	49	57	50	58	51	59
	__m512i r7 = _mm512_unpackhi_epi16(in6, in7); 	//52	60	53	61	54	62	55	63		

	in0 = _mm512_shuffle_epi8(r0, _mm512_broadcast_i32x4(_mm_set_epi8(11, 10, 13, 12, 9, 8, 7, 6, -1, -1, 3, 2, 5, 4, 1, 0)));
	in2 = _mm512_bslli_epi128(in2, 6);
	in0 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x8)), in0, in2);
	__m512i t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1)), r2, r4);
	in1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(5)), r0, r1);
	t = _mm512_shuffle_epi8(t, _mm512_broadcast_i32x4(_mm_set_epi8(-1, -1, -1, -1, -1, -1, 9, 8, 7, 6, 1, 0, 3, 2, 5, 4)));
	in1 = _mm512_shuffle_epi8(in1, _mm512_broadcast_i32x4(_mm_set_epi8(5, 4, 1, 0, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)));
	in1 = _mm512_or_si512(in1, t);
	t = _mm512_alignr_epi8(r6, r1, 2);
	in2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(96)), r4, r2);
	in2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1 + 128)), in2, t);
	in2 = _mm512_shuffle_epi8(in2, _mm512_broadcast_i32x4(_mm_set_epi8(9, 8, 7, 6, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0)));
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(7)), r1, r3);
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(128)), t, r2);
	in3 = _mm512_shuffle_epi8(t, _mm512_broadcast_i32x4(_mm_set_epi8(3, 2, 5, 4, 11, 10, 13, 12, 9, 8, 7, 6, 1, 0, 15, 14)));
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(30)), r4, r6);
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1)), t, r5);
	in4 = _mm512_shuffle_epi8(t, _mm512_broadcast_i32x4(_mm_set_epi8(1, 0, 15, 14, 9, 8, 7, 6, 3, 2, 5, 4, 11, 10, 13, 12)));
	t = _mm512_alignr_epi8(r6, r1, 14);
	in5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(6)), r3, r5);
	in5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1 + 128)), in5, t);
	in5 = _mm512_shuffle_epi8(in5, _mm512_broadcast_i32x4(_mm_set_epi8(15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 9, 8, 7, 6)));
	in6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(128)), r5, r3);
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1)), r6, r7);
	t = _mm512_shuffle_epi8(t, _mm512_broadcast_i32x4(_mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 0, 15, 14, 11, 10)));
	in6 = _mm512_shuffle_epi8(in6, _mm512_broadcast_i32x4(_mm_set_epi8(11, 10, 13, 12, 15, 14, 9, 8, 7, 6, -1, -1, -1, -1, -1, -1)));
	r5 = _mm512_bsrli_epi128(r5, 6);
	in6 = _mm512_or_si512(in6, t);
	in7 = _mm512_shuffle_epi8(r7, _mm512_broadcast_i32x4(_mm_set_epi8(15, 14, 11, 10, 13, 12, -1, -1, 9, 8, 7, 6, 3, 2, 5, 4)));
	in7 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x10)), in7, r5);

	*out0 = in0;
	*out1 = in1;
	*out2 = in2;
	*out3 = in3;
	*out4 = in4;
	*out5 = in5;
	*out6 = in6;
	*out7 = in7;
}

VMX_AVX512_FN static VMX_ALWAYS_INLINE void VMX_FDCT_8X8_QUANT_ZIG_512_16(const BYTE* src, int stride, unsigned short* matrix, short addVal, __m512i* out0, __m512i* out1, __m512i* out2, __m512i* out3, __m512i* out4, __m512i* out5, __m512i* out6, __m512i* out7)
{
	// Load four horizontally adjacent 8x8 blocks (64 bytes = 32 samples per row).
	__m512i in0 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in1 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in2 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in3 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in4 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in5 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in6 = _mm512_loadu_si512((const void*)&src[0]); src += stride;
	__m512i in7 = _mm512_loadu_si512((const void*)&src[0]);
	//Shift down by 6 bits, as actual DCT range is between -512 and +512
	in0 = _mm512_srli_epi16(in0, 6);
	in1 = _mm512_srli_epi16(in1, 6);
	in2 = _mm512_srli_epi16(in2, 6);
	in3 = _mm512_srli_epi16(in3, 6);
	in4 = _mm512_srli_epi16(in4, 6);
	in5 = _mm512_srli_epi16(in5, 6);
	in6 = _mm512_srli_epi16(in6, 6);
	in7 = _mm512_srli_epi16(in7, 6);

	__m512i vadd = _mm512_set1_epi16(addVal);
	in0 = _mm512_adds_epi16(in0, vadd);
	in1 = _mm512_adds_epi16(in1, vadd);
	in2 = _mm512_adds_epi16(in2, vadd);
	in3 = _mm512_adds_epi16(in3, vadd);
	in4 = _mm512_adds_epi16(in4, vadd);
	in5 = _mm512_adds_epi16(in5, vadd);
	in6 = _mm512_adds_epi16(in6, vadd);
	in7 = _mm512_adds_epi16(in7, vadd);


	// Load input data
	__m512i xmm0 = in0;
	__m512i xmm2 = in2;
	__m512i xmm3 = xmm0;
	__m512i xmm4 = xmm2;
	__m512i xmm7 = in7;
	__m512i xmm5 = in5;

	// First stage
	xmm0 = _mm512_subs_epi16(xmm0, xmm7);
	xmm7 = _mm512_adds_epi16(xmm7, xmm3);
	xmm2 = _mm512_subs_epi16(xmm2, xmm5);
	xmm5 = _mm512_adds_epi16(xmm5, xmm4);

	xmm3 = in3;
	xmm4 = in4;
	__m512i xmm1 = xmm3;
	xmm3 = _mm512_subs_epi16(xmm3, xmm4);
	xmm4 = _mm512_adds_epi16(xmm4, xmm1);

	__m512i xmm6 = in6;
	xmm1 = in1;
	__m512i tmp = xmm1;
	xmm1 = _mm512_subs_epi16(xmm1, xmm6);
	xmm6 = _mm512_adds_epi16(xmm6, tmp);

	// Second stage
	__m512i tm03 = _mm512_subs_epi16(xmm7, xmm4);
	__m512i tm12 = _mm512_subs_epi16(xmm6, xmm5);
	xmm4 = _mm512_adds_epi16(xmm4, xmm4);
	xmm5 = _mm512_adds_epi16(xmm5, xmm5);

	__m512i tp03 = _mm512_adds_epi16(xmm4, tm03);
	__m512i tp12 = _mm512_adds_epi16(xmm5, tm12);

	// Shift operations
	xmm2 = _mm512_slli_epi16(xmm2, SHIFT_FRW_COL10 + 1);
	xmm1 = _mm512_slli_epi16(xmm1, SHIFT_FRW_COL10 + 1);
	tp03 = _mm512_slli_epi16(tp03, SHIFT_FRW_COL10);
	tp12 = _mm512_slli_epi16(tp12, SHIFT_FRW_COL10);
	tm03 = _mm512_slli_epi16(tm03, SHIFT_FRW_COL10);
	tm12 = _mm512_slli_epi16(tm12, SHIFT_FRW_COL10);
	xmm3 = _mm512_slli_epi16(xmm3, SHIFT_FRW_COL10);
	xmm0 = _mm512_slli_epi16(xmm0, SHIFT_FRW_COL10);

	// Output calculations
	in4 = _mm512_subs_epi16(tp03, tp12);
	__m512i diff = _mm512_subs_epi16(xmm1, xmm2);
	tp12 = _mm512_adds_epi16(tp12, tp12);
	xmm2 = _mm512_adds_epi16(xmm2, xmm2);
	in0 = _mm512_adds_epi16(tp12, in4);

	__m512i sum = _mm512_adds_epi16(xmm2, diff);

	// Tan2
	__m512i tan2v = _mm512_set1_epi16(FDCT_TAN2);
	__m512i tmp1 = _mm512_mulhi_epi16(tan2v, tm03);
	in6 = _mm512_subs_epi16(tmp1, tm12);
	__m512i tmp2 = _mm512_mulhi_epi16(tan2v, tm12);
	in2 = _mm512_adds_epi16(tmp2, tm03);

	// Sqrt2
	__m512i sqrt2v = _mm512_set1_epi16(FDCT_SQRT2);
	__m512i rounder = _mm512_set1_epi16(FDCT_ROUND1);

	__m512i tp65 = _mm512_mulhi_epi16(sum, sqrt2v);
	in2 = _mm512_or_si512(in2, rounder);
	in6 = _mm512_or_si512(in6, rounder);
	__m512i tm65 = _mm512_mulhi_epi16(diff, sqrt2v);
	tp65 = _mm512_or_si512(tp65, rounder);

	// Final calculations
	__m512i tm465 = _mm512_subs_epi16(xmm3, tm65);
	__m512i tm765 = _mm512_subs_epi16(xmm0, tp65);
	__m512i tp765 = _mm512_adds_epi16(tp65, xmm0);
	__m512i tp465 = _mm512_adds_epi16(tm65, xmm3);

	__m512i tan3v = _mm512_set1_epi16(FDCT_TAN3);
	__m512i tan1v = _mm512_set1_epi16(FDCT_TAN1);

	__m512i tmp3 = _mm512_mulhi_epi16(tm465, tan3v);
	__m512i tmp4 = _mm512_mulhi_epi16(tp465, tan1v);
	tmp3 = _mm512_adds_epi16(tmp3, tm465);

	__m512i tmp5 = _mm512_mulhi_epi16(tm765, tan3v);
	tmp5 = _mm512_adds_epi16(tmp5, tm765);
	__m512i tmp6 = _mm512_mulhi_epi16(tp765, tan1v);

	in1 = _mm512_adds_epi16(tmp4, tp765);
	in3 = _mm512_subs_epi16(tm765, tmp3);
	in5 = _mm512_adds_epi16(tm465, tmp5);
	in7 = _mm512_subs_epi16(tmp6, tp465);

	__m512i round = _mm512_set1_epi32(RND_FRW_ROW10);

	/////////////////////
	//ROW 0
	/////////////////////
	xmm0 = in0;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	__m512i temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab1_256[16]));
	__m512i temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab1_256[32]));
	__m512i temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab1_256[48]));
	__m512i temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab1_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in0 = xmm0;

	/////////////////////
	//ROW 1
	/////////////////////
	xmm0 = in1;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab2_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab2_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab2_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab2_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in1 = xmm0;

	/////////////////////
	//ROW 2
	/////////////////////
	xmm0 = in2;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab3_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab3_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab3_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab3_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in2 = xmm0;

	/////////////////////
	//ROW 3
	/////////////////////
	xmm0 = in3;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab4_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab4_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab4_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab4_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in3 = xmm0;

	/////////////////////
	//ROW 4
	/////////////////////
	xmm0 = in4;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab1_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab1_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab1_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab1_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in4 = xmm0;

	/////////////////////
	//ROW 5
	/////////////////////
	xmm0 = in5;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab4_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab4_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab4_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab4_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in5 = xmm0;

	/////////////////////
	//ROW 6
	/////////////////////
	xmm0 = in6;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab3_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab3_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab3_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab3_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in6 = xmm0;

	/////////////////////
	//ROW 7
	/////////////////////
	xmm0 = in7;
	xmm1 = _mm512_shufflehi_epi16(xmm0, 0b00011011);
	xmm0 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01000100));
	xmm1 = _mm512_shuffle_epi32(xmm1, (_MM_PERM_ENUM)(0b11101110));

	xmm2 = xmm0;
	xmm0 = _mm512_adds_epi16(xmm0, xmm1);
	xmm2 = _mm512_subs_epi16(xmm2, xmm1);

	xmm0 = _mm512_unpacklo_epi32(xmm0, xmm2);
	xmm2 = _mm512_shuffle_epi32(xmm0, (_MM_PERM_ENUM)(0b01001110));

	temp1 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab2_256[16]));
	temp2 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab2_256[32]));
	temp3 = _mm512_madd_epi16(xmm2, VMX_B4(&ftab2_256[48]));
	temp4 = _mm512_madd_epi16(xmm0, VMX_B4(&ftab2_256[0]));

	xmm0 = _mm512_add_epi32(temp4, temp1);
	xmm2 = _mm512_add_epi32(temp3, temp2);

	xmm0 = _mm512_add_epi32(xmm0, round);
	xmm2 = _mm512_add_epi32(xmm2, round);

	xmm0 = _mm512_srai_epi32(xmm0, SHIFT_FRW_ROW10);
	xmm2 = _mm512_srai_epi32(xmm2, SHIFT_FRW_ROW10);

	xmm0 = _mm512_packs_epi32(xmm0, xmm2);

	in7 = xmm0;

	//===================
	//BEGIN QUANTIZATION. We eliminate the 4 shift back and forth by doing DCT and QUANTIZE together! 
	// This also improves the quality slightly due to less rounding errors...
	//===================

	//abs source
	__m512i b0 = _mm512_abs_epi16(in0);
	__m512i b1 = _mm512_abs_epi16(in1);
	__m512i b2 = _mm512_abs_epi16(in2);
	__m512i b3 = _mm512_abs_epi16(in3);
	__m512i b4 = _mm512_abs_epi16(in4);
	__m512i b5 = _mm512_abs_epi16(in5);
	__m512i b6 = _mm512_abs_epi16(in6);
	__m512i b7 = _mm512_abs_epi16(in7);

	//////shift 4 bits
	//b0 = _mm512_slli_epi16(b0, 4);
	//b1 = _mm512_slli_epi16(b1, 4);
	//b2 = _mm512_slli_epi16(b2, 4);
	//b3 = _mm512_slli_epi16(b3, 4);
	//b4 = _mm512_slli_epi16(b4, 4);
	//b5 = _mm512_slli_epi16(b5, 4);
	//b6 = _mm512_slli_epi16(b6, 4);
	//b7 = _mm512_slli_epi16(b7, 4);

	//load correction
	__m512i c0 = VMX_B4(&matrix[0]);
	__m512i c1 = VMX_B4(&matrix[16]);
	__m512i c2 = VMX_B4(&matrix[32]);
	__m512i c3 = VMX_B4(&matrix[48]);
	__m512i c4 = VMX_B4(&matrix[64]);
	__m512i c5 = VMX_B4(&matrix[80]);
	__m512i c6 = VMX_B4(&matrix[96]);
	__m512i c7 = VMX_B4(&matrix[112]);

	//add correction
	b0 = _mm512_add_epi16(b0, c0);
	b1 = _mm512_add_epi16(b1, c1);
	b2 = _mm512_add_epi16(b2, c2);
	b3 = _mm512_add_epi16(b3, c3);
	b4 = _mm512_add_epi16(b4, c4);
	b5 = _mm512_add_epi16(b5, c5);
	b6 = _mm512_add_epi16(b6, c6);
	b7 = _mm512_add_epi16(b7, c7);

	//load reciprocal
	c0 = VMX_B4(&matrix[128]);
	c1 = VMX_B4(&matrix[144]);
	c2 = VMX_B4(&matrix[160]);
	c3 = VMX_B4(&matrix[176]);
	c4 = VMX_B4(&matrix[192]);
	c5 = VMX_B4(&matrix[208]);
	c6 = VMX_B4(&matrix[224]);
	c7 = VMX_B4(&matrix[240]);


	//multiply reciprocal
	b0 = _mm512_mulhi_epu16(b0, c0);
	b1 = _mm512_mulhi_epu16(b1, c1);
	b2 = _mm512_mulhi_epu16(b2, c2);
	b3 = _mm512_mulhi_epu16(b3, c3);
	b4 = _mm512_mulhi_epu16(b4, c4);
	b5 = _mm512_mulhi_epu16(b5, c5);
	b6 = _mm512_mulhi_epu16(b6, c6);
	b7 = _mm512_mulhi_epu16(b7, c7);

	//load scale
	c0 = VMX_B4(&matrix[256]);
	c1 = VMX_B4(&matrix[272]);
	c2 = VMX_B4(&matrix[288]);
	c3 = VMX_B4(&matrix[304]);
	c4 = VMX_B4(&matrix[320]);
	c5 = VMX_B4(&matrix[336]);
	c6 = VMX_B4(&matrix[352]);
	c7 = VMX_B4(&matrix[368]);

	//multiply scale
	b0 = _mm512_mulhi_epu16(b0, c0);
	b1 = _mm512_mulhi_epu16(b1, c1);
	b2 = _mm512_mulhi_epu16(b2, c2);
	b3 = _mm512_mulhi_epu16(b3, c3);
	b4 = _mm512_mulhi_epu16(b4, c4);
	b5 = _mm512_mulhi_epu16(b5, c5);
	b6 = _mm512_mulhi_epu16(b6, c6);
	b7 = _mm512_mulhi_epu16(b7, c7);

	//sign
	in0 = VMX_SIGN_EPI16_512(b0, in0);
	in1 = VMX_SIGN_EPI16_512(b1, in1);
	in2 = VMX_SIGN_EPI16_512(b2, in2);
	in3 = VMX_SIGN_EPI16_512(b3, in3);
	in4 = VMX_SIGN_EPI16_512(b4, in4);
	in5 = VMX_SIGN_EPI16_512(b5, in5);
	in6 = VMX_SIGN_EPI16_512(b6, in6);
	in7 = VMX_SIGN_EPI16_512(b7, in7);

	//===================
	//BEGIN ZIG ZAG. ~38 instructions. Probably not optimal, but sure beats using a loop!
	//===================

	__m512i r0 = _mm512_unpacklo_epi16(in0, in1); 	//0	8	1	9	2	10	3	11
	__m512i r1 = _mm512_unpackhi_epi16(in0, in1); 	//4	12	5	13	6	14	7	15
	__m512i r2 = _mm512_unpacklo_epi16(in2, in3); 	// 16	24	17	25	18	26	19	27
	__m512i r3 = _mm512_unpackhi_epi16(in2, in3); 	//20	28	21	29	22	30	23	31
	__m512i r4 = _mm512_unpacklo_epi16(in4, in5); 	//32	40	33	41	34	42	35	43
	__m512i r5 = _mm512_unpackhi_epi16(in4, in5); 	//36	44	37	45	38	46	39	47
	__m512i r6 = _mm512_unpacklo_epi16(in6, in7); 	//48	56	49	57	50	58	51	59
	__m512i r7 = _mm512_unpackhi_epi16(in6, in7); 	//52	60	53	61	54	62	55	63		

	in0 = _mm512_shuffle_epi8(r0, _mm512_broadcast_i32x4(_mm_set_epi8(11, 10, 13, 12, 9, 8, 7, 6, -1, -1, 3, 2, 5, 4, 1, 0)));
	in2 = _mm512_bslli_epi128(in2, 6);
	in0 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x8)), in0, in2);
	__m512i t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1)), r2, r4);
	in1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(5)), r0, r1);
	t = _mm512_shuffle_epi8(t, _mm512_broadcast_i32x4(_mm_set_epi8(-1, -1, -1, -1, -1, -1, 9, 8, 7, 6, 1, 0, 3, 2, 5, 4)));
	in1 = _mm512_shuffle_epi8(in1, _mm512_broadcast_i32x4(_mm_set_epi8(5, 4, 1, 0, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)));
	in1 = _mm512_or_si512(in1, t);
	t = _mm512_alignr_epi8(r6, r1, 2);
	in2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(96)), r4, r2);
	in2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1 + 128)), in2, t);
	in2 = _mm512_shuffle_epi8(in2, _mm512_broadcast_i32x4(_mm_set_epi8(9, 8, 7, 6, 15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0)));
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(7)), r1, r3);
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(128)), t, r2);
	in3 = _mm512_shuffle_epi8(t, _mm512_broadcast_i32x4(_mm_set_epi8(3, 2, 5, 4, 11, 10, 13, 12, 9, 8, 7, 6, 1, 0, 15, 14)));
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(30)), r4, r6);
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1)), t, r5);
	in4 = _mm512_shuffle_epi8(t, _mm512_broadcast_i32x4(_mm_set_epi8(1, 0, 15, 14, 9, 8, 7, 6, 3, 2, 5, 4, 11, 10, 13, 12)));
	t = _mm512_alignr_epi8(r6, r1, 14);
	in5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(6)), r3, r5);
	in5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1 + 128)), in5, t);
	in5 = _mm512_shuffle_epi8(in5, _mm512_broadcast_i32x4(_mm_set_epi8(15, 14, 3, 2, 5, 4, 11, 10, 13, 12, 1, 0, 9, 8, 7, 6)));
	in6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(128)), r5, r3);
	t = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(1)), r6, r7);
	t = _mm512_shuffle_epi8(t, _mm512_broadcast_i32x4(_mm_set_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 0, 15, 14, 11, 10)));
	in6 = _mm512_shuffle_epi8(in6, _mm512_broadcast_i32x4(_mm_set_epi8(11, 10, 13, 12, 15, 14, 9, 8, 7, 6, -1, -1, -1, -1, -1, -1)));
	r5 = _mm512_bsrli_epi128(r5, 6);
	in6 = _mm512_or_si512(in6, t);
	in7 = _mm512_shuffle_epi8(r7, _mm512_broadcast_i32x4(_mm_set_epi8(15, 14, 11, 10, 13, 12, -1, -1, 9, 8, 7, 6, 3, 2, 5, 4)));
	in7 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x10)), in7, r5);

	*out0 = in0;
	*out1 = in1;
	*out2 = in2;
	*out3 = in3;
	*out4 = in4;
	*out5 = in5;
	*out6 = in6;
	*out7 = in7;
}
struct alignas(32) VMX_COEF4_512
{
	__m256i lo[8];
	__m256i hi[8];
};
VMX_AVX512_FN static void VMX_FDCT_QUAD_512_8(const BYTE* src, int stride, unsigned short* matrix, short addVal, VMX_COEF4_512* out)
{
	__m512i q0, q1, q2, q3, q4, q5, q6, q7;
	VMX_FDCT_8X8_QUANT_ZIG_512_8(src, stride, matrix, addVal, &q0, &q1, &q2, &q3, &q4, &q5, &q6, &q7);
	out->lo[0] = _mm512_castsi512_si256(q0);
	out->hi[0] = _mm512_extracti64x4_epi64(q0, 1);
	out->lo[1] = _mm512_castsi512_si256(q1);
	out->hi[1] = _mm512_extracti64x4_epi64(q1, 1);
	out->lo[2] = _mm512_castsi512_si256(q2);
	out->hi[2] = _mm512_extracti64x4_epi64(q2, 1);
	out->lo[3] = _mm512_castsi512_si256(q3);
	out->hi[3] = _mm512_extracti64x4_epi64(q3, 1);
	out->lo[4] = _mm512_castsi512_si256(q4);
	out->hi[4] = _mm512_extracti64x4_epi64(q4, 1);
	out->lo[5] = _mm512_castsi512_si256(q5);
	out->hi[5] = _mm512_extracti64x4_epi64(q5, 1);
	out->lo[6] = _mm512_castsi512_si256(q6);
	out->hi[6] = _mm512_extracti64x4_epi64(q6, 1);
	out->lo[7] = _mm512_castsi512_si256(q7);
	out->hi[7] = _mm512_extracti64x4_epi64(q7, 1);
}
VMX_AVX512_FN static void VMX_FDCT_QUAD_512_16(const BYTE* src, int stride, unsigned short* matrix, short addVal, VMX_COEF4_512* out)
{
	__m512i q0, q1, q2, q3, q4, q5, q6, q7;
	VMX_FDCT_8X8_QUANT_ZIG_512_16(src, stride, matrix, addVal, &q0, &q1, &q2, &q3, &q4, &q5, &q6, &q7);
	out->lo[0] = _mm512_castsi512_si256(q0);
	out->hi[0] = _mm512_extracti64x4_epi64(q0, 1);
	out->lo[1] = _mm512_castsi512_si256(q1);
	out->hi[1] = _mm512_extracti64x4_epi64(q1, 1);
	out->lo[2] = _mm512_castsi512_si256(q2);
	out->hi[2] = _mm512_extracti64x4_epi64(q2, 1);
	out->lo[3] = _mm512_castsi512_si256(q3);
	out->hi[3] = _mm512_extracti64x4_epi64(q3, 1);
	out->lo[4] = _mm512_castsi512_si256(q4);
	out->hi[4] = _mm512_extracti64x4_epi64(q4, 1);
	out->lo[5] = _mm512_castsi512_si256(q5);
	out->hi[5] = _mm512_extracti64x4_epi64(q5, 1);
	out->lo[6] = _mm512_castsi512_si256(q6);
	out->hi[6] = _mm512_extracti64x4_epi64(q6, 1);
	out->lo[7] = _mm512_castsi512_si256(q7);
	out->hi[7] = _mm512_extracti64x4_epi64(q7, 1);
}
#endif
