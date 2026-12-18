//AVX-512 (F+BW) 16-bit inverse DCT for four horizontally adjacent 8x8 blocks, generated from
//the AVX2 two-block 16-bit version. Lane k holds block k, so the arithmetic is bit-identical.
#if defined(__GNUC__) || defined(__clang__)
#define VMX_LOAD4ROWS_16(s, k) _mm512_inserti32x4(_mm512_inserti32x4(_mm512_inserti32x4(_mm512_castsi128_si512( \
	_mm_loadu_si128((const __m128i*)&(s)[0 + (k)])), _mm_loadu_si128((const __m128i*)&(s)[64 + (k)]), 1), \
	_mm_loadu_si128((const __m128i*)&(s)[128 + (k)]), 2), _mm_loadu_si128((const __m128i*)&(s)[192 + (k)]), 3)
template<int NR>
VMX_AVX512_FN static inline __attribute__((always_inline)) void VMX_IDCT512_16_Tail(__m512i a0, __m512i a1, __m512i a2, __m512i a3, __m512i a4, __m512i a5, __m512i a6, __m512i a7, unsigned short* matrix, BYTE* dst, int stride, short addVal) {
	if (2 >= NR) { a2 = _mm512_setzero_si512(); a3 = _mm512_setzero_si512(); }
	if (4 >= NR) { a4 = _mm512_setzero_si512(); a5 = _mm512_setzero_si512(); a6 = _mm512_setzero_si512(); a7 = _mm512_setzero_si512(); }
	//load quant
	__m512i c0 = VMX_B4(&matrix[0]);
	__m512i c1 = VMX_B4(&matrix[16]);
	__m512i c2 = VMX_B4(&matrix[32]);
	__m512i c3 = VMX_B4(&matrix[48]);
	__m512i c4 = VMX_B4(&matrix[64]);
	__m512i c5 = VMX_B4(&matrix[80]);
	__m512i c6 = VMX_B4(&matrix[96]);
	__m512i c7 = VMX_B4(&matrix[112]);

	//multiply
	a0 = _mm512_mullo_epi16(a0, c0);
	a1 = _mm512_mullo_epi16(a1, c1);
	a2 = _mm512_mullo_epi16(a2, c2);
	a3 = _mm512_mullo_epi16(a3, c3);
	a4 = _mm512_mullo_epi16(a4, c4);
	a5 = _mm512_mullo_epi16(a5, c5);
	a6 = _mm512_mullo_epi16(a6, c6);
	a7 = _mm512_mullo_epi16(a7, c7);

	//__m512i mmax = _mm512_set1_epi16(4095);
	//__m512i mmin = _mm512_set1_epi16(-4095);
	//a0 = _mm512_min_epi16(a0, mmax);
	//a0 = _mm512_max_epi16(a0, mmin);

	//a1 = _mm512_min_epi16(a1, mmax);
	//a1 = _mm512_max_epi16(a1, mmin);

	//a2 = _mm512_min_epi16(a2, mmax);
	//a2 = _mm512_max_epi16(a2, mmin);

	//a3 = _mm512_min_epi16(a3, mmax);
	//a3 = _mm512_max_epi16(a3, mmin);

	//a4 = _mm512_min_epi16(a4, mmax);
	//a4 = _mm512_max_epi16(a4, mmin);

	//a5 = _mm512_min_epi16(a5, mmax);
	//a5 = _mm512_max_epi16(a5, mmin);

	//a6 = _mm512_min_epi16(a6, mmax);
	//a6 = _mm512_max_epi16(a6, mmin);

	//a7 = _mm512_min_epi16(a7, mmax);
	//a7 = _mm512_max_epi16(a7, mmin);

	//shift
	a0 = _mm512_srai_epi16(a0, 2);
	a1 = _mm512_srai_epi16(a1, 2);
	a2 = _mm512_srai_epi16(a2, 2);
	a3 = _mm512_srai_epi16(a3, 2);
	a4 = _mm512_srai_epi16(a4, 2);
	a5 = _mm512_srai_epi16(a5, 2);
	a6 = _mm512_srai_epi16(a6, 2);
	a7 = _mm512_srai_epi16(a7, 2);


	// /////////////////////////////
	// //////////Row 1 And row 3
	// ////////////////////////////
	__m512i r_xmm0 = a0;
	__m512i r_xmm4 = a2;
	r_xmm0 = _mm512_shufflelo_epi16(r_xmm0, 0xd8);
	__m512i r_xmm1 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0));
	r_xmm1 = _mm512_madd_epi16(r_xmm1, VMX_B4(&tab_i_04_256[0]));
	__m512i r_xmm3 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0x55));
	r_xmm0 = _mm512_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm512_madd_epi16(r_xmm3, VMX_B4(&tab_i_04_256[32]));
	__m512i r_xmm2 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xaa));
	r_xmm0 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_madd_epi16(r_xmm2, VMX_B4(&tab_i_04_256[16]));
	r_xmm4 = _mm512_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm512_add_epi32(r_xmm1, VMX_B4(round_inv_row_256_10));
	r_xmm4 = _mm512_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm512_madd_epi16(r_xmm0, VMX_B4(&tab_i_04_256[48]));
	__m512i r_xmm5 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0));
	__m512i r_xmm6 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xaa));
	r_xmm5 = _mm512_madd_epi16(r_xmm5, VMX_B4(&tab_i_26_256[0]));
	r_xmm1 = _mm512_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	__m512i r_xmm7 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0x55));
	r_xmm6 = _mm512_madd_epi16(r_xmm6, VMX_B4(&tab_i_26_256[16]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm512_madd_epi16(r_xmm7, VMX_B4(&tab_i_26_256[32]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm512_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm512_add_epi32(r_xmm5, VMX_B4(round_inv_row_256_10));
	r_xmm4 = _mm512_madd_epi16(r_xmm4, VMX_B4(&tab_i_26_256[48]));
	r_xmm5 = _mm512_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm512_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm512_shuffle_epi32(r_xmm2, (_MM_PERM_ENUM)(0x1b));
	__m512i row0 = _mm512_packs_epi32(r_xmm0, r_xmm2);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm512_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm512_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm512_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm512_shuffle_epi32(r_xmm6, (_MM_PERM_ENUM)(0x1b));
	__m512i row2 = _mm512_packs_epi32(r_xmm4, r_xmm6);
	if (2 >= NR) row2 = _mm512_setzero_si512();
	// /////////////////////////////
	// //////////Row 5 And row 7
	// ////////////////////////////
	r_xmm0 = a4;
	r_xmm4 = a6;
	r_xmm0 = _mm512_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0));
	r_xmm1 = _mm512_madd_epi16(r_xmm1, VMX_B4(&tab_i_04_256[0]));
	r_xmm3 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0x55));
	r_xmm0 = _mm512_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm512_madd_epi16(r_xmm3, VMX_B4(&tab_i_04_256[32]));
	r_xmm2 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xaa));
	r_xmm0 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_madd_epi16(r_xmm2, VMX_B4(&tab_i_04_256[16]));
	r_xmm4 = _mm512_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm512_add_epi32(r_xmm1, VMX_B4(round_inv_row_256_10));
	r_xmm4 = _mm512_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm512_madd_epi16(r_xmm0, VMX_B4(&tab_i_04_256[48]));
	r_xmm5 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0));
	r_xmm6 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xaa));
	r_xmm5 = _mm512_madd_epi16(r_xmm5, VMX_B4(&tab_i_26_256[0]));
	r_xmm1 = _mm512_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0x55));
	r_xmm6 = _mm512_madd_epi16(r_xmm6, VMX_B4(&tab_i_26_256[16]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm512_madd_epi16(r_xmm7, VMX_B4(&tab_i_26_256[32]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm512_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm512_add_epi32(r_xmm5, VMX_B4(round_inv_row_256_10));
	r_xmm4 = _mm512_madd_epi16(r_xmm4, VMX_B4(&tab_i_26_256[48]));
	r_xmm5 = _mm512_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm512_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm512_shuffle_epi32(r_xmm2, (_MM_PERM_ENUM)(0x1b));
	__m512i row4 = _mm512_packs_epi32(r_xmm0, r_xmm2);
	if (4 >= NR) row4 = _mm512_setzero_si512();
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm512_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm512_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm512_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm512_shuffle_epi32(r_xmm6, (_MM_PERM_ENUM)(0x1b));
	__m512i row6 = _mm512_packs_epi32(r_xmm4, r_xmm6);
	if (6 >= NR) row6 = _mm512_setzero_si512();
	// /////////////////////////////
	// //////////Row 4 And row 2
	// ////////////////////////////
	r_xmm0 = a3;
	r_xmm4 = a1;
	r_xmm0 = _mm512_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0));
	r_xmm1 = _mm512_madd_epi16(r_xmm1, VMX_B4(&tab_i_35_256[0]));
	r_xmm3 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0x55));
	r_xmm0 = _mm512_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm512_madd_epi16(r_xmm3, VMX_B4(&tab_i_35_256[32]));
	r_xmm2 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xaa));
	r_xmm0 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_madd_epi16(r_xmm2, VMX_B4(&tab_i_35_256[16]));
	r_xmm4 = _mm512_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm512_add_epi32(r_xmm1, VMX_B4(round_inv_row_256_10));
	r_xmm4 = _mm512_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm512_madd_epi16(r_xmm0, VMX_B4(&tab_i_35_256[48]));
	r_xmm5 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0));
	r_xmm6 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xaa));
	r_xmm5 = _mm512_madd_epi16(r_xmm5, VMX_B4(&tab_i_17_256[0]));
	r_xmm1 = _mm512_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0x55));
	r_xmm6 = _mm512_madd_epi16(r_xmm6, VMX_B4(&tab_i_17_256[16]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm512_madd_epi16(r_xmm7, VMX_B4(&tab_i_17_256[32]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm512_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm512_add_epi32(r_xmm5, VMX_B4(round_inv_row_256_10));
	r_xmm4 = _mm512_madd_epi16(r_xmm4, VMX_B4(&tab_i_17_256[48]));
	r_xmm5 = _mm512_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm512_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm512_shuffle_epi32(r_xmm2, (_MM_PERM_ENUM)(0x1b));
	__m512i row3 = _mm512_packs_epi32(r_xmm0, r_xmm2);
	if (3 >= NR) row3 = _mm512_setzero_si512();
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm512_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm512_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm512_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm512_shuffle_epi32(r_xmm6, (_MM_PERM_ENUM)(0x1b));
	__m512i row1 = _mm512_packs_epi32(r_xmm4, r_xmm6);
	if (1 >= NR) row1 = _mm512_setzero_si512();
	// /////////////////////////////
	// //////////Row 6 And row 8
	// ////////////////////////////
	r_xmm0 = a5;
	r_xmm4 = a7;
	r_xmm0 = _mm512_shufflelo_epi16(r_xmm0, 0xd8);
	r_xmm1 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0));
	r_xmm1 = _mm512_madd_epi16(r_xmm1, VMX_B4(&tab_i_35_256[0]));
	r_xmm3 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0x55));
	r_xmm0 = _mm512_shufflehi_epi16(r_xmm0, 0xd8);
	r_xmm3 = _mm512_madd_epi16(r_xmm3, VMX_B4(&tab_i_35_256[32]));
	r_xmm2 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xaa));
	r_xmm0 = _mm512_shuffle_epi32(r_xmm0, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_madd_epi16(r_xmm2, VMX_B4(&tab_i_35_256[16]));
	r_xmm4 = _mm512_shufflehi_epi16(r_xmm4, 0xd8);
	r_xmm1 = _mm512_add_epi32(r_xmm1, VMX_B4(round_inv_row_256_10));
	r_xmm4 = _mm512_shufflelo_epi16(r_xmm4, 0xd8);
	r_xmm0 = _mm512_madd_epi16(r_xmm0, VMX_B4(&tab_i_35_256[48]));
	r_xmm5 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0));
	r_xmm6 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xaa));
	r_xmm5 = _mm512_madd_epi16(r_xmm5, VMX_B4(&tab_i_17_256[0]));
	r_xmm1 = _mm512_add_epi32(r_xmm1, r_xmm2);
	r_xmm2 = r_xmm1;
	r_xmm7 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0x55));
	r_xmm6 = _mm512_madd_epi16(r_xmm6, VMX_B4(&tab_i_17_256[16]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm3);
	r_xmm4 = _mm512_shuffle_epi32(r_xmm4, (_MM_PERM_ENUM)(0xff));
	r_xmm2 = _mm512_sub_epi32(r_xmm2, r_xmm0);
	r_xmm7 = _mm512_madd_epi16(r_xmm7, VMX_B4(&tab_i_17_256[32]));
	r_xmm0 = _mm512_add_epi32(r_xmm0, r_xmm1);
	r_xmm2 = _mm512_srai_epi32(r_xmm2, SHIFT_INV_ROW10);
	r_xmm5 = _mm512_add_epi32(r_xmm5, VMX_B4(round_inv_row_256_10));
	r_xmm4 = _mm512_madd_epi16(r_xmm4, VMX_B4(&tab_i_17_256[48]));
	r_xmm5 = _mm512_add_epi32(r_xmm5, r_xmm6);
	r_xmm6 = r_xmm5;
	r_xmm0 = _mm512_srai_epi32(r_xmm0, SHIFT_INV_ROW10);
	r_xmm2 = _mm512_shuffle_epi32(r_xmm2, (_MM_PERM_ENUM)(0x1b));
	__m512i row5 = _mm512_packs_epi32(r_xmm0, r_xmm2);
	if (5 >= NR) row5 = _mm512_setzero_si512();
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm7);
	r_xmm6 = _mm512_sub_epi32(r_xmm6, r_xmm4);
	r_xmm4 = _mm512_add_epi32(r_xmm4, r_xmm5);
	r_xmm6 = _mm512_srai_epi32(r_xmm6, SHIFT_INV_ROW10);
	r_xmm4 = _mm512_srai_epi32(r_xmm4, SHIFT_INV_ROW10);
	r_xmm6 = _mm512_shuffle_epi32(r_xmm6, (_MM_PERM_ENUM)(0x1b));
	__m512i row7 = _mm512_packs_epi32(r_xmm4, r_xmm6);
	if (7 >= NR) row7 = _mm512_setzero_si512();
	r_xmm1 = VMX_B4(tg_3_16_256);
	r_xmm2 = row5;
	r_xmm3 = row3;
	r_xmm0 = _mm512_mulhi_epi16(row5, r_xmm1);
	r_xmm1 = _mm512_mulhi_epi16(r_xmm1, r_xmm3);
	r_xmm5 = VMX_B4(tg_1_16_256);
	r_xmm6 = row7;
	r_xmm4 = _mm512_mulhi_epi16(row7, r_xmm5);
	r_xmm0 = _mm512_adds_epi16(r_xmm0, r_xmm2);
	r_xmm5 = _mm512_mulhi_epi16(r_xmm5, row1);
	r_xmm1 = _mm512_adds_epi16(r_xmm1, r_xmm3);
	r_xmm7 = row6;
	r_xmm0 = _mm512_adds_epi16(r_xmm0, r_xmm3);
	r_xmm3 = VMX_B4(tg_2_16_256);
	r_xmm2 = _mm512_subs_epi16(r_xmm2, r_xmm1);
	r_xmm7 = _mm512_mulhi_epi16(r_xmm7, r_xmm3);
	r_xmm1 = r_xmm0;
	r_xmm3 = _mm512_mulhi_epi16(r_xmm3, row2);
	r_xmm5 = _mm512_subs_epi16(r_xmm5, r_xmm6);
	r_xmm4 = _mm512_adds_epi16(r_xmm4, row1);
	r_xmm0 = _mm512_adds_epi16(r_xmm0, r_xmm4);
	r_xmm0 = _mm512_adds_epi16(r_xmm0, VMX_B4(one_corr_256));
	r_xmm4 = _mm512_subs_epi16(r_xmm4, r_xmm1);
	r_xmm6 = r_xmm5;
	r_xmm5 = _mm512_subs_epi16(r_xmm5, r_xmm2);
	r_xmm5 = _mm512_adds_epi16(r_xmm5, VMX_B4(one_corr_256));
	r_xmm6 = _mm512_adds_epi16(r_xmm6, r_xmm2);
	__m512i temp7 = r_xmm0;
	r_xmm1 = r_xmm4;
	r_xmm0 = VMX_B4(cos_4_16_256);
	r_xmm4 = _mm512_adds_epi16(r_xmm4, r_xmm5);
	r_xmm2 = VMX_B4(cos_4_16_256);
	r_xmm2 = _mm512_mulhi_epi16(r_xmm2, r_xmm4);
	__m512i temp3 = r_xmm6;
	r_xmm1 = _mm512_subs_epi16(r_xmm1, r_xmm5);
	r_xmm7 = _mm512_adds_epi16(r_xmm7, row2);
	r_xmm3 = _mm512_subs_epi16(r_xmm3, row6);
	r_xmm6 = row0;
	r_xmm0 = _mm512_mulhi_epi16(r_xmm0, r_xmm1);
	r_xmm5 = row4;
	r_xmm5 = _mm512_adds_epi16(r_xmm5, r_xmm6);
	r_xmm6 = _mm512_subs_epi16(r_xmm6, row4);
	r_xmm4 = _mm512_adds_epi16(r_xmm4, r_xmm2);
	r_xmm4 = _mm512_or_si512(r_xmm4, VMX_B4(one_corr_256));
	r_xmm0 = _mm512_adds_epi16(r_xmm0, r_xmm1);
	r_xmm0 = _mm512_or_si512(r_xmm0, VMX_B4(one_corr_256));
	r_xmm2 = r_xmm5;
	r_xmm5 = _mm512_adds_epi16(r_xmm5, r_xmm7);
	r_xmm1 = r_xmm6;
	r_xmm5 = _mm512_adds_epi16(r_xmm5, VMX_B4(round_inv_col_256_10));
	r_xmm2 = _mm512_subs_epi16(r_xmm2, r_xmm7);
	r_xmm7 = temp7;
	r_xmm6 = _mm512_adds_epi16(r_xmm6, r_xmm3);
	r_xmm6 = _mm512_adds_epi16(r_xmm6, VMX_B4(round_inv_col_256_10));
	r_xmm7 = _mm512_adds_epi16(r_xmm7, r_xmm5);
	r_xmm7 = _mm512_srai_epi16(r_xmm7, SHIFT_INV_COL10);
	r_xmm1 = _mm512_subs_epi16(r_xmm1, r_xmm3);
	r_xmm1 = _mm512_adds_epi16(r_xmm1, VMX_B4(round_inv_corr_256_10));
	r_xmm3 = r_xmm6;
	r_xmm2 = _mm512_adds_epi16(r_xmm2, VMX_B4(round_inv_corr_256_10));
	r_xmm6 = _mm512_adds_epi16(r_xmm6, r_xmm4);

	__m512i vadd = _mm512_set1_epi16(addVal);
	__m512i mmax = _mm512_set1_epi16(1023);
	__m512i mmin = _mm512_setzero_si512();

	r_xmm7 = _mm512_adds_epi16(r_xmm7, vadd);
	r_xmm7 = _mm512_min_epi16(r_xmm7, mmax);
	r_xmm7 = _mm512_max_epi16(r_xmm7, mmin);
	r_xmm7 = _mm512_slli_epi16(r_xmm7, 6);

	_mm512_storeu_si512((void*) (&dst[0]), r_xmm7);
	dst += stride;

	r_xmm6 = _mm512_srai_epi16(r_xmm6, SHIFT_INV_COL10);

	r_xmm6 = _mm512_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm512_min_epi16(r_xmm6, mmax);
	r_xmm6 = _mm512_max_epi16(r_xmm6, mmin);
	r_xmm6 = _mm512_slli_epi16(r_xmm6, 6);

	r_xmm7 = r_xmm1;
	r_xmm1 = _mm512_adds_epi16(r_xmm1, r_xmm0);

	r_xmm1 = _mm512_srai_epi16(r_xmm1, SHIFT_INV_COL10);

	_mm512_storeu_si512((void*) (&dst[0]), r_xmm6);
	dst += stride;

	r_xmm6 = temp3;
	r_xmm7 = _mm512_subs_epi16(r_xmm7, r_xmm0);
	r_xmm7 = _mm512_srai_epi16(r_xmm7, SHIFT_INV_COL10);

	r_xmm1 = _mm512_adds_epi16(r_xmm1, vadd);
	r_xmm1 = _mm512_min_epi16(r_xmm1, mmax);
	r_xmm1 = _mm512_max_epi16(r_xmm1, mmin);
	r_xmm1 = _mm512_slli_epi16(r_xmm1, 6);

	r_xmm5 = _mm512_subs_epi16(r_xmm5, temp7);
	r_xmm5 = _mm512_srai_epi16(r_xmm5, SHIFT_INV_COL10);

	r_xmm5 = _mm512_adds_epi16(r_xmm5, vadd);
	r_xmm5 = _mm512_min_epi16(r_xmm5, mmax);
	r_xmm5 = _mm512_max_epi16(r_xmm5, mmin);
	r_xmm5 = _mm512_slli_epi16(r_xmm5, 6);

	r_xmm3 = _mm512_subs_epi16(r_xmm3, r_xmm4);
	r_xmm6 = _mm512_adds_epi16(r_xmm6, r_xmm2);
	r_xmm2 = _mm512_subs_epi16(r_xmm2, temp3);
	r_xmm6 = _mm512_srai_epi16(r_xmm6, SHIFT_INV_COL10);
	r_xmm2 = _mm512_srai_epi16(r_xmm2, SHIFT_INV_COL10);

	r_xmm6 = _mm512_adds_epi16(r_xmm6, vadd);
	r_xmm6 = _mm512_min_epi16(r_xmm6, mmax);
	r_xmm6 = _mm512_max_epi16(r_xmm6, mmin);
	r_xmm6 = _mm512_slli_epi16(r_xmm6, 6);

	r_xmm3 = _mm512_srai_epi16(r_xmm3, SHIFT_INV_COL10);

	r_xmm2 = _mm512_adds_epi16(r_xmm2, vadd);
	r_xmm2 = _mm512_min_epi16(r_xmm2, mmax);
	r_xmm2 = _mm512_max_epi16(r_xmm2, mmin);
	r_xmm2 = _mm512_slli_epi16(r_xmm2, 6);

	r_xmm7 = _mm512_adds_epi16(r_xmm7, vadd);
	r_xmm7 = _mm512_min_epi16(r_xmm7, mmax);
	r_xmm7 = _mm512_max_epi16(r_xmm7, mmin);
	r_xmm7 = _mm512_slli_epi16(r_xmm7, 6);

	_mm512_storeu_si512((void*) (&dst[0]), r_xmm1);
	dst += stride;
	_mm512_storeu_si512((void*) (&dst[0]), r_xmm6);
	dst += stride;

	_mm512_storeu_si512((void*) (&dst[0]), r_xmm2);
	dst += stride;
	_mm512_storeu_si512((void*) (&dst[0]), r_xmm7);
	dst += stride;

	r_xmm3 = _mm512_adds_epi16(r_xmm3, vadd);
	r_xmm3 = _mm512_min_epi16(r_xmm3, mmax);
	r_xmm3 = _mm512_max_epi16(r_xmm3, mmin);
	r_xmm3 = _mm512_slli_epi16(r_xmm3, 6);

	_mm512_storeu_si512((void*) (&dst[0]), r_xmm3);
	dst += stride;
	_mm512_storeu_si512((void*) (&dst[0]), r_xmm5);
	dst += stride;

}

VMX_AVX512_FN void VMX_ZIG_INVQUANTIZE_IDCT_8X8_512_16(short* src, unsigned short* matrix, BYTE* dst, int stride, short addVal) {

	//load 8x8x16x2
	__m512i a0 = VMX_LOAD4ROWS_16(src, 0);
	__m512i a1 = VMX_LOAD4ROWS_16(src, 8);
	__m512i a2 = VMX_LOAD4ROWS_16(src, 16);
	__m512i a3 = VMX_LOAD4ROWS_16(src, 24);
	__m512i a4 = VMX_LOAD4ROWS_16(src, 32);
	__m512i a5 = VMX_LOAD4ROWS_16(src, 40);
	__m512i a6 = VMX_LOAD4ROWS_16(src, 48);
	__m512i a7 = VMX_LOAD4ROWS_16(src, 56);

	//Inverse Zig Zag ~47 instructions. Around 40% faster than a loop
	__m512i v0 = _mm512_shuffle_epi8(a0, _mm512_broadcast_i32x4(_mm_set_epi8(7, 6, 15, 14, 9, 8, 5, 4, 13, 12, 11, 10, 3, 2, 1, 0))); //0,1,5,6,2,4,7,3
	__m512i v1 = _mm512_shuffle_epi8(a1, _mm512_broadcast_i32x4(_mm_set_epi8(7, 6, 3, 2, 15, 14, 13, 12, 11, 10, 9, 8, 1, 0, 5, 4))); //10,8,12,13,14,15,9,11
	__m512i v3 = _mm512_shuffle_epi8(a3, _mm512_broadcast_i32x4(_mm_set_epi8(9, 8, 7, 6, 13, 12, 3, 2, 11, 10, 5, 4, 15, 14, 1, 0))); //24,31,26,29,25,30,27,28

	//a0 0, 1, 5, 6, 14, 15, 27, 28, 
	a0 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x30)), v0, v1); //-,0,0,0,14,15,-,-
	a0 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC0)), a0, v3); //-,-,-,-,-,-,27,28

	__m512i v2 = _mm512_shuffle_epi8(a2, _mm512_broadcast_i32x4(_mm_set_epi8(5, 4, 13, 12, 9, 8, 1, 0, 3, 2, 15, 14, 7, 6, 11, 10))); //21,19,23,17,16,20,22,18
	__m512i v5 = _mm512_shuffle_epi8(a5, _mm512_broadcast_i32x4(_mm_set_epi8(7, 6, 3, 2, 11, 10, 13, 12, 15, 14, 5, 4, 9, 8, 1, 0))); //40,44,42,47,46,45,41,43

	//a2 3, 8, 12, 17, 25, 30, 41, 43,
	a2 = _mm512_bsrli_epi128(v0, 14); //3
	a2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x30)), a2, v3); //25,30
	a2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x6)), a2, v1); //8,12
	a2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x8)), a2, v2); //-,-,-,17,-,-,-,-
	a2 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC0)), a2, v5); //-,-,-,-,-,-,41,43

	//v3 = _mm_shuffle_epi8(a3, _mm_set_epi8(-1, -1, 11, 10, 5, 4, 15, 14, 1, 0, -1, -1, -1, -1, -1, -1)); //-,-,-,24,31,26,29,-
	v3 = _mm512_bslli_epi128(v3, 6);
	__m512i v4 = _mm512_shuffle_epi8(a4, _mm512_broadcast_i32x4(_mm_set_epi8(13, 12, 3, 2, 5, 4, 15, 14, 1, 0, 11, 10, 9, 8, 7, 6))); //35,36,37,32,39,34,33,38

	//a1 2, 4, 7, 13, 16, 26, 29, 42,
	v0 = _mm512_bsrli_epi128(v0, 8); //2,4,7,3,0,0,0,0
	a1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x8)), v0, v1); //13
	a1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x10)), a1, v2); //-,-,-,-,16,-,-,-
	a1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x60)), a1, v3); //-,-,-,-,-,26,29,-

	__m512i v6 = _mm512_shuffle_epi8(a6, _mm512_broadcast_i32x4(_mm_set_epi8(13, 12, 9, 8, -1, -1, 5, 4, 3, 2, 1, 0, -1, -1, -1, -1))); //-,-,48,49,50,-,52,54
	__m512i v7 = _mm512_shuffle_epi8(a7, _mm512_broadcast_i32x4(_mm_set_epi8(15, 14, 13, 12, 5, 4, 3, 2, 11, 10, 7, 6, 1, 0, 9, 8))); //60,56,59,61,57,58,62,63

	//a4 10, 19, 23, 32, 39, 45, 52, 54, 
	a4 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC0)), v1, v6); //10 + 52,54
	a4 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x6)), a4, v2); //-,19,23,-,-,-,-,-
	a4 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x18)), a4, v4); //32,39
	a4 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x20)), a4, v5); //45

	__m512i x6 = _mm512_shuffle_epi8(a6, _mm512_broadcast_i32x4(_mm_set_epi8(11, 10, 15, 14, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1))); //-,-,-,-,-,51,55,53

	//a3 9, 11, 18, 24, 31, 40, 44, 53, 
	a3 = _mm512_bsrli_epi128(v1, 12); //9,11,-,-,-,-,-,-
	a3 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x18)), a3, v3); //-,-,-,24,31,-,-,-
	a3 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x80)), a3, x6); //53

	//a7 35, 36, 48, 49, 57, 58, 62, 63 
	a7 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x3)), v7, v4); //-,-,-,-,57,58,62,63 + //35,36
	a7 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC)), a7, v6); //48,49

	//a6 21, 34, 37, 47, 50, 56, 59, 61,
	a6 = _mm512_bslli_epi128(v7, 8); //-,-,-,-,56,59,61
	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x4)), a6, v4); //-,-,37,-,-,-,-,-
	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x10)), a6, v6); //50
	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x8)), a6, v5); //47
	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x1)), a6, v2); //21

	v4 = _mm512_bsrli_epi128(v4, 8); //-,34,33,38,-,-,-,-

	//a5 20, 22, 33, 38, 46, 51, 55, 60,
	v2 = _mm512_bsrli_epi128(v2, 10);
	a5 = _mm512_bslli_epi128(v7, 14); //-,-,-,-,-,-,60
	a5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0xC)), a5, v4); //33,38
	a5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x3)), a5, v2); //20,22
	a5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x10)), a5, v5); //46
	a5 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x60)), a5, x6); //51,55

	a6 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x2)), a6, v4); //34
	a3 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x4)), a3, v2); //18

	v5 = _mm512_bslli_epi128(v5, 10); //-,-,-,-,-,40,44,42
	a3 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x60)), a3, v5); //40,44
	a1 = _mm512_mask_blend_epi16((__mmask32)(0x01010101u * (unsigned)(0x80)), a1, v5); //42


	__m512i o23 = _mm512_or_si512(a2, a3);
	__m512i o47 = _mm512_or_si512(_mm512_or_si512(a4, a5), _mm512_or_si512(a6, a7));
	if ((_mm512_test_epi64_mask(o47, o47) == 0)) {
		if ((_mm512_test_epi64_mask(o23, o23) == 0)) VMX_IDCT512_16_Tail<2>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
		else VMX_IDCT512_16_Tail<4>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
	} else VMX_IDCT512_16_Tail<8>(a0, a1, a2, a3, a4, a5, a6, a7, matrix, dst, stride, addVal);
}
#endif
