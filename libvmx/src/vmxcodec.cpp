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
#include "vmxcodec.h"
#include "vmxcodec_hybrid.h"
#include <vector>
#include "thread_tasks.h"
#include <thread>
#include <atomic>
#include <chrono>
#include <iostream>
#include <fstream>
#if defined(__linux__) || defined(__ANDROID__)
#include <sched.h>   // sched_getaffinity / CPU_COUNT: how many CPUs this process may run on
#endif

#if defined(X64)
#include "vmxcodec_x86.h"
#if defined(AVX2)
#include "vmxcodec_avx2.h"
#endif
#endif

#if defined(ARM64)
#include "vmxcodec_arm.h"
#endif

#include "vmxcodec_common.h"

using namespace std;

static inline void VMX_SetQualityInternal(VMX_INSTANCE* instance, int q) 
{
	int index = 0;
	for (int i = 0; i < VMX_QUALITY_COUNT; i++)
	{
		if (VMX_QUALITY[i] >= (100 - q)) {
			q = 100 - VMX_QUALITY[i];
			index = i;
			break;
		}
	}
	instance->Quality = q;
	instance->DecodeMatrix = instance->DecodeQualityPresets[index];
	instance->EncodeMatrix = instance->EncodeQualityPresets[index];
	instance->DecodeMatrix256 = instance->DecodeQualityPresets256[index];
	instance->EncodeMatrix256 = instance->EncodeQualityPresets256[index];
}

VMX_API void VMX_SetQuality(VMX_INSTANCE* instance, int q)
{
	if (!instance) return;
	if (q > VMX_MAXQ) q = VMX_MAXQ;
	if (q < instance->MinQuality) q = instance->MinQuality;
	VMX_SetQualityInternal(instance, q);
}

VMX_API int VMX_GetQuality(VMX_INSTANCE* instance)
{
	if (!instance) return 0;
	return instance->Quality;
}

VMX_API void VMX_GetEncodingParameters(VMX_INSTANCE* instance, int* frameMin, int* frameMax, int* minQuality, int* dcShift)
{
	if (!instance) return;
	*frameMin = instance->TargetBytesPerFrameMin;
	*frameMax = instance->TargetBytesPerFrameMax;
	*minQuality = instance->MinQuality;
	*dcShift = instance->DCShift;
}

VMX_API void VMX_SetEncodingParameters(VMX_INSTANCE* instance, int frameMin, int frameMax, int minQuality, int dcShift)
{
	if (!instance) return;
	instance->TargetBytesPerFrameMin = frameMin;
	instance->TargetBytesPerFrameMax = frameMax;
	instance->MinQuality = minQuality;
	// DC coefficients are 16-bit. Keep reconstruction shifts within a defined range.
	instance->DCShift = dcShift < 0 ? 0 : (dcShift > 15 ? 15 : dcShift);
}

// Number of 0xFF bytes kept immediately after every loaded stream so the entropy
// decoder always reads deterministic guard data, even for empty or very short
// streams. The reader refills in sizeof(buffer_t) (8-byte) chunks and looks at
// most 12 bits ahead, so 64 bytes leave eight refills of slack.
static const int StreamGuardBytes = 64;

// Re-establish the guard just past a loaded stream. `len` is clamped to
// MaxStreamLength by the caller; for AC streams the reserved tail past
// MaxStreamLength is already 0xFF and survives every load, so this only needs
// to cover the gap between the loaded length and that tail.
static inline void VMX_GuardLoadedStream(VMX_SLICE_DATA& d, uint32_t len)
{
	int room = d.MaxStreamLength - (int)len;
	int guard = room < StreamGuardBytes ? room : StreamGuardBytes;
	if (guard > 0) memset(d.Stream + len, 0xFF, guard);
}

void VMX_ResetData(VMX_SLICE_DATA* s)
{
	s->StreamPos = s->Stream;
	s->BitsLeft = VMX_BITSSIZE;
	s->Temp = 0;
	memcpy(&s->TempRead, s->StreamPos, sizeof(buffer_t));
	s->TempRead = VMX_BUFFERSWAP(s->TempRead);
}

void VMX_ResetStream(VMX_INSTANCE* instance)
{
	for (int i = 0; i < instance->SliceCount; i++)
	{
		VMX_ResetData(&(instance->Slices[i]->AC));
		VMX_ResetData(&(instance->Slices[i]->DC));
	}
}

VMX_API void VMX_Destroy(VMX_INSTANCE* instance)
{
	if (instance)
	{
		if (instance->Tasks)
		{
			DestroyTasks(instance->Tasks);
			instance->Tasks = NULL;
		}
		if (instance->Planes[0].Data) _mm_free(instance->Planes[0].Data);
		if (instance->Planes[1].Data) _mm_free(instance->Planes[1].Data);
		if (instance->Planes[2].Data) _mm_free(instance->Planes[2].Data);
		if (instance->Planes[3].Data) _mm_free(instance->Planes[3].Data);
		if (instance->Slices) {
			for (int i = 0; i < instance->SliceCount; i++)
			{
				if (instance->Slices[i])
				{
					if (instance->Slices[i]->AC.Stream) _mm_free(instance->Slices[i]->AC.Stream);
					if (instance->Slices[i]->DC.Stream) _mm_free(instance->Slices[i]->DC.Stream);
					delete instance->Slices[i];
				}
			}
			delete[] instance->Slices;
		}
		for (int p = 0; p < VMX_QUALITY_COUNT; p++)
		{
			_mm_free(instance->EncodeQualityPresets[p]);
			_mm_free(instance->DecodeQualityPresets[p]);
			_mm_free(instance->EncodeQualityPresets256[p]);
			_mm_free(instance->DecodeQualityPresets256[p]);
		}
		delete instance;
	}
}

static inline int flss(unsigned short val)
{
	int bit = 16;
	if (val == 0) return 0;
	if ((val & 0xff00) == 0) {
		bit -= 8;
		val <<= 8;
	}
	if ((val & 0xF000) == 0) {
		bit -= 4;
		val <<= 4;
	}
	if ((val & 0xC000) == 0) {
		bit -= 2;
		val <<= 2;
	}
	if ((val & 0x8000) == 0) {
		bit -= 1;
		val <<= 1;
	}
	return bit;
}
static inline void createReciprocal(unsigned short divisor, unsigned short* dst)
{
	if (divisor == 1)
	{
		dst[0] = 0;
		dst[1] = 1;
		dst[2] = 1;
	}
	int b = flss(divisor) - 1;
	int r = 2 * 8 + b;
	uint32_t fq = (1 << r) / divisor;
	uint32_t fr = (1 << r) % divisor;
	uint16_t c = divisor / 2;
	if (fr == 0)
	{
		fq >>= 1;
		r -= 1;
	}
	else if (fr <= (divisor / 2U))
	{
		c += 1;
	}
	else {
		fq += 1;
	}
	uint16_t s = (1 << (2 * 8 * 2 - r));
	dst[0] = c;
	dst[1] = fq;
	dst[2] = s;
}

static int VMX_CalculateBitrate(int targetMbps, bool min)
{
	float t = (float)targetMbps;
	t /= (60 * 8);
	t *= 1048576;
	if (min)
	{
		t *= 0.95;
	}
	else 
	{
		t *= 1.05;
	}
	return (int)t;
}

/*
 * How many CPUs can this process actually run on right now? (opencamera-omt patch, ee94099)
 *
 * std::thread::hardware_concurrency() answers "how many CPUs are online", which includes cores this
 * process will never be scheduled on (a cpuset-restricted process, or an Android app whose
 * background work the scheduler parks on the little cores). The affinity mask is the number that
 * describes what can run; hardware_concurrency() is the fallback where there is no affinity API.
 */
static int VMX_AvailableCpuCount()
{
#if defined(__linux__) || defined(__ANDROID__)
	cpu_set_t set;
	CPU_ZERO(&set);
	if (sched_getaffinity(0, sizeof(set), &set) == 0)
	{
		int n = CPU_COUNT(&set);
		if (n >= 1)
			return n;
	}
#endif
	unsigned n = std::thread::hardware_concurrency();
	return n > 0 ? (int)n : 1;   // 0 means "could not determine" — never fan out to zero tasks
}

VMX_API VMX_INSTANCE* VMX_Create(VMX_SIZE dimensions, VMX_PROFILE profile, VMX_COLORSPACE colorSpace)
{
	if (dimensions.width < VMX_MIN_WIDTH) return NULL;
	if (dimensions.width > VMX_MAX_WIDTH) return NULL;
	if (dimensions.height < VMX_MIN_HEIGHT) return NULL;
	if (dimensions.height > VMX_MAX_HEIGHT) return NULL;
	if (dimensions.width % 2) return NULL;

	VMX_INSTANCE* instance = new VMX_INSTANCE;

	if (profile == VMX_PROFILE_DEFAULT) { profile = VMX_PROFILE_HQ; }

	instance->avx2 = 0;

#if defined(X64)
	//Require both AVX2 and BMI2 for the 256-bit path.
	//That path only actually uses BMI1 + LZCNT (BEXTR in the entropy decoder, TZCNT when
	//scanning AC runs). 
	//Checking for BMI2 is simpler than an extra check for LZCNT, since hardly any CPUs are still in use that have BMI1, AVX2 and LZCNT without BMI2 anyway.
	#if defined(__GNUC__)
		if (__builtin_cpu_supports("avx2")) {
			instance->avx2 = 1;
		}
		if (!__builtin_cpu_supports("bmi2")) {
			instance->avx2 = 0;
		}
	#else
		int cpu_info7[4] = { 0 };
		__cpuidex(cpu_info7, 7, 0);

		//avx2
		if ((cpu_info7[1] & (1 << 5)) != 0)
		{
			instance->avx2 = 1;
		}

		//bmi2
		if ((cpu_info7[1] & (1 << 8)) == 0)
		{
			instance->avx2 = 0;
		}
	#endif
#endif

	if (colorSpace == VMX_COLORSPACE_UNDEFINED) {
		if (dimensions.height >= 720) {
			colorSpace = VMX_COLORSPACE_BT709;
		}
		else {
			colorSpace = VMX_COLORSPACE_BT601;
		}
	}

	instance->Profile = profile;
	instance->MinQuality = 80;
	instance->DCShift = 0;
	instance->Format = VMX_FORMAT_PROGRESSIVE;
	instance->ColorSpace = colorSpace;


	for (int i = 0; i < VMX_BR_TABLE_COUNT; i++)
	{
		if (VMX_BITRATE_TABLE[i][VMX_BR_PROFILE_INDEX] == profile)
		{
			if (dimensions.height >= VMX_BITRATE_TABLE[i][VMX_BR_RESOLUTION_INDEX])
			{
				instance->MinQuality = VMX_BITRATE_TABLE[i][VMX_BR_MINQ_INDEX];
				instance->DCShift = VMX_BITRATE_TABLE[i][VMX_BR_SHIFT_INDEX];
				instance->Threads = VMX_BITRATE_TABLE[i][VMX_BR_THREADS_INDEX];
				instance->TargetBytesPerFrameMin = VMX_CalculateBitrate(VMX_BITRATE_TABLE[i][VMX_BR_TARGET_INDEX], true);
				instance->TargetBytesPerFrameMax = VMX_CalculateBitrate(VMX_BITRATE_TABLE[i][VMX_BR_TARGET_INDEX], false);
				break;
			}
		}
	}

	unsigned int nthreads = std::thread::hardware_concurrency();
	if (dimensions.height >= 4320)
	{
		if (nthreads >= 16)
		{
			instance->Threads = 16;
		}

	}
	else if (dimensions.height >= 2160)
	{
		if (nthreads >= 8)
		{
			instance->Threads = 8;
		}
	}	

#if defined(__ANDROID__)
	//The table's counts assume desktop cores: 2 threads at 720p and 1080p leave most of a phone idle. Slices are
	//handed out one at a time, so the little cores help without holding the frame back.
	if (dimensions.height >= 720 && dimensions.height < 4320 && nthreads > 2)
		instance->Threads = nthreads < 8 ? static_cast<int>(nthreads) : 8;
#endif

	//instance->Threads = 1;

	/* Cap the slice fan-out to the CPUs this process can run on (opencamera-omt patch, ee94099).
	 * Only the task fan-out changes: SliceCount and each task's slice range stay as the codec
	 * computed them, so the bitstream is unchanged (qa/vmx-thread-cap.cpp checks this). Clamped to
	 * >= 1 because the encoder divides by it. */
	{
		int runnable = VMX_AvailableCpuCount();
		if (runnable < 1) runnable = 1;
		if (instance->Threads > runnable) instance->Threads = runnable;
		if (instance->Threads < 1) instance->Threads = 1;
	}

	instance->Tasks = CreateTasks(instance->Threads);

	//128bit SIMD
	for (int i = 0; i < VMX_QUALITY_COUNT; i++)
	{
		instance->DecodeQualityPresets[i] = (unsigned short*)_mm_malloc(VMX_DECODE_MATRIX_COUNT * 2, 16);
		instance->EncodeQualityPresets[i] = (unsigned short*)_mm_malloc(VMX_ENCODE_MATRIX_COUNT * 2, 16);
		for (int y = 0; y < VMX_DECODE_MATRIX_COUNT; y++)
		{
			if (y == 0)
			{
				instance->DecodeQualityPresets[i][0] = VMX_DEFAULT_QUANTIZATION_MATRIX[0];
			}
			else {
				instance->DecodeQualityPresets[i][y] = VMX_DEFAULT_QUANTIZATION_MATRIX[y] * VMX_QUALITY[i];
			}
			unsigned short rc[3];
			createReciprocal(instance->DecodeQualityPresets[i][y], &rc[0]);
			instance->EncodeQualityPresets[i][y] = rc[0];
			instance->EncodeQualityPresets[i][y + 64] = rc[1];
			instance->EncodeQualityPresets[i][y + 128] = rc[2];
		}
	}

	//Duplicate matrices for 256bit
	for (int i = 0; i < VMX_QUALITY_COUNT; i++)
	{
		instance->DecodeQualityPresets256[i] = (unsigned short*)_mm_malloc(VMX_DECODE_MATRIX_COUNT * 4, 32);
		instance->EncodeQualityPresets256[i] = (unsigned short*)_mm_malloc(VMX_ENCODE_MATRIX_COUNT * 4, 32);
		for (int y = 0; y < VMX_DECODE_MATRIX_COUNT; y += 8)
		{
			memcpy(&instance->DecodeQualityPresets256[i][y * 2], &instance->DecodeQualityPresets[i][y], 16);
			memcpy(&instance->DecodeQualityPresets256[i][(y * 2) + 8], &instance->DecodeQualityPresets[i][y], 16);

			memcpy(&instance->EncodeQualityPresets256[i][y * 2], &instance->EncodeQualityPresets[i][y], 16);
			memcpy(&instance->EncodeQualityPresets256[i][(y * 2) + 8], &instance->EncodeQualityPresets[i][y], 16);

			memcpy(&instance->EncodeQualityPresets256[i][(y * 2) + 128], &instance->EncodeQualityPresets[i][y + 64], 16);
			memcpy(&instance->EncodeQualityPresets256[i][(y * 2) + 136], &instance->EncodeQualityPresets[i][y + 64], 16);

			memcpy(&instance->EncodeQualityPresets256[i][(y * 2) + 256], &instance->EncodeQualityPresets[i][y + 128], 16);
			memcpy(&instance->EncodeQualityPresets256[i][(y * 2) + 264], &instance->EncodeQualityPresets[i][y + 128], 16);

		}

	}

	instance->Planes[0].Index = 0;
	instance->Planes[1].Index = 1;
	instance->Planes[2].Index = 2;
	instance->Planes[3].Index = 3;

	instance->Planes[0].Size = dimensions;
	instance->Planes[1].Size.width = dimensions.width / 2;
	instance->Planes[1].Size.height = dimensions.height;
	instance->Planes[2].Size = instance->Planes[1].Size;
	instance->Planes[0].Stride = dimensions.width;
	instance->Planes[1].Stride = instance->Planes[1].Size.width;
	instance->Planes[2].Stride = instance->Planes[2].Size.width;
	//Alpha plane
	instance->Planes[3].Size = dimensions;
	instance->Planes[3].Stride = dimensions.width;

	//Preview Dimensions and alignment 
	instance->PreviewSize.width = dimensions.width >> 3;
	instance->PreviewSize.height = dimensions.height >> 3;
	VMX_ALIGN(instance->PreviewSize.width, 2);

	instance->PreviewSizeInterlaced = instance->PreviewSize;
	if (instance->PreviewSizeInterlaced.height % 2) instance->PreviewSizeInterlaced.height--;

	VMX_ALIGN(instance->Planes[0].Stride, 8);
	VMX_ALIGN(instance->Planes[1].Stride, 8);
	VMX_ALIGN(instance->Planes[2].Stride, 8);
	VMX_ALIGN(instance->Planes[3].Stride, 8);
	if (instance->Planes[1].Size.width % 16)
	{
		//We can't use AVX2 if uv plane width is not divisible by 16.
		//Even though there is sufficient space in the plane buffers and stride to avoid overflows, the resulting encoded file could have more 8x8 blocks
		//than non-AVX2 decoders expect, leading to a broken image.
		instance->avx2 = 0;
	}

	instance->AlignedHeight = dimensions.height;
	VMX_ALIGN(instance->AlignedHeight, 16);

	int planeLen = instance->Planes[0].Stride * instance->AlignedHeight * 2;
	instance->Planes[0].Data = (BYTE*)_mm_malloc(planeLen, VMX_ALIGNMENT);
	instance->Planes[1].Data = (BYTE*)_mm_malloc(planeLen, VMX_ALIGNMENT);
	instance->Planes[2].Data = (BYTE*)_mm_malloc(planeLen, VMX_ALIGNMENT);
	instance->Planes[3].Data = (BYTE*)_mm_malloc(planeLen, VMX_ALIGNMENT);

	//The planes start as deterministic black / neutral chroma / opaque alpha; skipped
	//blocks rely on that content. Fill them from the instance's own task threads: at
	//8K that is 4 x planeLen (about 1 GB) of fresh pages, and a single-threaded fill
	//is dominated by page faults. The pool below has already been created with
	//instance->Threads workers, so this adds no threads or other resources; the
	//thread count is still configurable through VMX_SetThreads after creation.
	{
		const BYTE fillValues[4] = { 0, 128, 128, 255 };
		const int workers = instance->Threads;
		const int chunk = (planeLen + workers - 1) / workers;
		for (int t = 0; t < workers; t++)
		{
			instance->Tasks->tasks[t]->Push([instance, t, chunk, planeLen, fillValues] {
				const int start = t * chunk;
				const int len = start + chunk > planeLen ? planeLen - start : chunk;
				if (len > 0)
				{
					for (int p = 0; p < 4; p++)
						memset(instance->Planes[p].Data + start, fillValues[p], len);
				}
			});
		}
		for (int t = 0; t < workers; t++) instance->Tasks->tasks[t]->Join();
	}

	instance->Planes[0].DataLowerPreview = instance->Planes[0].Data + ((instance->Planes[0].Stride) * (instance->AlignedHeight >> 4));
	instance->Planes[1].DataLowerPreview = instance->Planes[1].Data + ((instance->Planes[1].Stride) * (instance->AlignedHeight >> 4));
	instance->Planes[2].DataLowerPreview = instance->Planes[2].Data + ((instance->Planes[2].Stride) * (instance->AlignedHeight >> 4));
	instance->Planes[3].DataLowerPreview = instance->Planes[3].Data + ((instance->Planes[3].Stride) * (instance->AlignedHeight >> 4));

	instance->SliceCount = instance->AlignedHeight >> 4;
	instance->Slices = new VMX_SLICE_SET * [instance->SliceCount];

	int dcLen = instance->Planes[0].Stride * VMX_SLICE_HEIGHT * 2;
	int acLen = instance->Planes[0].Stride * VMX_SLICE_HEIGHT * 4;

	//Each ac stream contains 0xFF to prevent any corrupt frames overflowing the buffer at the entropy stage
	//The 2 bit code 11 is needed per pixel so (width * sliceHeight * planes) / 8 is enough
	//MaxStreamLength is reduced by this amount so it can't be overwritten in VMX_LoadFrom
	int protectionBytes = (instance->Planes[0].Stride * VMX_SLICE_HEIGHT * 4) >> 3;

	int offsets[4] = { 0,0,0,0 };
	int offsets16[4] = { 0,0,0,0 };
	for (int i = 0; i < instance->SliceCount; i++)
	{
		instance->Slices[i] = new VMX_SLICE_SET;
		instance->Slices[i]->DC.Stream = (BYTE*)_mm_malloc(dcLen, VMX_ALIGNMENT);
		instance->Slices[i]->AC.Stream = (BYTE*)_mm_malloc(acLen, VMX_ALIGNMENT);
		instance->Slices[i]->AC.StreamLength = 0;
		instance->Slices[i]->DC.StreamLength = 0;
		instance->Slices[i]->AC.MaxStreamLength = acLen - protectionBytes;
		instance->Slices[i]->DC.MaxStreamLength = dcLen;
		//Deterministic guards instead of filling the whole streams: the decoder only
		//reads the head (VMX_ResetData) and can overread a little past the end of a
		//loaded stream. Filling the middle added nothing: every load overwrites it,
		//and VMX_LoadFrom re-writes the guard after the loaded length. The AC tail
		//is reserved by MaxStreamLength so it survives every frame. DC reserves no
		//tail, so its tail guard remains best-effort, as before.
		memset(instance->Slices[i]->DC.Stream, 0xFF, dcLen < StreamGuardBytes ? dcLen : StreamGuardBytes);
		memset(instance->Slices[i]->AC.Stream, 0xFF, acLen < StreamGuardBytes ? acLen : StreamGuardBytes);
		memset(instance->Slices[i]->AC.Stream + (acLen - protectionBytes), 0xFF, protectionBytes);
		if (dcLen >= protectionBytes)
			memset(instance->Slices[i]->DC.Stream + (dcLen - protectionBytes), 0xFF, protectionBytes);

		instance->Slices[i]->PixelSize = { dimensions.width, VMX_SLICE_HEIGHT };
		if (i == instance->SliceCount - 1) {
			instance->Slices[i]->PixelSize.height = VMX_SLICE_HEIGHT - (instance->AlignedHeight - dimensions.height);
		}

		instance->Slices[i]->PixelSizeInterlaced = { dimensions.width, VMX_SLICE_HEIGHT };
		if ((i == ((instance->SliceCount >> 1) - 1)) || (i == instance->SliceCount - 1)) {
			instance->Slices[i]->PixelSizeInterlaced.height = VMX_SLICE_HEIGHT - ((instance->AlignedHeight - dimensions.height) >> 1);
		}

		if (i >= (instance->SliceCount >> 1)) {
			instance->Slices[i]->LowerField = 1;
		}
		else {
			instance->Slices[i]->LowerField = 0;
		}

		instance->Slices[i]->Offset[0] = offsets[0];
		instance->Slices[i]->Offset[1] = offsets[1];
		instance->Slices[i]->Offset[2] = offsets[2];
		instance->Slices[i]->Offset[3] = offsets[3];

		instance->Slices[i]->Offset16[0] = offsets16[0];
		instance->Slices[i]->Offset16[1] = offsets16[1];
		instance->Slices[i]->Offset16[2] = offsets16[2];
		instance->Slices[i]->Offset16[3] = offsets16[3];

		offsets[0] += instance->Planes[0].Stride * VMX_SLICE_HEIGHT;
		offsets[1] += instance->Planes[1].Stride * VMX_SLICE_HEIGHT;
		offsets[2] += instance->Planes[2].Stride * VMX_SLICE_HEIGHT;
		offsets[3] += instance->Planes[3].Stride * VMX_SLICE_HEIGHT;

		offsets16[0] += instance->Planes[0].Stride * VMX_SLICE_HEIGHT * 2;
		offsets16[1] += instance->Planes[1].Stride * VMX_SLICE_HEIGHT * 2;
		offsets16[2] += instance->Planes[2].Stride * VMX_SLICE_HEIGHT * 2;
		offsets16[3] += instance->Planes[3].Stride * VMX_SLICE_HEIGHT * 2;

	}
	VMX_ResetStream(instance);
	VMX_SetQuality(instance, 80);
	return instance;
}

#define CHECKBUFF(checkNumBytes) \
{ \
	if ((size_t)(maxB - b) < (size_t)(checkNumBytes)) { return VMX_ERR_BUFFER_OVERFLOW; } \
} 

#define CHECKBUFF_SAVE(checkNumBytes) \
{ \
	/* P0 #10 (from the desktop vendored copy): the old form was \
	   `if ((b + checkNumBytes) > maxB) return 0;`. Two problems. It FORMS the out-of-range \
	   pointer b+n before comparing it, which is undefined as soon as n points past the end of \
	   the caller's buffer; and it is a check that a hostile or corrupted n wins outright — n \
	   negative puts b+n BELOW maxB, the check passes, and the memcpy that follows is handed \
	   (size_t)(negative) as a length. Compare the bytes that are left instead, and refuse an n \
	   that cannot be a real write: the slice loops below pass `4 + len`, so anything under 4 \
	   is either a negative length or a length that wrapped in 32 bits on the way here. \
	   maxB >= b holds because VMX_SaveTo() rejects maxLen <= 0 before the first use. */ \
	const long long _remaining = (long long)(maxB - b); \
	const long long _need = (long long)(checkNumBytes); \
	if (_need < 4 || _need > _remaining) return 0; \
} 

inline void VMX_ConfigureInterlaced(VMX_INSTANCE* instance, int interlaced) {
	instance->Format = VMX_FORMAT_PROGRESSIVE;
	if (interlaced) {
		int height = instance->Planes[0].Size.height;
		//Only these three resolutions will work with interlaced, as they need to be divisible by slice height * 2. 1080 is an exception as it is aligned to 1088
		if (height == 480 || height == 576 || height == 1080) {
			instance->Format = VMX_FORMAT_INTERLACED;
		}
	}
}

//Copies of the compressed slice streams in VMX_SaveTo/VMX_LoadFrom. A high-bitrate 4K frame is several MB, which
//one thread copies in close to a millisecond; with more than one thread and enough bytes the copies are handed out
//to the instance's threads (the calling thread takes part). Every copy goes to its own disjoint range, so the bytes
//written are the same as the serial loop. Below about 1 MB waking the threads costs more than it saves, hence the
//2 MB threshold; smaller frames keep the original loop.
#if defined(_MSC_VER)
#define VMX_NOINLINE __declspec(noinline)
#else
#define VMX_NOINLINE __attribute__((noinline))
#endif
struct VMX_COPY_JOB { BYTE* dst; const BYTE* src; uint32_t len; };
static const size_t VMX_PARALLEL_COPY_MIN = 2 * 1024 * 1024;
static void VMX_CopyJobs(VMX_INSTANCE* instance, const VMX_COPY_JOB* jobs, int count, size_t totalBytes)
{
	int numThreads = instance->Threads;
	if (numThreads <= 1 || totalBytes < VMX_PARALLEL_COPY_MIN)
	{
		for (int i = 0; i < count; i++) memcpy(jobs[i].dst, jobs[i].src, jobs[i].len);
		return;
	}
	std::atomic<int> next(0);
	auto worker = [jobs, count, &next] {
		int i;
		while ((i = next.fetch_add(4, std::memory_order_relaxed)) < count)
		{
			int e = (i + 4 < count) ? i + 4 : count;
			for (; i < e; i++) memcpy(jobs[i].dst, jobs[i].src, jobs[i].len);
		}
	};
	for (int i = 1; i < numThreads; i++) instance->Tasks->tasks[i]->Push(worker);
	worker();
	for (int i = 1; i < numThreads; i++) instance->Tasks->tasks[i]->Join();
}

//Large-frame path of VMX_LoadFrom: parse and check every length first, then copy the streams on the instance's
//threads. On an error the slices that passed are still copied before returning, as the slice-by-slice loop did.
static VMX_NOINLINE VMX_ERR VMX_LoadStreamsParallel(VMX_INSTANCE* instance, BYTE* b, BYTE* maxB)
{
	uint32_t len = 0;
	std::vector<VMX_COPY_JOB> jobs;
	jobs.reserve((size_t)instance->SliceCount * 2);
	size_t totalBytes = 0;
	VMX_ERR err = VMX_ERR_OK;
	auto finish = [&]() {
		VMX_CopyJobs(instance, jobs.data(), (int)jobs.size(), totalBytes);
		for (size_t j = 0; j < jobs.size(); j++)
		{
			int i = (int)(j % instance->SliceCount);
			VMX_SLICE_DATA d = (j < (size_t)instance->SliceCount) ? instance->Slices[i]->DC : instance->Slices[i]->AC;
			VMX_GuardLoadedStream(d, jobs[j].len);
		}
	};
#define CHECKBUFF_LOAD(checkNumBytes) \
{ \
	if ((size_t)(maxB - b) < (size_t)(checkNumBytes)) { err = VMX_ERR_BUFFER_OVERFLOW; break; } \
}
	for (int i = 0; i < instance->SliceCount; i++)
	{
		VMX_SLICE_DATA d = instance->Slices[i]->DC;
		CHECKBUFF_LOAD(4);
		memcpy(&len, b, sizeof(uint32_t));
		b += 4;
		CHECKBUFF_LOAD(len);
		if (len > d.MaxStreamLength) { err = VMX_ERR_BUFFER_OVERFLOW; break; }
		jobs.push_back({ d.Stream, b, len });
		totalBytes += len;
		b += len;
		instance->Slices[i]->DC.StreamLength = len;
	}
	//We may be loading a preview only image which only has DC
	if (err == VMX_ERR_OK && b < maxB)
	{
		for (int i = 0; i < instance->SliceCount; i++)
		{
			VMX_SLICE_DATA d = instance->Slices[i]->AC;
			CHECKBUFF_LOAD(4);
			memcpy(&len, b, sizeof(uint32_t));
			b += 4;
			CHECKBUFF_LOAD(len);
			if (len > d.MaxStreamLength) { err = VMX_ERR_BUFFER_OVERFLOW; break; }
			jobs.push_back({ d.Stream, b, len });
			totalBytes += len;
			b += len;
			instance->Slices[i]->AC.StreamLength = len;
		}
	}
#undef CHECKBUFF_LOAD
	finish();
	return err;
}

VMX_API VMX_ERR VMX_LoadFrom(VMX_INSTANCE* instance, BYTE* data, int dataLen)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (!data) return VMX_ERR_INVALID_PARAMETERS;
	if (dataLen <= 0) return VMX_ERR_INVALID_PARAMETERS;

	BYTE* b = data;
	BYTE* maxB = data + dataLen;
	int offset = 0;
	int dcshift = 0;
	int format = 0;
	int sliceCount = 0;

	CHECKBUFF(5);

	if (b[0] == VMX_CODEC_FORMAT_PROGRESSIVE || b[0] == VMX_CODEC_FORMAT_INTERLACED || b[0] == VMX_CODEC_FORMAT_EXTENDED)
	{
		if (b[0] == VMX_CODEC_FORMAT_EXTENDED)
		{
			offset = 2;
			dcshift = b[1];
			if (dcshift > 15) return VMX_ERR_INVALID_PARAMETERS;
		}
		format = b[offset] - 1;
		sliceCount = b[offset + 2];
		if (sliceCount == 14 && instance->SliceCount == 270) sliceCount = 270; //Special case for 8K 4320p
		if (sliceCount == instance->SliceCount)
		{
			//Bypass min/max checking in setquality to ensure exact quality is used when decoding
			VMX_SetQualityInternal(instance, b[offset + 1]);
			b += (3 + offset);
			uint32_t len = 0;
			if (instance->Threads > 1 && (size_t)dataLen >= VMX_PARALLEL_COPY_MIN)
			{
				VMX_ERR err = VMX_LoadStreamsParallel(instance, b, maxB);
				if (err != VMX_ERR_OK) return err;
			}
			else
			{
				for (int i = 0; i < instance->SliceCount; i++)
				{
					VMX_SLICE_DATA d = instance->Slices[i]->DC;
					CHECKBUFF(4);
					memcpy(&len, b, sizeof(uint32_t));
					b += 4;
					CHECKBUFF(len);
					if (len > d.MaxStreamLength) return VMX_ERR_BUFFER_OVERFLOW;
					memcpy(d.Stream, b, len);
					b += len;
					VMX_GuardLoadedStream(d, len);
					instance->Slices[i]->DC.StreamLength = len;
				}
				//We may be loading a preview only image which only has DC
				if (b < maxB)
				{
					for (int i = 0; i < instance->SliceCount; i++)
					{
						VMX_SLICE_DATA d = instance->Slices[i]->AC;
						CHECKBUFF(4);
						memcpy(&len, b, sizeof(uint32_t));
						b += 4;
						CHECKBUFF(len);
						if (len > d.MaxStreamLength) return VMX_ERR_BUFFER_OVERFLOW;
						memcpy(d.Stream, b, len);
						b += len;
						VMX_GuardLoadedStream(d, len);
						instance->Slices[i]->AC.StreamLength = len;
					}
				}
			}
			//instance->Format = (VMX_FORMAT)format;
			VMX_ConfigureInterlaced(instance, format);
			instance->DCShift = dcshift;
			return VMX_ERR_OK;
		}
		else {
			return VMX_ERR_INVALID_SLICE_COUNT;
		}
	}
	else {
		return VMX_ERR_INVALID_CODEC_FORMAT;
	}
	return VMX_ERR_OK;
}

extern "C" {
VMX_API void VMX_DecodePlanePreview(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_DecodePlanePreviewInternal(instance, pPlane, s);
}

VMX_API void VMX_DecodePlane(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET * s)
{
	VMX_DecodePlaneInternal(instance, pPlane, s);
}

VMX_API void VMX_DecodePlane16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_DecodePlaneInternal16(instance, pPlane, s);
}
}

//Decodes planes y,u,v(,a) of slices [startIndex, startIndex+count). Pairs of slices are decoded together
//(see VMX_DecodePlanePairInternal) so the serial entropy chains of two independent bitstreams overlap.
//Within one slice the planes stay in y,u,v,a order because they share one continuous AC/DC stream.
static void VMX_DecodeSlicePlanes(VMX_INSTANCE* instance, int startIndex, int count, VMX_PLANE* y, VMX_PLANE* u, VMX_PLANE* v, VMX_PLANE* a)
{
	int i = startIndex;
	int end = startIndex + count;
	for (; i + 1 < end; i += 2)
	{
		VMX_SLICE_SET* sA = instance->Slices[i];
		VMX_SLICE_SET* sB = instance->Slices[i + 1];
		VMX_DecodePlanePairInternal(instance, y, sA, sB);
		VMX_DecodePlanePairInternal(instance, u, sA, sB);
		VMX_DecodePlanePairInternal(instance, v, sA, sB);
		if (a) VMX_DecodePlanePairInternal(instance, a, sA, sB);
	}
	for (; i < end; i++)
	{
		VMX_SLICE_SET* s = instance->Slices[i];
		VMX_DecodePlane(instance, y, s);
		VMX_DecodePlane(instance, u, s);
		VMX_DecodePlane(instance, v, s);
		if (a) VMX_DecodePlane(instance, a, s);
	}
}

void VMX_DecodeSlices(VMX_INSTANCE* instance, int startIndex, int count)
{
	VMX_PLANE y = instance->Planes[0];
	VMX_PLANE u = instance->Planes[1];
	VMX_PLANE v = instance->Planes[2];
	VMX_PLANE a = instance->Planes[3];

	const short* colorTable;

	if (instance->Format == VMX_FORMAT_PROGRESSIVE) {
		int sliceStride = instance->ImageStride * VMX_SLICE_HEIGHT;
		int sliceStrideA;
		int sliceStrideU;

		switch (instance->ImageFormat) 
		{
		case VMX_IMAGE_P216:
			sliceStrideU = instance->ImageStrideU * VMX_SLICE_HEIGHT;
			{
				//When the P216 Y rows are laid out exactly like the internal Y plane (ImageStride == Y plane row size),
				//full slices decode Y straight into the image, which saves copying the Y plane afterwards.
				//The last, partial slice still goes through the plane buffer so nothing is written past the image.
				VMX_PLANE yd = y;
				yd.Data = instance->ImageData;
				const bool directY = instance->ImageStride == y.Stride * 2;
				int i = startIndex;
				int end = startIndex + count;
				for (; i + 1 < end; i += 2)
				{
					VMX_SLICE_SET* sA = instance->Slices[i];
					VMX_SLICE_SET* sB = instance->Slices[i + 1];
					const bool d = directY && sA->PixelSize.height == VMX_SLICE_HEIGHT && sB->PixelSize.height == VMX_SLICE_HEIGHT;
					VMX_DecodePlanePairInternal16(instance, d ? &yd : &y, sA, sB);
					VMX_DecodePlanePairInternal16(instance, &u, sA, sB);
					VMX_DecodePlanePairInternal16(instance, &v, sA, sB);
					for (int j = i; j < i + 2; j++)
					{
						VMX_SLICE_SET* s = instance->Slices[j];
						VMX_PlanarToP216(d ? nullptr : y.Data + s->Offset16[0], y.Stride * 2,
							u.Data + s->Offset16[1], u.Stride * 2,
							v.Data + s->Offset16[2], v.Stride * 2,
							instance->ImageData + (j * sliceStride), instance->ImageStride,
							instance->ImageDataU + (j * sliceStrideU), instance->ImageStrideU,
							s->PixelSize);
					}
				}
				for (; i < end; i++)
				{
					VMX_SLICE_SET* s = instance->Slices[i];
					const bool d = directY && s->PixelSize.height == VMX_SLICE_HEIGHT;
					VMX_DecodePlane16(instance, d ? &yd : &y, s);
					VMX_DecodePlane16(instance, &u, s);
					VMX_DecodePlane16(instance, &v, s);
					VMX_PlanarToP216(d ? nullptr : y.Data + s->Offset16[0], y.Stride * 2,
						u.Data + s->Offset16[1], u.Stride * 2,
						v.Data + s->Offset16[2], v.Stride * 2,
						instance->ImageData + (i * sliceStride), instance->ImageStride,
						instance->ImageDataU + (i * sliceStrideU), instance->ImageStrideU,
						s->PixelSize);
				}
			}
			break;
		case VMX_IMAGE_PA16:
			sliceStrideU = instance->ImageStrideU * VMX_SLICE_HEIGHT;
			sliceStrideA = instance->ImageStrideA * VMX_SLICE_HEIGHT;
			{
				//Y and A straight into the image for full slices, as for P216.
				VMX_PLANE yd = y;
				yd.Data = instance->ImageData;
				VMX_PLANE ad = a;
				ad.Data = instance->ImageDataA;
				const bool directY = instance->ImageStride == y.Stride * 2;
				const bool directA = instance->ImageStrideA == a.Stride * 2;
				int i = startIndex;
				int end = startIndex + count;
				for (; i + 1 < end; i += 2)
				{
					VMX_SLICE_SET* sA = instance->Slices[i];
					VMX_SLICE_SET* sB = instance->Slices[i + 1];
					const bool full = sA->PixelSize.height == VMX_SLICE_HEIGHT && sB->PixelSize.height == VMX_SLICE_HEIGHT;
					const bool dy = directY && full;
					const bool da = directA && full;
					VMX_DecodePlanePairInternal16(instance, dy ? &yd : &y, sA, sB);
					VMX_DecodePlanePairInternal16(instance, &u, sA, sB);
					VMX_DecodePlanePairInternal16(instance, &v, sA, sB);
					VMX_DecodePlanePairInternal16(instance, da ? &ad : &a, sA, sB);
					for (int j = i; j < i + 2; j++)
					{
						VMX_SLICE_SET* s = instance->Slices[j];
						VMX_PlanarToP216(dy ? nullptr : y.Data + s->Offset16[0], y.Stride * 2,
							u.Data + s->Offset16[1], u.Stride * 2,
							v.Data + s->Offset16[2], v.Stride * 2,
							instance->ImageData + (j * sliceStride), instance->ImageStride,
							instance->ImageDataU + (j * sliceStrideU), instance->ImageStrideU,
							s->PixelSize);
						if (!da) VMX_PlanarToA16(a.Data + s->Offset16[3], a.Stride * 2,
							instance->ImageDataA + (j * sliceStrideA), instance->ImageStrideA, s->PixelSize);
					}
				}
				for (; i < end; i++)
				{
					VMX_SLICE_SET* s = instance->Slices[i];
					const bool full = s->PixelSize.height == VMX_SLICE_HEIGHT;
					const bool dy = directY && full;
					const bool da = directA && full;
					VMX_DecodePlane16(instance, dy ? &yd : &y, s);
					VMX_DecodePlane16(instance, &u, s);
					VMX_DecodePlane16(instance, &v, s);
					VMX_DecodePlane16(instance, da ? &ad : &a, s);
					VMX_PlanarToP216(dy ? nullptr : y.Data + s->Offset16[0], y.Stride * 2,
						u.Data + s->Offset16[1], u.Stride * 2,
						v.Data + s->Offset16[2], v.Stride * 2,
						instance->ImageData + (i * sliceStride), instance->ImageStride,
						instance->ImageDataU + (i * sliceStrideU), instance->ImageStrideU,
						s->PixelSize);
					if (!da) VMX_PlanarToA16(a.Data + s->Offset16[3], a.Stride * 2,
						instance->ImageDataA + (i * sliceStrideA), instance->ImageStrideA, s->PixelSize);
				}
			}
			break;
		case VMX_IMAGE_UYVY:
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, nullptr);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				VMX_PlanarToUYVY(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					instance->ImageData + (i * sliceStride), instance->ImageStride, s->PixelSize);
			}
			break;
		case VMX_IMAGE_UYVA:
			sliceStrideA = instance->ImageStrideA * VMX_SLICE_HEIGHT;
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, &a);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				VMX_PlanarToUYVY(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					instance->ImageData + (i * sliceStride), instance->ImageStride, s->PixelSize);
				VMX_PlanarToA(a.Data + s->Offset[3],a.Stride,
					instance->ImageDataA + (i * sliceStrideA),instance->ImageStrideA,s->PixelSize);
			}
			break;
		case VMX_IMAGE_YUY2:
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, nullptr);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				VMX_PlanarToYUY2(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					instance->ImageData + (i * sliceStride), instance->ImageStride, s->PixelSize);
			}
			break;
		case VMX_IMAGE_BGRA:
			colorTable = YUV_RGB_709;
			if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = YUV_RGB_601;
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, &a);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				VMX_YUV4224ToBGRA(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					a.Data + s->Offset[3], a.Stride,
					instance->ImageData + (i * sliceStride), instance->ImageStride, s->PixelSize, colorTable);
			}
			break;
		case VMX_IMAGE_BGRX:
			colorTable = YUV_RGB_709;
			if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = YUV_RGB_601;
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, nullptr);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				VMX_YUV4224ToBGRX(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					instance->ImageData + (i * sliceStride), instance->ImageStride, s->PixelSize, colorTable);
			}
			break;
		default:
			break;
		}

	} else {

		int sourceStride = instance->ImageStride << 1;
		int sliceStride = sourceStride * VMX_SLICE_HEIGHT;
		int offset = 0;
		int interlacedOffset = -(instance->ImageStride * (instance->AlignedHeight - 1));

		int sliceStrideA;
		int offsetA;
		int sourceStrideA;
		int interlacedOffsetA;

		int sliceStrideU;
		int offsetU;
		int sourceStrideU;
		int interlacedOffsetU;

		switch (instance->ImageFormat)
		{
		case VMX_IMAGE_P216:
			sourceStrideU = instance->ImageStrideU << 1;
			sliceStrideU = sourceStrideU * VMX_SLICE_HEIGHT;
			offsetU = 0;
			interlacedOffsetU = -(instance->ImageStrideU * (instance->AlignedHeight - 1));
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) {
					offset = interlacedOffset;
					offsetU = interlacedOffsetU;
				}
				VMX_DecodePlane16(instance, &y, s);
				VMX_DecodePlane16(instance, &u, s);
				VMX_DecodePlane16(instance, &v, s);
				VMX_PlanarToP216(y.Data + s->Offset16[0], y.Stride * 2,
					u.Data + s->Offset16[1], u.Stride * 2,
					v.Data + s->Offset16[2], v.Stride * 2,
					instance->ImageData + (i * sliceStride) + offset, sourceStride, 
					instance->ImageDataU + (i * sliceStrideU) + offsetU, sourceStrideU,
					s->PixelSizeInterlaced);
			}
			break;
		case VMX_IMAGE_PA16:
			sourceStrideU = instance->ImageStrideU << 1;
			sliceStrideU = sourceStrideU * VMX_SLICE_HEIGHT;
			offsetU = 0;
			interlacedOffsetU = -(instance->ImageStrideU * (instance->AlignedHeight - 1));

			offsetA = 0;
			sourceStrideA = instance->ImageStrideA << 1;
			sliceStrideA = sourceStrideA * VMX_SLICE_HEIGHT;
			interlacedOffsetA = -(instance->ImageStrideA * (instance->AlignedHeight - 1));

			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) {
					offset = interlacedOffset;
					offsetU = interlacedOffsetU;
					offsetA = interlacedOffsetA;
				}
				VMX_DecodePlane16(instance, &y, s);
				VMX_DecodePlane16(instance, &u, s);
				VMX_DecodePlane16(instance, &v, s);
				VMX_DecodePlane16(instance, &a, s);
				VMX_PlanarToP216(y.Data + s->Offset16[0], y.Stride * 2,
					u.Data + s->Offset16[1], u.Stride * 2,
					v.Data + s->Offset16[2], v.Stride * 2,
					instance->ImageData + (i * sliceStride) + offset, sourceStride,
					instance->ImageDataU + (i * sliceStrideU) + offsetU, sourceStrideU,
					s->PixelSizeInterlaced);
				VMX_PlanarToA16(a.Data + s->Offset16[3], a.Stride * 2,
					instance->ImageDataA + (i * sliceStrideA) + offsetA, sourceStrideA, s->PixelSizeInterlaced);
			}
			break;
		case VMX_IMAGE_UYVY:
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, nullptr);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) offset = interlacedOffset;
				VMX_PlanarToUYVY(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					instance->ImageData + (i * sliceStride) + offset, sourceStride, s->PixelSizeInterlaced);
			}
			break;
		case VMX_IMAGE_UYVA:
			offsetA = 0;
			sourceStrideA = instance->ImageStrideA << 1;
			sliceStrideA = sourceStrideA * VMX_SLICE_HEIGHT;
			interlacedOffsetA = -(instance->ImageStrideA * (instance->AlignedHeight - 1));
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, &a);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) {
					offset = interlacedOffset; 
					offsetA = interlacedOffsetA;
				}
				VMX_PlanarToUYVY(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					instance->ImageData + (i * sliceStride) + offset, sourceStride, s->PixelSizeInterlaced);
				VMX_PlanarToA(a.Data + s->Offset[3], a.Stride,
					instance->ImageDataA + (i * sliceStrideA) + offsetA, sourceStrideA, s->PixelSizeInterlaced);
			}
			break;
		case VMX_IMAGE_YUY2:
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, nullptr);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) offset = interlacedOffset;
				VMX_PlanarToYUY2(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					instance->ImageData + (i * sliceStride) + offset, sourceStride, s->PixelSizeInterlaced);
			}
			break;
		case VMX_IMAGE_BGRA:
			colorTable = YUV_RGB_709;
			if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = YUV_RGB_601;
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, &a);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) offset = interlacedOffset;
				VMX_YUV4224ToBGRA(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					a.Data + s->Offset[3], a.Stride,
					instance->ImageData + (i * sliceStride) + offset, sourceStride, s->PixelSizeInterlaced, colorTable);
			}
			break;
		case VMX_IMAGE_BGRX:
			colorTable = YUV_RGB_709;
			if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = YUV_RGB_601;
			VMX_DecodeSlicePlanes(instance, startIndex, count, &y, &u, &v, nullptr);
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) offset = interlacedOffset;
				VMX_YUV4224ToBGRX(y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					instance->ImageData + (i * sliceStride) + offset, sourceStride, s->PixelSizeInterlaced, colorTable);
			}
			break;
		default:
			break;
		}
	}
}

void VMX_DecodePlanesPreview(VMX_INSTANCE* instance, bool alpha)
{
	VMX_PLANE y = instance->Planes[0];
	VMX_PLANE u = instance->Planes[1];
	VMX_PLANE v = instance->Planes[2];
	VMX_PLANE a = instance->Planes[3];
	auto decodeSlice = [&](int i) {
		VMX_SLICE_SET* s = instance->Slices[i];
		VMX_DecodePlanePreview(instance, &y, s);
		VMX_DecodePlanePreview(instance, &u, s);
		VMX_DecodePlanePreview(instance, &v, s);
		if (alpha) VMX_DecodePlanePreview(instance, &a, s);
	};
	int numThreads = instance->Threads;
	int totalSlices = instance->SliceCount;
	int workers = numThreads < totalSlices ? numThreads : totalSlices;
	if (workers <= 1)
	{
		for (int i = 0; i < totalSlices; i++) decodeSlice(i);
		return;
	}
	// Each slice writes only its own preview block rows (Offset >> 3), so
	// slices are independent just like in VMX_DecodeSlices.
	std::atomic<int> nextSlice(0);
	auto worker = [instance, totalSlices, &nextSlice, &decodeSlice] {
		int i;
		while ((i = nextSlice.fetch_add(1, std::memory_order_relaxed)) < totalSlices)
		{
			decodeSlice(i);
		}
	};
	for (int i = 1; i < workers; i++)
	{
		instance->Tasks->tasks[i]->Push(worker);
	}
	worker();
	for (int i = 1; i < workers; i++)
	{
		instance->Tasks->tasks[i]->Join();
	}
}

inline void VMX_DecodePlanes(VMX_INSTANCE* instance)
{
	//Slices are handed out dynamically (one at a time) instead of a fixed split where the last thread
	//also took the whole remainder (e.g. 2160p = 135 slices on 8 threads used to be 7x16 + 1x23).
	//The calling thread also takes part, so only Threads-1 workers are woken.
	//Each slice writes only its own streams/plane rows, so the output is identical.
	int numThreads = instance->Threads;
	int totalSlices = instance->SliceCount;
	int workers = numThreads < totalSlices ? numThreads : totalSlices;
	if (workers <= 1)
	{
		//Two slices per call also at T=1: the pair decoder overlaps the two serial AC entropy chains.
		for (int i = 0; i < totalSlices; i += 2)
		{
			VMX_DecodeSlices(instance, i, (i + 1 < totalSlices) ? 2 : 1);
		}
		return;
	}
	std::atomic<int> nextSlice(0);
	auto worker = [instance, totalSlices, &nextSlice] {
		int i;
		//Two slices per grab: the 8-bit paths decode them as an interleaved pair.
		while ((i = nextSlice.fetch_add(2, std::memory_order_relaxed)) < totalSlices)
		{
			VMX_DecodeSlices(instance, i, (totalSlices - i) < 2 ? 1 : 2);
		}
	};
	for (int i = 1; i < workers; i++)
	{
		instance->Tasks->tasks[i]->Push(worker);
	}
	worker();
	for (int i = 1; i < workers; i++)
	{
		instance->Tasks->tasks[i]->Join();
	}
}

VMX_API VMX_ERR VMX_DecodeP216(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = dst;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_P216;
	instance->ImageDataU = dst + (stride * instance->Planes[0].Size.height);
	instance->ImageStrideU = stride;
	VMX_DecodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodePA16(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = dst;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_PA16;
	instance->ImageDataU = dst + (stride * instance->Planes[0].Size.height);
	instance->ImageStrideU = stride;
	instance->ImageDataA = instance->ImageDataU + (stride * instance->Planes[0].Size.height);
	instance->ImageStrideA = stride;
	VMX_DecodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodeUYVY(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = dst;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_UYVY;
	VMX_DecodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodeUYVA(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = dst;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_UYVA;
	instance->ImageDataA = dst + (stride * instance->Planes[0].Size.height);
	instance->ImageStrideA = stride >> 1;
	VMX_DecodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodeYUY2(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = dst;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_YUY2;
	VMX_DecodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodePreviewUYVY(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	VMX_SIZE previewSize = instance->PreviewSize;
	if (stride < (previewSize.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	VMX_DecodePlanesPreview(instance, false);
	if (instance->Format == VMX_FORMAT_INTERLACED)
	{
		previewSize = instance->PreviewSizeInterlaced;
		VMX_SIZE sz = { previewSize.width, previewSize.height >> 1 };
		VMX_PlanarToUYVY(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, dst, stride << 1, sz);
		dst += stride;
		VMX_PlanarToUYVY(instance->Planes[0].DataLowerPreview, instance->Planes[0].Stride, instance->Planes[1].DataLowerPreview, instance->Planes[1].Stride, instance->Planes[2].DataLowerPreview, instance->Planes[2].Stride, dst, stride << 1, sz);
	}
	else
	{
		VMX_PlanarToUYVY(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, dst, stride, previewSize);
	}
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodePreviewUYVA(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	VMX_SIZE previewSize = instance->PreviewSize;
	if (stride < (previewSize.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	VMX_DecodePlanesPreview(instance, true);
	BYTE* dstA = dst + (previewSize.height * stride);
	if (instance->Format == VMX_FORMAT_INTERLACED)
	{
		previewSize = instance->PreviewSizeInterlaced;
		VMX_SIZE sz = { previewSize.width, previewSize.height >> 1 };
		VMX_PlanarToUYVY(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, dst, stride << 1, sz);
		VMX_PlanarToA(instance->Planes[3].Data, instance->Planes[3].Stride, dstA, stride, sz);
		dst += stride;
		dstA += (stride >> 1);
		VMX_PlanarToUYVY(instance->Planes[0].DataLowerPreview, instance->Planes[0].Stride, instance->Planes[1].DataLowerPreview, instance->Planes[1].Stride, instance->Planes[2].DataLowerPreview, instance->Planes[2].Stride, dst, stride << 1, sz);
		VMX_PlanarToA(instance->Planes[3].DataLowerPreview, instance->Planes[3].Stride, dstA, stride, sz);
	}
	else
	{
		VMX_PlanarToUYVY(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, dst, stride, previewSize);
		VMX_PlanarToA(instance->Planes[3].Data, instance->Planes[3].Stride, dstA, stride >> 1, previewSize);
	}
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodePreviewYUY2(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	VMX_SIZE previewSize = instance->PreviewSize;
	if (stride < (previewSize.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	VMX_DecodePlanesPreview(instance, false);
	if (instance->Format == VMX_FORMAT_INTERLACED)
	{
		previewSize = instance->PreviewSizeInterlaced;
		VMX_SIZE sz = { previewSize.width, previewSize.height >> 1 };
		VMX_PlanarToYUY2(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, dst, stride << 1, sz);
		dst += stride;
		VMX_PlanarToYUY2(instance->Planes[0].DataLowerPreview, instance->Planes[0].Stride, instance->Planes[1].DataLowerPreview, instance->Planes[1].Stride, instance->Planes[2].DataLowerPreview, instance->Planes[2].Stride, dst, stride << 1, sz);
	}
	else
	{
		VMX_PlanarToYUY2(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, dst, stride, previewSize);
	}
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodePreviewBGRA(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	VMX_SIZE previewSize = instance->PreviewSize;
	if (stride < (previewSize.width * 4)) return VMX_ERR_INVALID_PARAMETERS;

	const short* colorTable = YUV_RGB_709;
	if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = YUV_RGB_601;

	VMX_ResetStream(instance);
	VMX_DecodePlanesPreview(instance, true);

	if (instance->Format == VMX_FORMAT_INTERLACED)
	{
		previewSize = instance->PreviewSizeInterlaced;
		VMX_SIZE sz = { previewSize.width, previewSize.height >> 1 };
		VMX_YUV4224ToBGRA(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, instance->Planes[3].Data, instance->Planes[3].Stride, dst, stride << 1, sz, colorTable);
		dst += stride;
		VMX_YUV4224ToBGRA(instance->Planes[0].DataLowerPreview, instance->Planes[0].Stride, instance->Planes[1].DataLowerPreview, instance->Planes[1].Stride, instance->Planes[2].DataLowerPreview, instance->Planes[2].Stride, instance->Planes[3].DataLowerPreview, instance->Planes[3].Stride, dst, stride << 1, sz, colorTable);
	}
	else
	{
		VMX_YUV4224ToBGRA(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, instance->Planes[3].Data, instance->Planes[3].Stride, dst, stride, previewSize, colorTable);
	}
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodePreviewBGRX(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	VMX_SIZE previewSize = instance->PreviewSize;
	if (stride < (previewSize.width * 4)) return VMX_ERR_INVALID_PARAMETERS;

	const short* colorTable = YUV_RGB_709;
	if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = YUV_RGB_601;

	VMX_ResetStream(instance);
	VMX_DecodePlanesPreview(instance, false);

	if (instance->Format == VMX_FORMAT_INTERLACED)
	{
		previewSize = instance->PreviewSizeInterlaced;
		VMX_SIZE sz = { previewSize.width, previewSize.height >> 1 };
		VMX_YUV4224ToBGRX(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, dst, stride << 1, sz, colorTable);
		dst += stride;
		VMX_YUV4224ToBGRX(instance->Planes[0].DataLowerPreview, instance->Planes[0].Stride, instance->Planes[1].DataLowerPreview, instance->Planes[1].Stride, instance->Planes[2].DataLowerPreview, instance->Planes[2].Stride, dst, stride << 1, sz, colorTable);
	}
	else
	{
		VMX_YUV4224ToBGRX(instance->Planes[0].Data, instance->Planes[0].Stride, instance->Planes[1].Data, instance->Planes[1].Stride, instance->Planes[2].Data, instance->Planes[2].Stride, dst, stride, previewSize, colorTable);
	}
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodeBGRA(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 4)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = dst;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_BGRA;
	VMX_DecodePlanes(instance);	
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodeBGRX(VMX_INSTANCE* instance, BYTE* dst, int stride)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 4)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = dst;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_BGRX;
	VMX_DecodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API void VMX_AdjustBitrate(VMX_INSTANCE* instance, int prevFrameLength)
{
	if (!prevFrameLength) return;

	int targetMin = instance->TargetBytesPerFrameMin;
	int targetMax = instance->TargetBytesPerFrameMax;
	int qual = instance->Quality;
	int minQual = instance->MinQuality;

	if (targetMin && targetMax)
	{
		if (prevFrameLength < targetMin)
		{
			if (qual < minQual) { VMX_SetQuality(instance, minQual); }
			else if (qual < 76) { VMX_SetQuality(instance, qual + 4); }
			else if (qual < 92) { VMX_SetQuality(instance, qual + 2); }
			else if (qual < 99) { VMX_SetQuality(instance, qual + 1); }
		}
		else if (prevFrameLength > targetMax)
		{
			if (qual > 92) { VMX_SetQuality(instance, qual - 1); }
			else if (qual > minQual) { VMX_SetQuality(instance, qual - 2); }
			else { VMX_SetQuality(instance, minQual); }
		}
	}
}
VMX_API int VMX_GetEncodedPreviewLength(VMX_INSTANCE* instance)
{
	int len = 0;
	if (instance->DCShift > 0)
	{
		len += 5;
	}
	else 
	{
		len += 3;
	}
	for (int i = 0; i < instance->SliceCount; i++)
	{
		VMX_SLICE_DATA d = instance->Slices[i]->DC;
		len += d.StreamPos - d.Stream;
		len += 4;
	}
	return len;
}
VMX_API void VMX_BGRXToUYVY(BYTE* pSrc, int srcStride, BYTE* pDst, int dstStride, VMX_SIZE size)
{
	const ByteBGRXVec* colorTable = RGB_YUV_709_VEC;
	if (size.height < 720) colorTable = RGB_YUV_601_VEC;
	VMX_BGRXToUYVYInternal(pSrc, srcStride, pDst, dstStride, size, colorTable);	
}
VMX_API int VMX_BGRXToUYVYConditional(BYTE* pSrc, BYTE* pSrcPrev, int srcStride, BYTE* pDst, int dstStride, VMX_SIZE size)
{
	const ByteBGRXVec* colorTable = RGB_YUV_709_VEC;
	if (size.height < 720) colorTable = RGB_YUV_601_VEC;
	return VMX_BGRXToUYVYConditionalInternal(pSrc, pSrcPrev, srcStride, pDst, dstStride, size, colorTable);
}
VMX_API int VMX_GetThreads(VMX_INSTANCE* instance)
{
	if (!instance) return 0;
	return instance->Threads;
}
VMX_API void VMX_SetThreads(VMX_INSTANCE* instance, int numThreads)
{
	if (!instance) return;
	if (numThreads > 0) {
		if (numThreads != instance->Threads) {
			DestroyTasks(instance->Tasks);
			instance->Threads = numThreads;
			instance->Tasks = CreateTasks(numThreads);
		}
	}
}
//Large-frame path of VMX_SaveTo: lay out the slices and write their lengths first, then copy the streams on the
//instance's threads. On an overflow the slices that fitted are still copied, as before; returns nullptr then.
static VMX_NOINLINE BYTE* VMX_SaveStreamsParallel(VMX_INSTANCE* instance, BYTE* b, BYTE* maxB, int slicecount)
{
	uint32_t len = 0;
	std::vector<VMX_COPY_JOB> jobs;
	jobs.reserve((size_t)slicecount * 2);
	size_t totalBytes = 0;
	bool overflow = false;
	for (int pass = 0; pass < 2 && !overflow; pass++)
	{
		for (int i = 0; i < slicecount; i++)
		{
			VMX_SLICE_DATA d = pass ? instance->Slices[i]->AC : instance->Slices[i]->DC;
			len = d.StreamPos - d.Stream;
			if ((size_t)(maxB - b) < (size_t)len + 4) { overflow = true; break; }
			memcpy(b, &len, sizeof(uint32_t));
			b += 4;
			jobs.push_back({ b, d.Stream, len });
			totalBytes += len;
			b += len;
		}
	}
	VMX_CopyJobs(instance, jobs.data(), (int)jobs.size(), totalBytes);
	return overflow ? nullptr : b;
}
VMX_API int VMX_SaveTo(VMX_INSTANCE* instance, BYTE* dst, int maxLen)
{
	// the contract is "0 = failure, >0 = bytes written". The old
	// code returned positive VMX_ERR_* enum values here, which callers (and the
	// encodeFrame caller guard `0 < len <= cap`) could mistake for a tiny valid
	// frame. Return 0 for every failure. Also reject negative maxLen (was !maxLen).
	if (!instance) return 0;
	if (!dst) return 0;
	if (maxLen <= 0) return 0;

	BYTE* b = dst;
	BYTE* maxB = dst + maxLen;

	int dcshift = instance->DCShift;
	int slicecount = instance->SliceCount;
	int qual = instance->Quality;
	VMX_FORMAT fmt = instance->Format;

	CHECKBUFF_SAVE(5);

	if (dcshift > 0)
	{
		b[0] = VMX_CODEC_FORMAT_EXTENDED;
		b[1] = dcshift;

		b[2] = VMX_CODEC_FORMAT_PROGRESSIVE;
		if (fmt == VMX_FORMAT_INTERLACED) b[2] = VMX_CODEC_FORMAT_INTERLACED;
		b[3] = qual;
		b[4] = slicecount;
		b += 5;
	}
	else {
		b[0] = VMX_CODEC_FORMAT_PROGRESSIVE;
		if (fmt == VMX_FORMAT_INTERLACED) b[0] = VMX_CODEC_FORMAT_INTERLACED;
		b[1] = qual;
		b[2] = slicecount;
		b += 3;
	}
	uint32_t len = 0;
	size_t streamBytes = 0;
	if (instance->Threads > 1)
	{
		for (int i = 0; i < slicecount; i++)
		{
			streamBytes += (size_t)(instance->Slices[i]->DC.StreamPos - instance->Slices[i]->DC.Stream);
			streamBytes += (size_t)(instance->Slices[i]->AC.StreamPos - instance->Slices[i]->AC.Stream);
		}
	}
	if (streamBytes >= VMX_PARALLEL_COPY_MIN)
	{
		b = VMX_SaveStreamsParallel(instance, b, maxB, slicecount);
		if (!b) return 0;
	}
	else
	{
		for (int i = 0; i < slicecount; i++)
		{
			VMX_SLICE_DATA d = instance->Slices[i]->DC;
			len = d.StreamPos - d.Stream;
			CHECKBUFF_SAVE(len + 4);
			memcpy(b, &len, sizeof(uint32_t));
			b += 4;
			memcpy(b, d.Stream, len);
			b += len;
		}
		for (int i = 0; i < slicecount; i++)
		{
			VMX_SLICE_DATA d = instance->Slices[i]->AC;
			len = d.StreamPos - d.Stream;
			CHECKBUFF_SAVE(len + 4);
			memcpy(b, &len, sizeof(uint32_t));
			b += 4;
			memcpy(b, d.Stream, len);
			b += len;
		}
	}
	len = b - dst;
	VMX_AdjustBitrate(instance, len);
	return len;
}

VMX_API int VMX_SaveFromSliceStreams(VMX_INSTANCE* instance, int planeCount, int interlaced,
                                     const BYTE* dcStreams, size_t dcSliceStride,
                                     const BYTE* acStreams, size_t acSliceStride,
                                     const uint32_t* lengths, BYTE* dst, int maxLen)
{
	if (!instance || !lengths || !dst || maxLen <= 0) return 0;
	//Both null: the streams already sit at their final positions in dst, so only the header and lengths are written.
	const bool inPlace = !dcStreams && !acStreams;
	if (!inPlace && (!dcStreams || !acStreams)) return 0;
	if (planeCount != 3 && planeCount != 4) return 0;
	const int slicecount = instance->SliceCount;
	for (int i = 0; i < slicecount; i++)
	{
		if (lengths[2 * i] > (uint32_t)instance->Slices[i]->DC.MaxStreamLength) return 0;
		if (lengths[2 * i + 1] > (uint32_t)instance->Slices[i]->AC.MaxStreamLength) return 0;
	}

	//Same instance state as VMX_EncodeFromCompactBlocks leaves before VMX_SaveTo.
	VMX_ResetStream(instance);
	VMX_ConfigureInterlaced(instance, interlaced);
	instance->ImageFormat = (planeCount == 4) ? VMX_IMAGE_BGRA : VMX_IMAGE_BGRX;

	BYTE* b = dst;
	BYTE* maxB = dst + maxLen;
	CHECKBUFF_SAVE(5);
	if (instance->DCShift > 0)
	{
		b[0] = VMX_CODEC_FORMAT_EXTENDED;
		b[1] = instance->DCShift;
		b[2] = (instance->Format == VMX_FORMAT_INTERLACED) ? VMX_CODEC_FORMAT_INTERLACED : VMX_CODEC_FORMAT_PROGRESSIVE;
		b[3] = instance->Quality;
		b[4] = slicecount;
		b += 5;
	}
	else
	{
		b[0] = (instance->Format == VMX_FORMAT_INTERLACED) ? VMX_CODEC_FORMAT_INTERLACED : VMX_CODEC_FORMAT_PROGRESSIVE;
		b[1] = instance->Quality;
		b[2] = slicecount;
		b += 3;
	}

	//Lay out every slice and write its length, then copy the bytes. The DC streams are also copied into the
	//instance's own slice streams (they are small), so VMX_GetEncodedPreviewLength still describes this frame.
	std::vector<VMX_COPY_JOB> jobs;
	jobs.reserve((size_t)slicecount * 3);
	size_t totalBytes = 0;
	for (int pass = 0; pass < 2; pass++)
	{
		for (int i = 0; i < slicecount; i++)
		{
			const uint32_t len = lengths[2 * i + pass];
			CHECKBUFF_SAVE((size_t)len + 4);
			memcpy(b, &len, sizeof(uint32_t));
			b += 4;
			const BYTE* src = inPlace ? b : (pass ? acStreams + (size_t)i * acSliceStride : dcStreams + (size_t)i * dcSliceStride);
			if (!inPlace)
			{
				jobs.push_back({ b, src, len });
				totalBytes += len;
			}
			if (!pass)
			{
				VMX_SLICE_DATA& d = instance->Slices[i]->DC;
				jobs.push_back({ d.Stream, src, len });
				d.StreamPos = d.Stream + len;
				totalBytes += len;
			}
			b += len;
		}
	}
	VMX_CopyJobs(instance, jobs.data(), (int)jobs.size(), totalBytes);

	int len = (int)(b - dst);
	VMX_AdjustBitrate(instance, len);
	return len;
}

VMX_API VMX_ERR VMX_GetSliceStreamCapacity(VMX_INSTANCE* instance, uint32_t* dcBytes, uint32_t* acBytes)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (!dcBytes || !acBytes || !instance->Slices || instance->SliceCount <= 0) return VMX_ERR_INVALID_PARAMETERS;
	*dcBytes = (uint32_t)instance->Slices[0]->DC.MaxStreamLength;
	*acBytes = (uint32_t)instance->Slices[0]->AC.MaxStreamLength;
	return VMX_ERR_OK;
}

inline void VMX_EncodePlane(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_EncodePlaneInternal(instance, pPlane, s);
}

inline void VMX_EncodePlane16(VMX_INSTANCE* instance, VMX_PLANE* pPlane, VMX_SLICE_SET* s)
{
	VMX_EncodePlaneInternal16(instance, pPlane, s);
}

void VMX_EncodeSlices(VMX_INSTANCE* instance, int startIndex, int count)
{
	VMX_PLANE y = instance->Planes[0];
	VMX_PLANE u = instance->Planes[1];
	VMX_PLANE v = instance->Planes[2];
	VMX_PLANE a = instance->Planes[3];

	const ShortRGB* colorTable;

	if (instance->Format == VMX_FORMAT_PROGRESSIVE) {

		int sliceStride = instance->ImageStride * VMX_SLICE_HEIGHT;
		int sliceStrideU;
		int sliceStrideV;
		int sliceStrideA;
		switch (instance->ImageFormat)
		{
		case VMX_IMAGE_P216:
			sliceStrideU = (instance->ImageStrideU * VMX_SLICE_HEIGHT);
			{
				//When the P216 Y rows are laid out exactly like the internal Y plane, full slices encode Y straight
				//from the image (the encoder only reads it), which saves copying the Y plane first.
				VMX_PLANE yd = y;
				yd.Data = instance->ImageData;
				const bool directY = instance->ImageStride == y.Stride * 2;
				for (int i = startIndex; i < (startIndex + count); i++)
				{
					VMX_SLICE_SET* s = instance->Slices[i];
					const bool d = directY && s->PixelSize.height == VMX_SLICE_HEIGHT;
					VMX_P216ToPlanar(instance->ImageData + (i * sliceStride), instance->ImageStride,
						instance->ImageDataU + (i * sliceStrideU), instance->ImageStrideU,
						d ? nullptr : y.Data + s->Offset16[0], y.Stride * 2,
						u.Data + s->Offset16[1], u.Stride * 2,
						v.Data + s->Offset16[2], v.Stride * 2, s->PixelSize);
					VMX_EncodePlane16(instance, d ? &yd : &y, s);
					VMX_EncodePlane16(instance, &u, s);
					VMX_EncodePlane16(instance, &v, s);
				}
			}
			break;
		case VMX_IMAGE_PA16:
			sliceStrideU = (instance->ImageStrideU * VMX_SLICE_HEIGHT);
			sliceStrideA = instance->ImageStrideA * VMX_SLICE_HEIGHT;
			{
				//Y and A straight from the image for full slices, as for P216.
				VMX_PLANE yd = y;
				yd.Data = instance->ImageData;
				VMX_PLANE ad = a;
				ad.Data = instance->ImageDataA;
				const bool directY = instance->ImageStride == y.Stride * 2;
				const bool directA = instance->ImageStrideA == a.Stride * 2;
				for (int i = startIndex; i < (startIndex + count); i++)
				{
					VMX_SLICE_SET* s = instance->Slices[i];
					const bool full = s->PixelSize.height == VMX_SLICE_HEIGHT;
					const bool dy = directY && full;
					const bool da = directA && full;
				VMX_P216ToPlanar(instance->ImageData + (i * sliceStride), instance->ImageStride,
						instance->ImageDataU + (i * sliceStrideU), instance->ImageStrideU,
						dy ? nullptr : y.Data + s->Offset16[0], y.Stride * 2,
						u.Data + s->Offset16[1], u.Stride * 2,
						v.Data + s->Offset16[2], v.Stride * 2, s->PixelSize);
					if (!da) VMX_A16ToPlanar(instance->ImageDataA + (i * sliceStrideA), instance->ImageStrideA,
						a.Data + s->Offset16[3], a.Stride * 2, s->PixelSize);
					VMX_EncodePlane16(instance, dy ? &yd : &y, s);
					VMX_EncodePlane16(instance, &u, s);
					VMX_EncodePlane16(instance, &v, s);
					VMX_EncodePlane16(instance, da ? &ad : &a, s);
				}
			}
			break;
		case VMX_IMAGE_UYVY:
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (VMX_EncodeSliceFromUYVY(instance, s, instance->ImageData + (i * sliceStride), instance->ImageStride, s->PixelSize)) continue;
				VMX_UYVYToPlanar(instance->ImageData + (i * sliceStride), instance->ImageStride,
					y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride, s->PixelSize);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
			}
			break;
		case VMX_IMAGE_UYVA:
			sliceStrideA = instance->ImageStrideA * VMX_SLICE_HEIGHT;
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				VMX_AToPlanar(instance->ImageDataA + (i * sliceStrideA), instance->ImageStrideA,
					a.Data + s->Offset[3], a.Stride, s->PixelSize);
				if (!VMX_EncodeSliceFromUYVY(instance, s, instance->ImageData + (i * sliceStride), instance->ImageStride, s->PixelSize))
				{
					VMX_UYVYToPlanar(instance->ImageData + (i * sliceStride), instance->ImageStride,
						y.Data + s->Offset[0], y.Stride,
						u.Data + s->Offset[1], u.Stride,
						v.Data + s->Offset[2], v.Stride, s->PixelSize);
					VMX_EncodePlane(instance, &y, s);
					VMX_EncodePlane(instance, &u, s);
					VMX_EncodePlane(instance, &v, s);
				}
				VMX_EncodePlane(instance, &a, s);
			}
			break;
		case VMX_IMAGE_YUY2:
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (VMX_EncodeSliceFromYUY2(instance, s, instance->ImageData + (i * sliceStride), instance->ImageStride, s->PixelSize)) continue;
				VMX_YUY2ToPlanar(instance->ImageData + (i * sliceStride), instance->ImageStride,
					y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride, s->PixelSize);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
			}
			break;
		case VMX_IMAGE_NV12:
		case VMX_IMAGE_NV21:
			sliceStrideU = (instance->ImageStrideU * VMX_SLICE_HEIGHT) >> 1;
			{
				//NV21 is NV12 with the chroma pairs stored V,U: deinterleave it the same way and swap the destinations.
				const bool swapUV = instance->ImageFormat == VMX_IMAGE_NV21;
				VMX_PLANE& cu = swapUV ? v : u;
				VMX_PLANE& cv = swapUV ? u : v;
				//When the Y rows are laid out exactly like the internal Y plane (ImageStride == Y plane stride), full
				//slices encode Y straight from the image (the encoder only reads it), which saves copying it first.
				//The last, partial slice still goes through the plane buffer.
				VMX_PLANE yd = y;
				yd.Data = instance->ImageData;
				const bool directY = instance->ImageStride == y.Stride;
				for (int i = startIndex; i < (startIndex + count); i++)
				{
					VMX_SLICE_SET* s = instance->Slices[i];
					const bool d = directY && s->PixelSize.height == VMX_SLICE_HEIGHT;
#if defined(ARM64)
					if (d && s->PixelSize.width == y.Stride)
					{
						// Y comes first in the slice streams, so encode it before the chroma.
						VMX_EncodePlane(instance, &yd, s);
						if (VMX_EncodeSliceChromaFromNV12(instance, s, instance->ImageDataU + (i * sliceStrideU), instance->ImageStrideU, swapUV)) continue;
						VMX_NV12ToPlanar(nullptr, 0,
							instance->ImageDataU + (i * sliceStrideU), instance->ImageStrideU, nullptr, 0,
							cu.Data + s->Offset[swapUV ? 2 : 1], cu.Stride,
							cv.Data + s->Offset[swapUV ? 1 : 2], cv.Stride, s->PixelSize);
						VMX_EncodePlane(instance, &u, s);
						VMX_EncodePlane(instance, &v, s);
						continue;
					}
#endif
					VMX_NV12ToPlanar(instance->ImageData + (i * sliceStride), instance->ImageStride,
						instance->ImageDataU + (i * sliceStrideU), instance->ImageStrideU,
						d ? nullptr : y.Data + s->Offset[0], y.Stride,
						cu.Data + s->Offset[swapUV ? 2 : 1], cu.Stride,
						cv.Data + s->Offset[swapUV ? 1 : 2], cv.Stride, s->PixelSize);
					VMX_EncodePlane(instance, d ? &yd : &y, s);
					VMX_EncodePlane(instance, &u, s);
					VMX_EncodePlane(instance, &v, s);
				}
			}
			break;
		case VMX_IMAGE_YV12:
			sliceStrideU = (instance->ImageStrideU * VMX_SLICE_HEIGHT) >> 1;
			sliceStrideV = (instance->ImageStrideV * VMX_SLICE_HEIGHT) >> 1;
			{
				//Y straight from the image for full slices, as for NV12.
				VMX_PLANE yd = y;
				yd.Data = instance->ImageData;
				const bool directY = instance->ImageStride == y.Stride;
				for (int i = startIndex; i < (startIndex + count); i++)
				{
					VMX_SLICE_SET* s = instance->Slices[i];
					const bool d = directY && s->PixelSize.height == VMX_SLICE_HEIGHT;
					VMX_YV12ToPlanar(instance->ImageData + (i * sliceStride), instance->ImageStride,
						instance->ImageDataU + (i * sliceStrideU), instance->ImageStrideU,
						instance->ImageDataV + (i * sliceStrideV), instance->ImageStrideV,
						d ? nullptr : y.Data + s->Offset[0], y.Stride,
						u.Data + s->Offset[1], u.Stride,
						v.Data + s->Offset[2], v.Stride, s->PixelSize);
					VMX_EncodePlane(instance, d ? &yd : &y, s);
					VMX_EncodePlane(instance, &u, s);
					VMX_EncodePlane(instance, &v, s);
				}
			}
			break;
		case VMX_IMAGE_YUVPLANAR422:
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
			}
			break;
		case VMX_IMAGE_BGRA:
			colorTable = RGB_YUV_709;
			if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = RGB_YUV_601;
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				VMX_BGRAToYUV4224(instance->ImageData + (i * sliceStride), instance->ImageStride,
					y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride, 
					a.Data + s->Offset[3], a.Stride,
					s->PixelSize, colorTable);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
				VMX_EncodePlane(instance, &a, s);
			}
			break;
		case VMX_IMAGE_BGRX:
			colorTable = RGB_YUV_709;
			if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = RGB_YUV_601;
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				VMX_BGRAToYUV4224(instance->ImageData + (i * sliceStride), instance->ImageStride,
					y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					nullptr, 0,
					s->PixelSize, colorTable);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
			}
			break;
		default:
			break;
		}
	}
	else {
		int sourceStride = instance->ImageStride << 1;
		int sliceStride = sourceStride * VMX_SLICE_HEIGHT;
		int offset = 0;
		int interlacedOffset = -(instance->ImageStride * (instance->AlignedHeight - 1));

		int sourceStrideU;
		int sliceStrideU;
		int offsetU;
		int interlacedOffsetU;

		int sourceStrideV;
		int sliceStrideV;
		int offsetV;
		int interlacedOffsetV;

		int sourceStrideA;
		int sliceStrideA;
		int offsetA;
		int interlacedOffsetA;

		switch (instance->ImageFormat)
		{
		case VMX_IMAGE_P216:
			sourceStrideU = instance->ImageStrideU << 1;
			sliceStrideU = (sourceStrideU * VMX_SLICE_HEIGHT);
			offsetU = 0;
			interlacedOffsetU = -(instance->ImageStrideU * (instance->AlignedHeight - 1));
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) { offset = interlacedOffset; offsetU = interlacedOffsetU; }
				VMX_P216ToPlanar(instance->ImageData + (i * sliceStride) + offset, sourceStride,
					instance->ImageDataU + (i * sliceStrideU) + offsetU, sourceStrideU,
					y.Data + s->Offset16[0], y.Stride * 2,
					u.Data + s->Offset16[1], u.Stride * 2,
					v.Data + s->Offset16[2], v.Stride * 2, s->PixelSizeInterlaced);
				VMX_EncodePlane16(instance, &y, s);
				VMX_EncodePlane16(instance, &u, s);
				VMX_EncodePlane16(instance, &v, s);
			}
			break;
		case VMX_IMAGE_PA16:
			sourceStrideU = instance->ImageStrideU << 1;
			sliceStrideU = (sourceStrideU * VMX_SLICE_HEIGHT);
			offsetU = 0;
			interlacedOffsetU = -(instance->ImageStrideU * (instance->AlignedHeight - 1));

			sourceStrideA = instance->ImageStrideA << 1;
			sliceStrideA = sourceStrideA * VMX_SLICE_HEIGHT;
			offsetA = 0;
			interlacedOffsetA = -(instance->ImageStrideA * (instance->AlignedHeight - 1));

			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) { offset = interlacedOffset; offsetU = interlacedOffsetU; offsetA = interlacedOffsetA; }
				VMX_P216ToPlanar(instance->ImageData + (i * sliceStride) + offset, sourceStride,
					instance->ImageDataU + (i * sliceStrideU) + offsetU, sourceStrideU,
					y.Data + s->Offset16[0], y.Stride * 2,
					u.Data + s->Offset16[1], u.Stride * 2,
					v.Data + s->Offset16[2], v.Stride * 2, s->PixelSizeInterlaced);
				VMX_A16ToPlanar(instance->ImageDataA + (i * sliceStrideA) + offsetA, sourceStrideA,
					a.Data + s->Offset16[3], a.Stride * 2, s->PixelSizeInterlaced);
				VMX_EncodePlane16(instance, &y, s);
				VMX_EncodePlane16(instance, &u, s);
				VMX_EncodePlane16(instance, &v, s);
				VMX_EncodePlane16(instance, &a, s);
			}
			break;
		case VMX_IMAGE_UYVY:
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) offset = interlacedOffset;
				if (VMX_EncodeSliceFromUYVY(instance, s, instance->ImageData + (i * sliceStride) + offset, sourceStride, s->PixelSizeInterlaced)) continue;
				VMX_UYVYToPlanar(instance->ImageData + (i * sliceStride) + offset, sourceStride,
					y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride, s->PixelSizeInterlaced);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
			}
			break;
		case VMX_IMAGE_UYVA:
			sourceStrideA = instance->ImageStrideA << 1;
			sliceStrideA = sourceStrideA * VMX_SLICE_HEIGHT;
			offsetA = 0;
			interlacedOffsetA = -(instance->ImageStrideA * (instance->AlignedHeight - 1));
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) {
					offset = interlacedOffset;
					offsetA = interlacedOffsetA;
				}
				VMX_AToPlanar(instance->ImageDataA + (i * sliceStrideA) + offsetA, sourceStrideA,
					a.Data + s->Offset[3], a.Stride, s->PixelSizeInterlaced);
				if (!VMX_EncodeSliceFromUYVY(instance, s, instance->ImageData + (i * sliceStride) + offset, sourceStride, s->PixelSizeInterlaced))
				{
					VMX_UYVYToPlanar(instance->ImageData + (i * sliceStride) + offset, sourceStride,
						y.Data + s->Offset[0], y.Stride,
						u.Data + s->Offset[1], u.Stride,
						v.Data + s->Offset[2], v.Stride, s->PixelSizeInterlaced);
					VMX_EncodePlane(instance, &y, s);
					VMX_EncodePlane(instance, &u, s);
					VMX_EncodePlane(instance, &v, s);
				}
				VMX_EncodePlane(instance, &a, s);
			}
			break;
		case VMX_IMAGE_YUY2:
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) offset = interlacedOffset;
				if (VMX_EncodeSliceFromYUY2(instance, s, instance->ImageData + (i * sliceStride) + offset, sourceStride, s->PixelSizeInterlaced)) continue;
				VMX_YUY2ToPlanar(instance->ImageData + (i * sliceStride) + offset, sourceStride,
					y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride, s->PixelSizeInterlaced);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
			}
			break;
		case VMX_IMAGE_NV12:
		case VMX_IMAGE_NV21:
		{
			//NV21 is NV12 with the chroma pairs stored V,U: deinterleave it the same way and swap the destinations.
			const bool swapUV = instance->ImageFormat == VMX_IMAGE_NV21;
			VMX_PLANE& cu = swapUV ? v : u;
			VMX_PLANE& cv = swapUV ? u : v;
			sourceStrideU = instance->ImageStrideU << 1;
			sliceStrideU = (instance->ImageStrideU * VMX_SLICE_HEIGHT);
			offsetU = 0;
			interlacedOffsetU = -(instance->ImageStrideU * ((instance->AlignedHeight >> 1) - 1));
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) { offset = interlacedOffset; offsetU = interlacedOffsetU;  }
				VMX_NV12ToPlanar(instance->ImageData + (i * sliceStride) + offset, sourceStride,
					instance->ImageDataU + (i * sliceStrideU) + offsetU, sourceStrideU,
					y.Data + s->Offset[0], y.Stride,
					cu.Data + s->Offset[swapUV ? 2 : 1], cu.Stride,
					cv.Data + s->Offset[swapUV ? 1 : 2], cv.Stride, s->PixelSizeInterlaced);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
			}
			break;
		}
		case VMX_IMAGE_YV12:
			sourceStrideU = instance->ImageStrideU << 1;
			sliceStrideU = (instance->ImageStrideU * VMX_SLICE_HEIGHT);
			offsetU = 0;
			interlacedOffsetU = -(instance->ImageStrideU * ((instance->AlignedHeight >> 1) - 1));

			sourceStrideV = instance->ImageStrideV << 1;
			sliceStrideV = (instance->ImageStrideV * VMX_SLICE_HEIGHT);
			offsetV = 0;
			interlacedOffsetV = -(instance->ImageStrideV * ((instance->AlignedHeight >> 1) - 1));

			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) { offset = interlacedOffset; offsetU = interlacedOffsetU; offsetV = interlacedOffsetV; }
				VMX_YV12ToPlanar(instance->ImageData + (i * sliceStride) + offset, sourceStride,
					instance->ImageDataU + (i * sliceStrideU) + offsetU, sourceStrideU,
					instance->ImageDataV + (i * sliceStrideV) + offsetV, sourceStrideV,
					y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride, s->PixelSizeInterlaced);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
			}
			break;
		case VMX_IMAGE_BGRA:
			colorTable = RGB_YUV_709;
			if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = RGB_YUV_601;
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) offset = interlacedOffset;
				VMX_BGRAToYUV4224(instance->ImageData + (i * sliceStride) + offset, sourceStride,
					y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					a.Data + s->Offset[3], a.Stride, 
					s->PixelSizeInterlaced, colorTable);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
				VMX_EncodePlane(instance, &a, s);
			}
			break;
		case VMX_IMAGE_BGRX:
			colorTable = RGB_YUV_709;
			if (instance->ColorSpace == VMX_COLORSPACE_BT601) colorTable = RGB_YUV_601;
			for (int i = startIndex; i < (startIndex + count); i++)
			{
				VMX_SLICE_SET* s = instance->Slices[i];
				if (s->LowerField) offset = interlacedOffset;
				VMX_BGRAToYUV4224(instance->ImageData + (i * sliceStride) + offset, sourceStride,
					y.Data + s->Offset[0], y.Stride,
					u.Data + s->Offset[1], u.Stride,
					v.Data + s->Offset[2], v.Stride,
					nullptr, 0,
					s->PixelSizeInterlaced, colorTable);
				VMX_EncodePlane(instance, &y, s);
				VMX_EncodePlane(instance, &u, s);
				VMX_EncodePlane(instance, &v, s);
			}
			break;
		default:
			break;
		}
	}

}
inline void VMX_EncodePlanes(VMX_INSTANCE* instance)
{
	//Slices are handed out dynamically (one at a time) instead of a fixed split where the last thread
	//also took the whole remainder (e.g. 2160p = 135 slices on 8 threads used to be 7x16 + 1x23).
	//The calling thread also takes part, so only Threads-1 workers are woken.
	//Each slice writes only its own streams/plane rows, so the output is identical.
	int numThreads = instance->Threads;
	int totalSlices = instance->SliceCount;
	int workers = numThreads < totalSlices ? numThreads : totalSlices;
	if (workers <= 1)
	{
		for (int i = 0; i < totalSlices; i++) VMX_EncodeSlices(instance, i, 1);
		return;
	}
	std::atomic<int> nextSlice(0);
	auto worker = [instance, totalSlices, &nextSlice] {
		int i;
		while ((i = nextSlice.fetch_add(1, std::memory_order_relaxed)) < totalSlices)
		{
			VMX_EncodeSlices(instance, i, 1);
		}
	};
	for (int i = 1; i < workers; i++)
	{
		instance->Tasks->tasks[i]->Push(worker);
	}
	worker();
	for (int i = 1; i < workers; i++)
	{
		instance->Tasks->tasks[i]->Join();
	}
}

VMX_API VMX_ERR VMX_EncodeP216(VMX_INSTANCE* instance, BYTE* src, int stride, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = src;
	instance->ImageStride = stride;
	instance->ImageDataU = src + (stride * instance->Planes[0].Size.height);
	instance->ImageStrideU = stride;
	instance->ImageFormat = VMX_IMAGE_P216;
	VMX_ConfigureInterlaced(instance, interlaced);
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}
VMX_API VMX_ERR VMX_EncodePA16(VMX_INSTANCE* instance, BYTE* src, int stride, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = src;
	instance->ImageStride = stride;
	instance->ImageDataU = src + (stride * instance->Planes[0].Size.height);
	instance->ImageStrideU = stride;
	instance->ImageDataA = instance->ImageDataU + (stride * instance->Planes[0].Size.height);
	instance->ImageStrideA = stride;
	instance->ImageFormat = VMX_IMAGE_PA16;
	VMX_ConfigureInterlaced(instance, interlaced);
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_EncodeUYVY(VMX_INSTANCE* instance, BYTE* src, int stride, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = src;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_UYVY;
	VMX_ConfigureInterlaced(instance, interlaced);
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}
VMX_API VMX_ERR VMX_EncodeUYVA(VMX_INSTANCE* instance, BYTE* src, int stride, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = src;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_UYVA;
	instance->ImageDataA = src + (stride * instance->Planes[0].Size.height);
	instance->ImageStrideA = stride >> 1;
	VMX_ConfigureInterlaced(instance, interlaced);
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_EncodeYUY2(VMX_INSTANCE* instance, BYTE* src, int stride, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 2)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = src;
	instance->ImageStride = stride;
	instance->ImageFormat = VMX_IMAGE_YUY2;
	VMX_ConfigureInterlaced(instance, interlaced);
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_EncodeNV12(VMX_INSTANCE* instance, BYTE* srcY, int srcStrideY, BYTE* srcUV, int srcStrideUV, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (srcStrideY < (instance->Planes[0].Size.width)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = srcY;
	instance->ImageStride = srcStrideY;
	instance->ImageDataU = srcUV;
	instance->ImageStrideU = srcStrideUV;
	instance->ImageFormat = VMX_IMAGE_NV12;
	VMX_ConfigureInterlaced(instance, interlaced);
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_EncodeNV21(VMX_INSTANCE* instance, BYTE* srcY, int srcStrideY, BYTE* srcVU, int srcStrideVU, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (srcStrideY < (instance->Planes[0].Size.width)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = srcY;
	instance->ImageStride = srcStrideY;
	instance->ImageDataU = srcVU;
	instance->ImageStrideU = srcStrideVU;
	instance->ImageFormat = VMX_IMAGE_NV21;
	VMX_ConfigureInterlaced(instance, interlaced);
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_EncodeYV12(VMX_INSTANCE* instance, BYTE* srcY, int srcStrideY, BYTE* srcU, int srcStrideU, BYTE* srcV, int srcStrideV, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (srcStrideY < (instance->Planes[0].Size.width)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	instance->ImageData = srcY;
	instance->ImageStride = srcStrideY;
	instance->ImageDataU = srcU;
	instance->ImageStrideU = srcStrideU;
	instance->ImageDataV = srcV;
	instance->ImageStrideV = srcStrideV;
	instance->ImageFormat = VMX_IMAGE_YV12;
	VMX_ConfigureInterlaced(instance, interlaced);
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_EncodePlanar(VMX_INSTANCE* instance, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	VMX_ResetStream(instance);
	VMX_ConfigureInterlaced(instance, interlaced);
	instance->ImageFormat = VMX_IMAGE_YUVPLANAR422;
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_EncodeBGRA(VMX_INSTANCE* instance, BYTE* src, int stride, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 4)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	VMX_ConfigureInterlaced(instance, interlaced);
	instance->ImageFormat = VMX_IMAGE_BGRA;
	instance->ImageData = src;
	instance->ImageStride = stride;
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_EncodeBGRX(VMX_INSTANCE* instance, BYTE* src, int stride, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (stride < (instance->Planes[0].Size.width * 4)) return VMX_ERR_INVALID_PARAMETERS;
	VMX_ResetStream(instance);
	VMX_ConfigureInterlaced(instance, interlaced);
	instance->ImageFormat = VMX_IMAGE_BGRX;
	instance->ImageData = src;
	instance->ImageStride = stride;
	VMX_EncodePlanes(instance);
	return VMX_ERR_OK;
}

VMX_API float VMX_CalculatePSNR(BYTE* p1, BYTE* p2, int stride, int bytesPerPixel, VMX_SIZE sz)
{
	return VMX_CalculatePSNR_128(p1, p2, stride, bytesPerPixel, sz);
}

VMX_API int VMX_Test(VMX_INSTANCE* instance, short * src, short * dst)
{
	return 0;
}

//===========================================================================
// Hybrid compact-block API (GPU / external transform + CPU entropy coding).
//===========================================================================

static inline uint32_t VMX_HybridAcToMagSignPlusOneScalar(int16_t raw)
{
	int32_t r = (int32_t)raw;
	int32_t doubled = r + r;
	if (doubled > 32767) doubled = 32767;
	else if (doubled < -32768) doubled = -32768;
	return (uint32_t)(uint16_t)((int16_t)(doubled ^ (r >> 15)) + 1);
}

static inline void VMX_HybridPutBitsScalar(VMX_SLICE_DATA& d, uint64_t code, uint32_t len)
{
	if (!len) return;
	if (d.BitsLeft > (int)len)
	{
		d.BitsLeft -= (int)len;
		d.Temp |= (buffer_t)(code << d.BitsLeft);
	}
	else
	{
		int rem = (int)len - d.BitsLeft;
		if (d.BitsLeft > 0) d.Temp |= (buffer_t)(code >> rem);
		buffer_t o = VMX_BUFFERSWAP(d.Temp);
		memcpy(d.StreamPos, &o, sizeof(buffer_t));
		d.StreamPos += sizeof(buffer_t);
		d.BitsLeft = VMX_BITSSIZE - rem;
		d.Temp = rem ? (buffer_t)(code << d.BitsLeft) : 0;
	}
}

static inline void VMX_HybridFlushScalar(VMX_SLICE_DATA& d)
{
	int used = VMX_BITSSIZE - d.BitsLeft;
	int bytes = (used + 7) >> 3;
	if (bytes > 0)
	{
		buffer_t o = VMX_BUFFERSWAP(d.Temp);
		memcpy(d.StreamPos, &o, (size_t)bytes);
		d.StreamPos += bytes;
	}
	d.Temp = 0;
	d.BitsLeft = VMX_BITSSIZE;
}

static inline void VMX_HybridEncodeDcScalar(VMX_SLICE_DATA& d, int delta)
{
	// The VMX1 bitstream codes a zero DC delta as "11" (2 bits), not as the
	// 1-bit Exp-Golomb code "1". See EncodeDC in vmxcodec_common.h.
	if (delta == 0)
	{
		VMX_HybridPutBitsScalar(d, 3u, 2u);
		return;
	}
	int v = delta;
	int sign = v >> 31;
	uint32_t mag = (uint32_t)(((v << 1) ^ sign) + 1);
	uint32_t bits = 0;
	for (uint32_t t = mag; t > 0; t >>= 1) bits++;
	uint32_t len = bits * 2 - 1;
	VMX_HybridPutBitsScalar(d, (uint64_t)mag, len);
}

static void VMX_EncodeCompactPlaneScalar(VMX_SLICE_SET* s, const VMX_HYBRID_PLANE* hp, int sliceIdx)
{
	const int blocks = (int)hp->blockCols * 2;
	const VMX_HYBRID_BLOCK_HDR* inBlocks = hp->blocks + static_cast<size_t>(sliceIdx * 2) * hp->blockCols;
	const uint32_t* acWords = hp->acWords;

	VMX_SLICE_DATA dataDC = s->DC;
	VMX_SLICE_DATA dataAC = s->AC;
	short dcPred = 0;
	uint32_t numZeros = 0;

	auto putZeroRun = [&](uint32_t n) {
		if (!n) return;
		uint32_t bits = 0;
		for (uint32_t t = n; t > 0; t >>= 1) bits++;
		uint64_t code = ((uint64_t)1 << (bits * 2 - 1u)) | (uint64_t)n;
		VMX_HybridPutBitsScalar(dataAC, code, bits * 2u);
	};

	for (int b = 0; b < blocks; b++)
	{
		const VMX_HYBRID_BLOCK_HDR& hdr = inBlocks[b];
		short dc = (short)hdr.dc;
		VMX_HybridEncodeDcScalar(dataDC, (int)(short)(dc - dcPred));
		dcPred = dc;

		uint64_t m = ((uint64_t)hdr.maskHi << 32) | (uint64_t)(hdr.maskLo & ~1u);
		if (!m)
		{
			numZeros += 64u;
			continue;
		}
		const int16_t* ac16 = reinterpret_cast<const int16_t*>(acWords + hdr.acWordOffset);
		uint32_t acIdx = 0;
		uint32_t last = 0;
		bool first = true;
		for (uint32_t p = 1; p < 64u; p++)
		{
			if (!((m >> p) & 1ULL)) continue;
			uint32_t run = first ? (numZeros + p) : (p - last - 1u);
			first = false;
			last = p;
			putZeroRun(run);
			uint32_t v = VMX_HybridAcToMagSignPlusOneScalar(ac16[acIdx++]);
			uint32_t vbits = 0;
			for (uint32_t t = v; t > 0; t >>= 1) vbits++;
			VMX_HybridPutBitsScalar(dataAC, (uint64_t)v, vbits * 2u - 1u);
		}
		numZeros = 63u - last;
	}
	if (numZeros) putZeroRun(numZeros);
	VMX_HybridFlushScalar(dataAC);
	VMX_HybridFlushScalar(dataDC);
	s->DC = dataDC;
	s->AC = dataAC;
}

static inline uint32_t VMX_HybridReadExpGolombScalar(const BYTE*& ptr, uint64_t& buf, int& bitsLeft, const BYTE* end)
{
	auto refill = [&]() {
		while (bitsLeft <= 56 && ptr < end)
		{
			buf = (buf << 8) | (uint64_t)(*ptr++);
			bitsLeft += 8;
		}
	};
	refill();
	int zeros = 0;
	while (zeros < 24)
	{
		if (bitsLeft == 0) refill();
		if (bitsLeft == 0) return 1;
		uint64_t bit = (buf >> (bitsLeft - 1)) & 1ULL;
		bitsLeft--;
		if (bit) break;
		zeros++;
	}
	if (zeros == 0) return 1;
	if (bitsLeft < zeros) refill();
	if (bitsLeft < zeros) return 1;
	uint32_t suffix = (uint32_t)((buf >> (bitsLeft - zeros)) & ((1ULL << zeros) - 1ULL));
	bitsLeft -= zeros;
	return (1u << zeros) | suffix;
}

static void VMX_DecodeCompactPlaneScalar(VMX_INSTANCE* instance, VMX_SLICE_SET* s, VMX_HYBRID_PLANE* hp, int sliceIdx)
{
	const int blocks = (int)hp->blockCols * 2;
	VMX_HYBRID_BLOCK_HDR* outBlocks = hp->blocks + static_cast<size_t>(sliceIdx * 2) * hp->blockCols;
	uint32_t* acWords = hp->acWords;
	uint32_t acWordCursor = static_cast<uint32_t>(sliceIdx) * hp->sliceAcWordStride;

	// Decode DC stream
	const BYTE* dcPtr = s->DC.StreamPos;
	const BYTE* dcEnd = s->DC.Stream + s->DC.StreamLength;
	uint64_t dcBuf = 0;
	int dcLeft = 0;
	int dcPred = 0;
	const int dcScale = 1 << instance->DCShift;

	for (int b = 0; b < blocks; b++)
	{
		uint32_t v = VMX_HybridReadExpGolombScalar(dcPtr, dcBuf, dcLeft, dcEnd);
		if (v == 1u)
		{
			// Zero DC delta is coded as "11": skip the second bit.
			if (dcLeft == 0)
			{
				while (dcLeft <= 56 && dcPtr < dcEnd) { dcBuf = (dcBuf << 8) | (uint64_t)(*dcPtr++); dcLeft += 8; }
			}
			if (dcLeft > 0) dcLeft--;
		}
		uint32_t vm = v - 1u;
		int32_t d = (int32_t)((vm >> 1) ^ (0u - (vm & 1u)));
		short dc = (short)(d * dcScale + dcPred);
		dcPred = dc;
		outBlocks[b].dc = (int32_t)dc;
		outBlocks[b].acWordOffset = 0;
		outBlocks[b].maskLo = 0;
		outBlocks[b].maskHi = 0;
	}
	s->DC.StreamPos = const_cast<BYTE*>(dcPtr - (dcLeft >> 3));

	// Decode AC stream
	const BYTE* acPtr = s->AC.StreamPos;
	const BYTE* acEnd = s->AC.Stream + s->AC.StreamLength;
	uint64_t acBuf = 0;
	int acLeft = 0;

	int totalTerms = blocks * 64;
	int pos = 0;
	int curBlock = 0;
	uint64_t curMask = 0;
	int16_t curVals[64];
	uint32_t curCnt = 0;

	// Matches the AVX2/reference decoders: a block is "entered" (full IDCT rather than the
	// DC-only broadcast) when any AC symbol, zero run or value, starts inside it. This is
	// reported as bit 0 of maskLo, exactly like VMX_CompactOneBlock256.
	bool curEntered = false;
	auto flushBlock = [&](int blkIdx) {
		if (curEntered) curMask |= 1ULL;
		curEntered = false;
		outBlocks[blkIdx].maskLo = (uint32_t)(curMask & 0xFFFFFFFFULL);
		outBlocks[blkIdx].maskHi = (uint32_t)(curMask >> 32);
		if (curCnt)
		{
			uint32_t startWord = acWordCursor;
			outBlocks[blkIdx].acWordOffset = startWord;
			int16_t* dst16 = reinterpret_cast<int16_t*>(acWords + startWord);
			memcpy(dst16, curVals, curCnt * sizeof(int16_t));
			if (curCnt & 1u) dst16[curCnt++] = 0;
			acWordCursor = startWord + (curCnt >> 1);
		}
		curMask = 0;
		curCnt = 0;
	};

	while (pos < totalTerms)
	{
		while (acLeft <= 56 && acPtr < acEnd) { acBuf = (acBuf << 8) | (uint64_t)(*acPtr++); acLeft += 8; }
		if (acLeft == 0) break;
		if ((pos >> 6) == curBlock) curEntered = true;
		uint64_t isZeroRun = (acBuf >> (acLeft - 1)) & 1ULL;
		acLeft--;
		if (isZeroRun)
		{
			uint32_t run = VMX_HybridReadExpGolombScalar(acPtr, acBuf, acLeft, acEnd);
			int nextPos = pos + (int)run;
			if (nextPos > totalTerms) nextPos = totalTerms;
			while (curBlock < (nextPos >> 6))
			{
				flushBlock(curBlock);
				curBlock++;
			}
			pos = nextPos;
		}
		else
		{
			int zeros = 1;
			while (zeros < 24)
			{
				if (acLeft == 0) { while (acLeft <= 56 && acPtr < acEnd) { acBuf = (acBuf << 8) | (uint64_t)(*acPtr++); acLeft += 8; } }
				if (acLeft == 0) break;
				uint64_t bit = (acBuf >> (acLeft - 1)) & 1ULL;
				acLeft--;
				if (bit) break;
				zeros++;
			}
			if (acLeft < zeros) { while (acLeft <= 56 && acPtr < acEnd) { acBuf = (acBuf << 8) | (uint64_t)(*acPtr++); acLeft += 8; } }
			if (acLeft < zeros) break;
			uint32_t suffix = (uint32_t)((acBuf >> (acLeft - zeros)) & ((1ULL << zeros) - 1ULL));
			acLeft -= zeros;
			uint32_t v = (1u << zeros) | suffix;
			uint32_t vm = v - 1u;
			int16_t val = static_cast<int16_t>((vm >> 1) ^ (0u - (vm & 1u)));
			uint32_t idxInBlk = static_cast<uint32_t>(pos & 63);
			if (idxInBlk != 0)
			{
				curMask |= (1ULL << idxInBlk);
				curVals[curCnt++] = val;
			}
			pos++;
			if ((pos & 63) == 0 && curBlock < blocks)
			{
				flushBlock(curBlock);
				curBlock++;
			}
		}
	}
	if (curBlock < blocks && (curCnt || curEntered))
	{
		flushBlock(curBlock);
	}
	s->AC.StreamPos = const_cast<BYTE*>(acPtr - (acLeft >> 3));
}

VMX_API VMX_ERR VMX_GetHybridQuantParams(VMX_INSTANCE* instance, VMX_HYBRID_QUANT_PARAMS* outParams)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (!outParams) return VMX_ERR_INVALID_PARAMETERS;
	memset(outParams, 0, sizeof(*outParams));
	for (int i = 0; i < 64; i++)
	{
		outParams->corr[i] = instance->EncodeMatrix[i];
		outParams->recip[i] = instance->EncodeMatrix[i + 64];
		outParams->scale[i] = instance->EncodeMatrix[i + 128];
		outParams->dequant[i] = instance->DecodeMatrix[i];
	}
	outParams->dcShift = instance->DCShift;
	outParams->quality = instance->Quality;
	outParams->colorSpace = (int32_t)instance->ColorSpace;
	outParams->alignedHeight = instance->AlignedHeight;
	outParams->sliceCount = instance->SliceCount;
	outParams->width = instance->Planes[0].Size.width;
	outParams->height = instance->Planes[0].Size.height;
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_GetHybridLayout(VMX_INSTANCE* instance, int planeCount, VMX_HYBRID_PLANE* outPlanes)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (!outPlanes || (planeCount != 3 && planeCount != 4)) return VMX_ERR_INVALID_PARAMETERS;
	const uint32_t blockRows = static_cast<uint32_t>(instance->AlignedHeight >> 3);
	const uint32_t sliceCount = static_cast<uint32_t>(instance->SliceCount);
	for (int p = 0; p < planeCount; p++)
	{
		const uint32_t blockCols = static_cast<uint32_t>(instance->Planes[p].Stride >> 3);
		const uint32_t blocksPerSlice = blockCols * 2u;
		outPlanes[p].blocks = nullptr;
		outPlanes[p].acWords = nullptr;
		outPlanes[p].blockCols = blockCols;
		outPlanes[p].blockRows = blockRows;
		outPlanes[p].sliceAcWordStride = blocksPerSlice * 32u; // worst-case 64 int16_t = 32 uint32_t per block
		outPlanes[p].totalBlocks = blockCols * blockRows;
		outPlanes[p].totalAcWords = sliceCount * outPlanes[p].sliceAcWordStride;
	}
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_EncodeFromCompactBlocks(VMX_INSTANCE* instance, const VMX_HYBRID_PLANE* planes, int planeCount, int interlaced)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (!planes || (planeCount != 3 && planeCount != 4)) return VMX_ERR_INVALID_PARAMETERS;
	for (int p = 0; p < planeCount; p++)
	{
		if (!planes[p].blocks || !planes[p].acWords) return VMX_ERR_INVALID_PARAMETERS;
		if (planes[p].blockCols != static_cast<uint32_t>(instance->Planes[p].Stride >> 3)) return VMX_ERR_INVALID_PARAMETERS;
		if (planes[p].blockRows != static_cast<uint32_t>(instance->AlignedHeight >> 3)) return VMX_ERR_INVALID_PARAMETERS;
	}

	VMX_ResetStream(instance);
	VMX_ConfigureInterlaced(instance, interlaced);
	instance->ImageFormat = (planeCount == 4) ? VMX_IMAGE_BGRA : VMX_IMAGE_BGRX;

	auto encodeSlice = [&](int i) {
		VMX_SLICE_SET* s = instance->Slices[i];
		for (int p = 0; p < planeCount; p++)
		{
#if defined(AVX2)
			if (instance->avx2)
			{
				VMX_EncodeCompactPlane256(instance, &instance->Planes[p], s, &planes[p], i);
			}
			else
#endif
			{
				VMX_EncodeCompactPlaneScalar(s, &planes[p], i);
			}
		}
	};

	const int totalSlices = instance->SliceCount;
	const int workers = instance->Threads < totalSlices ? instance->Threads : totalSlices;
	if (workers <= 1)
	{
		for (int i = 0; i < totalSlices; i++) encodeSlice(i);
	}
	else
	{
		std::atomic<int> nextSlice(0);
		auto worker = [&]() {
			int i;
			while ((i = nextSlice.fetch_add(1, std::memory_order_relaxed)) < totalSlices)
			{
				encodeSlice(i);
			}
		};
		for (int w = 1; w < workers; w++) instance->Tasks->tasks[w]->Push(worker);
		worker();
		for (int w = 1; w < workers; w++) instance->Tasks->tasks[w]->Join();
	}
	return VMX_ERR_OK;
}

VMX_API VMX_ERR VMX_DecodeToCompactBlocks(VMX_INSTANCE* instance, VMX_HYBRID_PLANE* planes, int planeCount)
{
	if (!instance) return VMX_ERR_INVALID_INSTANCE;
	if (!planes || (planeCount != 3 && planeCount != 4)) return VMX_ERR_INVALID_PARAMETERS;
	for (int p = 0; p < planeCount; p++)
	{
		if (!planes[p].blocks || !planes[p].acWords) return VMX_ERR_INVALID_PARAMETERS;
		if (planes[p].blockCols != static_cast<uint32_t>(instance->Planes[p].Stride >> 3)) return VMX_ERR_INVALID_PARAMETERS;
		if (planes[p].blockRows != static_cast<uint32_t>(instance->AlignedHeight >> 3)) return VMX_ERR_INVALID_PARAMETERS;
	}

	VMX_ResetStream(instance);
	instance->ImageFormat = (planeCount == 4) ? VMX_IMAGE_BGRA : VMX_IMAGE_BGRX;

	auto decodeSlices = [&](int startIdx, int count) {
#if defined(AVX2)
		if (instance->avx2)
		{
			if (count == 2)
			{
				VMX_SLICE_SET* sA = instance->Slices[startIdx];
				VMX_SLICE_SET* sB = instance->Slices[startIdx + 1];
				for (int p = 0; p < planeCount; p++)
				{
					VMX_DecodeCompactPlanePair256(instance, &instance->Planes[p], sA, sB, &planes[p], startIdx, startIdx + 1);
				}
				return;
			}
			VMX_SLICE_SET* s = instance->Slices[startIdx];
			for (int p = 0; p < planeCount; p++)
			{
				VMX_DecodeCompactPlaneSingle256(instance, &instance->Planes[p], s, &planes[p], startIdx);
			}
			return;
		}
#endif
		for (int i = startIdx; i < startIdx + count; i++)
		{
			VMX_SLICE_SET* s = instance->Slices[i];
			for (int p = 0; p < planeCount; p++)
			{
				VMX_DecodeCompactPlaneScalar(instance, s, &planes[p], i);
			}
		}
	};

	const int totalSlices = instance->SliceCount;
	const int workers = instance->Threads < totalSlices ? instance->Threads : totalSlices;
	if (workers <= 1)
	{
		for (int i = 0; i < totalSlices; i += 2)
		{
			decodeSlices(i, (i + 1 < totalSlices) ? 2 : 1);
		}
	}
	else
	{
		std::atomic<int> nextSlice(0);
		auto worker = [&]() {
			int i;
			while ((i = nextSlice.fetch_add(2, std::memory_order_relaxed)) < totalSlices)
			{
				decodeSlices(i, (totalSlices - i) < 2 ? 1 : 2);
			}
		};
		for (int w = 1; w < workers; w++) instance->Tasks->tasks[w]->Push(worker);
		worker();
		for (int w = 1; w < workers; w++) instance->Tasks->tasks[w]->Join();
	}
	return VMX_ERR_OK;
}
