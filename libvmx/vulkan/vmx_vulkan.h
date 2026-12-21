/*
 * MIT License
 *
 * Generic Vulkan 1.1+ hybrid compute backend for libvmx.
 * Runs RGB<->YUV4224 and bit-exact 8x8 integer FDCT/IDCT on the GPU. Encode also runs the
 * Exp-Golomb entropy coding on the GPU by default (see VMX_VulkanSetGpuEntropy); decode
 * entropy runs on libvmx's AVX2/AVX-512 CPU path.
 */
#pragma once

#include "vmxcodec.h"
#include "vmxcodec_hybrid.h"
#include <vulkan/vulkan.h>
#include <cstdint>
#include <cstddef>

struct VMX_VulkanTiming {
	double gpuSubmitWaitMs = 0.0;
	double cpuEntropyMs = 0.0;     // encode with GPU entropy: writing the frame from the GPU's slice streams
	double totalMs = 0.0;
	size_t compactReadOrWriteBytes = 0; // encode with GPU entropy: slice stream bytes read back instead
	bool gpuEntropy = false;       // encode: the entropy coding ran on the GPU for this frame
	// GPU execution time of the compute passes from timestamp queries, -1 where the queue has no
	// timestamps. Encode: gpuShaderMs is the DCT/quantization pass, gpuEntropyShaderMs the entropy
	// pass (-1 when the entropy ran on the CPU). Decode: gpuShaderMs is the IDCT pass.
	double gpuShaderMs = -1.0;
	double gpuEntropyShaderMs = -1.0;
};

struct VMX_VulkanContext;

// Create a standalone headless Vulkan compute context (selects discrete GPU if available).
// Returns nullptr when no device supports Vulkan 1.1 (the shaders are SPIR-V for Vulkan 1.1);
// callers should then use the CPU encode/decode path.
VMX_VulkanContext* VMX_VulkanCreateStandalone(int deviceIndex = -1);

// Wrap an existing external Vulkan device + compute-capable queue (caller retains ownership).
// Returns nullptr when the physical device reports an API version below 1.1. The caller's
// VkInstance must also be created with apiVersion >= VK_API_VERSION_1_1.
VMX_VulkanContext* VMX_VulkanCreateExternal(VkPhysicalDevice physDev, VkDevice device,
                                            VkQueue computeQueue, uint32_t queueFamilyIndex);

void VMX_VulkanDestroy(VMX_VulkanContext* ctx);
const char* VMX_VulkanDeviceName(const VMX_VulkanContext* ctx);
VkDevice VMX_VulkanGetDevice(const VMX_VulkanContext* ctx);
VkPhysicalDevice VMX_VulkanGetPhysicalDevice(const VMX_VulkanContext* ctx);
VkQueue VMX_VulkanGetQueue(const VMX_VulkanContext* ctx);
uint32_t VMX_VulkanGetQueueFamily(const VMX_VulkanContext* ctx);

// Encode entropy coding on the GPU (default: on). When on, the compact blocks stay in VRAM, a
// second compute pass codes each slice's DC and AC streams bit-exactly as the CPU does, and only
// the coded streams are read back, so the CPU just writes the frame. When off, or for a frame whose
// streams would not fit the instance's slice capacity, the encode uses the CPU entropy path.
// The entropy shader needs 256 invocations per workgroup and 5 storage buffers. On a device without
// them the context is still created, encodes use CPU entropy and VMX_VulkanGetGpuEntropy returns false.
void VMX_VulkanSetGpuEntropy(VMX_VulkanContext* ctx, bool enable);
bool VMX_VulkanGetGpuEntropy(const VMX_VulkanContext* ctx);

// Ensure internal staging/scratch buffers are allocated for (width, height, hasAlpha).
VMX_ERR VMX_VulkanPrepare(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx, bool hasAlpha);

// Hybrid Encode: GPU (BGRA device buffer -> YUV4224 + FDCT + Quant + Compact -> entropy, see
// VMX_VulkanSetGpuEntropy) -> CPU writes the frame (as VMX_SaveTo).
// Returns encoded byte count (>0 on success, 0 on error).
// If outNonOpaque is non-null, receives whether any pixel had alpha != 255 (when hasAlpha=true).
int VMX_VulkanEncodeFromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                     VkBuffer srcBgraDeviceBuf, uint32_t stridePixels,
                                     bool hasAlpha, BYTE* dstBitstream, int maxBitstreamLen,
                                     bool* outNonOpaque = nullptr,
                                     VMX_VulkanTiming* outTiming = nullptr);

// Hybrid NV12 Encode (mobile/camera YUV 4:2:0 input):
// GPU (NV12 device buffer: Y at byte 0, interleaved UV at uvOffsetBytes -> FDCT + Quant + Compact
// -> entropy, see VMX_VulkanSetGpuEntropy) -> CPU writes the frame (as VMX_SaveTo).
// Bit-exact with VMX_EncodeNV12 for width%16 == 0 and even height.
// Returns encoded byte count (>0 on success, 0 on error).
int VMX_VulkanEncodeNV12FromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                         VkBuffer srcNv12DeviceBuf, uint32_t strideYBytes,
                                         uint32_t strideUVBytes, uint32_t uvOffsetBytes,
                                         BYTE* dstBitstream, int maxBitstreamLen,
                                         VMX_VulkanTiming* outTiming = nullptr);

// Hybrid NV21 Encode: same as NV12, but the interleaved chroma plane is ordered V,U
// (the semi-planar layout many Android cameras deliver for YUV_420_888).
// Bit-exact with VMX_EncodeNV21 for width%16 == 0 and even height.
int VMX_VulkanEncodeNV21FromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                         VkBuffer srcNv21DeviceBuf, uint32_t strideYBytes,
                                         uint32_t strideVUBytes, uint32_t vuOffsetBytes,
                                         BYTE* dstBitstream, int maxBitstreamLen,
                                         VMX_VulkanTiming* outTiming = nullptr);

// Hybrid 10-bit P216 Encode (4:2:2, 10-bit MSB-aligned in uint16, 4 bytes/pixel):
// Layout matches VMX_EncodeP216: Y plane at byte 0, interleaved UV plane at strideBytes * height.
// Bit-exact with VMX_EncodeP216 + VMX_SaveTo for width%16 == 0 and strideBytes >= width * 2.
int VMX_VulkanEncodeP216FromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                         VkBuffer srcP216DeviceBuf, uint32_t strideBytes,
                                         BYTE* dstBitstream, int maxBitstreamLen,
                                         VMX_VulkanTiming* outTiming = nullptr);

// Hybrid 10-bit PA16 Encode (4:2:2:4 with 10-bit alpha, MSB-aligned in uint16, 6 bytes/pixel):
// Layout matches VMX_EncodePA16: Y at 0, UV at strideBytes * height, A at 2 * strideBytes * height.
// Bit-exact with VMX_EncodePA16 + VMX_SaveTo for width%16 == 0 and strideBytes >= width * 2.
// If outNonOpaque is non-null, receives whether any pixel had 10-bit alpha != 1023.
int VMX_VulkanEncodePA16FromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                         VkBuffer srcPA16DeviceBuf, uint32_t strideBytes,
                                         BYTE* dstBitstream, int maxBitstreamLen,
                                         bool* outNonOpaque = nullptr,
                                         VMX_VulkanTiming* outTiming = nullptr);

// Hybrid Decode: CPU VMX_LoadFrom + entropy decode into mapped compact staging -> GPU (InvQuant + IDCT + YUV->BGRA) -> device buffer.
VMX_ERR VMX_VulkanDecodeToDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                       const BYTE* srcBitstream, int bitstreamLen,
                                       VkBuffer dstBgraDeviceBuf, uint32_t stridePixels,
                                       bool hasAlpha,
                                       VMX_VulkanTiming* outTiming = nullptr);

// Hybrid 10-bit P216 Decode (4:2:2, 10-bit MSB-aligned in uint16, 4 bytes/pixel):
// CPU VMX_LoadFrom + entropy decode into mapped compact staging -> GPU (10-bit InvQuant + IDCT + pack) -> device buffer.
// Layout matches VMX_DecodeP216: Y plane at byte 0, interleaved UV plane at strideBytes * height.
// Bit-exact with VMX_DecodeP216 for width%16 == 0, strideBytes >= width * 2, and (strideBytes % 4) == 0.
VMX_ERR VMX_VulkanDecodeP216ToDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                           const BYTE* srcBitstream, int bitstreamLen,
                                           VkBuffer dstP216DeviceBuf, uint32_t strideBytes,
                                           VMX_VulkanTiming* outTiming = nullptr);

// Hybrid 10-bit PA16 Decode (4:2:2:4 with 10-bit alpha, MSB-aligned in uint16, 6 bytes/pixel):
// Layout matches VMX_DecodePA16: Y at 0, UV at strideBytes * height, A at 2 * strideBytes * height.
// Bit-exact with VMX_DecodePA16 for width%16 == 0, strideBytes >= width * 2, and (strideBytes % 4) == 0.
VMX_ERR VMX_VulkanDecodePA16ToDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                           const BYTE* srcBitstream, int bitstreamLen,
                                           VkBuffer dstPA16DeviceBuf, uint32_t strideBytes,
                                           VMX_VulkanTiming* outTiming = nullptr);

// Helpers for tests/benchmarks: create/copy device-local BGRA buffers and measure CPU baseline transfer cost.
bool VMX_VulkanCreateBuffer(VMX_VulkanContext* ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags props, VkBuffer* outBuf, VkDeviceMemory* outMem);
bool VMX_VulkanCopyBufferSync(VMX_VulkanContext* ctx, VkBuffer src, VkBuffer dst, VkDeviceSize size);

// ---------------------------------------------------------------------------
// Multi-slot asynchronous pipelined encode ring (depth 1..8, GPU entropy).
//
// Overlaps CPU host-staging writes and bitstream framing with GPU compute/DMA
// across multiple frames in flight. Multiple VMX_VulkanEncodeRing instances
// (e.g. multi-channel 4K60 streams) may safely share one VMX_VulkanContext
// across threads; queue submissions are serialized internally.
//
// Threading: one ring (and the VMX_INSTANCE passed with it) belongs to one thread at a time; do not
// submit to it from one thread and wait on it from another without your own locking. Destroy every
// ring before VMX_VulkanDestroy of its context.
// ---------------------------------------------------------------------------
struct VMX_VulkanEncodeRing;

// Create an encode ring sized for (vmx width/height, hasAlpha) with `depth` slots (clamped to [1, 8]).
// Requires GPU entropy support (VMX_VulkanGetGpuEntropy(ctx) == true) and width % 16 == 0.
// Set enableHostStaging=true to allocate per-slot host-visible upload staging buffers for RAM input
// (VMX_VulkanEncodeRingSubmitHost / VMX_VulkanEncodeRingMapHostInput).
// Returns nullptr if unsupported or allocation fails.
VMX_VulkanEncodeRing* VMX_VulkanCreateEncodeRing(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                                 bool hasAlpha, int depth = 3,
                                                 bool enableHostStaging = false);
void VMX_VulkanDestroyEncodeRing(VMX_VulkanEncodeRing* ring);
int VMX_VulkanEncodeRingDepth(const VMX_VulkanEncodeRing* ring);

// Direct pointer to slot's mapped host-visible BGRA/BGRX upload staging buffer (width * height * 4 bytes).
// Valid only when created with enableHostStaging=true and the slot is not currently in flight.
// Callers (e.g. capture cards or decoders) can write directly here and pass srcHostPixels=nullptr
// to VMX_VulkanEncodeRingSubmitHost() to eliminate an extra CPU memcpy.
BYTE* VMX_VulkanEncodeRingMapHostInput(VMX_VulkanEncodeRing* ring, int slotIndex);

// Submit a GPU-resident BGRA/BGRX device buffer into `slotIndex` (non-blocking).
// Returns false if `slotIndex` is invalid or still in flight (call Wait first).
bool VMX_VulkanEncodeRingSubmitDeviceBuffer(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                            int slotIndex, VkBuffer srcBgraDeviceBuf,
                                            uint32_t stridePixels);

// Submit a GPU-resident 10-bit P216 (ring created with hasAlpha=false) or PA16 (hasAlpha=true)
// device buffer into `slotIndex` (non-blocking). Stride is in bytes (>= width * 2); layout matches
// VMX_EncodeP216 / VMX_EncodePA16.
bool VMX_VulkanEncodeRingSubmitP216DeviceBuffer(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                                int slotIndex, VkBuffer srcP216DeviceBuf,
                                                uint32_t strideBytes);

// Submit a GPU-resident 8-bit semi-planar 4:2:0 NV12 (nv21=false) or NV21 (nv21=true) device buffer
// into `slotIndex` (non-blocking). Requires ring created with hasAlpha=false and even height.
bool VMX_VulkanEncodeRingSubmitNV12DeviceBuffer(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                                int slotIndex, VkBuffer srcNv12DeviceBuf,
                                                uint32_t strideYBytes, uint32_t strideUVBytes,
                                                uint32_t uvOffsetBytes, bool nv21 = false);

// Submit a RAM-resident BGRA/BGRX frame into `slotIndex` (non-blocking; requires enableHostStaging=true).
// If srcHostPixels != nullptr, copies width*height*4 bytes (or row-by-row when strideBytes > width*4)
// into the slot's staging buffer before uploading to GPU.
// If srcHostPixels == nullptr, uploads whatever the caller wrote via VMX_VulkanEncodeRingMapHostInput().
bool VMX_VulkanEncodeRingSubmitHost(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                    int slotIndex, const BYTE* srcHostPixels,
                                    uint32_t strideBytes = 0);

// Submit a RAM-resident 8-bit semi-planar 4:2:0 NV12 (nv21=false) or NV21 (nv21=true) frame into
// `slotIndex` (non-blocking; requires enableHostStaging=true, hasAlpha=false, and even height).
// If srcHostPixels != nullptr, copies Y (height rows) and UV (height/2 rows) into the slot's staging
// buffer. If srcHostPixels == nullptr, encodes whatever the caller wrote via
// VMX_VulkanEncodeRingMapHostInput() using the supplied strides/uvOffset. Zero values default to
// width, the resolved Y stride and Y stride times height, respectively. On unified-memory
// integrated/mobile GPUs and ReBAR-enabled discrete GPUs, the shader reads the mapped staging
// buffer directly with no GPU-side copy.
bool VMX_VulkanEncodeRingSubmitNV12Host(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                        int slotIndex, const BYTE* srcHostPixels,
                                        uint32_t strideYBytes = 0, uint32_t strideUVBytes = 0,
                                        uint32_t uvOffsetBytes = 0, bool nv21 = false);

// Wait for `slotIndex` to finish on the GPU and frame the resulting VMX1 bitstream into dstBitstream.
// The frame is written with the quality and DC shift that were on `vmx` when it was submitted, so the
// VMX1 header matches the GPU quantization. The settings you have on `vmx` are left as they are, and the
// adaptive bitrate step (VMX_SetEncodingParameters targets) is then applied to them, as VMX_SaveTo does.
// Frames complete in the order you Wait for them, so with depth N the quality reacts to the size of
// a frame up to N-1 frames later than the synchronous calls do.
// A device source buffer must stay unchanged until Wait returns (the GPU reads it until then).
// Falls back to CPU entropy automatically on overflow, from the slot's own data: the source buffer is
// not read again after the GPU has finished with it.
// Returns encoded byte count (>0 on success, 0 on error or if slot was not in flight).
int VMX_VulkanEncodeRingWait(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx, int slotIndex,
                             BYTE* dstBitstream, int maxBitstreamLen,
                             bool* outNonOpaque = nullptr,
                             VMX_VulkanTiming* outTiming = nullptr);
