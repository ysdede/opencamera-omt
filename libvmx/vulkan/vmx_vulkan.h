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

// Hybrid Decode: CPU VMX_LoadFrom + entropy decode into mapped compact staging -> GPU (InvQuant + IDCT + YUV->BGRA) -> device buffer.
VMX_ERR VMX_VulkanDecodeToDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                       const BYTE* srcBitstream, int bitstreamLen,
                                       VkBuffer dstBgraDeviceBuf, uint32_t stridePixels,
                                       bool hasAlpha,
                                       VMX_VulkanTiming* outTiming = nullptr);

// Helpers for tests/benchmarks: create/copy device-local BGRA buffers and measure CPU baseline transfer cost.
bool VMX_VulkanCreateBuffer(VMX_VulkanContext* ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags props, VkBuffer* outBuf, VkDeviceMemory* outMem);
bool VMX_VulkanCopyBufferSync(VMX_VulkanContext* ctx, VkBuffer src, VkBuffer dst, VkDeviceSize size);
