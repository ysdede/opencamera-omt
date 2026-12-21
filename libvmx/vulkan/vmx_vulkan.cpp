/*
 * MIT License — Standalone / External-device Vulkan Compute hybrid backend for libvmx.
 */
#include "vmx_vulkan.h"
#include "shaders/vmx_vulkan_shaders.inl"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

struct alignas(16) EncodeParamsUBO {
	uint32_t Width;
	uint32_t Height;
	uint32_t AlignedHeight;
	uint32_t StridePixels;

	uint32_t SliceCount;
	uint32_t ColorSpace;
	uint32_t DcShift;
	uint32_t HasAlpha;

	uint32_t PlaneBlockCols[4];
	uint32_t PlaneHdrBase[4];
	uint32_t PlaneAcBase[4];
	uint32_t PlaneSliceAcStride[4];

	uint32_t Corr[64];
	uint32_t Recip[64];
	uint32_t Scale[64];
};

struct alignas(16) DecodeParamsUBO {
	uint32_t Width;
	uint32_t Height;
	uint32_t AlignedHeight;
	uint32_t StridePixels;

	uint32_t ColorSpace;
	uint32_t HasAlpha;
	uint32_t Reserved0;
	uint32_t Reserved1;

	uint32_t PlaneBlockCols[4];
	uint32_t PlaneHdrBase[4];
	uint32_t PlaneAcBase[4];

	uint32_t Dequant[64];
};

struct alignas(16) EntropyParamsUBO {
	uint32_t SliceCount;
	uint32_t PlaneCount;
	uint32_t DcSliceWords;
	uint32_t AcSliceWords;

	uint32_t DcBase;
	uint32_t AcBase;
	uint32_t Pad0;
	uint32_t Pad1;

	uint32_t PlaneBlockCols[4];
	uint32_t PlaneHdrBase[4];
	uint32_t PlaneAcBase[4];
};

struct GpuBuf {
	VkBuffer buf = VK_NULL_HANDLE;
	VkDeviceMemory mem = VK_NULL_HANDLE;
	VkDeviceSize size = 0;
	void* mapped = nullptr;
	bool coherent = true;
};

static inline void InvalidateBuf(VkDevice dev, const GpuBuf& b)
{
	if (b.coherent || !b.mem) return;
	VkMappedMemoryRange r{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
	r.memory = b.mem;
	r.offset = 0;
	r.size = VK_WHOLE_SIZE;
	vkInvalidateMappedMemoryRanges(dev, 1, &r);
}

static inline void FlushBuf(VkDevice dev, const GpuBuf& b)
{
	if (b.coherent || !b.mem) return;
	VkMappedMemoryRange r{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
	r.memory = b.mem;
	r.offset = 0;
	r.size = VK_WHOLE_SIZE;
	vkFlushMappedMemoryRanges(dev, 1, &r);
}

// Invalidate only the slice stream byte ranges actually written by the entropy shader,
// avoiding full-buffer (up to 32+ MB) cache invalidation on non-coherent mobile GPUs.
static std::vector<VkMappedMemoryRange> SliceStreamRanges(
	VkDeviceSize atomSize, const GpuBuf& b, uint32_t sliceCount,
	size_t dcStride, size_t acStride, const uint32_t* lens)
{
	const VkDeviceSize atom = atomSize ? atomSize : 64;
	const VkDeviceSize acBase = static_cast<VkDeviceSize>(sliceCount) * dcStride;
	std::vector<VkMappedMemoryRange> ranges;
	ranges.reserve(2u * sliceCount);
	auto addRange = [&](VkDeviceSize off, VkDeviceSize len) {
		if (len == 0) return;
		VkDeviceSize start = (off / atom) * atom;
		VkDeviceSize end = ((off + len + atom - 1) / atom) * atom;
		if (end > b.size) end = b.size;
		if (!ranges.empty())
		{
			auto& prev = ranges.back();
			if (prev.size == VK_WHOLE_SIZE) return;
			if (start <= prev.offset + prev.size)
			{
				VkDeviceSize prevEnd = prev.offset + prev.size;
				if (end > prevEnd) prev.size = (end >= b.size) ? VK_WHOLE_SIZE : end - prev.offset;
				return;
			}
		}
		VkMappedMemoryRange r{ VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
		r.memory = b.mem;
		r.offset = start;
		r.size = (end >= b.size) ? VK_WHOLE_SIZE : (end - start);
		ranges.push_back(r);
	};
	// Payloads are grouped by plane, but the shader writes one DC/AC length pair per slice.
	for (uint32_t i = 0; i < sliceCount; i++)
		addRange(static_cast<VkDeviceSize>(i) * dcStride, lens[2u * i]);
	for (uint32_t i = 0; i < sliceCount; i++)
		addRange(acBase + static_cast<VkDeviceSize>(i) * acStride, lens[2u * i + 1u]);
	return ranges;
}

static void InvalidateSliceStreams(VkDevice dev, VkDeviceSize atomSize, const GpuBuf& b,
                                   uint32_t sliceCount, size_t dcStride, size_t acStride,
                                   const uint32_t* lens)
{
	if (b.coherent || !b.mem) return;
	auto ranges = SliceStreamRanges(atomSize, b, sliceCount, dcStride, acStride, lens);
	if (!ranges.empty())
		vkInvalidateMappedMemoryRanges(dev, static_cast<uint32_t>(ranges.size()), ranges.data());
}

static uint32_t FindMemoryType(VkPhysicalDevice phys, uint32_t typeBits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer = 0, bool* outCoherent = nullptr)
{
	VkPhysicalDeviceMemoryProperties mp{};
	vkGetPhysicalDeviceMemoryProperties(phys, &mp);
	auto pick = [&](VkMemoryPropertyFlags req) -> uint32_t {
		for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
		{
			if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req)
			{
				if (outCoherent) *outCoherent = (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
				return i;
			}
		}
		return UINT32_MAX;
	};
	if (prefer)
	{
		uint32_t idx = pick(want | prefer);
		if (idx != UINT32_MAX) return idx;
		// Mobile GPUs (e.g. ARM Mali) often expose HOST_CACHED only on non-coherent memory types.
		// When the caller explicitly prefers HOST_CACHED for CPU readback, prefer cached+non-coherent
		// (explicitly invalidated after fence wait) over uncached coherent memory (4x faster reads).
		if ((prefer & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) && (want & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
		{
			idx = pick((want & ~VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) | prefer);
			if (idx != UINT32_MAX) return idx;
		}
	}
	return pick(want);
}

static bool AllocBuf(VkPhysicalDevice phys, VkDevice dev, VkDeviceSize size, VkBufferUsageFlags usage,
                     VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer, bool mapIt, GpuBuf& out)
{
	VkBufferCreateInfo bci{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bci.size = size;
	bci.usage = usage;
	bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	if (vkCreateBuffer(dev, &bci, nullptr, &out.buf) != VK_SUCCESS) return false;

	VkMemoryRequirements mr{};
	vkGetBufferMemoryRequirements(dev, out.buf, &mr);
	bool coherent = true;
	uint32_t mt = FindMemoryType(phys, mr.memoryTypeBits, want, prefer, &coherent);
	if (mt == UINT32_MAX) { vkDestroyBuffer(dev, out.buf, nullptr); out.buf = VK_NULL_HANDLE; return false; }

	VkMemoryAllocateInfo mai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
	mai.allocationSize = mr.size;
	mai.memoryTypeIndex = mt;
	if (vkAllocateMemory(dev, &mai, nullptr, &out.mem) != VK_SUCCESS)
	{
		vkDestroyBuffer(dev, out.buf, nullptr);
		out.buf = VK_NULL_HANDLE;
		return false;
	}
	if (vkBindBufferMemory(dev, out.buf, out.mem, 0) != VK_SUCCESS)
	{
		vkFreeMemory(dev, out.mem, nullptr);
		vkDestroyBuffer(dev, out.buf, nullptr);
		out = {};
		return false;
	}
	out.size = size;
	out.coherent = coherent;
	if (mapIt)
	{
		if (vkMapMemory(dev, out.mem, 0, coherent ? size : VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS)
		{
			vkFreeMemory(dev, out.mem, nullptr);
			vkDestroyBuffer(dev, out.buf, nullptr);
			out = {};
			return false;
		}
	}
	return true;
}

static void FreeBuf(VkDevice dev, GpuBuf& b)
{
	if (b.mapped && b.mem) { vkUnmapMemory(dev, b.mem); b.mapped = nullptr; }
	if (b.buf) { vkDestroyBuffer(dev, b.buf, nullptr); b.buf = VK_NULL_HANDLE; }
	if (b.mem) { vkFreeMemory(dev, b.mem, nullptr); b.mem = VK_NULL_HANDLE; }
	b.size = 0;
}

static double NowMs()
{
	using clk = std::chrono::steady_clock;
	return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

} // namespace

static constexpr uint32_t kTsCount = 3; // encode: start, after DCT pass, after entropy pass

struct VMX_VulkanContext {
	bool ownsDevice = false;
	VkInstance instance = VK_NULL_HANDLE;
	VkPhysicalDevice physDev = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	uint32_t queueFamily = 0;
	char deviceName[256] = {};
	VkDeviceSize nonCoherentAtomSize = 64;
	bool isIntegratedGpu = false;
	std::mutex queueMtx;

	VkCommandPool cmdPool = VK_NULL_HANDLE;
	VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;

	// Timestamp queries around the compute passes (none when the queue has no timestamps).
	VkQueryPool tsPool = VK_NULL_HANDLE;
	uint64_t tsMask = 0;      // valid timestamp bits
	double tsPeriodNs = 0.0;  // nanoseconds per timestamp tick

	VkDescriptorSetLayout encDsl = VK_NULL_HANDLE;
	VkPipelineLayout encPipeLayout = VK_NULL_HANDLE;
	VkPipeline encPipeline = VK_NULL_HANDLE;
	VkPipeline encNv12Pipeline = VK_NULL_HANDLE;
	VkPipeline encP216Pipeline = VK_NULL_HANDLE;

	VkDescriptorSetLayout decDsl = VK_NULL_HANDLE;
	VkPipelineLayout decPipeLayout = VK_NULL_HANDLE;
	VkPipeline decPipeline = VK_NULL_HANDLE;
	VkPipeline decP216Pipeline = VK_NULL_HANDLE;

	VkDescriptorSetLayout entDsl = VK_NULL_HANDLE;
	VkPipelineLayout entPipeLayout = VK_NULL_HANDLE;
	VkPipeline entPipeline = VK_NULL_HANDLE;

	VkDescriptorPool descPool = VK_NULL_HANDLE;
	VkDescriptorSet encDescSet = VK_NULL_HANDLE;
	VkDescriptorSet decDescSet = VK_NULL_HANDLE;
	VkDescriptorSet entDescSet = VK_NULL_HANDLE;

	// Cached buffers for current (width, height, hasAlpha)
	int prepW = 0, prepH = 0;
	bool prepAlpha = false;
	VMX_HYBRID_PLANE layout[4] = {};
	uint32_t hdrBase[4] = {};
	uint32_t acBase[4] = {};
	uint32_t totalHdrBlocks = 0;
	uint32_t totalAcWords = 0;
	uint32_t sliceCount = 0;

	// Encode buffers: HOST_VISIBLE | HOST_CACHED for fast CPU readback;
	// Atomic cursors MUST live in DEVICE_LOCAL VRAM (never PCIe host RAM!).
	GpuBuf encHdrBuf;
	GpuBuf encAcBuf;
	GpuBuf encCursorDevBuf;
	GpuBuf encCursorHostBuf;
	GpuBuf encUboBuf;

	// Decode buffers: HOST_VISIBLE | HOST_COHERENT for fast CPU sequential write + GPU direct read
	GpuBuf decHdrBuf;
	GpuBuf decAcBuf;
	GpuBuf decUboBuf;

	// GPU entropy (encode): the compact blocks stay in VRAM; the entropy pass codes the slice streams
	// in a VRAM work buffer (all zero between frames) and copies the used bytes to host memory.
	bool gpuEntropy = true;
	bool entReady = false;          // buffers below allocated for the prepared size
	uint32_t entDcSliceWords = 0;   // capacity of one slice's DC stream, in words
	uint32_t entAcSliceWords = 0;   // capacity of one slice's AC stream, in words
	GpuBuf encHdrDevBuf;
	GpuBuf encAcDevBuf;
	GpuBuf entWorkBuf;
	GpuBuf entOutBuf;
	GpuBuf entLensBuf;              // [2*s] DC bytes, [2*s+1] AC bytes, [2*slices] overflow flag
	GpuBuf entUboBuf;
};

static void FreeGpuEntropyBufs(VMX_VulkanContext* ctx)
{
	FreeBuf(ctx->device, ctx->encHdrDevBuf);
	FreeBuf(ctx->device, ctx->encAcDevBuf);
	FreeBuf(ctx->device, ctx->entWorkBuf);
	FreeBuf(ctx->device, ctx->entOutBuf);
	FreeBuf(ctx->device, ctx->entLensBuf);
	FreeBuf(ctx->device, ctx->entUboBuf);
	ctx->entReady = false;
}

// The entropy shader needs more than Vulkan guarantees: 256 invocations per workgroup (guaranteed: 128)
// and 5 storage buffers (guaranteed: 4). On failure entPipeline stays null and encode uses CPU entropy;
// the other pipelines are unaffected. Objects created before a failure are freed by VMX_VulkanDestroy.
static void CreateEntropyPipeline(VMX_VulkanContext* ctx)
{
	VkPhysicalDeviceProperties props{};
	vkGetPhysicalDeviceProperties(ctx->physDev, &props);
	ctx->nonCoherentAtomSize = props.limits.nonCoherentAtomSize ? props.limits.nonCoherentAtomSize : 64;
	ctx->isIntegratedGpu = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
	const VkPhysicalDeviceLimits& lim = props.limits;
	if (lim.maxComputeWorkGroupInvocations < 256 || lim.maxComputeWorkGroupSize[0] < 256 ||
	    lim.maxPerStageDescriptorStorageBuffers < 5)
		return;

	// 5 SSBO + 1 UBO
	VkDescriptorSetLayoutBinding bindings[6] = {};
	for (uint32_t i = 0; i < 6; i++)
	{
		bindings[i].binding = i;
		bindings[i].descriptorType = (i < 5) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		bindings[i].descriptorCount = 1;
		bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	VkDescriptorSetLayoutCreateInfo dslci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	dslci.bindingCount = 6;
	dslci.pBindings = bindings;
	if (vkCreateDescriptorSetLayout(ctx->device, &dslci, nullptr, &ctx->entDsl) != VK_SUCCESS) return;

	VkPipelineLayoutCreateInfo plci{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	plci.setLayoutCount = 1;
	plci.pSetLayouts = &ctx->entDsl;
	if (vkCreatePipelineLayout(ctx->device, &plci, nullptr, &ctx->entPipeLayout) != VK_SUCCESS) return;

	VkDescriptorSetAllocateInfo dsai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	dsai.descriptorPool = ctx->descPool;
	dsai.descriptorSetCount = 1;
	dsai.pSetLayouts = &ctx->entDsl;
	if (vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->entDescSet) != VK_SUCCESS) return;

	VkShaderModuleCreateInfo smci{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	smci.codeSize = sizeof(kVmxEntropyEncodeSpv);
	smci.pCode = kVmxEntropyEncodeSpv;
	VkShaderModule mod = VK_NULL_HANDLE;
	if (vkCreateShaderModule(ctx->device, &smci, nullptr, &mod) != VK_SUCCESS) return;

	VkComputePipelineCreateInfo cpci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	cpci.stage.module = mod;
	cpci.stage.pName = "main";
	cpci.layout = ctx->entPipeLayout;
	VkResult r = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &ctx->entPipeline);
	vkDestroyShaderModule(ctx->device, mod, nullptr);
	if (r != VK_SUCCESS) ctx->entPipeline = VK_NULL_HANDLE;
}

static void CreateTimestampPool(VMX_VulkanContext* ctx)
{
	uint32_t qfCount = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(ctx->physDev, &qfCount, nullptr);
	if (ctx->queueFamily >= qfCount) return;
	std::vector<VkQueueFamilyProperties> qf(qfCount);
	vkGetPhysicalDeviceQueueFamilyProperties(ctx->physDev, &qfCount, qf.data());
	const uint32_t bits = qf[ctx->queueFamily].timestampValidBits;
	VkPhysicalDeviceProperties props{};
	vkGetPhysicalDeviceProperties(ctx->physDev, &props);
	if (bits == 0 || props.limits.timestampPeriod <= 0.0f) return;

	VkQueryPoolCreateInfo qpci{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
	qpci.queryCount = kTsCount;
	if (vkCreateQueryPool(ctx->device, &qpci, nullptr, &ctx->tsPool) != VK_SUCCESS) { ctx->tsPool = VK_NULL_HANDLE; return; }
	ctx->tsMask = (bits >= 64) ? ~0ull : ((1ull << bits) - 1ull);
	ctx->tsPeriodNs = props.limits.timestampPeriod;
}

// Raw timestamps of the last submit (all zero if they cannot be read).
static void ReadTimestamps(VMX_VulkanContext* ctx, uint32_t count, uint64_t* out)
{
	if (vkGetQueryPoolResults(ctx->device, ctx->tsPool, 0, count, count * sizeof(uint64_t), out, sizeof(uint64_t),
	                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
	{
		for (uint32_t i = 0; i < count; i++) out[i] = 0;
	}
}

// Milliseconds from timestamp a to b, or -1 when they could not be read.
static double TsMs(const VMX_VulkanContext* ctx, uint64_t a, uint64_t b)
{
	if (a == 0 && b == 0) return -1.0;
	const uint64_t d = (b - a) & ctx->tsMask;
	return static_cast<double>(d) * ctx->tsPeriodNs * 1e-6;
}

static bool CreatePipelines(VMX_VulkanContext* ctx)
{
	VkCommandPoolCreateInfo cpci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	cpci.queueFamilyIndex = ctx->queueFamily;
	if (vkCreateCommandPool(ctx->device, &cpci, nullptr, &ctx->cmdPool) != VK_SUCCESS) return false;
	CreateTimestampPool(ctx);

	VkCommandBufferAllocateInfo cbai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
	cbai.commandPool = ctx->cmdPool;
	cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cbai.commandBufferCount = 1;
	if (vkAllocateCommandBuffers(ctx->device, &cbai, &ctx->cmdBuf) != VK_SUCCESS) return false;

	VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	if (vkCreateFence(ctx->device, &fci, nullptr, &ctx->fence) != VK_SUCCESS) return false;

	// Encode DSL: 4 SSBO + 1 UBO
	VkDescriptorSetLayoutBinding encBindings[5] = {};
	for (uint32_t i = 0; i < 4; i++)
	{
		encBindings[i].binding = i;
		encBindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		encBindings[i].descriptorCount = 1;
		encBindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	encBindings[4].binding = 4;
	encBindings[4].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	encBindings[4].descriptorCount = 1;
	encBindings[4].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

	VkDescriptorSetLayoutCreateInfo dslci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	dslci.bindingCount = 5;
	dslci.pBindings = encBindings;
	if (vkCreateDescriptorSetLayout(ctx->device, &dslci, nullptr, &ctx->encDsl) != VK_SUCCESS) return false;

	VkPipelineLayoutCreateInfo plci{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	plci.setLayoutCount = 1;
	plci.pSetLayouts = &ctx->encDsl;
	if (vkCreatePipelineLayout(ctx->device, &plci, nullptr, &ctx->encPipeLayout) != VK_SUCCESS) return false;

	VkShaderModuleCreateInfo smci{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	smci.codeSize = sizeof(kVmxEncodeBgraSpv);
	smci.pCode = kVmxEncodeBgraSpv;
	VkShaderModule encMod = VK_NULL_HANDLE;
	if (vkCreateShaderModule(ctx->device, &smci, nullptr, &encMod) != VK_SUCCESS) return false;

	VkComputePipelineCreateInfo cpci2{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	cpci2.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	cpci2.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	cpci2.stage.module = encMod;
	cpci2.stage.pName = "main";
	cpci2.layout = ctx->encPipeLayout;
	VkResult r = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci2, nullptr, &ctx->encPipeline);
	vkDestroyShaderModule(ctx->device, encMod, nullptr);
	if (r != VK_SUCCESS) return false;

	smci.codeSize = sizeof(kVmxEncodeNv12Spv);
	smci.pCode = kVmxEncodeNv12Spv;
	VkShaderModule encNv12Mod = VK_NULL_HANDLE;
	if (vkCreateShaderModule(ctx->device, &smci, nullptr, &encNv12Mod) != VK_SUCCESS) return false;

	cpci2.stage.module = encNv12Mod;
	cpci2.layout = ctx->encPipeLayout;
	r = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci2, nullptr, &ctx->encNv12Pipeline);
	vkDestroyShaderModule(ctx->device, encNv12Mod, nullptr);
	if (r != VK_SUCCESS) return false;

	smci.codeSize = sizeof(kVmxEncodeP216Spv);
	smci.pCode = kVmxEncodeP216Spv;
	VkShaderModule encP216Mod = VK_NULL_HANDLE;
	if (vkCreateShaderModule(ctx->device, &smci, nullptr, &encP216Mod) != VK_SUCCESS) return false;

	cpci2.stage.module = encP216Mod;
	cpci2.layout = ctx->encPipeLayout;
	r = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci2, nullptr, &ctx->encP216Pipeline);
	vkDestroyShaderModule(ctx->device, encP216Mod, nullptr);
	if (r != VK_SUCCESS) return false;

	// Decode DSL: 3 SSBO + 1 UBO
	VkDescriptorSetLayoutBinding decBindings[4] = {};
	for (uint32_t i = 0; i < 3; i++)
	{
		decBindings[i].binding = i;
		decBindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		decBindings[i].descriptorCount = 1;
		decBindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	decBindings[3].binding = 3;
	decBindings[3].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	decBindings[3].descriptorCount = 1;
	decBindings[3].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

	dslci.bindingCount = 4;
	dslci.pBindings = decBindings;
	if (vkCreateDescriptorSetLayout(ctx->device, &dslci, nullptr, &ctx->decDsl) != VK_SUCCESS) return false;

	plci.pSetLayouts = &ctx->decDsl;
	if (vkCreatePipelineLayout(ctx->device, &plci, nullptr, &ctx->decPipeLayout) != VK_SUCCESS) return false;

	smci.codeSize = sizeof(kVmxDecodeBgraSpv);
	smci.pCode = kVmxDecodeBgraSpv;
	VkShaderModule decMod = VK_NULL_HANDLE;
	if (vkCreateShaderModule(ctx->device, &smci, nullptr, &decMod) != VK_SUCCESS) return false;

	cpci2.stage.module = decMod;
	cpci2.layout = ctx->decPipeLayout;
	r = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci2, nullptr, &ctx->decPipeline);
	vkDestroyShaderModule(ctx->device, decMod, nullptr);
	if (r != VK_SUCCESS) return false;

	smci.codeSize = sizeof(kVmxDecodeP216Spv);
	smci.pCode = kVmxDecodeP216Spv;
	VkShaderModule decP216Mod = VK_NULL_HANDLE;
	if (vkCreateShaderModule(ctx->device, &smci, nullptr, &decP216Mod) != VK_SUCCESS) return false;

	cpci2.stage.module = decP216Mod;
	cpci2.layout = ctx->decPipeLayout;
	r = vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci2, nullptr, &ctx->decP216Pipeline);
	vkDestroyShaderModule(ctx->device, decP216Mod, nullptr);
	if (r != VK_SUCCESS) return false;

	// Descriptor pool + sets
	VkDescriptorPoolSize poolSizes[2] = {
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16 },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4 },
	};
	VkDescriptorPoolCreateInfo dpci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	dpci.maxSets = 4;
	dpci.poolSizeCount = 2;
	dpci.pPoolSizes = poolSizes;
	if (vkCreateDescriptorPool(ctx->device, &dpci, nullptr, &ctx->descPool) != VK_SUCCESS) return false;

	VkDescriptorSetAllocateInfo dsai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	dsai.descriptorPool = ctx->descPool;
	dsai.descriptorSetCount = 1;
	dsai.pSetLayouts = &ctx->encDsl;
	if (vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->encDescSet) != VK_SUCCESS) return false;
	dsai.pSetLayouts = &ctx->decDsl;
	if (vkAllocateDescriptorSets(ctx->device, &dsai, &ctx->decDescSet) != VK_SUCCESS) return false;

	CreateEntropyPipeline(ctx);
	return true;
}

VMX_VulkanContext* VMX_VulkanCreateExternal(VkPhysicalDevice physDev, VkDevice device,
                                            VkQueue computeQueue, uint32_t queueFamilyIndex)
{
	auto* ctx = new VMX_VulkanContext();
	ctx->ownsDevice = false;
	ctx->physDev = physDev;
	ctx->device = device;
	ctx->queue = computeQueue;
	ctx->queueFamily = queueFamilyIndex;
	VkPhysicalDeviceProperties props{};
	vkGetPhysicalDeviceProperties(physDev, &props);
	// The embedded SPIR-V targets Vulkan 1.1; a 1.0-only device must fall back to the CPU path.
	if (props.apiVersion < VK_API_VERSION_1_1)
	{
		delete ctx;
		return nullptr;
	}
	strncpy(ctx->deviceName, props.deviceName, sizeof(ctx->deviceName) - 1);
	if (!CreatePipelines(ctx))
	{
		VMX_VulkanDestroy(ctx);
		return nullptr;
	}
	return ctx;
}

VMX_VulkanContext* VMX_VulkanCreateStandalone(int deviceIndex)
{
	auto* ctx = new VMX_VulkanContext();
	ctx->ownsDevice = true;

	VkApplicationInfo ai{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
	ai.pApplicationName = "libvmx_vulkan";
	ai.apiVersion = VK_API_VERSION_1_1;

	VkInstanceCreateInfo ici{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
	ici.pApplicationInfo = &ai;
	if (vkCreateInstance(&ici, nullptr, &ctx->instance) != VK_SUCCESS)
	{
		delete ctx;
		return nullptr;
	}

	uint32_t devCount = 0;
	vkEnumeratePhysicalDevices(ctx->instance, &devCount, nullptr);
	if (devCount == 0) { VMX_VulkanDestroy(ctx); return nullptr; }
	std::vector<VkPhysicalDevice> devs(devCount);
	vkEnumeratePhysicalDevices(ctx->instance, &devCount, devs.data());

	// The embedded SPIR-V targets Vulkan 1.1, so devices that only report 1.0 are skipped.
	auto supports11 = [](VkPhysicalDevice d) {
		VkPhysicalDeviceProperties p{};
		vkGetPhysicalDeviceProperties(d, &p);
		return p.apiVersion >= VK_API_VERSION_1_1;
	};
	VkPhysicalDevice picked = VK_NULL_HANDLE;
	if (deviceIndex >= 0 && (uint32_t)deviceIndex < devCount)
	{
		if (supports11(devs[deviceIndex])) picked = devs[deviceIndex];
	}
	else
	{
		for (auto d : devs)
		{
			if (!supports11(d)) continue;
			VkPhysicalDeviceProperties p{};
			vkGetPhysicalDeviceProperties(d, &p);
			if (picked == VK_NULL_HANDLE) picked = d;
			if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) { picked = d; break; }
		}
	}
	if (picked == VK_NULL_HANDLE) { VMX_VulkanDestroy(ctx); return nullptr; }
	ctx->physDev = picked;
	VkPhysicalDeviceProperties props{};
	vkGetPhysicalDeviceProperties(picked, &props);
	strncpy(ctx->deviceName, props.deviceName, sizeof(ctx->deviceName) - 1);

	uint32_t qfCount = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(picked, &qfCount, nullptr);
	std::vector<VkQueueFamilyProperties> qfs(qfCount);
	vkGetPhysicalDeviceQueueFamilyProperties(picked, &qfCount, qfs.data());
	uint32_t qfIdx = UINT32_MAX;
	for (uint32_t i = 0; i < qfCount; i++)
	{
		if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfIdx = i; break; }
	}
	if (qfIdx == UINT32_MAX) { VMX_VulkanDestroy(ctx); return nullptr; }
	ctx->queueFamily = qfIdx;

	float prio = 1.0f;
	VkDeviceQueueCreateInfo qci{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
	qci.queueFamilyIndex = qfIdx;
	qci.queueCount = 1;
	qci.pQueuePriorities = &prio;

	VkDeviceCreateInfo dci{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
	dci.queueCreateInfoCount = 1;
	dci.pQueueCreateInfos = &qci;
	if (vkCreateDevice(picked, &dci, nullptr, &ctx->device) != VK_SUCCESS)
	{
		VMX_VulkanDestroy(ctx);
		return nullptr;
	}
	vkGetDeviceQueue(ctx->device, qfIdx, 0, &ctx->queue);

	if (!CreatePipelines(ctx))
	{
		VMX_VulkanDestroy(ctx);
		return nullptr;
	}
	return ctx;
}

void VMX_VulkanDestroy(VMX_VulkanContext* ctx)
{
	if (!ctx) return;
	if (ctx->device)
	{
		vkDeviceWaitIdle(ctx->device);
		FreeBuf(ctx->device, ctx->encHdrBuf);
		FreeBuf(ctx->device, ctx->encAcBuf);
		FreeBuf(ctx->device, ctx->encCursorDevBuf);
		FreeBuf(ctx->device, ctx->encCursorHostBuf);
		FreeBuf(ctx->device, ctx->encUboBuf);
		FreeBuf(ctx->device, ctx->decHdrBuf);
		FreeBuf(ctx->device, ctx->decAcBuf);
		FreeBuf(ctx->device, ctx->decUboBuf);
		FreeGpuEntropyBufs(ctx);
		if (ctx->descPool) vkDestroyDescriptorPool(ctx->device, ctx->descPool, nullptr);
		if (ctx->entPipeline) vkDestroyPipeline(ctx->device, ctx->entPipeline, nullptr);
		if (ctx->entPipeLayout) vkDestroyPipelineLayout(ctx->device, ctx->entPipeLayout, nullptr);
		if (ctx->entDsl) vkDestroyDescriptorSetLayout(ctx->device, ctx->entDsl, nullptr);
		if (ctx->encPipeline) vkDestroyPipeline(ctx->device, ctx->encPipeline, nullptr);
		if (ctx->encNv12Pipeline) vkDestroyPipeline(ctx->device, ctx->encNv12Pipeline, nullptr);
		if (ctx->encP216Pipeline) vkDestroyPipeline(ctx->device, ctx->encP216Pipeline, nullptr);
		if (ctx->encPipeLayout) vkDestroyPipelineLayout(ctx->device, ctx->encPipeLayout, nullptr);
		if (ctx->encDsl) vkDestroyDescriptorSetLayout(ctx->device, ctx->encDsl, nullptr);
		if (ctx->decPipeline) vkDestroyPipeline(ctx->device, ctx->decPipeline, nullptr);
		if (ctx->decP216Pipeline) vkDestroyPipeline(ctx->device, ctx->decP216Pipeline, nullptr);
		if (ctx->decPipeLayout) vkDestroyPipelineLayout(ctx->device, ctx->decPipeLayout, nullptr);
		if (ctx->decDsl) vkDestroyDescriptorSetLayout(ctx->device, ctx->decDsl, nullptr);
		if (ctx->fence) vkDestroyFence(ctx->device, ctx->fence, nullptr);
		if (ctx->tsPool) vkDestroyQueryPool(ctx->device, ctx->tsPool, nullptr);
		if (ctx->cmdPool) vkDestroyCommandPool(ctx->device, ctx->cmdPool, nullptr);
		if (ctx->ownsDevice) vkDestroyDevice(ctx->device, nullptr);
	}
	if (ctx->ownsDevice && ctx->instance) vkDestroyInstance(ctx->instance, nullptr);
	delete ctx;
}

const char* VMX_VulkanDeviceName(const VMX_VulkanContext* ctx) { return ctx ? ctx->deviceName : ""; }
VkDevice VMX_VulkanGetDevice(const VMX_VulkanContext* ctx) { return ctx ? ctx->device : VK_NULL_HANDLE; }
VkPhysicalDevice VMX_VulkanGetPhysicalDevice(const VMX_VulkanContext* ctx) { return ctx ? ctx->physDev : VK_NULL_HANDLE; }
VkQueue VMX_VulkanGetQueue(const VMX_VulkanContext* ctx) { return ctx ? ctx->queue : VK_NULL_HANDLE; }
uint32_t VMX_VulkanGetQueueFamily(const VMX_VulkanContext* ctx) { return ctx ? ctx->queueFamily : 0; }

void VMX_VulkanSetGpuEntropy(VMX_VulkanContext* ctx, bool enable) { if (ctx) ctx->gpuEntropy = enable; }
bool VMX_VulkanGetGpuEntropy(const VMX_VulkanContext* ctx) { return ctx && ctx->gpuEntropy && ctx->entPipeline != VK_NULL_HANDLE; }

VMX_ERR VMX_VulkanPrepare(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx, bool hasAlpha)
{
	if (!ctx || !vmx) return VMX_ERR_INVALID_PARAMETERS;
	VMX_HYBRID_QUANT_PARAMS qp{};
	if (VMX_GetHybridQuantParams(vmx, &qp) != VMX_ERR_OK) return VMX_ERR_INVALID_INSTANCE;
	// The shaders pad partial 16x8 macroblocks differently from the CPU encoder, so frames whose
	// width is not a multiple of 16 are not bit-exact (e.g. 1366x768). Refuse them so callers
	// fall back to the CPU path instead of producing a mismatching stream.
	if (qp.width <= 0 || qp.height <= 0 || (qp.width % 16) != 0) return VMX_ERR_INVALID_PARAMETERS;

	if (ctx->prepW == qp.width && ctx->prepH == qp.height && ctx->prepAlpha == hasAlpha)
		return VMX_ERR_OK;

	vkDeviceWaitIdle(ctx->device);
	FreeGpuEntropyBufs(ctx);
	FreeBuf(ctx->device, ctx->encHdrBuf);
	FreeBuf(ctx->device, ctx->encAcBuf);
	FreeBuf(ctx->device, ctx->encCursorDevBuf);
	FreeBuf(ctx->device, ctx->encCursorHostBuf);
	FreeBuf(ctx->device, ctx->encUboBuf);
	FreeBuf(ctx->device, ctx->decHdrBuf);
	FreeBuf(ctx->device, ctx->decAcBuf);
	FreeBuf(ctx->device, ctx->decUboBuf);

	int planes = hasAlpha ? 4 : 3;
	if (VMX_GetHybridLayout(vmx, planes, ctx->layout) != VMX_ERR_OK) return VMX_ERR_INVALID_PARAMETERS;

	uint32_t hb = 0, ab = 0;
	for (int p = 0; p < 4; p++)
	{
		if (p < planes)
		{
			ctx->hdrBase[p] = hb;
			ctx->acBase[p] = ab;
			hb += ctx->layout[p].totalBlocks;
			ab += ctx->layout[p].totalAcWords;
		}
		else
		{
			ctx->hdrBase[p] = 0;
			ctx->acBase[p] = 0;
			ctx->layout[p] = {};
		}
	}
	ctx->totalHdrBlocks = hb;
	ctx->totalAcWords = ab;
	ctx->sliceCount = static_cast<uint32_t>(qp.sliceCount);

	const VkDeviceSize hdrBytes = static_cast<VkDeviceSize>(hb) * sizeof(VMX_HYBRID_BLOCK_HDR);
	const VkDeviceSize acBytes = static_cast<VkDeviceSize>(ab) * sizeof(uint32_t);
	const VkDeviceSize curBytes = static_cast<VkDeviceSize>(4u * ctx->sliceCount + 1u) * sizeof(uint32_t);

	// Encode output buffers: HOST_VISIBLE | HOST_COHERENT, prefer HOST_CACHED for fast CPU readback!
	if (!AllocBuf(ctx->physDev, ctx->device, hdrBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, ctx->encHdrBuf)) return VMX_ERR_UNKNOWN;
	if (!AllocBuf(ctx->physDev, ctx->device, acBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, ctx->encAcBuf)) return VMX_ERR_UNKNOWN;
	if (!AllocBuf(ctx->physDev, ctx->device, curBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, ctx->encCursorDevBuf)) return VMX_ERR_UNKNOWN;
	if (!AllocBuf(ctx->physDev, ctx->device, curBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, ctx->encCursorHostBuf)) return VMX_ERR_UNKNOWN;
	if (!AllocBuf(ctx->physDev, ctx->device, sizeof(EncodeParamsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	              0, true, ctx->encUboBuf)) return VMX_ERR_UNKNOWN;

	// Decode input buffers: HOST_VISIBLE | HOST_COHERENT (write-combined host RAM for fast CPU write + PCIe read)
	if (!AllocBuf(ctx->physDev, ctx->device, hdrBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	              0, true, ctx->decHdrBuf)) return VMX_ERR_UNKNOWN;
	if (!AllocBuf(ctx->physDev, ctx->device, acBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	              0, true, ctx->decAcBuf)) return VMX_ERR_UNKNOWN;
	if (!AllocBuf(ctx->physDev, ctx->device, sizeof(DecodeParamsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
	              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
	              0, true, ctx->decUboBuf)) return VMX_ERR_UNKNOWN;

	ctx->prepW = qp.width;
	ctx->prepH = qp.height;
	ctx->prepAlpha = hasAlpha;
	return VMX_ERR_OK;
}

// Allocates the GPU entropy buffers for the prepared size (once per VMX_VulkanPrepare) and writes the
// entropy pass's parameters. Returns false when they cannot be allocated: the encode then uses the CPU.
static bool EnsureGpuEntropy(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx)
{
	if (ctx->entReady) return true;
	if (!ctx->entPipeline || !vmx->Slices || vmx->SliceCount <= 0) return false;

	const uint32_t slices = ctx->sliceCount;
	// The instance's slice stream capacities (VMX_Create): the CPU path can never write more.
	uint32_t dcCap = 0, acCap = 0;
	if (VMX_GetSliceStreamCapacity(vmx, &dcCap, &acCap) != VMX_ERR_OK) return false;
	ctx->entDcSliceWords = dcCap / 4u;
	ctx->entAcSliceWords = acCap / 4u;
	const VkDeviceSize streamBytes = static_cast<VkDeviceSize>(slices) * (ctx->entDcSliceWords + ctx->entAcSliceWords) * 4u;
	const VkDeviceSize hdrBytes = static_cast<VkDeviceSize>(ctx->totalHdrBlocks) * sizeof(VMX_HYBRID_BLOCK_HDR);
	const VkDeviceSize acBytes = static_cast<VkDeviceSize>(ctx->totalAcWords) * sizeof(uint32_t);
	const VkMemoryPropertyFlags hostVis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	bool ok =
		AllocBuf(ctx->physDev, ctx->device, hdrBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, ctx->encHdrDevBuf) &&
		AllocBuf(ctx->physDev, ctx->device, acBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, ctx->encAcDevBuf) &&
		AllocBuf(ctx->physDev, ctx->device, streamBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, ctx->entWorkBuf) &&
		AllocBuf(ctx->physDev, ctx->device, streamBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		         hostVis, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, ctx->entOutBuf) &&
		AllocBuf(ctx->physDev, ctx->device, static_cast<VkDeviceSize>(2u * slices + 1u) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		         hostVis, 0, true, ctx->entLensBuf) &&
		AllocBuf(ctx->physDev, ctx->device, sizeof(EntropyParamsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		         hostVis, 0, true, ctx->entUboBuf);
	if (ok)
	{
		// The work buffer starts all zero; the entropy pass clears what it used, so this is done once.
		vkResetFences(ctx->device, 1, &ctx->fence);
		vkResetCommandBuffer(ctx->cmdBuf, 0);
		VkCommandBufferBeginInfo cbbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
		cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		vkBeginCommandBuffer(ctx->cmdBuf, &cbbi);
		vkCmdFillBuffer(ctx->cmdBuf, ctx->entWorkBuf.buf, 0, VK_WHOLE_SIZE, 0);
		vkEndCommandBuffer(ctx->cmdBuf);
		VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
		si.commandBufferCount = 1;
		si.pCommandBuffers = &ctx->cmdBuf;
		{
			std::lock_guard<std::mutex> lk(ctx->queueMtx);
			ok = vkQueueSubmit(ctx->queue, 1, &si, ctx->fence) == VK_SUCCESS;
		}
		if (ok) ok = vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
	}
	if (!ok)
	{
		FreeGpuEntropyBufs(ctx);
		return false;
	}

	EntropyParamsUBO eu{};
	eu.SliceCount = slices;
	eu.PlaneCount = ctx->prepAlpha ? 4u : 3u;
	eu.DcSliceWords = ctx->entDcSliceWords;
	eu.AcSliceWords = ctx->entAcSliceWords;
	eu.DcBase = 0;
	eu.AcBase = slices * ctx->entDcSliceWords;
	for (int p = 0; p < 4; p++)
	{
		eu.PlaneBlockCols[p] = ctx->layout[p].blockCols;
		eu.PlaneHdrBase[p] = ctx->hdrBase[p];
		eu.PlaneAcBase[p] = ctx->acBase[p];
	}
	memcpy(ctx->entUboBuf.mapped, &eu, sizeof(eu));
	FlushBuf(ctx->device, ctx->entUboBuf);

	VkDescriptorBufferInfo bi[6] = {
		{ ctx->encHdrDevBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->encAcDevBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->entWorkBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->entOutBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->entLensBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->entUboBuf.buf, 0, sizeof(EntropyParamsUBO) },
	};
	VkWriteDescriptorSet wd[6] = {};
	for (int i = 0; i < 6; i++)
	{
		wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		wd[i].dstSet = ctx->entDescSet;
		wd[i].dstBinding = i;
		wd[i].descriptorCount = 1;
		wd[i].descriptorType = (i < 5) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		wd[i].pBufferInfo = &bi[i];
	}
	vkUpdateDescriptorSets(ctx->device, 6, wd, 0, nullptr);
	ctx->entReady = true;
	return true;
}

static const int kEncodeOverflow = -1;

// One encode submission: the compact pass (pipe, UBO already in encUboBuf), then either the GPU
// entropy pass and the frame written from its slice streams, or the CPU entropy path.
// Returns the encoded bytes, 0 on error, or kEncodeOverflow when a GPU-coded stream did not fit.
static int EncodeOnce(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx, VkPipeline pipe, VkBuffer src,
                      uint32_t groupsY, int planes, bool gpuEntropy, BYTE* dstBitstream, int maxBitstreamLen,
                      bool* outNonOpaque, VMX_VulkanTiming* outTiming, double t0)
{
	VkDescriptorBufferInfo bi[5] = {
		{ src, 0, VK_WHOLE_SIZE },
		{ gpuEntropy ? ctx->encHdrDevBuf.buf : ctx->encHdrBuf.buf, 0, VK_WHOLE_SIZE },
		{ gpuEntropy ? ctx->encAcDevBuf.buf : ctx->encAcBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->encCursorDevBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->encUboBuf.buf, 0, sizeof(EncodeParamsUBO) },
	};
	VkWriteDescriptorSet wd[5] = {};
	for (int i = 0; i < 5; i++)
	{
		wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		wd[i].dstSet = ctx->encDescSet;
		wd[i].dstBinding = i;
		wd[i].descriptorCount = 1;
		wd[i].descriptorType = (i < 4) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		wd[i].pBufferInfo = &bi[i];
	}
	vkUpdateDescriptorSets(ctx->device, 5, wd, 0, nullptr);

	uint32_t* lens = gpuEntropy ? static_cast<uint32_t*>(ctx->entLensBuf.mapped) : nullptr;
	if (lens)
	{
		lens[2u * ctx->sliceCount] = 0u;
		FlushBuf(ctx->device, ctx->entLensBuf);
	}

	vkResetFences(ctx->device, 1, &ctx->fence);
	vkResetCommandBuffer(ctx->cmdBuf, 0);
	VkCommandBufferBeginInfo cbbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(ctx->cmdBuf, &cbbi);

	// Zero device-local atomic cursors + nonOpaqueFlag on GPU
	vkCmdFillBuffer(ctx->cmdBuf, ctx->encCursorDevBuf.buf, 0, ctx->encCursorDevBuf.size, 0);
	VkMemoryBarrier mbFill{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mbFill.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	mbFill.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
	vkCmdPipelineBarrier(ctx->cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	                     0, 1, &mbFill, 0, nullptr, 0, nullptr);

	const bool ts = ctx->tsPool != VK_NULL_HANDLE;
	if (ts)
	{
		vkCmdResetQueryPool(ctx->cmdBuf, ctx->tsPool, 0, kTsCount);
		vkCmdWriteTimestamp(ctx->cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, ctx->tsPool, 0);
	}
	vkCmdBindPipeline(ctx->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
	vkCmdBindDescriptorSets(ctx->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->encPipeLayout, 0, 1, &ctx->encDescSet, 0, nullptr);
	vkCmdDispatch(ctx->cmdBuf, ctx->layout[1].blockCols, groupsY, 1);
	if (ts) vkCmdWriteTimestamp(ctx->cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx->tsPool, 1);

	if (gpuEntropy)
	{
		// One workgroup per slice codes the slice's streams from the compact blocks in VRAM.
		VkMemoryBarrier mbEnt{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
		mbEnt.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
		mbEnt.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
		vkCmdPipelineBarrier(ctx->cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		                     0, 1, &mbEnt, 0, nullptr, 0, nullptr);
		vkCmdBindPipeline(ctx->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->entPipeline);
		vkCmdBindDescriptorSets(ctx->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->entPipeLayout, 0, 1, &ctx->entDescSet, 0, nullptr);
		vkCmdDispatch(ctx->cmdBuf, ctx->sliceCount, 1, 1);
		if (ts) vkCmdWriteTimestamp(ctx->cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx->tsPool, 2);
	}

	// Copy tiny cursor buffer back to host + make shader writes host-visible
	VkMemoryBarrier mbPost{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mbPost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
	mbPost.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
	vkCmdPipelineBarrier(ctx->cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
	                     0, 1, &mbPost, 0, nullptr, 0, nullptr);
	VkBufferCopy curCopy{ 0, 0, ctx->encCursorDevBuf.size };
	vkCmdCopyBuffer(ctx->cmdBuf, ctx->encCursorDevBuf.buf, ctx->encCursorHostBuf.buf, 1, &curCopy);
	VkMemoryBarrier mbHost{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mbHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	mbHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
	vkCmdPipelineBarrier(ctx->cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
	                     0, 1, &mbHost, 0, nullptr, 0, nullptr);
	vkEndCommandBuffer(ctx->cmdBuf);

	VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
	si.commandBufferCount = 1;
	si.pCommandBuffers = &ctx->cmdBuf;
	{
		std::lock_guard<std::mutex> lk(ctx->queueMtx);
		if (vkQueueSubmit(ctx->queue, 1, &si, ctx->fence) != VK_SUCCESS) return 0;
	}
	if (vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;

	const double t1 = NowMs();

	InvalidateBuf(ctx->device, ctx->encCursorHostBuf);
	const uint32_t* cursors = static_cast<const uint32_t*>(ctx->encCursorHostBuf.mapped);
	if (outNonOpaque) *outNonOpaque = (cursors[4u * ctx->sliceCount] != 0u);

	int encodedBytes = 0;
	size_t readBytes = 0;
	if (gpuEntropy)
	{
		InvalidateBuf(ctx->device, ctx->entLensBuf);
		if (lens[2u * ctx->sliceCount] != 0u) return kEncodeOverflow;
		const BYTE* out = static_cast<const BYTE*>(ctx->entOutBuf.mapped);
		const size_t dcStride = static_cast<size_t>(ctx->entDcSliceWords) * 4u;
		const size_t acStride = static_cast<size_t>(ctx->entAcSliceWords) * 4u;
		InvalidateSliceStreams(ctx->device, ctx->nonCoherentAtomSize, ctx->entOutBuf,
		                       ctx->sliceCount, dcStride, acStride, lens);
		for (uint32_t i = 0; i < 2u * ctx->sliceCount; i++) readBytes += lens[i];
		encodedBytes = VMX_SaveFromSliceStreams(vmx, planes, 0, out, dcStride,
		                                        out + static_cast<size_t>(ctx->sliceCount) * dcStride, acStride,
		                                        lens, dstBitstream, maxBitstreamLen);
	}
	else
	{
		InvalidateBuf(ctx->device, ctx->encHdrBuf);
		InvalidateBuf(ctx->device, ctx->encAcBuf);
		VMX_HYBRID_PLANE hp[4] = {};
		auto* baseHdr = static_cast<VMX_HYBRID_BLOCK_HDR*>(ctx->encHdrBuf.mapped);
		auto* baseAc = static_cast<uint32_t*>(ctx->encAcBuf.mapped);
		size_t usedAcWords = 0;
		for (int p = 0; p < planes; p++)
		{
			hp[p] = ctx->layout[p];
			hp[p].blocks = baseHdr + ctx->hdrBase[p];
			hp[p].acWords = baseAc + ctx->acBase[p];
			for (uint32_t s = 0; s < ctx->sliceCount; s++)
				usedAcWords += cursors[p * ctx->sliceCount + s];
		}
		if (VMX_EncodeFromCompactBlocks(vmx, hp, planes, 0) != VMX_ERR_OK) return 0;
		encodedBytes = VMX_SaveTo(vmx, dstBitstream, maxBitstreamLen);
		readBytes = static_cast<size_t>(ctx->totalHdrBlocks) * sizeof(VMX_HYBRID_BLOCK_HDR) + usedAcWords * sizeof(uint32_t);
	}

	const double t2 = NowMs();
	if (outTiming)
	{
		uint64_t tsv[kTsCount] = {};
		if (ts) ReadTimestamps(ctx, gpuEntropy ? 3u : 2u, tsv);
		outTiming->gpuSubmitWaitMs = t1 - t0;
		outTiming->cpuEntropyMs = t2 - t1;
		outTiming->totalMs = t2 - t0;
		outTiming->compactReadOrWriteBytes = readBytes;
		outTiming->gpuEntropy = gpuEntropy;
		outTiming->gpuShaderMs = ts ? TsMs(ctx, tsv[0], tsv[1]) : -1.0;
		outTiming->gpuEntropyShaderMs = (ts && gpuEntropy) ? TsMs(ctx, tsv[1], tsv[2]) : -1.0;
	}
	return encodedBytes;
}

// The compact pass with the GPU entropy pass when it is on, falling back to the CPU entropy path when
// the GPU buffers are unavailable or a GPU-coded stream did not fit the instance's slice capacity.
static int RunEncode(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx, VkPipeline pipe, VkBuffer src, uint32_t groupsY,
                     int planes, BYTE* dstBitstream, int maxBitstreamLen, bool* outNonOpaque,
                     VMX_VulkanTiming* outTiming, double t0)
{
	if (ctx->gpuEntropy && EnsureGpuEntropy(ctx, vmx))
	{
		const int r = EncodeOnce(ctx, vmx, pipe, src, groupsY, planes, true, dstBitstream, maxBitstreamLen,
		                         outNonOpaque, outTiming, t0);
		if (r != kEncodeOverflow) return r;
	}
	return EncodeOnce(ctx, vmx, pipe, src, groupsY, planes, false, dstBitstream, maxBitstreamLen,
	                  outNonOpaque, outTiming, t0);
}

int VMX_VulkanEncodeFromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                     VkBuffer srcBgraDeviceBuf, uint32_t stridePixels,
                                     bool hasAlpha, BYTE* dstBitstream, int maxBitstreamLen,
                                     bool* outNonOpaque, VMX_VulkanTiming* outTiming)
{
	if (!ctx || !vmx || !srcBgraDeviceBuf || !dstBitstream || maxBitstreamLen <= 0) return 0;
	if (VMX_VulkanPrepare(ctx, vmx, hasAlpha) != VMX_ERR_OK) return 0;

	const double t0 = NowMs();

	VMX_HYBRID_QUANT_PARAMS qp{};
	VMX_GetHybridQuantParams(vmx, &qp);

	EncodeParamsUBO ubo{};
	ubo.Width = static_cast<uint32_t>(qp.width);
	ubo.Height = static_cast<uint32_t>(qp.height);
	ubo.AlignedHeight = static_cast<uint32_t>(qp.alignedHeight);
	ubo.StridePixels = stridePixels;
	ubo.SliceCount = static_cast<uint32_t>(qp.sliceCount);
	ubo.ColorSpace = static_cast<uint32_t>(qp.colorSpace);
	ubo.DcShift = static_cast<uint32_t>(qp.dcShift);
	ubo.HasAlpha = hasAlpha ? 1u : 0u;
	for (int p = 0; p < 4; p++)
	{
		ubo.PlaneBlockCols[p] = ctx->layout[p].blockCols;
		ubo.PlaneHdrBase[p] = ctx->hdrBase[p];
		ubo.PlaneAcBase[p] = ctx->acBase[p];
		ubo.PlaneSliceAcStride[p] = ctx->layout[p].sliceAcWordStride;
	}
	memcpy(ubo.Corr, qp.corr, sizeof(ubo.Corr));
	memcpy(ubo.Recip, qp.recip, sizeof(ubo.Recip));
	memcpy(ubo.Scale, qp.scale, sizeof(ubo.Scale));
	memcpy(ctx->encUboBuf.mapped, &ubo, sizeof(ubo));
	FlushBuf(ctx->device, ctx->encUboBuf);

	return RunEncode(ctx, vmx, ctx->encPipeline, srcBgraDeviceBuf, static_cast<uint32_t>(qp.alignedHeight >> 3),
	                 hasAlpha ? 4 : 3, dstBitstream, maxBitstreamLen, outNonOpaque, outTiming, t0);
}

static int EncodeSemiPlanar420(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                               VkBuffer srcNv12DeviceBuf, uint32_t strideYBytes,
                               uint32_t strideUVBytes, uint32_t uvOffsetBytes, bool swapUV,
                               BYTE* dstBitstream, int maxBitstreamLen,
                               VMX_VulkanTiming* outTiming)
{
	if (!ctx || !vmx || !srcNv12DeviceBuf || !dstBitstream || maxBitstreamLen <= 0) return 0;
	if (VMX_VulkanPrepare(ctx, vmx, false) != VMX_ERR_OK) return 0;

	VMX_HYBRID_QUANT_PARAMS qp{};
	VMX_GetHybridQuantParams(vmx, &qp);
	if ((qp.height & 1) != 0) return 0;
	if (strideYBytes < static_cast<uint32_t>(qp.width) || strideUVBytes < static_cast<uint32_t>(qp.width)) return 0;

	const double t0 = NowMs();

	EncodeParamsUBO ubo{};
	ubo.Width = static_cast<uint32_t>(qp.width);
	ubo.Height = static_cast<uint32_t>(qp.height);
	ubo.AlignedHeight = static_cast<uint32_t>(qp.alignedHeight);
	ubo.StridePixels = strideYBytes;       // StrideYBytes in vmx_encode_nv12.comp
	ubo.SliceCount = static_cast<uint32_t>(qp.sliceCount);
	ubo.ColorSpace = strideUVBytes;        // StrideUVBytes in vmx_encode_nv12.comp
	ubo.DcShift = static_cast<uint32_t>(qp.dcShift);
	ubo.HasAlpha = uvOffsetBytes;          // UvOffsetBytes in vmx_encode_nv12.comp
	for (int p = 0; p < 3; p++)
	{
		ubo.PlaneBlockCols[p] = ctx->layout[p].blockCols;
		ubo.PlaneHdrBase[p] = ctx->hdrBase[p];
		ubo.PlaneAcBase[p] = ctx->acBase[p];
		ubo.PlaneSliceAcStride[p] = ctx->layout[p].sliceAcWordStride;
	}
	ubo.PlaneBlockCols[3] = swapUV ? 1u : 0u; // SwapUV in vmx_encode_nv12.comp (NV21)
	memcpy(ubo.Corr, qp.corr, sizeof(ubo.Corr));
	memcpy(ubo.Recip, qp.recip, sizeof(ubo.Recip));
	memcpy(ubo.Scale, qp.scale, sizeof(ubo.Scale));
	memcpy(ctx->encUboBuf.mapped, &ubo, sizeof(ubo));
	FlushBuf(ctx->device, ctx->encUboBuf);

	return RunEncode(ctx, vmx, ctx->encNv12Pipeline, srcNv12DeviceBuf, static_cast<uint32_t>(qp.alignedHeight >> 3),
	                 3, dstBitstream, maxBitstreamLen, nullptr, outTiming, t0);
}

int VMX_VulkanEncodeNV12FromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                         VkBuffer srcNv12DeviceBuf, uint32_t strideYBytes,
                                         uint32_t strideUVBytes, uint32_t uvOffsetBytes,
                                         BYTE* dstBitstream, int maxBitstreamLen,
                                         VMX_VulkanTiming* outTiming)
{
	return EncodeSemiPlanar420(ctx, vmx, srcNv12DeviceBuf, strideYBytes, strideUVBytes, uvOffsetBytes, false,
	                           dstBitstream, maxBitstreamLen, outTiming);
}

int VMX_VulkanEncodeNV21FromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                         VkBuffer srcNv21DeviceBuf, uint32_t strideYBytes,
                                         uint32_t strideVUBytes, uint32_t vuOffsetBytes,
                                         BYTE* dstBitstream, int maxBitstreamLen,
                                         VMX_VulkanTiming* outTiming)
{
	return EncodeSemiPlanar420(ctx, vmx, srcNv21DeviceBuf, strideYBytes, strideVUBytes, vuOffsetBytes, true,
	                           dstBitstream, maxBitstreamLen, outTiming);
}

static int EncodeP216Common(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                            VkBuffer srcDeviceBuf, uint32_t strideBytes, bool hasAlpha,
                            BYTE* dstBitstream, int maxBitstreamLen,
                            bool* outNonOpaque, VMX_VulkanTiming* outTiming)
{
	if (!ctx || !vmx || !srcDeviceBuf || !dstBitstream || maxBitstreamLen <= 0) return 0;
	if (VMX_VulkanPrepare(ctx, vmx, hasAlpha) != VMX_ERR_OK) return 0;

	VMX_HYBRID_QUANT_PARAMS qp{};
	VMX_GetHybridQuantParams(vmx, &qp);
	if (strideBytes < static_cast<uint32_t>(qp.width) * 2u) return 0;

	const double t0 = NowMs();

	EncodeParamsUBO ubo{};
	ubo.Width = static_cast<uint32_t>(qp.width);
	ubo.Height = static_cast<uint32_t>(qp.height);
	ubo.AlignedHeight = static_cast<uint32_t>(qp.alignedHeight);
	ubo.StridePixels = strideBytes; // StrideBytes in vmx_encode_p216.comp
	ubo.SliceCount = static_cast<uint32_t>(qp.sliceCount);
	ubo.ColorSpace = static_cast<uint32_t>(qp.colorSpace);
	ubo.DcShift = static_cast<uint32_t>(qp.dcShift);
	ubo.HasAlpha = hasAlpha ? 1u : 0u;
	for (int p = 0; p < 4; p++)
	{
		ubo.PlaneBlockCols[p] = ctx->layout[p].blockCols;
		ubo.PlaneHdrBase[p] = ctx->hdrBase[p];
		ubo.PlaneAcBase[p] = ctx->acBase[p];
		ubo.PlaneSliceAcStride[p] = ctx->layout[p].sliceAcWordStride;
	}
	memcpy(ubo.Corr, qp.corr, sizeof(ubo.Corr));
	memcpy(ubo.Recip, qp.recip, sizeof(ubo.Recip));
	memcpy(ubo.Scale, qp.scale, sizeof(ubo.Scale));
	memcpy(ctx->encUboBuf.mapped, &ubo, sizeof(ubo));
	FlushBuf(ctx->device, ctx->encUboBuf);

	return RunEncode(ctx, vmx, ctx->encP216Pipeline, srcDeviceBuf, static_cast<uint32_t>(qp.alignedHeight >> 3),
	                 hasAlpha ? 4 : 3, dstBitstream, maxBitstreamLen, outNonOpaque, outTiming, t0);
}

int VMX_VulkanEncodeP216FromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                         VkBuffer srcP216DeviceBuf, uint32_t strideBytes,
                                         BYTE* dstBitstream, int maxBitstreamLen,
                                         VMX_VulkanTiming* outTiming)
{
	return EncodeP216Common(ctx, vmx, srcP216DeviceBuf, strideBytes, false,
	                        dstBitstream, maxBitstreamLen, nullptr, outTiming);
}

int VMX_VulkanEncodePA16FromDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                         VkBuffer srcPA16DeviceBuf, uint32_t strideBytes,
                                         BYTE* dstBitstream, int maxBitstreamLen,
                                         bool* outNonOpaque, VMX_VulkanTiming* outTiming)
{
	return EncodeP216Common(ctx, vmx, srcPA16DeviceBuf, strideBytes, true,
	                        dstBitstream, maxBitstreamLen, outNonOpaque, outTiming);
}

VMX_ERR VMX_VulkanDecodeToDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                       const BYTE* srcBitstream, int bitstreamLen,
                                       VkBuffer dstBgraDeviceBuf, uint32_t stridePixels,
                                       bool hasAlpha, VMX_VulkanTiming* outTiming)
{
	if (!ctx || !vmx || !srcBitstream || bitstreamLen <= 0 || !dstBgraDeviceBuf) return VMX_ERR_INVALID_PARAMETERS;
	if (VMX_VulkanPrepare(ctx, vmx, hasAlpha) != VMX_ERR_OK) return VMX_ERR_UNKNOWN;

	const double t0 = NowMs();

	VMX_ERR err = VMX_LoadFrom(vmx, const_cast<BYTE*>(srcBitstream), bitstreamLen);
	if (err != VMX_ERR_OK) return err;

	int planes = hasAlpha ? 4 : 3;
	VMX_HYBRID_PLANE hp[4] = {};
	auto* baseHdr = static_cast<VMX_HYBRID_BLOCK_HDR*>(ctx->decHdrBuf.mapped);
	auto* baseAc = static_cast<uint32_t*>(ctx->decAcBuf.mapped);
	for (int p = 0; p < planes; p++)
	{
		hp[p] = ctx->layout[p];
		hp[p].blocks = baseHdr + ctx->hdrBase[p];
		hp[p].acWords = baseAc + ctx->acBase[p];
	}

	err = VMX_DecodeToCompactBlocks(vmx, hp, planes);
	if (err != VMX_ERR_OK) return err;

	const double t1 = NowMs();

	VMX_HYBRID_QUANT_PARAMS qp{};
	VMX_GetHybridQuantParams(vmx, &qp);

	DecodeParamsUBO ubo{};
	ubo.Width = static_cast<uint32_t>(qp.width);
	ubo.Height = static_cast<uint32_t>(qp.height);
	ubo.AlignedHeight = static_cast<uint32_t>(qp.alignedHeight);
	ubo.StridePixels = stridePixels;
	ubo.ColorSpace = static_cast<uint32_t>(qp.colorSpace);
	ubo.HasAlpha = hasAlpha ? 1u : 0u;
	for (int p = 0; p < 4; p++)
	{
		ubo.PlaneBlockCols[p] = ctx->layout[p].blockCols;
		ubo.PlaneHdrBase[p] = ctx->hdrBase[p];
		ubo.PlaneAcBase[p] = ctx->acBase[p];
	}
	memcpy(ubo.Dequant, qp.dequant, sizeof(ubo.Dequant));
	memcpy(ctx->decUboBuf.mapped, &ubo, sizeof(ubo));
	FlushBuf(ctx->device, ctx->decHdrBuf);
	FlushBuf(ctx->device, ctx->decAcBuf);
	FlushBuf(ctx->device, ctx->decUboBuf);

	VkDescriptorBufferInfo bi[4] = {
		{ ctx->decHdrBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->decAcBuf.buf, 0, VK_WHOLE_SIZE },
		{ dstBgraDeviceBuf, 0, VK_WHOLE_SIZE },
		{ ctx->decUboBuf.buf, 0, sizeof(DecodeParamsUBO) },
	};
	VkWriteDescriptorSet wd[4] = {};
	for (int i = 0; i < 4; i++)
	{
		wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		wd[i].dstSet = ctx->decDescSet;
		wd[i].dstBinding = i;
		wd[i].descriptorCount = 1;
		wd[i].descriptorType = (i < 3) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		wd[i].pBufferInfo = &bi[i];
	}
	vkUpdateDescriptorSets(ctx->device, 4, wd, 0, nullptr);

	vkResetFences(ctx->device, 1, &ctx->fence);
	vkResetCommandBuffer(ctx->cmdBuf, 0);
	VkCommandBufferBeginInfo cbbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(ctx->cmdBuf, &cbbi);
	const bool ts = ctx->tsPool != VK_NULL_HANDLE;
	if (ts)
	{
		vkCmdResetQueryPool(ctx->cmdBuf, ctx->tsPool, 0, kTsCount);
		vkCmdWriteTimestamp(ctx->cmdBuf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->tsPool, 0);
	}
	vkCmdBindPipeline(ctx->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->decPipeline);
	vkCmdBindDescriptorSets(ctx->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->decPipeLayout, 0, 1, &ctx->decDescSet, 0, nullptr);
	vkCmdDispatch(ctx->cmdBuf, ctx->layout[1].blockCols, static_cast<uint32_t>(qp.alignedHeight >> 3), 1);
	if (ts) vkCmdWriteTimestamp(ctx->cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx->tsPool, 1);
	vkEndCommandBuffer(ctx->cmdBuf);

	VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
	si.commandBufferCount = 1;
	si.pCommandBuffers = &ctx->cmdBuf;
	{
		std::lock_guard<std::mutex> lk(ctx->queueMtx);
		if (vkQueueSubmit(ctx->queue, 1, &si, ctx->fence) != VK_SUCCESS) return VMX_ERR_UNKNOWN;
	}
	if (vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return VMX_ERR_UNKNOWN;

	const double t2 = NowMs();
	if (outTiming)
	{
		uint64_t tsv[2] = {};
		if (ts) ReadTimestamps(ctx, 2u, tsv);
		outTiming->cpuEntropyMs = t1 - t0;
		outTiming->gpuSubmitWaitMs = t2 - t1;
		outTiming->totalMs = t2 - t0;
		outTiming->compactReadOrWriteBytes = static_cast<size_t>(ctx->totalHdrBlocks) * sizeof(VMX_HYBRID_BLOCK_HDR);
		outTiming->gpuShaderMs = ts ? TsMs(ctx, tsv[0], tsv[1]) : -1.0;
		outTiming->gpuEntropyShaderMs = -1.0;
	}
	return VMX_ERR_OK;
}

static VMX_ERR DecodeP216Common(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                const BYTE* srcBitstream, int bitstreamLen,
                                VkBuffer dstDeviceBuf, uint32_t strideBytes,
                                bool hasAlpha, VMX_VulkanTiming* outTiming)
{
	if (!ctx || !vmx || !srcBitstream || bitstreamLen <= 0 || !dstDeviceBuf) return VMX_ERR_INVALID_PARAMETERS;
	if (VMX_VulkanPrepare(ctx, vmx, hasAlpha) != VMX_ERR_OK) return VMX_ERR_UNKNOWN;

	VMX_HYBRID_QUANT_PARAMS qpCheck{};
	VMX_GetHybridQuantParams(vmx, &qpCheck);
	if (strideBytes < static_cast<uint32_t>(qpCheck.width * 2) || (strideBytes & 3u) != 0u)
		return VMX_ERR_INVALID_PARAMETERS;

	const double t0 = NowMs();

	VMX_ERR err = VMX_LoadFrom(vmx, const_cast<BYTE*>(srcBitstream), bitstreamLen);
	if (err != VMX_ERR_OK) return err;

	int planes = hasAlpha ? 4 : 3;
	VMX_HYBRID_PLANE hp[4] = {};
	auto* baseHdr = static_cast<VMX_HYBRID_BLOCK_HDR*>(ctx->decHdrBuf.mapped);
	auto* baseAc = static_cast<uint32_t*>(ctx->decAcBuf.mapped);
	for (int p = 0; p < planes; p++)
	{
		hp[p] = ctx->layout[p];
		hp[p].blocks = baseHdr + ctx->hdrBase[p];
		hp[p].acWords = baseAc + ctx->acBase[p];
	}

	err = VMX_DecodeToCompactBlocks(vmx, hp, planes);
	if (err != VMX_ERR_OK) return err;

	const double t1 = NowMs();

	VMX_HYBRID_QUANT_PARAMS qp{};
	VMX_GetHybridQuantParams(vmx, &qp);

	DecodeParamsUBO ubo{};
	ubo.Width = static_cast<uint32_t>(qp.width);
	ubo.Height = static_cast<uint32_t>(qp.height);
	ubo.AlignedHeight = static_cast<uint32_t>(qp.alignedHeight);
	ubo.StridePixels = strideBytes; // P216/PA16 shader interprets StridePixels as strideBytes
	ubo.ColorSpace = static_cast<uint32_t>(qp.colorSpace);
	ubo.HasAlpha = hasAlpha ? 1u : 0u;
#if defined(ARM64) || defined(__aarch64__) || defined(_M_ARM64)
	// ARM64 NEON 16-bit decode (VMX_DecodePlaneInternal128_16) always uses DC broadcast for DC-only blocks.
	ubo.Reserved0 = 0u;
#else
	// Match x86 CPU 16-bit decode DC-only behavior: AVX2 (width%32==0) uses DC broadcast shortcut;
	// 128-bit SSE fallback (!avx2 or width%32!=0) runs full IDCT even for DC-only blocks.
	ubo.Reserved0 = (!vmx->avx2 || (qp.width % 32) != 0) ? 1u : 0u;
#endif
	for (int p = 0; p < 4; p++)
	{
		ubo.PlaneBlockCols[p] = ctx->layout[p].blockCols;
		ubo.PlaneHdrBase[p] = ctx->hdrBase[p];
		ubo.PlaneAcBase[p] = ctx->acBase[p];
	}
	memcpy(ubo.Dequant, qp.dequant, sizeof(ubo.Dequant));
	memcpy(ctx->decUboBuf.mapped, &ubo, sizeof(ubo));
	FlushBuf(ctx->device, ctx->decHdrBuf);
	FlushBuf(ctx->device, ctx->decAcBuf);
	FlushBuf(ctx->device, ctx->decUboBuf);

	VkDescriptorBufferInfo bi[4] = {
		{ ctx->decHdrBuf.buf, 0, VK_WHOLE_SIZE },
		{ ctx->decAcBuf.buf, 0, VK_WHOLE_SIZE },
		{ dstDeviceBuf, 0, VK_WHOLE_SIZE },
		{ ctx->decUboBuf.buf, 0, sizeof(DecodeParamsUBO) },
	};
	VkWriteDescriptorSet wd[4] = {};
	for (int i = 0; i < 4; i++)
	{
		wd[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		wd[i].dstSet = ctx->decDescSet;
		wd[i].dstBinding = i;
		wd[i].descriptorCount = 1;
		wd[i].descriptorType = (i < 3) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
		wd[i].pBufferInfo = &bi[i];
	}
	vkUpdateDescriptorSets(ctx->device, 4, wd, 0, nullptr);

	vkResetFences(ctx->device, 1, &ctx->fence);
	vkResetCommandBuffer(ctx->cmdBuf, 0);
	VkCommandBufferBeginInfo cbbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(ctx->cmdBuf, &cbbi);
	const bool ts = ctx->tsPool != VK_NULL_HANDLE;
	if (ts)
	{
		vkCmdResetQueryPool(ctx->cmdBuf, ctx->tsPool, 0, kTsCount);
		vkCmdWriteTimestamp(ctx->cmdBuf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ctx->tsPool, 0);
	}
	vkCmdBindPipeline(ctx->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->decP216Pipeline);
	vkCmdBindDescriptorSets(ctx->cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->decPipeLayout, 0, 1, &ctx->decDescSet, 0, nullptr);
	vkCmdDispatch(ctx->cmdBuf, ctx->layout[1].blockCols, static_cast<uint32_t>(qp.alignedHeight >> 3), 1);
	if (ts) vkCmdWriteTimestamp(ctx->cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, ctx->tsPool, 1);
	vkEndCommandBuffer(ctx->cmdBuf);

	VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
	si.commandBufferCount = 1;
	si.pCommandBuffers = &ctx->cmdBuf;
	{
		std::lock_guard<std::mutex> lk(ctx->queueMtx);
		if (vkQueueSubmit(ctx->queue, 1, &si, ctx->fence) != VK_SUCCESS) return VMX_ERR_UNKNOWN;
	}
	if (vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return VMX_ERR_UNKNOWN;

	const double t2 = NowMs();
	if (outTiming)
	{
		uint64_t tsv[2] = {};
		if (ts) ReadTimestamps(ctx, 2u, tsv);
		outTiming->cpuEntropyMs = t1 - t0;
		outTiming->gpuSubmitWaitMs = t2 - t1;
		outTiming->totalMs = t2 - t0;
		outTiming->compactReadOrWriteBytes = static_cast<size_t>(ctx->totalHdrBlocks) * sizeof(VMX_HYBRID_BLOCK_HDR);
		outTiming->gpuShaderMs = ts ? TsMs(ctx, tsv[0], tsv[1]) : -1.0;
		outTiming->gpuEntropyShaderMs = -1.0;
	}
	return VMX_ERR_OK;
}

VMX_ERR VMX_VulkanDecodeP216ToDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                           const BYTE* srcBitstream, int bitstreamLen,
                                           VkBuffer dstP216DeviceBuf, uint32_t strideBytes,
                                           VMX_VulkanTiming* outTiming)
{
	return DecodeP216Common(ctx, vmx, srcBitstream, bitstreamLen, dstP216DeviceBuf, strideBytes, false, outTiming);
}

VMX_ERR VMX_VulkanDecodePA16ToDeviceBuffer(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                           const BYTE* srcBitstream, int bitstreamLen,
                                           VkBuffer dstPA16DeviceBuf, uint32_t strideBytes,
                                           VMX_VulkanTiming* outTiming)
{
	return DecodeP216Common(ctx, vmx, srcBitstream, bitstreamLen, dstPA16DeviceBuf, strideBytes, true, outTiming);
}

bool VMX_VulkanCreateBuffer(VMX_VulkanContext* ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags props, VkBuffer* outBuf, VkDeviceMemory* outMem)
{
	if (!ctx || !outBuf || !outMem) return false;
	GpuBuf g{};
	if (!AllocBuf(ctx->physDev, ctx->device, size, usage, props, 0, false, g)) return false;
	*outBuf = g.buf;
	*outMem = g.mem;
	return true;
}

bool VMX_VulkanCopyBufferSync(VMX_VulkanContext* ctx, VkBuffer src, VkBuffer dst, VkDeviceSize size)
{
	if (!ctx || !src || !dst || size == 0) return false;
	vkResetFences(ctx->device, 1, &ctx->fence);
	vkResetCommandBuffer(ctx->cmdBuf, 0);
	VkCommandBufferBeginInfo cbbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(ctx->cmdBuf, &cbbi);
	VkBufferCopy region{ 0, 0, size };
	vkCmdCopyBuffer(ctx->cmdBuf, src, dst, 1, &region);
	vkEndCommandBuffer(ctx->cmdBuf);
	VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
	si.commandBufferCount = 1;
	si.pCommandBuffers = &ctx->cmdBuf;
	{
		std::lock_guard<std::mutex> lk(ctx->queueMtx);
		if (vkQueueSubmit(ctx->queue, 1, &si, ctx->fence) != VK_SUCCESS) return false;
	}
	return vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
}

// ===========================================================================
// Multi-slot asynchronous pipelined encode ring
// ===========================================================================

enum class RingInputKind : uint8_t { BGRA = 0, P216 = 1, NV12 = 2, NV21 = 3 };

struct RingSlot {
	GpuBuf srcDevBuf;
	GpuBuf srcHostBuf;
	GpuBuf hdrDevBuf;
	GpuBuf acDevBuf;
	GpuBuf cursorDevBuf;
	GpuBuf cursorHostBuf;
	GpuBuf workDevBuf;
	GpuBuf outHostBuf;
	GpuBuf lensHostBuf;
	GpuBuf encUboBuf;
	GpuBuf entUboBuf;
	VkDescriptorSet encDescSet = VK_NULL_HANDLE;
	VkDescriptorSet entDescSet = VK_NULL_HANDLE;
	VkCommandBuffer cmdBuf = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	VkQueryPool tsPool = VK_NULL_HANDLE;
	VkBuffer boundSrcBuf = VK_NULL_HANDLE;
	int lastQuality = -1;
	int lastColorSpace = -1;
	int lastDcShift = -1;
	uint32_t lastStridePixels = 0;
	uint32_t lastStrideUV = 0;
	uint32_t lastUvOffset = 0;
	RingInputKind lastKind = RingInputKind::BGRA;
	int submittedQuality = 80;
	int submittedDcShift = 0;
	RingInputKind submittedKind = RingInputKind::BGRA;
	uint32_t submittedStrideY = 0;
	uint32_t submittedStrideUV = 0;
	uint32_t submittedUvOffset = 0;
	bool inFlight = false;
	bool usedHostStaging = false;
	bool hostIsDeviceLocal = false;
	bool workNeedsZero = true;
	double submitT0 = 0.0;
};

struct VMX_VulkanEncodeRing {
	VMX_VulkanContext* ctx = nullptr;
	int width = 0;
	int height = 0;
	int alignedHeight = 0;
	int colorSpace = 0;
	bool hasAlpha = false;
	bool hasHostStaging = false;
	int planes = 3;
	uint32_t sliceCount = 0;
	uint32_t groupsX = 0;
	uint32_t groupsY = 0;
	uint32_t dcSliceWords = 0;
	uint32_t acSliceWords = 0;
	size_t imgBytes = 0;
	VMX_HYBRID_PLANE layout[4] = {};
	uint32_t hdrBase[4] = {};
	uint32_t acBase[4] = {};

	VkCommandPool cmdPool = VK_NULL_HANDLE;
	VkDescriptorPool descPool = VK_NULL_HANDLE;
	std::vector<RingSlot> slots;

	// Host copies of one slot's compact blocks for the CPU entropy fallback. Created on the first overflow.
	VkDeviceSize hdrBytes = 0;
	VkDeviceSize acBytes = 0;
	GpuBuf fbHdrHost;
	GpuBuf fbAcHost;
};

static void UpdateSlotSrcDescriptor(VkDevice dev, RingSlot& s, VkBuffer srcBuf)
{
	if (s.boundSrcBuf == srcBuf) return;
	VkDescriptorBufferInfo bi{ srcBuf, 0, VK_WHOLE_SIZE };
	VkWriteDescriptorSet wd{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	wd.dstSet = s.encDescSet;
	wd.dstBinding = 0;
	wd.descriptorCount = 1;
	wd.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	wd.pBufferInfo = &bi;
	vkUpdateDescriptorSets(dev, 1, &wd, 0, nullptr);
	s.boundSrcBuf = srcBuf;
}

static bool SubmitRingSlotInternal(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx, int slotIndex,
                                   VkBuffer srcBuf, uint32_t strideParam, bool copyFromHost,
                                   VkPipeline encPipe, RingInputKind kind = RingInputKind::BGRA,
                                   uint32_t strideUVBytes = 0, uint32_t uvOffsetBytes = 0,
                                   VkDeviceSize copyBytes = 0)
{
	RingSlot& s = ring->slots[slotIndex];
	if (s.inFlight) return false;

	VMX_HYBRID_QUANT_PARAMS qp{};
	if (VMX_GetHybridQuantParams(vmx, &qp) != VMX_ERR_OK) return false;
	if (qp.width != ring->width || qp.height != ring->height) return false;

	const double t0 = NowMs();

	if (qp.quality != s.lastQuality || qp.colorSpace != s.lastColorSpace || qp.dcShift != s.lastDcShift ||
	    strideParam != s.lastStridePixels || kind != s.lastKind ||
	    strideUVBytes != s.lastStrideUV || uvOffsetBytes != s.lastUvOffset)
	{
		EncodeParamsUBO ubo{};
		ubo.Width = static_cast<uint32_t>(qp.width);
		ubo.Height = static_cast<uint32_t>(qp.height);
		ubo.AlignedHeight = static_cast<uint32_t>(qp.alignedHeight);
		ubo.StridePixels = strideParam;
		ubo.SliceCount = ring->sliceCount;
		const bool is420 = (kind == RingInputKind::NV12 || kind == RingInputKind::NV21);
		ubo.ColorSpace = is420 ? strideUVBytes : static_cast<uint32_t>(qp.colorSpace);
		ubo.DcShift = static_cast<uint32_t>(qp.dcShift);
		ubo.HasAlpha = is420 ? uvOffsetBytes : (ring->hasAlpha ? 1u : 0u);
		for (int p = 0; p < ring->planes; p++)
		{
			ubo.PlaneBlockCols[p] = ring->layout[p].blockCols;
			ubo.PlaneHdrBase[p] = ring->hdrBase[p];
			ubo.PlaneAcBase[p] = ring->acBase[p];
			ubo.PlaneSliceAcStride[p] = ring->layout[p].sliceAcWordStride;
		}
		if (is420) ubo.PlaneBlockCols[3] = (kind == RingInputKind::NV21) ? 1u : 0u;
		memcpy(ubo.Corr, qp.corr, sizeof(ubo.Corr));
		memcpy(ubo.Recip, qp.recip, sizeof(ubo.Recip));
		memcpy(ubo.Scale, qp.scale, sizeof(ubo.Scale));
		memcpy(s.encUboBuf.mapped, &ubo, sizeof(ubo));
		FlushBuf(ring->ctx->device, s.encUboBuf);
		s.lastQuality = qp.quality;
		s.lastColorSpace = qp.colorSpace;
		s.lastDcShift = qp.dcShift;
		s.lastStridePixels = strideParam;
		s.lastKind = kind;
		s.lastStrideUV = strideUVBytes;
		s.lastUvOffset = uvOffsetBytes;
	}

	if (copyFromHost) FlushBuf(ring->ctx->device, s.srcHostBuf);
	UpdateSlotSrcDescriptor(ring->ctx->device, s, srcBuf);
	static_cast<uint32_t*>(s.lensHostBuf.mapped)[2u * ring->sliceCount] = 0u;
	FlushBuf(ring->ctx->device, s.lensHostBuf);

	vkResetFences(ring->ctx->device, 1, &s.fence);
	vkResetCommandBuffer(s.cmdBuf, 0);
	VkCommandBufferBeginInfo cbbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(s.cmdBuf, &cbbi);

	if (copyFromHost && !s.hostIsDeviceLocal)
	{
		VkBufferCopy copy{ 0, 0, copyBytes ? copyBytes : ring->imgBytes };
		vkCmdCopyBuffer(s.cmdBuf, s.srcHostBuf.buf, s.srcDevBuf.buf, 1, &copy);
	}
	vkCmdFillBuffer(s.cmdBuf, s.cursorDevBuf.buf, 0, s.cursorDevBuf.size, 0);
	if (s.workNeedsZero)
	{
		vkCmdFillBuffer(s.cmdBuf, s.workDevBuf.buf, 0, VK_WHOLE_SIZE, 0);
		s.workNeedsZero = false;
	}

	VkMemoryBarrier mbFill{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mbFill.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	mbFill.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
	vkCmdPipelineBarrier(s.cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	                     0, 1, &mbFill, 0, nullptr, 0, nullptr);

	const bool ts = s.tsPool != VK_NULL_HANDLE;
	if (ts)
	{
		vkCmdResetQueryPool(s.cmdBuf, s.tsPool, 0, kTsCount);
		vkCmdWriteTimestamp(s.cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, s.tsPool, 0);
	}
	vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, encPipe);
	vkCmdBindDescriptorSets(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ring->ctx->encPipeLayout, 0, 1, &s.encDescSet, 0, nullptr);
	vkCmdDispatch(s.cmdBuf, ring->groupsX, ring->groupsY, 1);
	if (ts) vkCmdWriteTimestamp(s.cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, s.tsPool, 1);

	VkMemoryBarrier mbEnt{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mbEnt.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
	mbEnt.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
	vkCmdPipelineBarrier(s.cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	                     0, 1, &mbEnt, 0, nullptr, 0, nullptr);
	vkCmdBindPipeline(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ring->ctx->entPipeline);
	vkCmdBindDescriptorSets(s.cmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, ring->ctx->entPipeLayout, 0, 1, &s.entDescSet, 0, nullptr);
	vkCmdDispatch(s.cmdBuf, ring->sliceCount, 1, 1);
	if (ts) vkCmdWriteTimestamp(s.cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, s.tsPool, 2);

	VkMemoryBarrier mbPost{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mbPost.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
	mbPost.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
	vkCmdPipelineBarrier(s.cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
	                     0, 1, &mbPost, 0, nullptr, 0, nullptr);
	VkBufferCopy curCopy{ 0, 0, s.cursorDevBuf.size };
	vkCmdCopyBuffer(s.cmdBuf, s.cursorDevBuf.buf, s.cursorHostBuf.buf, 1, &curCopy);
	VkMemoryBarrier mbHost{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mbHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	mbHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
	vkCmdPipelineBarrier(s.cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
	                     0, 1, &mbHost, 0, nullptr, 0, nullptr);
	vkEndCommandBuffer(s.cmdBuf);

	VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
	si.commandBufferCount = 1;
	si.pCommandBuffers = &s.cmdBuf;
	VkResult sr = VK_SUCCESS;
	{
		std::lock_guard<std::mutex> lk(ring->ctx->queueMtx);
		sr = vkQueueSubmit(ring->ctx->queue, 1, &si, s.fence);
	}
	if (sr != VK_SUCCESS)
	{
		s.workNeedsZero = true;
		return false;
	}
	s.inFlight = true;
	s.usedHostStaging = copyFromHost;
	s.submittedQuality = qp.quality;
	s.submittedDcShift = qp.dcShift;
	s.submittedKind = kind;
	s.submittedStrideY = strideParam;
	s.submittedStrideUV = strideUVBytes;
	s.submittedUvOffset = uvOffsetBytes;
	s.submitT0 = t0;
	return true;
}

// Returns true when the device exposes a large (>= minHeapBytes) DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
// heap (Resizable BAR on discrete GPUs), avoiding legacy 256 MB small-BAR heaps that could be exhausted by
// multi-slot 4K/8K frame buffers.
static bool HasLargeDeviceLocalHostHeap(VkPhysicalDevice phys, VkDeviceSize minHeapBytes)
{
	VkPhysicalDeviceMemoryProperties mp{};
	vkGetPhysicalDeviceMemoryProperties(phys, &mp);
	const VkMemoryPropertyFlags req =
		VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
		VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
	{
		if ((mp.memoryTypes[i].propertyFlags & req) == req)
		{
			const uint32_t h = mp.memoryTypes[i].heapIndex;
			if (h < mp.memoryHeapCount && mp.memoryHeaps[h].size >= minHeapBytes)
				return true;
		}
	}
	return false;
}

VMX_VulkanEncodeRing* VMX_VulkanCreateEncodeRing(VMX_VulkanContext* ctx, VMX_INSTANCE* vmx,
                                                 bool hasAlpha, int depth, bool enableHostStaging)
{
	if (!ctx || !vmx || !VMX_VulkanGetGpuEntropy(ctx)) return nullptr;
	if (depth < 1) depth = 1;
	if (depth > 8) depth = 8;

	VMX_HYBRID_QUANT_PARAMS qp{};
	if (VMX_GetHybridQuantParams(vmx, &qp) != VMX_ERR_OK) return nullptr;
	if (qp.width <= 0 || qp.height <= 0 || (qp.width % 16) != 0) return nullptr;

	int planes = hasAlpha ? 4 : 3;
	VMX_HYBRID_PLANE lay[4] = {};
	if (VMX_GetHybridLayout(vmx, planes, lay) != VMX_ERR_OK) return nullptr;
	uint32_t dcCap = 0, acCap = 0;
	if (VMX_GetSliceStreamCapacity(vmx, &dcCap, &acCap) != VMX_ERR_OK || dcCap < 4u || acCap < 4u) return nullptr;

	auto* ring = new VMX_VulkanEncodeRing();
	ring->ctx = ctx;
	ring->width = qp.width;
	ring->height = qp.height;
	ring->alignedHeight = qp.alignedHeight;
	ring->colorSpace = qp.colorSpace;
	ring->hasAlpha = hasAlpha;
	ring->hasHostStaging = enableHostStaging;
	ring->planes = planes;
	ring->sliceCount = static_cast<uint32_t>(qp.sliceCount);
	ring->groupsX = lay[1].blockCols;
	ring->groupsY = static_cast<uint32_t>(qp.alignedHeight >> 3);
	ring->dcSliceWords = dcCap / 4u;
	ring->acSliceWords = acCap / 4u;
	ring->imgBytes = static_cast<size_t>(qp.width) * static_cast<size_t>(qp.height) * 4u;

	uint32_t totalHdr = 0, totalAc = 0;
	for (int p = 0; p < planes; p++)
	{
		ring->layout[p] = lay[p];
		ring->hdrBase[p] = totalHdr;
		ring->acBase[p] = totalAc;
		totalHdr += lay[p].totalBlocks;
		totalAc += lay[p].totalAcWords;
	}

	VkCommandPoolCreateInfo cpci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	cpci.queueFamilyIndex = ctx->queueFamily;
	if (vkCreateCommandPool(ctx->device, &cpci, nullptr, &ring->cmdPool) != VK_SUCCESS)
	{
		VMX_VulkanDestroyEncodeRing(ring);
		return nullptr;
	}

	VkDescriptorPoolSize dps[2] = {
		{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<uint32_t>(depth) * 12u },
		{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, static_cast<uint32_t>(depth) * 4u },
	};
	VkDescriptorPoolCreateInfo dpci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	dpci.maxSets = static_cast<uint32_t>(depth) * 2u;
	dpci.poolSizeCount = 2;
	dpci.pPoolSizes = dps;
	if (vkCreateDescriptorPool(ctx->device, &dpci, nullptr, &ring->descPool) != VK_SUCCESS)
	{
		VMX_VulkanDestroyEncodeRing(ring);
		return nullptr;
	}

	EntropyParamsUBO entUboVal{};
	entUboVal.SliceCount = ring->sliceCount;
	entUboVal.PlaneCount = static_cast<uint32_t>(planes);
	entUboVal.DcSliceWords = ring->dcSliceWords;
	entUboVal.AcSliceWords = ring->acSliceWords;
	entUboVal.DcBase = 0;
	entUboVal.AcBase = ring->sliceCount * ring->dcSliceWords;
	for (int p = 0; p < planes; p++)
	{
		entUboVal.PlaneBlockCols[p] = ring->layout[p].blockCols;
		entUboVal.PlaneHdrBase[p] = ring->hdrBase[p];
		entUboVal.PlaneAcBase[p] = ring->acBase[p];
	}

	const VkDeviceSize hdrBytes = static_cast<VkDeviceSize>(totalHdr) * sizeof(VMX_HYBRID_BLOCK_HDR);
	const VkDeviceSize acBytes = (totalAc > 0 ? static_cast<VkDeviceSize>(totalAc) : 1u) * sizeof(uint32_t);
	const VkDeviceSize curBytes = (4u * ring->sliceCount + 1u) * sizeof(uint32_t);
	ring->hdrBytes = hdrBytes;
	ring->acBytes = acBytes;
	const VkDeviceSize streamBytes = static_cast<VkDeviceSize>(ring->sliceCount) * (ring->dcSliceWords + ring->acSliceWords) * 4u;
	const VkDeviceSize lensBytes = (2u * ring->sliceCount + 1u) * sizeof(uint32_t);

	const VkDeviceSize minRebarBytes = static_cast<VkDeviceSize>(ring->imgBytes) * static_cast<VkDeviceSize>(depth) * 4u > (512ull << 20)
		? static_cast<VkDeviceSize>(ring->imgBytes) * static_cast<VkDeviceSize>(depth) * 4u
		: (512ull << 20);
	const bool tryDirectDeviceHost = enableHostStaging &&
		(ctx->isIntegratedGpu || HasLargeDeviceLocalHostHeap(ctx->physDev, minRebarBytes));

	ring->slots.resize(depth);
	for (int i = 0; i < depth; i++)
	{
		RingSlot& s = ring->slots[i];
		if (enableHostStaging)
		{
			// On unified-memory integrated/mobile GPUs and ReBAR-enabled discrete GPUs, allocate a single
			// DEVICE_LOCAL | HOST_VISIBLE storage buffer so the compute shader reads host writes directly
			// without a staging-to-VRAM vkCmdCopyBuffer pass.
			if (tryDirectDeviceHost &&
			    AllocBuf(ctx->physDev, ctx->device, ring->imgBytes,
			             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
			             0, true, s.srcHostBuf))
			{
				s.hostIsDeviceLocal = true;
			}
			else if (!AllocBuf(ctx->physDev, ctx->device, ring->imgBytes,
			                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
			                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, s.srcDevBuf) ||
			         !AllocBuf(ctx->physDev, ctx->device, ring->imgBytes,
			                   VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
			                   0, true, s.srcHostBuf))
			{
				VMX_VulkanDestroyEncodeRing(ring);
				return nullptr;
			}
		}
		// TRANSFER_SRC: the CPU entropy fallback in VMX_VulkanEncodeRingWait reads these back.
		if (!AllocBuf(ctx->physDev, ctx->device, hdrBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, s.hdrDevBuf) ||
		    !AllocBuf(ctx->physDev, ctx->device, acBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, s.acDevBuf) ||
		    !AllocBuf(ctx->physDev, ctx->device, curBytes,
		              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
		              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, s.cursorDevBuf) ||
		    !AllocBuf(ctx->physDev, ctx->device, curBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, s.cursorHostBuf) ||
		    !AllocBuf(ctx->physDev, ctx->device, streamBytes,
		              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, false, s.workDevBuf) ||
		    !AllocBuf(ctx->physDev, ctx->device, streamBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, s.outHostBuf) ||
		    !AllocBuf(ctx->physDev, ctx->device, lensBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, s.lensHostBuf) ||
		    !AllocBuf(ctx->physDev, ctx->device, sizeof(EncodeParamsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		              0, true, s.encUboBuf) ||
		    !AllocBuf(ctx->physDev, ctx->device, sizeof(EntropyParamsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
		              0, true, s.entUboBuf))
		{
			VMX_VulkanDestroyEncodeRing(ring);
			return nullptr;
		}
		memcpy(s.entUboBuf.mapped, &entUboVal, sizeof(entUboVal));
		FlushBuf(ctx->device, s.entUboBuf);

		VkDescriptorSetAllocateInfo dsai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
		dsai.descriptorPool = ring->descPool;
		dsai.descriptorSetCount = 1;
		dsai.pSetLayouts = &ctx->encDsl;
		if (vkAllocateDescriptorSets(ctx->device, &dsai, &s.encDescSet) != VK_SUCCESS)
		{
			VMX_VulkanDestroyEncodeRing(ring);
			return nullptr;
		}
		dsai.pSetLayouts = &ctx->entDsl;
		if (vkAllocateDescriptorSets(ctx->device, &dsai, &s.entDescSet) != VK_SUCCESS)
		{
			VMX_VulkanDestroyEncodeRing(ring);
			return nullptr;
		}

		// Pre-bind encDescSet bindings 1..4 (binding 0 bound on submit / srcDevBuf)
		VkDescriptorBufferInfo ebi[4] = {
			{ s.hdrDevBuf.buf, 0, VK_WHOLE_SIZE },
			{ s.acDevBuf.buf, 0, VK_WHOLE_SIZE },
			{ s.cursorDevBuf.buf, 0, VK_WHOLE_SIZE },
			{ s.encUboBuf.buf, 0, sizeof(EncodeParamsUBO) },
		};
		VkWriteDescriptorSet ewd[4] = {};
		for (int k = 0; k < 4; k++)
		{
			ewd[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			ewd[k].dstSet = s.encDescSet;
			ewd[k].dstBinding = static_cast<uint32_t>(k + 1);
			ewd[k].descriptorCount = 1;
			ewd[k].descriptorType = (k < 3) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			ewd[k].pBufferInfo = &ebi[k];
		}
		vkUpdateDescriptorSets(ctx->device, 4, ewd, 0, nullptr);
		if (enableHostStaging) UpdateSlotSrcDescriptor(ctx->device, s, s.srcDevBuf.buf);

		// Pre-bind entDescSet bindings 0..5
		VkDescriptorBufferInfo tbi[6] = {
			{ s.hdrDevBuf.buf, 0, VK_WHOLE_SIZE },
			{ s.acDevBuf.buf, 0, VK_WHOLE_SIZE },
			{ s.workDevBuf.buf, 0, VK_WHOLE_SIZE },
			{ s.outHostBuf.buf, 0, VK_WHOLE_SIZE },
			{ s.lensHostBuf.buf, 0, VK_WHOLE_SIZE },
			{ s.entUboBuf.buf, 0, sizeof(EntropyParamsUBO) },
		};
		VkWriteDescriptorSet twd[6] = {};
		for (int k = 0; k < 6; k++)
		{
			twd[k].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			twd[k].dstSet = s.entDescSet;
			twd[k].dstBinding = static_cast<uint32_t>(k);
			twd[k].descriptorCount = 1;
			twd[k].descriptorType = (k < 5) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			twd[k].pBufferInfo = &tbi[k];
		}
		vkUpdateDescriptorSets(ctx->device, 6, twd, 0, nullptr);

		VkCommandBufferAllocateInfo cbai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		cbai.commandPool = ring->cmdPool;
		cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		cbai.commandBufferCount = 1;
		if (vkAllocateCommandBuffers(ctx->device, &cbai, &s.cmdBuf) != VK_SUCCESS)
		{
			VMX_VulkanDestroyEncodeRing(ring);
			return nullptr;
		}
		VkFenceCreateInfo fci{ VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
		if (vkCreateFence(ctx->device, &fci, nullptr, &s.fence) != VK_SUCCESS)
		{
			VMX_VulkanDestroyEncodeRing(ring);
			return nullptr;
		}
		if (ctx->tsPool != VK_NULL_HANDLE)
		{
			VkQueryPoolCreateInfo qpci{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
			qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
			qpci.queryCount = kTsCount;
			if (vkCreateQueryPool(ctx->device, &qpci, nullptr, &s.tsPool) != VK_SUCCESS) s.tsPool = VK_NULL_HANDLE;
		}
	}
	return ring;
}

void VMX_VulkanDestroyEncodeRing(VMX_VulkanEncodeRing* ring)
{
	if (!ring) return;
	VkDevice dev = ring->ctx ? ring->ctx->device : VK_NULL_HANDLE;
	if (dev)
	{
		for (auto& s : ring->slots)
		{
			if (s.inFlight && s.fence) vkWaitForFences(dev, 1, &s.fence, VK_TRUE, UINT64_MAX);
			if (s.tsPool) vkDestroyQueryPool(dev, s.tsPool, nullptr);
			if (s.fence) vkDestroyFence(dev, s.fence, nullptr);
			FreeBuf(dev, s.srcDevBuf);
			FreeBuf(dev, s.srcHostBuf);
			FreeBuf(dev, s.hdrDevBuf);
			FreeBuf(dev, s.acDevBuf);
			FreeBuf(dev, s.cursorDevBuf);
			FreeBuf(dev, s.cursorHostBuf);
			FreeBuf(dev, s.workDevBuf);
			FreeBuf(dev, s.outHostBuf);
			FreeBuf(dev, s.lensHostBuf);
			FreeBuf(dev, s.encUboBuf);
			FreeBuf(dev, s.entUboBuf);
		}
		FreeBuf(dev, ring->fbHdrHost);
		FreeBuf(dev, ring->fbAcHost);
		if (ring->descPool) vkDestroyDescriptorPool(dev, ring->descPool, nullptr);
		if (ring->cmdPool) vkDestroyCommandPool(dev, ring->cmdPool, nullptr);
	}
	delete ring;
}

int VMX_VulkanEncodeRingDepth(const VMX_VulkanEncodeRing* ring)
{
	return ring ? static_cast<int>(ring->slots.size()) : 0;
}

BYTE* VMX_VulkanEncodeRingMapHostInput(VMX_VulkanEncodeRing* ring, int slotIndex)
{
	if (!ring || !ring->hasHostStaging || slotIndex < 0 || slotIndex >= static_cast<int>(ring->slots.size()))
		return nullptr;
	if (ring->slots[slotIndex].inFlight) return nullptr;
	return static_cast<BYTE*>(ring->slots[slotIndex].srcHostBuf.mapped);
}

bool VMX_VulkanEncodeRingSubmitDeviceBuffer(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                            int slotIndex, VkBuffer srcBgraDeviceBuf,
                                            uint32_t stridePixels)
{
	if (!ring || !vmx || !srcBgraDeviceBuf || stridePixels < static_cast<uint32_t>(ring->width)) return false;
	if (slotIndex < 0 || slotIndex >= static_cast<int>(ring->slots.size())) return false;
	return SubmitRingSlotInternal(ring, vmx, slotIndex, srcBgraDeviceBuf, stridePixels, false, ring->ctx->encPipeline);
}

bool VMX_VulkanEncodeRingSubmitP216DeviceBuffer(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                                int slotIndex, VkBuffer srcP216DeviceBuf,
                                                uint32_t strideBytes)
{
	if (!ring || !vmx || !srcP216DeviceBuf || strideBytes < static_cast<uint32_t>(ring->width) * 2u) return false;
	if (slotIndex < 0 || slotIndex >= static_cast<int>(ring->slots.size())) return false;
	return SubmitRingSlotInternal(ring, vmx, slotIndex, srcP216DeviceBuf, strideBytes, false,
	                              ring->ctx->encP216Pipeline, RingInputKind::P216);
}

bool VMX_VulkanEncodeRingSubmitNV12DeviceBuffer(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                                int slotIndex, VkBuffer srcNv12DeviceBuf,
                                                uint32_t strideYBytes, uint32_t strideUVBytes,
                                                uint32_t uvOffsetBytes, bool nv21)
{
	if (!ring || !vmx || !srcNv12DeviceBuf || ring->hasAlpha || (ring->height & 1) != 0) return false;
	if (strideYBytes < static_cast<uint32_t>(ring->width) || strideUVBytes < static_cast<uint32_t>(ring->width)) return false;
	if (slotIndex < 0 || slotIndex >= static_cast<int>(ring->slots.size())) return false;
	return SubmitRingSlotInternal(ring, vmx, slotIndex, srcNv12DeviceBuf, strideYBytes, false,
	                              ring->ctx->encNv12Pipeline, nv21 ? RingInputKind::NV21 : RingInputKind::NV12,
	                              strideUVBytes, uvOffsetBytes);
}

bool VMX_VulkanEncodeRingSubmitHost(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                    int slotIndex, const BYTE* srcHostPixels,
                                    uint32_t strideBytes)
{
	if (!ring || !vmx || !ring->hasHostStaging) return false;
	if (slotIndex < 0 || slotIndex >= static_cast<int>(ring->slots.size())) return false;
	RingSlot& s = ring->slots[slotIndex];
	if (s.inFlight) return false;

	const uint32_t rowBytes = static_cast<uint32_t>(ring->width) * 4u;
	if (srcHostPixels != nullptr)
	{
		if (strideBytes == 0 || strideBytes == rowBytes)
		{
			memcpy(s.srcHostBuf.mapped, srcHostPixels, ring->imgBytes);
		}
		else
		{
			if (strideBytes < rowBytes) return false;
			BYTE* dst = static_cast<BYTE*>(s.srcHostBuf.mapped);
			for (int y = 0; y < ring->height; y++)
				memcpy(dst + static_cast<size_t>(y) * rowBytes, srcHostPixels + static_cast<size_t>(y) * strideBytes, rowBytes);
		}
	}
	VkBuffer srcBuf = s.hostIsDeviceLocal ? s.srcHostBuf.buf : s.srcDevBuf.buf;
	return SubmitRingSlotInternal(ring, vmx, slotIndex, srcBuf, static_cast<uint32_t>(ring->width), true,
	                              ring->ctx->encPipeline, RingInputKind::BGRA);
}

bool VMX_VulkanEncodeRingSubmitNV12Host(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx,
                                        int slotIndex, const BYTE* srcHostPixels,
                                        uint32_t strideYBytes, uint32_t strideUVBytes,
                                        uint32_t uvOffsetBytes, bool nv21)
{
	if (!ring || !vmx || !ring->hasHostStaging || ring->hasAlpha || (ring->height & 1) != 0) return false;
	if (slotIndex < 0 || slotIndex >= static_cast<int>(ring->slots.size())) return false;
	RingSlot& s = ring->slots[slotIndex];
	if (s.inFlight) return false;

	const uint32_t w = static_cast<uint32_t>(ring->width);
	const uint32_t h = static_cast<uint32_t>(ring->height);
	const uint32_t sY = strideYBytes ? strideYBytes : w;
	const uint32_t sUV = strideUVBytes ? strideUVBytes : sY;
	if (sY < w || sUV < w) return false;
	// Compute offsets before narrowing. A wrapped row address can also reach the CPU fallback.
	const uint64_t yEnd = static_cast<uint64_t>(sY) * (h - 1u) + w;
	const uint64_t offset = uvOffsetBytes ? uvOffsetBytes : static_cast<uint64_t>(sY) * h;
	const uint64_t uvEnd = offset + static_cast<uint64_t>(sUV) * (h / 2u - 1u) + w;
	if (offset < yEnd || uvEnd > UINT32_MAX) return false;
	const uint32_t uvOff = static_cast<uint32_t>(offset);

	uint32_t outSY = sY;
	uint32_t outSUV = sUV;
	uint32_t outUvOff = uvOff;
	VkDeviceSize totalBytes = 0;
	if (srcHostPixels != nullptr)
	{
		outSY = w;
		outSUV = w;
		outUvOff = w * h;
		totalBytes = static_cast<VkDeviceSize>(w) * h * 3u / 2u;
		BYTE* dst = static_cast<BYTE*>(s.srcHostBuf.mapped);
		if (sY == w)
		{
			memcpy(dst, srcHostPixels, static_cast<size_t>(w) * h);
		}
		else
		{
			for (uint32_t y = 0; y < h; y++)
				memcpy(dst + static_cast<size_t>(y) * w, srcHostPixels + static_cast<size_t>(y) * sY, w);
		}
		const BYTE* srcUV = srcHostPixels + uvOff;
		BYTE* dstUV = dst + outUvOff;
		if (sUV == w)
		{
			memcpy(dstUV, srcUV, static_cast<size_t>(w) * (h / 2u));
		}
		else
		{
			for (uint32_t y = 0; y < h / 2u; y++)
				memcpy(dstUV + static_cast<size_t>(y) * w, srcUV + static_cast<size_t>(y) * sUV, w);
		}
	}
	else
	{
		if (uvEnd > ring->imgBytes) return false;
		totalBytes = static_cast<VkDeviceSize>(uvEnd);
	}
	VkBuffer srcBuf = s.hostIsDeviceLocal ? s.srcHostBuf.buf : s.srcDevBuf.buf;
	return SubmitRingSlotInternal(ring, vmx, slotIndex, srcBuf, outSY, true,
	                              ring->ctx->encNv12Pipeline, nv21 ? RingInputKind::NV21 : RingInputKind::NV12,
	                              outSUV, outUvOff, totalBytes);
}

// Reads this slot's compact blocks (written by the encode pass, left untouched by the entropy pass)
// into host memory. Used by the CPU entropy fallback when a GPU-coded stream did not fit. It needs
// only this slot's own buffers and command buffer, so it never touches the shared context state:
// no VMX_VulkanPrepare, no device-wide wait, no toggling of the context's entropy mode, and no
// re-read of the caller's source buffer.
static bool RingReadbackCompactBlocks(VMX_VulkanEncodeRing* ring, RingSlot& s)
{
	VMX_VulkanContext* ctx = ring->ctx;
	const VkMemoryPropertyFlags need = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	if (!ring->fbHdrHost.buf &&
	    !AllocBuf(ctx->physDev, ctx->device, ring->hdrBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, need,
	              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, ring->fbHdrHost))
		return false;
	if (!ring->fbAcHost.buf &&
	    !AllocBuf(ctx->physDev, ctx->device, ring->acBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, need,
	              VK_MEMORY_PROPERTY_HOST_CACHED_BIT, true, ring->fbAcHost))
		return false;

	vkResetFences(ctx->device, 1, &s.fence);
	vkResetCommandBuffer(s.cmdBuf, 0);
	VkCommandBufferBeginInfo cbbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(s.cmdBuf, &cbbi);
	VkMemoryBarrier mbRead{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mbRead.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
	mbRead.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	vkCmdPipelineBarrier(s.cmdBuf, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     0, 1, &mbRead, 0, nullptr, 0, nullptr);
	VkBufferCopy hdrCopy{ 0, 0, ring->hdrBytes };
	vkCmdCopyBuffer(s.cmdBuf, s.hdrDevBuf.buf, ring->fbHdrHost.buf, 1, &hdrCopy);
	VkBufferCopy acCopy{ 0, 0, ring->acBytes };
	vkCmdCopyBuffer(s.cmdBuf, s.acDevBuf.buf, ring->fbAcHost.buf, 1, &acCopy);
	VkMemoryBarrier mbHost{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mbHost.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	mbHost.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
	vkCmdPipelineBarrier(s.cmdBuf, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
	                     0, 1, &mbHost, 0, nullptr, 0, nullptr);
	vkEndCommandBuffer(s.cmdBuf);

	VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
	si.commandBufferCount = 1;
	si.pCommandBuffers = &s.cmdBuf;
	{
		std::lock_guard<std::mutex> lk(ctx->queueMtx);
		if (vkQueueSubmit(ctx->queue, 1, &si, s.fence) != VK_SUCCESS) return false;
	}
	if (vkWaitForFences(ctx->device, 1, &s.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
	InvalidateBuf(ctx->device, ring->fbHdrHost);
	InvalidateBuf(ctx->device, ring->fbAcHost);
	return true;
}

int VMX_VulkanEncodeRingWait(VMX_VulkanEncodeRing* ring, VMX_INSTANCE* vmx, int slotIndex,
                             BYTE* dstBitstream, int maxBitstreamLen,
                             bool* outNonOpaque, VMX_VulkanTiming* outTiming)
{
	if (!ring || !vmx || !dstBitstream || maxBitstreamLen <= 0) return 0;
	if (slotIndex < 0 || slotIndex >= static_cast<int>(ring->slots.size())) return 0;
	RingSlot& s = ring->slots[slotIndex];
	if (!s.inFlight) return 0;

	if (vkWaitForFences(ring->ctx->device, 1, &s.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS)
	{
		s.inFlight = false;
		s.workNeedsZero = true;
		return 0;
	}
	s.inFlight = false;
	const double t1 = NowMs();

	InvalidateBuf(ring->ctx->device, s.cursorHostBuf);
	InvalidateBuf(ring->ctx->device, s.lensHostBuf);
	const uint32_t* cursors = static_cast<const uint32_t*>(s.cursorHostBuf.mapped);
	if (outNonOpaque) *outNonOpaque = (cursors[4u * ring->sliceCount] != 0u);

	const uint32_t* lens = static_cast<const uint32_t*>(s.lensHostBuf.mapped);

	// The stream is framed with the quality and DC shift this slot was submitted with, so its header
	// matches what the GPU quantized with. Whatever the caller has set on the instance is put back
	// afterwards, and the bitrate step is then applied to that value (see finishFrame).
	const int callerQuality = VMX_GetQuality(vmx);
	int frameMin = 0, frameMax = 0, minQuality = 0, callerDcShift = 0;
	VMX_GetEncodingParameters(vmx, &frameMin, &frameMax, &minQuality, &callerDcShift);
	VMX_SetQuality(vmx, s.submittedQuality);
	VMX_SetEncodingParameters(vmx, frameMin, frameMax, minQuality, s.submittedDcShift);
	auto finishFrame = [&](int bytes) {
		VMX_SetQuality(vmx, callerQuality);
		VMX_SetEncodingParameters(vmx, frameMin, frameMax, minQuality, callerDcShift);
		// VMX_SaveTo and VMX_SaveFromSliceStreams adjusted the quality the frame was written with; the
		// instance's own quality follows the frames in completion order instead, as VMX_SaveTo does.
		VMX_AdjustBitrate(vmx, bytes);
	};

	if (lens[2u * ring->sliceCount] != 0u)
	{
		// Rare slice stream overflow: work buffer may contain nonzero residue; zero it on next submit.
		s.workNeedsZero = true;
		int fbBytes = 0;
		auto reencodeFromHostSlot = [&]() -> int {
			if (!s.usedHostStaging || !s.srcHostBuf.mapped) return 0;
			InvalidateBuf(ring->ctx->device, s.srcHostBuf);
			BYTE* srcBytes = static_cast<BYTE*>(s.srcHostBuf.mapped);
			VMX_ERR err = VMX_ERR_UNKNOWN;
			if (s.submittedKind == RingInputKind::NV12)
				err = VMX_EncodeNV12(vmx, srcBytes, static_cast<int>(s.submittedStrideY),
				                     srcBytes + s.submittedUvOffset, static_cast<int>(s.submittedStrideUV), 0);
			else if (s.submittedKind == RingInputKind::NV21)
				err = VMX_EncodeNV21(vmx, srcBytes, static_cast<int>(s.submittedStrideY),
				                     srcBytes + s.submittedUvOffset, static_cast<int>(s.submittedStrideUV), 0);
			else
				err = ring->hasAlpha
					? VMX_EncodeBGRA(vmx, srcBytes, ring->width * 4, 0)
					: VMX_EncodeBGRX(vmx, srcBytes, ring->width * 4, 0);
			return (err == VMX_ERR_OK) ? VMX_SaveTo(vmx, dstBitstream, maxBitstreamLen) : 0;
		};
		// On discrete ReBAR VRAM, CPU reads over PCIe BAR MMIO are uncached, so prefer DMA readback of the
		// slot's already-quantized compact blocks into cached host RAM.
		const bool preferHostReencode = s.usedHostStaging && s.srcHostBuf.mapped &&
		                                (!s.hostIsDeviceLocal || ring->ctx->isIntegratedGpu);
		if (preferHostReencode)
		{
			fbBytes = reencodeFromHostSlot();
		}
		else if (RingReadbackCompactBlocks(ring, s))
		{
			// Same CPU entropy path as the context's synchronous encode, fed from this slot's own blocks.
			VMX_HYBRID_PLANE hp[4] = {};
			auto* baseHdr = static_cast<VMX_HYBRID_BLOCK_HDR*>(ring->fbHdrHost.mapped);
			auto* baseAc = static_cast<uint32_t*>(ring->fbAcHost.mapped);
			for (int p = 0; p < ring->planes; p++)
			{
				hp[p] = ring->layout[p];
				hp[p].blocks = baseHdr + ring->hdrBase[p];
				hp[p].acWords = baseAc + ring->acBase[p];
			}
			if (VMX_EncodeFromCompactBlocks(vmx, hp, ring->planes, 0) == VMX_ERR_OK)
				fbBytes = VMX_SaveTo(vmx, dstBitstream, maxBitstreamLen);
		}
		else
		{
			fbBytes = reencodeFromHostSlot();
		}
		finishFrame(fbBytes);
		const double t2 = NowMs();
		if (outTiming)
		{
			outTiming->gpuSubmitWaitMs = t1 - s.submitT0;
			outTiming->cpuEntropyMs = t2 - t1;
			outTiming->totalMs = t2 - s.submitT0;
			outTiming->compactReadOrWriteBytes = 0;
			outTiming->gpuEntropy = false;
			outTiming->gpuShaderMs = -1.0;
			outTiming->gpuEntropyShaderMs = -1.0;
		}
		return fbBytes;
	}

	const BYTE* out = static_cast<const BYTE*>(s.outHostBuf.mapped);
	const size_t dcStride = static_cast<size_t>(ring->dcSliceWords) * 4u;
	const size_t acStride = static_cast<size_t>(ring->acSliceWords) * 4u;
	InvalidateSliceStreams(ring->ctx->device, ring->ctx->nonCoherentAtomSize, s.outHostBuf,
	                       ring->sliceCount, dcStride, acStride, lens);
	size_t readBytes = 0;
	for (uint32_t i = 0; i < 2u * ring->sliceCount; i++) readBytes += lens[i];

	int encodedBytes = VMX_SaveFromSliceStreams(vmx, ring->planes, 0, out, dcStride,
	                                            out + static_cast<size_t>(ring->sliceCount) * dcStride, acStride,
	                                            lens, dstBitstream, maxBitstreamLen);
	finishFrame(encodedBytes);
	const double t2 = NowMs();
	if (outTiming)
	{
		uint64_t tsv[kTsCount] = {};
		const bool ts = s.tsPool != VK_NULL_HANDLE;
		if (ts)
		{
			if (vkGetQueryPoolResults(ring->ctx->device, s.tsPool, 0, 3u, 3u * sizeof(uint64_t), tsv, sizeof(uint64_t),
			                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
				tsv[0] = tsv[1] = tsv[2] = 0;
		}
		outTiming->gpuSubmitWaitMs = t1 - s.submitT0;
		outTiming->cpuEntropyMs = t2 - t1;
		outTiming->totalMs = t2 - s.submitT0;
		outTiming->compactReadOrWriteBytes = readBytes;
		outTiming->gpuEntropy = true;
		outTiming->gpuShaderMs = ts ? TsMs(ring->ctx, tsv[0], tsv[1]) : -1.0;
		outTiming->gpuEntropyShaderMs = ts ? TsMs(ring->ctx, tsv[1], tsv[2]) : -1.0;
	}
	return encodedBytes;
}
