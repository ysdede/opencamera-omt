/*
 * OMTVmxGpu.cpp — libvmxgpu.so: libvmx's Vulkan NV12/NV21 encoder behind the C ABI in
 * ../OMTGpuEncodeAbi.h.
 *
 * Built only for Android API 24+ devices' use (it links libvulkan.so), loaded by libomt with dlopen,
 * and never required: every failure here returns NULL or 0 and the sender encodes on the CPU.
 *
 * The camera frame arrives in ordinary CPU memory. It is copied once into a Vulkan buffer the GPU can
 * read; on a phone that buffer is the same physical memory (unified memory), so the GPU reads it
 * where the CPU wrote it, with no second transfer. On a desktop GPU the driver may place it in system
 * memory and the shader reads it over PCIe; that is fine for the host bit-exactness check but is not
 * what the phone measures. Zero-copy import of the camera's AHardwareBuffer is a possible next step.
 */
#include "../OMTGpuEncodeAbi.h"

#include "vmxcodec.h"
#include "vmx_vulkan.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(__ANDROID__)
#include <android/log.h>
#define GPU_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "OMTVmxGpu", __VA_ARGS__)
#define GPU_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "OMTVmxGpu", __VA_ARGS__)
#else
#define GPU_LOGI(...) do { fprintf(stderr, "[OMTVmxGpu] " __VA_ARGS__); fputc('\n', stderr); } while (0)
#define GPU_LOGW(...) do { fprintf(stderr, "[OMTVmxGpu] " __VA_ARGS__); fputc('\n', stderr); } while (0)
#endif

#define OMT_VMXGPU_EXPORT extern "C" __attribute__((visibility("default")))

struct OmtVmxGpu {
    VMX_VulkanContext* ctx = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer inBuf = VK_NULL_HANDLE;
    VkDeviceMemory inMem = VK_NULL_HANDLE;
    void* inMapped = nullptr;
    VkDeviceSize inSize = 0;
    bool inDeviceLocal = false;
};

static double NowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static void SetWhy(char* why, int whyLen, const char* text) {
    if (why && whyLen > 0) snprintf(why, (size_t)whyLen, "%s", text);
}

static void FreeInput(OmtVmxGpu* g) {
    if (!g->device) return;
    if (g->inBuf || g->inMem) vkDeviceWaitIdle(g->device);
    if (g->inMapped) { vkUnmapMemory(g->device, g->inMem); g->inMapped = nullptr; }
    if (g->inBuf) { vkDestroyBuffer(g->device, g->inBuf, nullptr); g->inBuf = VK_NULL_HANDLE; }
    if (g->inMem) { vkFreeMemory(g->device, g->inMem, nullptr); g->inMem = VK_NULL_HANDLE; }
    g->inSize = 0;
}

// A storage buffer the CPU can write and the shader can read. Device-local + host-visible first
// (unified memory on a phone, ReBAR on a desktop), plain host-visible otherwise.
static bool EnsureInput(OmtVmxGpu* g, VkDeviceSize need) {
    // The shader reads 32-bit words, so the last word of a frame whose size is not a multiple of 4
    // must still be inside the buffer.
    need = (need + 15) & ~(VkDeviceSize)15;
    if (g->inBuf && g->inSize >= need) return true;
    FreeInput(g);
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkMemoryPropertyFlags hostVis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    bool local = true;
    if (!VMX_VulkanCreateBuffer(g->ctx, need, usage, hostVis | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &g->inBuf, &g->inMem)) {
        local = false;
        if (!VMX_VulkanCreateBuffer(g->ctx, need, usage, hostVis, &g->inBuf, &g->inMem)) {
            g->inBuf = VK_NULL_HANDLE;
            g->inMem = VK_NULL_HANDLE;
            return false;
        }
    }
    if (vkMapMemory(g->device, g->inMem, 0, VK_WHOLE_SIZE, 0, &g->inMapped) != VK_SUCCESS) {
        g->inMapped = nullptr;
        FreeInput(g);
        return false;
    }
    g->inSize = need;
    GPU_LOGI("input buffer %llu bytes, %s", (unsigned long long)need,
             local ? "device-local + host-visible (unified memory)" : "host-visible");
    g->inDeviceLocal = local;
    return true;
}

OMT_VMXGPU_EXPORT int omt_vmxgpu_abi_version(void) { return OMT_VMXGPU_ABI_VERSION; }

OMT_VMXGPU_EXPORT OmtVmxGpu* omt_vmxgpu_create(char* why, int whyLen) {
    OmtVmxGpu* g = new (std::nothrow) OmtVmxGpu();
    if (!g) { SetWhy(why, whyLen, "out of memory"); return nullptr; }
    g->ctx = VMX_VulkanCreateStandalone(-1);
    if (!g->ctx) {
        SetWhy(why, whyLen, "no Vulkan 1.1 compute device");
        delete g;
        return nullptr;
    }
    // The camera frame is in CPU memory. Measured on desktop GPUs (Dec 17), the GPU path with CPU
    // entropy coding is 2.1-2.2x slower than the plain CPU encoder for frames that start in RAM, in
    // every case tried; only GPU entropy coding pays for the trip (12-17x less CPU time). So a GPU
    // whose limits cannot run the entropy shader (256 invocations per workgroup, 5 storage buffers)
    // is refused here and the sender stays on the CPU encoder.
    // QA seam (qa/gpu-encode.cpp G8): behave like a GPU without the entropy shader's limits.
    if (getenv("OMT_VMXGPU_QA_NO_GPU_ENTROPY")) VMX_VulkanSetGpuEntropy(g->ctx, false);
    if (!VMX_VulkanGetGpuEntropy(g->ctx)) {
        char text[256];
        snprintf(text, sizeof(text), "%s cannot run GPU entropy coding (needs 256-thread workgroups and "
                 "5 storage buffers); the CPU encoder is faster for camera frames",
                 VMX_VulkanDeviceName(g->ctx));
        GPU_LOGW("%s", text);
        SetWhy(why, whyLen, text);
        VMX_VulkanDestroy(g->ctx);
        delete g;
        return nullptr;
    }
    g->device = VMX_VulkanGetDevice(g->ctx);
    GPU_LOGI("Vulkan device: %s (GPU entropy coding on)", VMX_VulkanDeviceName(g->ctx));
    return g;
}

OMT_VMXGPU_EXPORT void omt_vmxgpu_destroy(OmtVmxGpu* g) {
    if (!g) return;
    FreeInput(g);
    if (g->ctx) VMX_VulkanDestroy(g->ctx);
    delete g;
}

OMT_VMXGPU_EXPORT const char* omt_vmxgpu_device_name(OmtVmxGpu* g) {
    return (g && g->ctx) ? VMX_VulkanDeviceName(g->ctx) : "";
}

OMT_VMXGPU_EXPORT int omt_vmxgpu_encode_420sp(OmtVmxGpu* g, VMX_INSTANCE* vmx,
                                             const uint8_t* src, uint32_t srcBytes,
                                             uint32_t strideY, uint32_t strideUV, uint32_t uvOffset,
                                             int nv21, uint8_t* dst, int dstCap,
                                             OmtVmxGpuTiming* timing) {
    if (timing) {
        timing->uploadMs = 0; timing->encodeMs = 0;
        timing->gpuShaderMs = -1; timing->gpuEntropyShaderMs = -1; timing->gpuEntropy = 0;
    }
    if (!g || !g->ctx || !vmx || !src || srcBytes == 0 || !dst || dstCap <= 0) return 0;
    // Prepare refuses the sizes the shaders cannot encode bit-exactly (width % 16 != 0); the encode
    // itself refuses an odd height. Both return 0 here and the frame goes to the CPU.
    if (VMX_VulkanPrepare(g->ctx, vmx, false) != VMX_ERR_OK) return 0;
    if (!EnsureInput(g, srcBytes)) return 0;

    const double t0 = NowMs();
    memcpy(g->inMapped, src, srcBytes);
    const double t1 = NowMs();

    VMX_VulkanTiming vt{};
    int n = nv21
        ? VMX_VulkanEncodeNV21FromDeviceBuffer(g->ctx, vmx, g->inBuf, strideY, strideUV, uvOffset,
                                               dst, dstCap, &vt)
        : VMX_VulkanEncodeNV12FromDeviceBuffer(g->ctx, vmx, g->inBuf, strideY, strideUV, uvOffset,
                                               dst, dstCap, &vt);
    if (timing) {
        timing->uploadMs = t1 - t0;
        timing->encodeMs = vt.totalMs;
        timing->gpuShaderMs = vt.gpuShaderMs;
        timing->gpuEntropyShaderMs = vt.gpuEntropyShaderMs;
        timing->gpuEntropy = vt.gpuEntropy ? 1 : 0;
    }
    return n > 0 ? n : 0;
}
