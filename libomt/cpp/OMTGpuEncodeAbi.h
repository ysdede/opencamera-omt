/*
 * OMTGpuEncodeAbi.h — the C ABI between libomt and libvmxgpu.so.
 *
 * libvmxgpu.so (libomt/cpp/vmxgpu/OMTVmxGpu.cpp) wraps libvmx's Vulkan compute encoder
 * (libvmx/vulkan/vmx_vulkan.cpp). libomt never links it: Sender loads it with dlopen() the first
 * time a GPU encode is requested (see OMTGpuEncode.h). That keeps three things true:
 *   - the app's minSdk stays 21: libvulkan.so only exists from API 24, and only libvmxgpu.so needs it;
 *   - a phone with no usable Vulkan 1.1 device, or no libvmxgpu.so at all, encodes on the CPU exactly
 *     as before;
 *   - the host QA suite, which never builds libvmxgpu.so, compiles OMTSender.cpp unchanged.
 *
 * Plain C types only, so the two sides can be built by different targets. Bump
 * OMT_VMXGPU_ABI_VERSION on any change to these signatures or to OmtVmxGpuTiming; the loader refuses
 * a library that reports another version and stays on the CPU.
 */
#ifndef OMT_GPU_ENCODE_ABI_H
#define OMT_GPU_ENCODE_ABI_H

#include <stdint.h>

#define OMT_VMXGPU_ABI_VERSION 1

#ifdef __cplusplus
extern "C" {
#endif

struct VMX_INSTANCE;
typedef struct OmtVmxGpu OmtVmxGpu;

typedef struct OmtVmxGpuTiming {
    double uploadMs;            /* CPU copy of the NV12 frame into the GPU-visible input buffer */
    double encodeMs;            /* GPU passes + frame write, as libvmx reports it (totalMs) */
    double gpuShaderMs;         /* DCT/quant pass from GPU timestamps, -1 when not available */
    double gpuEntropyShaderMs;  /* entropy pass from GPU timestamps, -1 when not available */
    int gpuEntropy;             /* 1 when the entropy coding ran on the GPU for this frame */
} OmtVmxGpuTiming;

typedef int (*omt_vmxgpu_abi_version_fn)(void);
/* Returns NULL when no Vulkan 1.1 device is usable; `why` (may be NULL) gets the reason. */
typedef OmtVmxGpu* (*omt_vmxgpu_create_fn)(char* why, int whyLen);
typedef void (*omt_vmxgpu_destroy_fn)(OmtVmxGpu* gpu);
typedef const char* (*omt_vmxgpu_device_name_fn)(OmtVmxGpu* gpu);
/*
 * Encode one semi-planar 4:2:0 frame (Y plane at src, interleaved chroma at src + uvOffset; NV21 when
 * nv21 != 0) with `vmx`, and write the finished VMX frame to dst, as VMX_EncodeNV12 + VMX_SaveTo
 * would (same bytes, same rate-control update). srcBytes is how many bytes starting at src may be
 * read. Returns the frame length, or 0 when this frame was not encoded (unsupported size, device
 * error, buffer too small) — the caller then encodes it on the CPU; `vmx` is left as it was.
 */
typedef int (*omt_vmxgpu_encode_420sp_fn)(OmtVmxGpu* gpu, struct VMX_INSTANCE* vmx,
                                          const uint8_t* src, uint32_t srcBytes,
                                          uint32_t strideY, uint32_t strideUV, uint32_t uvOffset,
                                          int nv21, uint8_t* dst, int dstCap,
                                          OmtVmxGpuTiming* timing);

#ifdef __cplusplus
}
#endif

#endif /* OMT_GPU_ENCODE_ABI_H */
