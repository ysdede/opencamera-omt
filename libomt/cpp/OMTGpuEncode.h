/*
 * OMTGpuEncode.h — loads libvmxgpu.so on demand and holds one GPU encoder context.
 *
 * Header-only on purpose: OMTSender.cpp is the only user, and every host QA build that compiles
 * OMTSender.cpp keeps working without a new source file in its command line. Nothing here links
 * against Vulkan or libvmxgpu.so; when the library or a usable device is missing, create() returns
 * null with the reason and the sender stays on the CPU.
 *
 * Library lookup: $OMT_VMXGPU_LIB when set (host tests point it at a build-tree path), otherwise the
 * soname "libvmxgpu.so", which on Android resolves from the app's own native library directory.
 */
#ifndef OMT_GPU_ENCODE_H
#define OMT_GPU_ENCODE_H

#include "OMTGpuEncodeAbi.h"

#include <dlfcn.h>
#include <cstdlib>
#include <memory>
#include <string>

namespace omt {

class GpuEncoder {
public:
    // Returns null when the library cannot be loaded, reports another ABI version, or finds no usable
    // Vulkan 1.1 device. `why` says which.
    static std::unique_ptr<GpuEncoder> create(std::string& why) {
        const char* override = std::getenv("OMT_VMXGPU_LIB");
        const char* path = (override && *override) ? override : "libvmxgpu.so";
        void* lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            const char* e = dlerror();
            why = std::string("cannot load ") + path + ": " + (e ? e : "unknown error");
            return nullptr;
        }
        std::unique_ptr<GpuEncoder> g(new GpuEncoder(lib));
        auto ver = reinterpret_cast<omt_vmxgpu_abi_version_fn>(dlsym(lib, "omt_vmxgpu_abi_version"));
        g->create_ = reinterpret_cast<omt_vmxgpu_create_fn>(dlsym(lib, "omt_vmxgpu_create"));
        g->destroy_ = reinterpret_cast<omt_vmxgpu_destroy_fn>(dlsym(lib, "omt_vmxgpu_destroy"));
        g->name_ = reinterpret_cast<omt_vmxgpu_device_name_fn>(dlsym(lib, "omt_vmxgpu_device_name"));
        g->encode_ = reinterpret_cast<omt_vmxgpu_encode_420sp_fn>(dlsym(lib, "omt_vmxgpu_encode_420sp"));
        if (!ver || !g->create_ || !g->destroy_ || !g->name_ || !g->encode_) {
            why = std::string(path) + " is missing an entry point";
            return nullptr;
        }
        if (ver() != OMT_VMXGPU_ABI_VERSION) {
            why = std::string(path) + " has ABI version " + std::to_string(ver()) + ", expected " +
                  std::to_string(OMT_VMXGPU_ABI_VERSION);
            return nullptr;
        }
        char buf[256] = {0};
        g->gpu_ = g->create_(buf, (int)sizeof(buf));
        if (!g->gpu_) {
            why = buf[0] ? buf : "no usable GPU";
            return nullptr;
        }
        g->deviceName_ = g->name_(g->gpu_);
        return g;
    }

    ~GpuEncoder() {
        if (gpu_ && destroy_) destroy_(gpu_);
        // libvmxgpu.so stays mapped: dlclose() of a library holding a Vulkan driver is not worth the
        // risk on drivers that leave threads or atexit handlers behind, and the handle is reused by
        // the next dlopen() of the same path anyway.
    }

    const std::string& deviceName() const { return deviceName_; }

    int encode420sp(VMX_INSTANCE* vmx, const uint8_t* src, uint32_t srcBytes, uint32_t strideY,
                    uint32_t strideUV, uint32_t uvOffset, bool nv21, uint8_t* dst, int dstCap,
                    OmtVmxGpuTiming* timing) {
        return encode_(gpu_, vmx, src, srcBytes, strideY, strideUV, uvOffset, nv21 ? 1 : 0, dst,
                       dstCap, timing);
    }

    GpuEncoder(const GpuEncoder&) = delete;
    GpuEncoder& operator=(const GpuEncoder&) = delete;

private:
    explicit GpuEncoder(void* lib) : lib_(lib) {}

    void* lib_ = nullptr;
    OmtVmxGpu* gpu_ = nullptr;
    omt_vmxgpu_create_fn create_ = nullptr;
    omt_vmxgpu_destroy_fn destroy_ = nullptr;
    omt_vmxgpu_device_name_fn name_ = nullptr;
    omt_vmxgpu_encode_420sp_fn encode_ = nullptr;
    std::string deviceName_;
};

} // namespace omt

#endif // OMT_GPU_ENCODE_H
