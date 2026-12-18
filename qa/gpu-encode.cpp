/*
 * gpu-encode.cpp — the GPU encode path must send the same bytes the CPU path sends, and must fall
 * back to the CPU for every frame it cannot take.
 *
 * WHAT IS UNDER TEST. Two production Sender objects (libomt/cpp/OMTSender.cpp) side by side, one
 * with setGpuEncode(true). Both encode the same NV12 sequence through the real encodeFrame(); the
 * GPU one loads the real libvmxgpu.so (libomt/cpp/vmxgpu/OMTVmxGpu.cpp + libvmx/vulkan) through the
 * real loader (libomt/cpp/OMTGpuEncode.h), pointed at the build tree by $OMT_VMXGPU_LIB. The codec is
 * the real libvmx, as a shared library, exactly as the APK links it.
 *
 * The sequence is long enough for rate control to move: VMX_SaveTo / VMX_SaveFromSliceStreams adjust
 * the quality from each frame's length, so a GPU path that wrote the same first frame but skipped the
 * rate-control update would drift from the CPU stream within a few frames and fail G2.
 *
 *   G1  the loader finds the library and a Vulkan device, and names it.
 *   G2  1920x1080, padded stride, 709, Default profile: every frame byte-identical, all on the GPU.
 *   G3  1280x720, tight stride, High profile: byte-identical, all on the GPU.
 *   G4  1366x768 (width not a multiple of 16): the GPU refuses, the CPU encodes, bytes identical,
 *       and the refusal is counted and named.
 *   G5  interlaced 1080: never offered to the GPU, encoded on the CPU, bytes identical.
 *   G6  setGpuEncode(false): the context is released and frames go to the CPU.
 *   G7  a library path that does not exist: no GPU, every frame on the CPU, bytes identical, reason named.
 *   G8  a GPU that cannot run GPU entropy coding is refused: camera frames start in RAM, where the GPU
 *       path with CPU entropy coding was measured slower than the CPU encoder in every case.
 *   G9  NV21 (VU-ordered chroma, 0a956eb's Camera2 fast path): every frame byte-identical to the CPU's
 *       VMX_EncodeNV21, all on the GPU; and that stream equals the NV12 stream of the same picture with
 *       each Cb,Cr pair swapped, so a GPU that ignored the NV21 flag could not match it by accident.
 *
 * On a host this normally runs on lavapipe (Mesa's CPU Vulkan). That proves the bytes, not the speed:
 * the timings it prints are not GPU timings and are not reported as such.
 *
 * Build + run: bash qa/gpu-host.sh
 */
#define private public     // test seam: createEncoder()/encodeFrame()/encodeBuffer_ are private
#define protected public
#include "OMTSender.h"
#undef private
#undef protected
#include "OMTProtocol.h"
#include "OMTGpuEncode.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace omt;

static int failures = 0;
static void ok(bool cond, const std::string& what) {
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", what.c_str());
    if (!cond) ++failures;
}

// A frame with structure and motion, plus noise, so the coefficients and the per-frame lengths move.
static void fillNv12(std::vector<uint8_t>& buf, int w, int h, int stride, int frame) {
    buf.assign((size_t)stride * h + (size_t)stride * (h / 2), 0xEE);   // 0xEE in the row padding
    uint32_t rng = 0x9E3779B9u ^ (uint32_t)frame * 2654435761u;
    for (int y = 0; y < h; ++y) {
        uint8_t* row = buf.data() + (size_t)y * stride;
        for (int x = 0; x < w; ++x) {
            rng = rng * 1664525u + 1013904223u;
            int v = ((x + frame * 7) * 255 / (w + 1)) ^ ((y * 3 + frame) & 0x3F);
            v += (int)(rng >> 28) - 8;
            row[x] = (uint8_t)(v < 16 ? 16 : v > 235 ? 235 : v);
        }
    }
    uint8_t* uv = buf.data() + (size_t)stride * h;
    for (int y = 0; y < h / 2; ++y) {
        uint8_t* row = uv + (size_t)y * stride;
        for (int x = 0; x < w; x += 2) {
            row[x] = (uint8_t)(128 + ((x + frame * 3) % 64) - 32);
            row[x + 1] = (uint8_t)(128 + ((y * 2 - frame) % 48));
        }
    }
}

static MediaFrame makeFrame(std::vector<uint8_t>& buf, int w, int h, int stride, int cs, int flags,
                            int codec = Codec::NV12) {
    MediaFrame f{};
    f.data = buf.data();
    f.width = w; f.height = h; f.stride = stride;
    // Exactly what validateFrame() charges for NV12: the last chroma row only `width` bytes long.
    f.dataLength = stride * h + stride * (h / 2 - 1) + w;
    f.codec = codec;
    f.frameRateN = 30; f.frameRateD = 1;
    f.aspectRatio = (float)w / (float)h;
    f.flags = flags;
    f.colorSpace = cs;
    f.timestamp = 0;
    return f;
}

struct RunResult { int frames = 0; int identical = 0; int firstMismatch = -1; };

static RunResult compare(Sender& cpu, Sender& gpu, int w, int h, int stride, int cs, int flags, int n,
                         int codec = Codec::NV12) {
    RunResult r;
    std::string why;
    if (!cpu.createEncoder(w, h, 30, cs, why) || !gpu.createEncoder(w, h, 30, cs, why)) {
        std::printf("  createEncoder failed: %s\n", why.c_str());
        return r;
    }
    std::vector<uint8_t> buf;
    for (int i = 0; i < n; ++i) {
        fillNv12(buf, w, h, stride, i);
        MediaFrame f = makeFrame(buf, w, h, stride, cs, flags, codec);
        int a = cpu.encodeFrame(f);
        std::vector<uint8_t> ca(cpu.encodeBuffer_.begin(), cpu.encodeBuffer_.begin() + (a > 0 ? a : 0));
        int b = gpu.encodeFrame(f);
        ++r.frames;
        bool same = a > 0 && a == b && std::memcmp(ca.data(), gpu.encodeBuffer_.data(), (size_t)a) == 0;
        if (same) ++r.identical;
        else if (r.firstMismatch < 0) {
            r.firstMismatch = i;
            std::printf("  frame %d: cpu %d bytes, gpu-sender %d bytes\n", i, a, b);
        }
    }
    return r;
}

static SenderConfig cfg(const char* name, Quality q) {
    SenderConfig c;
    c.name = name;
    c.port = 0;
    c.quality = q;
    return c;
}

int main() {
    const char* lib = std::getenv("OMT_VMXGPU_LIB");
    std::printf("== gpu-encode (OMT_VMXGPU_LIB=%s) ==\n", lib ? lib : "(unset)");

    {
        std::string why;
        auto g = GpuEncoder::create(why);
        ok(g != nullptr, "G1: libvmxgpu.so loads and finds a Vulkan 1.1 device" +
                         (g ? " ('" + g->deviceName() + "')" : " — " + why));
        if (!g) { std::printf("RESULT: FAIL (%d)\n", failures + 1); return 1; }
    }

    {
        Sender cpu(cfg("qa-cpu", Quality::Default)), gpu(cfg("qa-gpu", Quality::Default));
        gpu.setGpuEncode(true);
        RunResult r = compare(cpu, gpu, 1920, 1080, 1984, 709, 0, 60);
        EncodePathInfo p = gpu.encodePathInfo();
        ok(r.frames == 60 && r.identical == 60,
           "G2: 1920x1080 stride 1984: " + std::to_string(r.identical) + "/60 frames byte-identical");
        ok(p.gpuFrames == 60 && p.gpuFallbacks == 0 && p.lastPath == 2 && p.gpuActive,
           "G2: all 60 encoded by the GPU (gpu " + std::to_string(p.gpuFrames) + ", cpu " +
               std::to_string(p.cpuFrames) + ", fallbacks " + std::to_string(p.gpuFallbacks) + ")");
        EncodePathInfo c = cpu.encodePathInfo();
        std::printf("  info only (not GPU speed on a software device): last encode cpu %.2f ms, "
                    "gpu-path %.2f ms (upload %.2f ms)\n", c.lastEncodeMs, p.lastEncodeMs, p.lastUploadMs);

        // G3 on the same pair: a size change re-creates the encoders and must keep the GPU context.
        Sender cpuH(cfg("qa-cpu-h", Quality::High)), gpuH(cfg("qa-gpu-h", Quality::High));
        gpuH.setGpuEncode(true);
        r = compare(cpuH, gpuH, 1280, 720, 1280, 709, 0, 40);
        p = gpuH.encodePathInfo();
        ok(r.identical == 40 && p.gpuFrames == 40,
           "G3: 1280x720 High: " + std::to_string(r.identical) + "/40 identical, " +
               std::to_string(p.gpuFrames) + " on the GPU");

        r = compare(cpu, gpu, 1920, 1080, 1920, 601, 0, 10);
        p = gpu.encodePathInfo();
        ok(r.identical == 10 && p.gpuFrames == 70,
           "G3b: colour-space change on the same sender re-creates the encoder, still identical on the GPU");

        // G4: width not a multiple of 16.
        r = compare(cpu, gpu, 1366, 768, 1408, 709, 0, 10);
        p = gpu.encodePathInfo();
        ok(r.identical == 10, "G4: 1366x768: " + std::to_string(r.identical) + "/10 identical");
        ok(p.gpuFrames == 70 && p.gpuFallbacks == 10 && p.lastPath == 1 &&
               p.gpuNote.find("1366x768") != std::string::npos,
           "G4: the GPU refused it, the CPU encoded all 10, and the note says why ('" + p.gpuNote + "')");

        // G5: interlaced 1080 goes to the CPU without asking the GPU. Its own pair: a libvmx instance
        // that has encoded interlaced frames encodes later progressive frames differently from a
        // fresh one (CPU-only behaviour, seen with no GPU involved), so it must not share G6's.
        {
            Sender cpuI(cfg("qa-cpu-i", Quality::Default)), gpuI(cfg("qa-gpu-i", Quality::Default));
            gpuI.setGpuEncode(true);
            r = compare(cpuI, gpuI, 1920, 1080, 1920, 709, VideoFlags::Interlaced, 6);
            p = gpuI.encodePathInfo();
            ok(r.identical == 6 && p.gpuFrames == 0 && p.cpuFrames == 6 && p.lastPath == 1,
               "G5: interlaced 1080: CPU-encoded and identical (" + std::to_string(r.identical) + "/6)");
        }

        // G6: switching it off releases the context.
        gpu.setGpuEncode(false);
        r = compare(cpu, gpu, 1920, 1080, 1920, 709, 0, 5);
        p = gpu.encodePathInfo();
        ok(!p.gpuActive && !p.gpuRequested && p.gpuFrames == 70 && r.identical == 5,
           "G6: setGpuEncode(false) releases the GPU and encodes on the CPU");
        gpu.setGpuEncode(true);
        r = compare(cpu, gpu, 1920, 1080, 1920, 709, 0, 5);
        p = gpu.encodePathInfo();
        ok(p.gpuActive && p.gpuFrames == 75 && r.identical == 5, "G6: and switching it back on uses the GPU again");
    }

    {
        setenv("OMT_VMXGPU_LIB", "/nonexistent/libvmxgpu.so", 1);
        Sender cpu(cfg("qa-cpu-7", Quality::Default)), gpu(cfg("qa-gpu-7", Quality::Default));
        gpu.setGpuEncode(true);
        RunResult r = compare(cpu, gpu, 1920, 1080, 1920, 709, 0, 5);
        EncodePathInfo p = gpu.encodePathInfo();
        ok(r.identical == 5 && p.gpuFrames == 0 && p.cpuFrames == 5 && !p.gpuActive &&
               p.gpuNote.find("cannot load") != std::string::npos,
           "G7: no library: CPU encode, identical, reason named ('" + p.gpuNote + "')");
        if (lib) setenv("OMT_VMXGPU_LIB", lib, 1);
    }

    {
        setenv("OMT_VMXGPU_QA_NO_GPU_ENTROPY", "1", 1);
        Sender cpu(cfg("qa-cpu-8", Quality::Default)), gpu(cfg("qa-gpu-8", Quality::Default));
        gpu.setGpuEncode(true);
        RunResult r = compare(cpu, gpu, 1920, 1080, 1920, 709, 0, 5);
        EncodePathInfo p = gpu.encodePathInfo();
        ok(r.identical == 5 && p.gpuFrames == 0 && p.cpuFrames == 5 && !p.gpuActive &&
               p.gpuNote.find("GPU entropy") != std::string::npos,
           "G8: no GPU entropy coding: the GPU is refused, CPU encode, identical ('" + p.gpuNote + "')");
        unsetenv("OMT_VMXGPU_QA_NO_GPU_ENTROPY");
    }

    {
        const int w = 1920, h = 1080, stride = 1984, n = 20;
        Sender cpu(cfg("qa-cpu-9", Quality::Default)), gpu(cfg("qa-gpu-9", Quality::Default));
        gpu.setGpuEncode(true);
        RunResult r = compare(cpu, gpu, w, h, stride, 709, 0, n, Codec::NV21);
        EncodePathInfo p = gpu.encodePathInfo();
        ok(r.frames == n && r.identical == n && p.gpuFrames == n && p.gpuFallbacks == 0,
           "G9: NV21 1920x1080 stride 1984: " + std::to_string(r.identical) + "/" + std::to_string(n) +
               " byte-identical to the CPU, " + std::to_string(p.gpuFrames) + " on the GPU");

        // The CPU's NV21 stream must be the NV12 stream of the swapped picture, otherwise the line
        // above would only prove two encoders agree with each other.
        Sender a(cfg("qa-cpu-9a", Quality::Default)), b(cfg("qa-cpu-9b", Quality::Default));
        std::string why;
        int same = 0;
        if (a.createEncoder(w, h, 30, 709, why) && b.createEncoder(w, h, 30, 709, why)) {
            std::vector<uint8_t> buf;
            for (int i = 0; i < 5; ++i) {
                fillNv12(buf, w, h, stride, i);
                std::vector<uint8_t> vu = buf;
                for (int row = 0; row < h / 2; ++row)
                    for (int c = 0; c + 1 < w; c += 2)
                        std::swap(vu[(size_t)stride * h + (size_t)row * stride + c],
                                  vu[(size_t)stride * h + (size_t)row * stride + c + 1]);
                MediaFrame f12 = makeFrame(buf, w, h, stride, 709, 0, Codec::NV12);
                MediaFrame f21 = makeFrame(vu, w, h, stride, 709, 0, Codec::NV21);
                int x = a.encodeFrame(f12);
                int y = b.encodeFrame(f21);
                if (x > 0 && x == y && std::memcmp(a.encodeBuffer_.data(), b.encodeBuffer_.data(), (size_t)x) == 0)
                    ++same;
            }
        }
        ok(same == 5, "G9: NV21 of the swapped picture encodes to the same bytes as NV12 (" +
                          std::to_string(same) + "/5)");
    }

    std::printf("RESULT: %s (%d failure%s)\n", failures ? "FAIL" : "PASS", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
