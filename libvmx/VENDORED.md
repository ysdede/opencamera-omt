# Vendored libvmx

`src/` and `vulkan/` come from ysdede/libvmx
commit 06b9a18 on master (prior archive PRs #36-#43, #48, #55, #61, #70-#73:
NEON/AVX2 work, GPU DCT and GPU entropy coding with zero-run fix for rows of
4096+ pixels, single-read input, CPU entropy fallback, SaveTo negative-slice
fix, asynchronous `VMX_VulkanEncodeRing` API, BGRX-to-UYVY byte-pointer fix,
10-bit P216/PA16 GPU encode/decode, faster ARM encode/decode, prepared half-row
pass constants and AC coefficient indexing, and thread cap at runnable CPUs;
plus PR #3: ARM/Android default thread rule `clamp(runnable / 2, 4, 8)` from
720p to 4K; and PR #4: NV12/NV21 encode ring APIs, 32-thread mobile-tuned NV12
shader, non-coherent cached host readback with explicit cache maintenance,
ARM64 10-bit P216/PA16 decode fix, and discrete GPU ReBAR staging).

Local changes on top of that commit:

- `src/thread_tasks.h`: the app's copy (same code as upstream, longer comments)
  with build tag `vmx-thread-task-predicate-wait-p0-17-neon`.
- `src/vmxcodec_common.h`: build tag `vmx-aligned-stride-ownership-p0-17-neon`
  and braces on the free check, so the QA mutants still find their anchors.

The app's own thread cap (ee94099) is gone: upstream has the same one since #61, and
qa/vmx-thread-cap.cpp checks it.

`vulkan/` is built only into the optional `libvmxgpu.so` (API 24+, see
`app/src/main/cpp/CMakeLists.txt`). `libomt.so` opens it with `dlopen` when the
"GPU Encoding (Vulkan, experimental)" setting is on, and encodes on the CPU
whenever the library, the Vulkan device or the frame size is not usable.
