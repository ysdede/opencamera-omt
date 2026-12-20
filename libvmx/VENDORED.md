# Vendored libvmx

`src/` and `vulkan/` come from ysdede/libvmx
commit b7e31bb on master (libvmx PRs #36, #37 and #38: NEON/AVX2 work,
GPU DCT, GPU entropy coding with the zero-run fix for rows of 4096+ pixels,
single-read input, and CPU entropy on GPUs without 256-thread workgroups;
#39: the SaveTo negative-slice-length fix; #41: the asynchronous
`VMX_VulkanEncodeRing` API, which the app does not use yet; #42: the BGRX-to-UYVY
byte-pointer fix; #43: 10-bit P216/PA16 GPU encode and decode, which the camera
path does not use; #55, #61, #70 and #71: faster ARM encode and decode, the fix for very
long zero runs, up to 8 threads from 720p on ARM, and a thread cap at the CPUs this
process may run on; #48: NEON BGRA conversion, which the camera path does not use).

ysdede/libvmx was published again on 2026-12-20 with new commit ids. The ids here are the new
ones. The PR numbers are from the repository before that, also in the comments of this copy.

Local changes on top of that commit:

- `src/thread_tasks.h`: the app's copy (same code as upstream, longer comments)
  with build tag `vmx-thread-task-predicate-wait-p0-15-neon`.
- `src/vmxcodec_common.h`: build tag `vmx-aligned-stride-ownership-p0-15-neon`
  and braces on the free check, so the QA mutants still find their anchors.

The app's own thread cap (ee94099) is gone: upstream has the same one since #61, and
qa/vmx-thread-cap.cpp checks it.

`vulkan/` is built only into the optional `libvmxgpu.so` (API 24+, see
`app/src/main/cpp/CMakeLists.txt`). `libomt.so` opens it with `dlopen` when the
"GPU Encoding (Vulkan, experimental)" setting is on, and encodes on the CPU
whenever the library, the Vulkan device or the frame size is not usable.
