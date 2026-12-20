# Vendored libvmx

`src/` and `vulkan/` come from ysdede/libvmx
commit bc087aa on master (libvmx PRs #36, #37 and #38: NEON/AVX2 work,
GPU DCT, GPU entropy coding with the zero-run fix for rows of 4096+ pixels,
single-read input, and CPU entropy on GPUs without 256-thread workgroups;
#39: the SaveTo negative-slice-length fix; #41: the asynchronous
`VMX_VulkanEncodeRing` API, which the app does not use yet; #42: the BGRX-to-UYVY
byte-pointer fix; #43: 10-bit P216/PA16 GPU encode and decode, which the camera
path does not use; #55, #61, #70, #71, #72 and #73: faster ARM encode and decode,
the fix for very long zero runs, up to 8 threads from 720p on ARM, a thread cap at
the CPUs this process may run on, prepared half-row pass constants, and AC coefficient
indexing in the 8-bit ARM encoder; #48: NEON BGRA conversion, which the camera path
does not use).

Local changes on top of that commit:

- `src/thread_tasks.h`: the app's copy (same code as upstream, longer comments)
  with build tag `vmx-thread-task-predicate-wait-p0-16-neon`.
- `src/vmxcodec_common.h`: build tag `vmx-aligned-stride-ownership-p0-16-neon`
  and braces on the free check, so the QA mutants still find their anchors.

The app's own thread cap (ee94099) is gone: upstream has the same one since #61, and
qa/vmx-thread-cap.cpp checks it.

`vulkan/` is built only into the optional `libvmxgpu.so` (API 24+, see
`app/src/main/cpp/CMakeLists.txt`). `libomt.so` opens it with `dlopen` when the
"GPU Encoding (Vulkan, experimental)" setting is on, and encodes on the CPU
whenever the library, the Vulkan device or the frame size is not usable.
