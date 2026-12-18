# Vendored libvmx

`src/` and `vulkan/` come from ysdede/libvmx
commit 953dc37 on master (libvmx PRs #36, #37 and #38: NEON/AVX2 work,
GPU DCT, GPU entropy coding with the zero-run fix for rows of 4096+ pixels,
single-read input, and CPU entropy on GPUs without 256-thread workgroups;
#39: the SaveTo negative-slice-length fix; #41: the asynchronous
`VMX_VulkanEncodeRing` API, which the app does not use yet; #42: the BGRX-to-UYVY
byte-pointer fix; #43: 10-bit P216/PA16 GPU encode and decode, which the camera
path does not use).

Local changes on top of that commit:

- `src/vmxcodec.cpp`: the app's encoder thread cap (`VMX_AvailableCpuCount`,
  from ee94099) is re-applied before `CreateTasks`, so the encoder never
  starts more workers than the CPUs this process may run on.
- `src/vmxcodec.cpp`: `CHECKBUFF_SAVE` is the same check as upstream (#39,
  which came from this app's copy) and keeps the app's longer comment.
  qa/vmx-saveto-contract.cpp C2 covers it under ASan.
- `src/thread_tasks.h`: the app's copy (same code as upstream, longer comments)
  with build tag `vmx-thread-task-predicate-wait-p0-13-gpustack`.
- `src/vmxcodec_common.h`: build tag `vmx-aligned-stride-ownership-p0-13-gpustack`
  and braces on the free check, so the QA mutants still find their anchors.

`vulkan/` is built only into the optional `libvmxgpu.so` (API 24+, see
`app/src/main/cpp/CMakeLists.txt`). `libomt.so` opens it with `dlopen` when the
"GPU Encoding (Vulkan, experimental)" setting is on, and encodes on the CPU
whenever the library, the Vulkan device or the frame size is not usable.
