# Vendored libvmx

`src/` and `vulkan/` come from ysdede/libvmx, branch `bench/gpu-stack`,
commit 365984e (libvmx PRs #36, #37 and #38 stacked: NEON/AVX2 work,
GPU DCT, GPU entropy coding, single-read input).

Local changes on top of that commit:

- `src/vmxcodec.cpp`: the app's encoder thread cap (`VMX_AvailableCpuCount`,
  from ee94099) is re-applied before `CreateTasks`, so the encoder never
  starts more workers than the CPUs this process may run on.
- `src/thread_tasks.h`: build tag `VMX_ThreadTaskBuildTag` so provenance
  shows which task-pool revision is in a .so.

`vulkan/` is built only into the optional `libvmxgpu.so` (API 24+, see
`app/src/main/cpp/CMakeLists.txt`). `libomt.so` opens it with `dlopen` when the
"GPU Encoding (Vulkan, experimental)" setting is on, and encodes on the CPU
whenever the library, the Vulkan device or the frame size is not usable.
