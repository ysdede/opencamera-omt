#!/usr/bin/env bash
# gpu-host.sh — build libvmx.so + libvmxgpu.so for the host and run qa/gpu-encode.cpp.
#
# Needs a Vulkan 1.1 loader and device: a real GPU, or Mesa's lavapipe (apt: mesa-vulkan-drivers
# libvulkan-dev). Separate from build-host.sh because that suite must run on machines with no Vulkan.
# On lavapipe this proves the bytes, not the speed.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$(mktemp -d)}; mkdir -p "$OUT"
CXX=${CXX:-clang++}
case "$($CXX --version 2>/dev/null | head -1)" in *clang*) DECLEXT="-fms-extensions -fdeclspec";; *) DECLEXT="";; esac
SAN=${SAN:--fsanitize=address}
FLAGS="-std=c++17 -O1 -g -fPIC -pthread $DECLEXT $SAN"

echo "== building into $OUT with $CXX =="
# libvmx exactly as the x86_64 APK builds it: SSE4.1 floor, AVX2 only in its own TU.
$CXX $FLAGS -msse4.1 -c -I"$ROOT/libvmx/src" "$ROOT/libvmx/src/vmxcodec.cpp" -o "$OUT/vmxcodec.o"
$CXX $FLAGS -msse4.1 -c -I"$ROOT/libvmx/src" "$ROOT/libvmx/src/vmxcodec_x86.cpp" -o "$OUT/vmxcodec_x86.o"
$CXX $FLAGS -mavx2 -mlzcnt -mbmi -c -I"$ROOT/libvmx/src" "$ROOT/libvmx/src/vmxcodec_avx2.cpp" -o "$OUT/vmxcodec_avx2.o"
$CXX $FLAGS -shared "$OUT"/vmxcodec*.o -o "$OUT/libvmx.so"

# libvmxgpu.so as the APK builds it: the shim + libvmx's Vulkan backend, linked to libvmx.so.
$CXX $FLAGS -shared -fvisibility=hidden -I"$ROOT/libvmx/src" -I"$ROOT/libvmx/vulkan" \
    "$ROOT/libomt/cpp/vmxgpu/OMTVmxGpu.cpp" "$ROOT/libvmx/vulkan/vmx_vulkan.cpp" \
    -L"$OUT" -lvmx -lvulkan -Wl,-rpath,"$OUT" -o "$OUT/libvmxgpu.so"

# The test, with the production Sender.
$CXX $FLAGS -I"$ROOT/libomt/cpp" -I"$ROOT/libomt" -I"$ROOT/libvmx/src" \
    "$ROOT/qa/gpu-encode.cpp" "$ROOT/libomt/cpp/OMTSender.cpp" "$ROOT/libomt/cpp/OMTChannel.cpp" \
    "$ROOT/libomt/cpp/OMTAsyncPool.cpp" -L"$OUT" -lvmx -ldl -Wl,-rpath,"$OUT" -o "$OUT/gpu-encode"

nm -D --defined-only "$OUT/libvmxgpu.so" | grep -q omt_vmxgpu_encode_420sp
echo "== running =="
OMT_VMXGPU_LIB="$OUT/libvmxgpu.so" ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=0} "$OUT/gpu-encode"
