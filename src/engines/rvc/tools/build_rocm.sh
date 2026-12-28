#!/bin/sh
set -eu
rvc_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$rvc_dir"
mkdir -p -- build-rocm
arch="${ROCM_ARCH:-gfx1102}"
target="${1:-plugin}"
common="-std=c++20 -O3 -DNDEBUG --offload-arch=$arch -Xarch_host -mavx2 -Xarch_host -mfma -Xarch_host -mf16c -ffp-contract=off -Wall -Wextra -Wno-deprecated-declarations"
case "$target" in
    plugin)
        hipcc -x hip $common -fPIC -shared -fvisibility=hidden -fvisibility-inlines-hidden \
            -Iinclude -Isrc -I/opt/rocm/include \
            src/rvcn_rocm_plugin.cpp \
            -L/opt/rocm/lib -lMIOpen -lrocblas -lamdhip64 -lpthread \
            -Wl,-rpath,/opt/rocm/lib \
            -o build-rocm/librvcn_rocm.so
        echo "built build-rocm/librvcn_rocm.so"
        ;;
    optest)
        hipcc -x hip $common -Iinclude -Itools -I/opt/rocm/include \
            tools/rvcn_rocm_optest.cpp \
            -L/opt/rocm/lib -lMIOpen -lrocblas -lamdhip64 -lpthread \
            -Wl,-rpath,/opt/rocm/lib \
            -o build-rocm/rvcn_rocm_optest
        echo "built build-rocm/rvcn_rocm_optest"
        ;;
    bench)
        hipcc -x hip $common -Iinclude -Itools -I/opt/rocm/include \
            tools/rvcn_rocm_bench.cpp \
            -L/opt/rocm/lib -lMIOpen -lrocblas -lamdhip64 -lpthread \
            -Wl,-rpath,/opt/rocm/lib \
            -o build-rocm/rvcn_rocm_bench
        echo "built build-rocm/rvcn_rocm_bench"
        ;;
    *)
        echo "usage: $0 [plugin|optest|bench]" >&2
        exit 2
        ;;
esac
