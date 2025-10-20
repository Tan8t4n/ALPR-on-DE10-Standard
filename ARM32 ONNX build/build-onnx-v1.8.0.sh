#!/bin/bash
set -euo pipefail
echo ">>> Optimized ONNX Runtime v1.8.0 build (ARMv7) with Eigen 8-byte alignment patch"

# config
ONNX_TAG="v1.8.0"
WORKDIR=/workspace
OUTPUT_DIR=/output
REPO_DIR="${WORKDIR}/onnxruntime"

mkdir -p "${WORKDIR}" "${OUTPUT_DIR}/lib" "${OUTPUT_DIR}/include"

# --- clone if missing ---
cd "${WORKDIR}"
if [ ! -d "${REPO_DIR}" ]; then
  echo ">>> Cloning onnxruntime ${ONNX_TAG}"
  git clone --recursive --branch "${ONNX_TAG}" https://github.com/microsoft/onnxruntime.git "${REPO_DIR}"
else
  echo ">>> onnxruntime present; switching to ${ONNX_TAG} and updating submodules"
  cd "${REPO_DIR}"
  git fetch --all --tags
  git checkout "${ONNX_TAG}"
  git submodule update --init --recursive
fi

cd "${REPO_DIR}"

# --- ensure we start clean ---
rm -rf build

# -----------------------
# Patch Eigen to force 8-byte alignment
# -----------------------
EIGEN_MACROS_PATH="cmake/external/eigen/Eigen/src/Core/util/Macros.h"
if [ -f "${EIGEN_MACROS_PATH}" ]; then
  echo ">>> Patching Eigen macros at ${EIGEN_MACROS_PATH}"
  cp -a "${EIGEN_MACROS_PATH}" "${EIGEN_MACROS_PATH}.orig" || true
  sed -i -E 's/(#define[[:space:]]+EIGEN_MAX_ALIGN_BYTES[[:space:]]+)[0-9]+/\1 8/' "${EIGEN_MACROS_PATH}" || true

  if ! grep -q "EIGEN_MAX_ALIGN_BYTES" "${EIGEN_MACROS_PATH}"; then
    awk '{
      print
      if (!added && NR<80 && /EIGEN_VECTORIZE_SOMEHOW/) { print "#define EIGEN_MAX_ALIGN_BYTES 8"; added=1; }
    } END { if(!added) print "// EIGEN_MAX_ALIGN_BYTES not inserted"; }' "${EIGEN_MACROS_PATH}" > "${EIGEN_MACROS_PATH}.tmp" && mv "${EIGEN_MACROS_PATH}.tmp" "${EIGEN_MACROS_PATH}"
  fi

  sed -i -E 's/EIGEN_ALIGN_TO_BOUNDARY\([[:space:]]*16[[:space:]]*\)/EIGEN_ALIGN_TO_BOUNDARY(8)/g' "${EIGEN_MACROS_PATH}" || true
  sed -i -E 's/#define[[:space:]]+EIGEN_ALIGN16[[:space:]]+.*/#define EIGEN_ALIGN16 EIGEN_ALIGN_TO_BOUNDARY(8)/' "${EIGEN_MACROS_PATH}" || true

  echo ">>> Eigen macros patched (backup saved as ${EIGEN_MACROS_PATH}.orig)"
fi

NEON_COMPLEX="cmake/external/eigen/Eigen/src/Core/arch/NEON/Complex.h"
if [ -f "${NEON_COMPLEX}" ]; then
  echo ">>> Patching NEON Complex.h"
  cp -a "${NEON_COMPLEX}" "${NEON_COMPLEX}.orig" || true
  sed -i -E 's/EIGEN_ALIGN16/EIGEN_ALIGN_TO_BOUNDARY(8)/g' "${NEON_COMPLEX}" || true
fi

GENERIC_PKT="cmake/external/eigen/Eigen/src/Core/arch/Default/GenericPacketMathFunctions.h"
if [ -f "${GENERIC_PKT}" ]; then
  cp -a "${GENERIC_PKT}" "${GENERIC_PKT}.orig" || true
  sed -i -E 's/EIGEN_ALIGN_TO_BOUNDARY\([[:space:]]*16[[:space:]]*\)/EIGEN_ALIGN_TO_BOUNDARY(8)/g' "${GENERIC_PKT}" || true
fi

# NEW: Patch EventCount.h (ThreadPool)
EVENTCOUNT="cmake/external/eigen/unsupported/Eigen/CXX11/src/ThreadPool/EventCount.h"
if [ -f "${EVENTCOUNT}" ]; then
  echo ">>> Patching EventCount.h (reduce 128-byte align -> 8)"
  cp -a "${EVENTCOUNT}" "${EVENTCOUNT}.orig" || true
  sed -i -E 's/EIGEN_ALIGN_TO_BOUNDARY\([[:space:]]*128[[:space:]]*\)/EIGEN_ALIGN_TO_BOUNDARY(8)/g' "${EVENTCOUNT}" || true
fi

echo ">>> Showing first 80 lines of patched Macros.h:"
head -n 80 "${EIGEN_MACROS_PATH}" || true

# -----------------------
# Build flags
# -----------------------
export CFLAGS="${CFLAGS:-} -DEIGEN_MAX_ALIGN_BYTES=8 -DEIGEN_DISABLE_UNALIGNED_ARRAY_ASSERT -Wno-error=attributes -Wno-error=maybe-uninitialized"
export CXXFLAGS="${CXXFLAGS:-} -DEIGEN_MAX_ALIGN_BYTES=8 -DEIGEN_DISABLE_UNALIGNED_ARRAY_ASSERT -Wno-error=attributes -Wno-error=maybe-uninitialized -fPIC"
export CC=gcc-5
export CXX=g++-5
export ONNXRUNTIME_USE_EIGEN_FOR_BLAS=ON
export ONNXRUNTIME_USE_EIGEN_THREADPOOL=ON

CMAKE_EXTRA_DEFINES="ONNXRUNTIME_DISABLE_SSE=ON Protobuf_USE_STATIC_LIBS=ON USE_STATIC_PROTOBUF=ON"


echo ">>> Build flags:"
echo "    CFLAGS=${CFLAGS}"
echo "    CXXFLAGS=${CXXFLAGS}"
echo "    CMAKE_EXTRA_DEFINES=${CMAKE_EXTRA_DEFINES}"


# -----------------------
# Run build.sh
# -----------------------
./build.sh \
  --config Release \
  --build_shared_lib \
  --parallel \
  --skip_tests \
  --disable_ml_ops \
  --disable_rtti \
  --cmake_extra_defines "${CMAKE_EXTRA_DEFINES}" 


# -----------------------
# Collect artifacts
# -----------------------
LIBDIR=$(find build -type f -name "libonnxruntime.so*" -exec dirname {} \; | sort -u | head -n 1 || true)
if [ -z "${LIBDIR}" ]; then
  echo ">>> ERROR: Could not find libonnxruntime.so in build/"
  exit 1
fi

echo ">>> Copying libs from ${LIBDIR} to ${OUTPUT_DIR}/lib"
cp -a "${LIBDIR}/libonnxruntime.so"* "${OUTPUT_DIR}/lib/"

if [ ! -e "${OUTPUT_DIR}/lib/libonnxruntime.so" ] && [ -e "${OUTPUT_DIR}/lib/libonnxruntime.so.1.8.0" ]; then
  ln -sf libonnxruntime.so.1.8.0 "${OUTPUT_DIR}/lib/libonnxruntime.so"
fi

if [ -d include ]; then
  cp -r include "${OUTPUT_DIR}/"
fi

if command -v strip >/dev/null 2>&1; then
  mkdir -p "${OUTPUT_DIR}/stripped"
  for f in "${OUTPUT_DIR}/lib"/libonnxruntime.so*; do
    base=$(basename "$f")
    cp -a "$f" "${OUTPUT_DIR}/stripped/${base}"
    if [ -f "${OUTPUT_DIR}/stripped/${base}" ]; then
      strip --strip-unneeded "${OUTPUT_DIR}/stripped/${base}" || true
    fi
  done
fi

echo ">>> Build finished. Outputs:"
ls -la "${OUTPUT_DIR}" || true
ls -la "${OUTPUT_DIR}/lib" || true

