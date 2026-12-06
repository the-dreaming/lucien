#!/usr/bin/env bash
set -euo pipefail

LLAMA_VERSION="b12910"
LLAMA_REVISION="6d0716cff4966cb587c758b1c1baec13ee950fcd"
BUILD_TMP="${LUCIEN_LLAMA_BUILD_DIR:-${TMPDIR:-/tmp}/lucien-llama.cpp-${LLAMA_VERSION}}"
BUILD_JOBS="${BUILD_JOBS:-2}"

if ! [[ "$BUILD_JOBS" =~ ^[1-9][0-9]*$ ]]; then
  printf 'BUILD_JOBS must be a positive integer\n' >&2
  exit 1
fi

if [[ ! -e "$BUILD_TMP" ]]; then
  git clone --depth 1 --branch "$LLAMA_VERSION" https://github.com/ggml-org/llama.cpp.git "$BUILD_TMP"
fi
if ! git -C "$BUILD_TMP" rev-parse --verify HEAD >/dev/null 2>&1 ||
   [[ -n "$(git -C "$BUILD_TMP" rev-parse --show-prefix)" ]] ||
   [[ "$(git -C "$BUILD_TMP" rev-parse HEAD)" != "$LLAMA_REVISION" ]]; then
  printf 'Expected llama.cpp %s at commit %s in %s; select another LUCIEN_LLAMA_BUILD_DIR\n' "$LLAMA_VERSION" "$LLAMA_REVISION" "$BUILD_TMP" >&2
  exit 1
fi

BUILD_TMP="$(cd "$BUILD_TMP" && pwd -P)"
arguments=(
  -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_INSTALL_LIBDIR=lib
  -DBUILD_SHARED_LIBS=ON
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF
  -DLLAMA_BUILD_SERVER=OFF
  -DLLAMA_BUILD_TOOLS=OFF
  -DLLAMA_BUILD_COMMON=OFF
  -DLLAMA_BUILD_APP=OFF
  "-DCMAKE_INSTALL_PREFIX=$BUILD_TMP/build/install"
)
case "$(uname -s)" in
  Darwin) arguments+=('-DCMAKE_INSTALL_RPATH=@loader_path') ;;
  Linux) arguments+=('-DCMAKE_INSTALL_RPATH=$ORIGIN') ;;
esac
if [[ "${LUCIEN_PORTABLE:-0}" == "1" ]]; then
  arguments+=(-DGGML_NATIVE=OFF)
fi
if [[ -n "${LUCIEN_CMAKE_ARGS:-}" ]]; then
  read -r -a extra_arguments <<< "$LUCIEN_CMAKE_ARGS"
  arguments+=("${extra_arguments[@]}")
fi
cmake -S "$BUILD_TMP" -B "$BUILD_TMP/build" "${arguments[@]}"
cmake --build "$BUILD_TMP/build" --config Release --parallel "$BUILD_JOBS"
cmake --install "$BUILD_TMP/build" --config Release
printf 'Native libraries installed. Use:\n  export LUCIEN_LLAMA_LIB="%s/build/install/lib"\n' "$BUILD_TMP"
