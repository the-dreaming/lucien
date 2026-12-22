#!/usr/bin/env bash
set -euo pipefail

# Build native archives outside the source tree.
: "${LLAMA_SOURCE:?Set LLAMA_SOURCE to a llama.cpp b12910 checkout}"
: "${LIBFFI_A:?Set LIBFFI_A to an ARM64 static libffi archive}"
: "${STATIC_BUILD_DIR:?Set STATIC_BUILD_DIR to a writable build directory}"
: "${OUTPUT:?Set OUTPUT to the output executable path}"
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || { echo 'Static build requires macOS ARM64' >&2; exit 1; }
[[ $(git -C "$LLAMA_SOURCE" rev-parse HEAD) == 6d0716cff4966cb587c758b1c1baec13ee950fcd ]] || { echo 'Expected llama.cpp b12910 revision' >&2; exit 1; }
[[ -z $(git -C "$LLAMA_SOURCE" status --porcelain) ]] || { echo 'llama.cpp source must be clean' >&2; exit 1; }
[[ ${BUILD_JOBS:-2} =~ ^[1-9][0-9]*$ ]] || { echo 'BUILD_JOBS must be a positive integer' >&2; exit 1; }
root=$(cd "$(dirname "$0")/.." && pwd -P)
LLAMA_SOURCE=$(cd "$LLAMA_SOURCE" && pwd -P)
cd "$root"
GOWORK=off go mod download
mkdir -p "$STATIC_BUILD_DIR"
STATIC_BUILD_DIR=$(cd "$STATIC_BUILD_DIR" && pwd -P)
case "$STATIC_BUILD_DIR/" in "$LLAMA_SOURCE/"*) echo 'STATIC_BUILD_DIR must be outside the source checkout' >&2; exit 1;; esac
LIBFFI_A=$(cd "$(dirname "$LIBFFI_A")" && pwd -P)/$(basename "$LIBFFI_A")
[[ -f "$LIBFFI_A" ]] || { echo 'libffi archive not found' >&2; exit 1; }
case "$STATIC_BUILD_DIR$LIBFFI_A" in *[[:space:],]*) echo 'Archive paths cannot contain spaces or commas (linker flags)' >&2; exit 1;; esac
cmake -S "$LLAMA_SOURCE" -B "$STATIC_BUILD_DIR" \
 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_INSTALL_PREFIX="$STATIC_BUILD_DIR/install" \
 -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
 -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF
cmake --build "$STATIC_BUILD_DIR" --config Release --parallel "${BUILD_JOBS:-2}"
cmake --install "$STATIC_BUILD_DIR" --config Release
flags='-Wl,-export_dynamic'
for lib in llama ggml ggml-base ggml-cpu ggml-blas ggml-metal; do
 archive="$STATIC_BUILD_DIR/install/lib/lib$lib.a"
 [[ -f "$archive" ]] || { echo "Missing archive: $archive" >&2; exit 1; }
 flags="$flags -Wl,-force_load,$archive"
done
flags="$flags -Wl,-force_load,$LIBFFI_A -lc++ -framework Accelerate -framework Metal -framework Foundation -framework CoreGraphics"
GOWORK=off CGO_ENABLED=1 CGO_LDFLAGS="$flags" go build -mod=readonly -tags 'lucien_static,ffi_static' -ldflags=-linkmode=external -o "$OUTPUT" ./cmd/lucien
printf 'Built %s\n' "$OUTPUT"
