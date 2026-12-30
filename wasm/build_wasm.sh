#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR}"
mkdir -p "$OUT_DIR"

COMMON_FLAGS=(
  -O3
  -flto
  -Wall
  -Wextra
  -Werror
  -lm
  -s WASM=1
  -s MODULARIZE=1
  -s EXPORT_NAME=createGlnWhisper
  -s ALLOW_MEMORY_GROWTH=1
  -s INITIAL_MEMORY=67108864
  -s STACK_SIZE=2097152
  -s ENVIRONMENT=web,worker,node
  -s 'EXPORTED_FUNCTIONS=["_malloc","_free","_gln_wasm_backend","_gln_wasm_load_model","_gln_wasm_transcribe_pcm","_gln_wasm_free_model"]'
  -s 'EXPORTED_RUNTIME_METHODS=["UTF8ToString","stringToUTF8","lengthBytesUTF8","HEAPU8","HEAPF32"]'
)

echo "Building WASM-SIMD128..."
emcc "${COMMON_FLAGS[@]}" -msimd128 "$REPO_ROOT/gln_whisper.c" -o "$OUT_DIR/gln_whisper_simd.js"

echo "Building WASM-Scalar (fallback)..."
emcc "${COMMON_FLAGS[@]}" -DGLN_FORCE_SCALAR "$REPO_ROOT/gln_whisper.c" -o "$OUT_DIR/gln_whisper_scalar.js"

ls -lh "$OUT_DIR"/gln_whisper_*.js "$OUT_DIR"/gln_whisper_*.wasm
