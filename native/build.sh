#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

variant="${1:-dual}"
case "$variant" in
  cpu|official|dual) ;;
  *) printf '%s\n' 'usage: build.sh [cpu|official|dual]' >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf '%s\n' 'usage: build.sh [cpu|official|dual]' >&2
    exit 2
fi
python_bin="${PYTHON_BIN:-python}"
export PYTHON_BIN="$python_bin"
export PHT_BUILD_ROOT="$(realpath -m "${PHT_BUILD_ROOT:-$PWD/.build/pht-tok}")"
build="$PHT_BUILD_ROOT/$variant"
native="$PWD/native"
source_dir="$PWD/third_party/DCVC/src"

read -r dcvc_pin cutlass_pin < <("$python_bin" -c '
import json
with open("native/dependencies.json", encoding="utf-8") as handle:
    settings = json.load(handle)
print(settings["dcvc"]["commit"], settings["cutlass"]["commit"])
')
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$dcvc_pin" ]] ||
   [[ -n "$(git -C "$source_dir" status --porcelain --untracked-files=no)" ]]; then
    printf '%s\n' 'Initialize the clean, pinned third_party/DCVC submodule first.' >&2
    exit 1
fi

mkdir -p "$build"/{src/cpp,site}
exec 9>"$build/.build.lock"
flock 9
cp -a "$source_dir/cpp/." "$build/src/cpp/"
(cd "$build/src/cpp" && "$python_bin" setup.py build_ext --build-lib "$build/site")
if [[ "$variant" != official ]]; then
    bash "$native/build_entropy.sh" "$variant"
fi
if [[ "$variant" == cpu ]]; then
    exit
fi

cutlass="$(realpath "${CUTLASS_HOME:?set CUTLASS_HOME to the pinned CUTLASS checkout}")"
if [[ "$(git -C "$cutlass" rev-parse HEAD)" != "$cutlass_pin" ]] ||
   [[ -n "$(git -C "$cutlass" status --porcelain --untracked-files=no)" ]]; then
    printf '%s\n' "CUTLASS must be clean at $cutlass_pin." >&2
    exit 1
fi
export CUDA_HOME="$(realpath "${CUDA_HOME:?set CUDA_HOME to the pinned CUDA toolkit}")"
export PATH="$(dirname "$python_bin"):$CUDA_HOME/bin:$PATH"
# The pip CUDA toolkit gets auxiliary library headers from the PyTorch vendor wheels.
cuda_headers="$("$python_bin" -c 'from sysconfig import get_path; print(get_path("purelib") + "/nvidia/cu13/include")')"
if [[ -d "$cuda_headers" ]]; then
    export CPLUS_INCLUDE_PATH="$cuda_headers${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi
export MAX_JOBS="${MAX_JOBS:-6}"

proxy="$build/src/layers/extensions/inference"
mkdir -p "$proxy" "$build/third_party"
ln -sfn "$cutlass" "$build/third_party/cutlass"
cp -a "$source_dir/layers/extensions/inference/." "$proxy/"
if [[ "$variant" == dual ]]; then
    for name in native_state_audit hts_adapter ld_adapter; do
        patch --batch --directory="$proxy" -p1 --fuzz=0 < "$native/patches/$name.patch"
    done
fi
(cd "$proxy" && "$python_bin" setup.py build_ext --build-lib "$build/site")
