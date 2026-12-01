#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

python_bin="$(realpath -s "${PYTHON_BIN:-$(command -v python)}")"
build="$(realpath -m "${DCVC_BUILD_DIR:-.build/dcvc-uf/native}")"
cutlass="$(realpath "${CUTLASS_HOME:?set CUTLASS_HOME to the pinned CUTLASS checkout}")"
export CUDA_HOME="$(realpath "${CUDA_HOME:?set CUDA_HOME to the CUDA toolkit}")"
export PATH="$(dirname "$python_bin"):$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-6}"
site_packages="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
for headers in "$site_packages"/nvidia/*/include; do
  if [[ -d "$headers" ]]; then
    export CPLUS_INCLUDE_PATH="$headers${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
  fi
done

"$python_bin" - "$cutlass" <<'PY'
import json
import subprocess
import sys

with open("configs/baselines/dcvc_uf.json") as f:
    lock = json.load(f)
for path, expected in [("third_party/DCVC", lock["commit"]), (sys.argv[1], lock["cutlass_commit"])]:
    git = ["git", "-C", path]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True)
    if head != expected or status:
        raise SystemExit(f"{path}: expected the pinned clean commit {expected}")
PY

source_dir="$PWD/third_party/DCVC/src"
proxy="$build/src/layers/extensions/inference"
mkdir -p "$proxy" "$build"/{src/cpp,third_party,site}
ln -sfnT "$cutlass" "$build/third_party/cutlass"
cp -a "$source_dir/cpp/." "$build/src/cpp/"
cp -a "$source_dir/layers/extensions/inference/." "$proxy/"
# Upstream scans recursively from its source directory. Keep object files outside it.
(cd "$build/src/cpp" && "$python_bin" setup.py build_ext --build-lib "$build/site" --build-temp "$build/objects/rans")
(cd "$proxy" && "$python_bin" setup.py build_ext --build-lib "$build/site" --build-temp "$build/objects/inference")
printf '%s\n' "$build/site"
