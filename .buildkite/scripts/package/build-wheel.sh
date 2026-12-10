#!/usr/bin/env bash
# Build and verify a wheel. With `TORCH_RBLN_VERSION_TAG` set, the tag must
# point at the checked-out commit, and the wheel takes its version.
# With `--skip-without-rebel-compiler`, build nothing when the pinned
# `rebel-compiler` build has no wheel for this machine and Python.
#
# Usage:
#   build-wheel.sh --build-type <Release|Debug>
#                  --artifact-dir <name>
#                  [--skip-without-rebel-compiler]
set -euo pipefail

build_type=""
artifact_dir=""
skip_without_rebel_compiler="false"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-type)
      build_type="$2"
      shift 2
      ;;
    --artifact-dir)
      artifact_dir="$2"
      shift 2
      ;;
    --skip-without-rebel-compiler)
      skip_without_rebel_compiler="true"
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${build_type}" ]]; then
  echo "--build-type is required" >&2
  exit 2
fi

if [[ -z "${artifact_dir}" ]]; then
  echo "--artifact-dir is required" >&2
  exit 2
fi

if [[ "${skip_without_rebel_compiler}" == "true" ]]; then
  rebel_compiler_index="$(
    .buildkite/scripts/read_index_setting.py \
      --index-of rebel-compiler \
      --setting name
  )"
  echo "--- Checking ${rebel_compiler_index} index"
  rebel_compiler_build="$(
    uv run \
      --no-config \
      tools/pin_rebel_compiler.py \
        --current
  )"
  python_tag="$(
    python3 \
      -c 'import sys; print("cp%d%d" % sys.version_info[:2])'
  )"
  # `rebel-compiler` publishes `manylinux_2_34` wheels. Should it move to
  # another tag, this check finds no wheel and skips the build.
  compatibility_tags="${python_tag}-${python_tag}-manylinux_2_34_$(uname -m)"
  wheel_file="rebel_compiler-${rebel_compiler_build}-${compatibility_tags}.whl"
  published="$(
    .buildkite/scripts/check_index_listing.py \
      --index "${rebel_compiler_index}" \
      --wheel-filename "${wheel_file}"
  )"
  if [[ "${published}" != "true" ]]; then
    echo "${wheel_file} is not on the ${rebel_compiler_index} index; nothing to build"
    exit 0
  fi
fi

if [[ "${build_type}" == "Debug" ]]; then
  torch_version="$(
    .buildkite/scripts/package/resolve_torch_build_version.py \
      --build-type Debug
  )"

  echo "--- Pinning torch to ${torch_version}"
  .buildkite/scripts/package/pin_torch.py \
    --torch-version "${torch_version}" \
    --torch-index rbln-internal
  uv lock
fi

if [[ -n "${TORCH_RBLN_VERSION_TAG:-}" ]]; then
  if ! git tag --points-at HEAD | grep --quiet --line-regexp --fixed-strings "${TORCH_RBLN_VERSION_TAG}"; then
    echo "${TORCH_RBLN_VERSION_TAG} does not point at the checked-out commit," \
      "or the checkout lacks the tag" >&2
    exit 1
  fi
  # An a0 tag shares its commit with a .dev0 tag, which setuptools-scm reads
  # instead, so the version comes from the tag.
  export SETUPTOOLS_SCM_PRETEND_VERSION="${TORCH_RBLN_VERSION_TAG#v}"
fi

echo "--- Building ${artifact_dir}"
TORCH_RBLN_BUILD_TYPE="${build_type}" \
TORCH_RBLN_BUILD_TESTING="OFF" \
uv build \
  --wheel

echo "--- Repairing wheel"
# The excluded libraries come from `torch` and `rebel-compiler`. With
# `--patcher none`, the repair fails instead of bundling any other library.
uv run \
  --isolated \
  --locked \
  --only-group ci \
  auditwheel repair \
    --patcher none \
    --exclude libc10.so \
    --exclude librbln.so \
    --exclude libtorch.so \
    --exclude libtorch_cpu.so \
    --exclude libtorch_python.so \
    --wheel-dir "${artifact_dir}" \
    dist/*.whl
wheels=("${artifact_dir}"/*.whl)
wheel="${wheels[0]}"
version="$(
  .buildkite/scripts/package/read_wheel_version.py \
    --wheel "${wheel}"
)"
echo "Built torch-rbln==${version}"
if [[ -n "${TORCH_RBLN_VERSION_TAG:-}" \
  && "${version}" != "${TORCH_RBLN_VERSION_TAG#v}" ]]; then
  echo "Built torch-rbln==${version}, not ${TORCH_RBLN_VERSION_TAG#v};" \
    "the checkout lacks the tag" >&2
  exit 1
fi

echo "--- Checking wheel metadata"
uv run \
  --isolated \
  --locked \
  --only-group ci \
  twine check \
    --strict \
    "${wheel}"

echo "--- Installing wheel in clean environment"
uv venv \
  verify-install/.venv
# Installing a built wheel ignores `[tool.uv.sources]`, so `--index` names the
# index each sourced package comes from on this machine.
torch_index="$(
  .buildkite/scripts/read_index_setting.py \
    --index-of torch \
    --setting name
)"
torch_index_url="$(
  .buildkite/scripts/read_index_setting.py \
    --index-of torch \
    --setting url
)"
indexes=(--index "${torch_index}=${torch_index_url}")
rebel_compiler_index="$(
  .buildkite/scripts/read_index_setting.py \
    --index-of rebel-compiler \
    --setting name \
    --optional
)"
if [[ -n "${rebel_compiler_index}" ]]; then
  rebel_compiler_index_url="$(
    .buildkite/scripts/read_index_setting.py \
      --index-of rebel-compiler \
      --setting url
  )"
  indexes+=(--index "${rebel_compiler_index}=${rebel_compiler_index_url}")
fi
uv pip install \
  --python verify-install/.venv/bin/python \
  "${indexes[@]}" \
  "${wheel}[runtime]"

echo "--- Verifying versions and debug marker"
verify-install/.venv/bin/python \
  .buildkite/scripts/package/verify_installed_versions.py \
  --torch-rbln-version "${version}" \
  --build-type "${build_type}"

echo "--- Verifying install RPATH"
env \
  --unset=LD_LIBRARY_PATH \
  verify-install/.venv/bin/python \
    .buildkite/scripts/package/verify_install_rpath.py

echo "--- Uploading wheel, pyproject.toml, and uv.lock"
cp \
  pyproject.toml \
  uv.lock \
  "${artifact_dir}/"
buildkite-agent artifact upload \
  "${wheel};${artifact_dir}/pyproject.toml;${artifact_dir}/uv.lock"
buildkite-agent meta-data set \
  "${artifact_dir}" \
  "$(basename "${wheel}")"
