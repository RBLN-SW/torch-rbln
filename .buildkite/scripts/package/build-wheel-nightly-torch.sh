#!/usr/bin/env bash
# Build and verify a wheel against the latest PyTorch nightly, or the one
# `TORCH_RBLN_TORCH_VERSION` names.
#
# Usage:
#   build-wheel-nightly-torch.sh --artifact-dir <name>
set -euo pipefail

record_crcr_pytorch_sha() (
  local torch_version="$1" index_url="$2" scratch torch_sha
  scratch="$(mktemp --directory)" || exit 1
  trap 'rm --recursive --force "${scratch}"' EXIT

  # The nightly branch can advance without publishing the matching wheel.
  uv pip install \
    --no-config \
    --no-deps \
    --index "pytorch-nightly-cpu=${index_url}" \
    --target "${scratch}" \
    "torch==${torch_version}" || exit 1
  torch_sha="$(
    sed \
      --quiet \
      --regexp-extended \
      "s/^git_version = ['\"]([0-9a-f]{40})['\"]$/\1/p" \
      "${scratch}/torch/version.py"
  )" || exit 1
  if [[ ! "${torch_sha}" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Could not read PyTorch's git_version from torch==${torch_version}." >&2
    exit 1
  fi

  cd "${scratch}" || exit 1
  printf '%s\n' "${torch_sha}" >nightly-pytorch-sha || exit 1
  buildkite-agent artifact upload nightly-pytorch-sha
)

artifact_dir=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --artifact-dir)
      artifact_dir="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${artifact_dir}" ]]; then
  echo "--artifact-dir is required" >&2
  exit 2
fi

read \
  -r \
  requested \
  <<<"${TORCH_RBLN_TORCH_VERSION:-}"

echo "--- Resolving torch version"
requirement="torch"
if [[ -n "${requested}" ]]; then
  requirement="torch==${requested}"
fi
index_url="$(
  .buildkite/scripts/read_index_setting.py \
    --index pytorch-nightly-cpu \
    --setting url
)"
# Without `--no-config`, a version this index lacks could resolve from another
# index that `pyproject.toml` declares.
if ! pinned_requirement="$(
  uv pip compile \
    - \
    --no-config \
    --index "pytorch-nightly-cpu=${index_url}" \
    --no-deps \
    --no-header \
    --no-annotate \
    --prerelease allow \
    <<<"${requirement}"
)"; then
  echo "Could not resolve ${requirement} from the pytorch-nightly-cpu index" >&2
  exit 1
fi
torch_version="$(
  sed \
    --quiet \
    's/^[^=]*==//p' \
    <<<"${pinned_requirement}"
)"
if [[ -z "${torch_version}" ]]; then
  echo "The pytorch-nightly-cpu index resolved ${requirement} to no version:" \
    "${pinned_requirement}" >&2
  exit 1
fi
echo "Resolved ${requirement} to ${torch_version}"

if [[ "${CRCR_NIGHTLY_ENABLED:-false}" == "true" && "${BUILDKITE_BRANCH:-}" =~ ^(main|test/crcr-nightly-report-failure)$ ]]; then
  echo "--- Recording PyTorch commit for CRCR reporting"
  if ! record_crcr_pytorch_sha "${torch_version}" "${index_url}"; then
    echo "Could not record the PyTorch commit for CRCR reporting." >&2
  fi
fi

echo "--- Pinning torch to ${torch_version}"
# PyTorch nightlies may omit wheels for Python versions outside this build.
.buildkite/scripts/package/pin_torch.py \
  --torch-version "${torch_version}" \
  --torch-index pytorch-nightly-cpu \
  --lock-current-python
uv lock

.buildkite/scripts/package/build-wheel.sh \
  --build-type Release \
  --artifact-dir "${artifact_dir}"
