# How to update the version of third party packages

This document explains how to update the versions of third party packages in `torch-rbln`.
The current third party packages are:

- **PyTorch** (for Debug CI builds)
- **`rebel-compiler`** (build dependency and optional dependency under the
  `runtime` extra)

## PyTorch

`torch-rbln` uses `torch` packages. The current version of `torch` is
fixed by `pyproject.toml` in the root directory.

### Version update checklist

When updating the PyTorch version (e.g. 2.10.0 → 2.11.0), change **all** of the
following together:

| #   | File                                         | What to change            |
| --- | -------------------------------------------- | ------------------------- |
| 1   | `pyproject.toml` `[project].dependencies`    | `torch==X.Y.Z+cpu`        |
| 2   | `pyproject.toml` `[build-system].requires`   | `torch==X.Y.Z+cpu`        |
| 3   | `pyproject.toml` `[dependency-groups].build` | `torch==X.Y.Z+cpu`        |
| 4   | Upstream files (see below)                   | Sync from the new tag     |
| 5   | `uv.lock`                                    | Regenerate with `uv lock` |

[Release checks](PIPELINES.md#release-checks) derive the version of their debug `torch`
from the `torch` pin in `pyproject.toml`, so no pipeline file needs updating.

For local Debug builds, clone PyTorch manually:

```bash
git clone --filter=blob:none https://github.com/pytorch/pytorch.git third_party/pytorch
cd third_party/pytorch && git checkout vX.Y.Z
```

`torch-rbln` directly takes the following files from PyTorch upstream.

```text
test/ops/test_ops.py
aten/src/ATen/native/native_functions.yaml
aten/src/ATen/native/tags.yaml
```

Each file's header comment links to the upstream file at the PyTorch tag it
was adapted from.

### Upstream files (grammar/syntax only)

These files are not identical to the ones in PyTorch upstream. We use their
grammar and syntax, not their full implementation—they describe how to generate
the actual implementation of operations for each device backend. When updating
the PyTorch version, you must manually bring in the updated versions of these
files from the upstream repository.

### Linter

To update the linters after a PyTorch version bump, follow these steps:

1. Run `tools/sync-linter.sh`. It copies the
   [upstream linter files](LINTING.md#linters) from the tag of the `torch` pin.
2. In `.lintrunner.toml`, update the `command` and `init_command` of each
   upstream linter to match upstream's `.lintrunner.toml` at that tag.
3. In `pyproject.toml`, set the `lintrunner` pin in the `lint` dependency group
   to the version in upstream's `.ci/docker/requirements-ci.txt`, and run
   `uv lock`.

## Rebel compiler

**`rebel-compiler`** is a build dependency and an optional dependency under the
`runtime` extra. For installation, versioning, and runtime use of the compiler
package, follow the **RBLN SDK** documentation:

- [PyTorch RBLN — Installation (quickstart)](https://docs.rbln.ai/latest/software/rbln_pytorch/installation.html#install)
- [PyTorch RBLN — Running and debugging](https://docs.rbln.ai/latest/software/rbln_pytorch/tutorial_running_n_debugging.html)

### Version update checklist

When updating the `rebel-compiler` build, change **all** of the following together:

| #   | Entry                                     | What to change                                                                                                |
| --- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| 1   | `[tool.uv].build-constraint-dependencies` | `rebel-compiler==<build>`                                                                                     |
| 2   | `[tool.uv].constraint-dependencies`       | `rebel-compiler==<build>`                                                                                     |
| 3   | `[project.optional-dependencies].runtime` | `rebel-compiler~=<public version>` for a development build, else `rebel-compiler>=<public version>,<X.Y.Z+1>` |
| 4   | `uv.lock`                                 | Regenerate with `uv lock`                                                                                     |

`<build>` is the pinned version with its local segment; `<public version>` is
the same without it, because PEP 440 allows no local segment after `~=`.

The `runtime` entry is what a published wheel declares, and installers read it
instead of `uv.lock`. A development build keeps `~=`, so a nightly install can
take a later build of the same minor line. A release candidate, final, or
post-release is bounded below the next patch release `X.Y.Z+1`, where `X.Y.Z` is
the pinned release: `0.12.0rc1` gives `>=0.12.0rc1,<0.12.1`. PEP 440 makes
`<X.Y.Z+1` exclude that release's own development and candidate builds too,
which `~=` would accept.

Run [`tools/pin_rebel_compiler.py`](../tools/pin_rebel_compiler.py) to rewrite
the `pyproject.toml` entries, then regenerate the lockfile:

```bash
uv run tools/pin_rebel_compiler.py <build>
uv lock
```

> [!NOTE]
> [Dependency updates](PIPELINES.md#dependency-updates) propose this change on their own.

### Release requirement

Before a final release or a post-release is tagged, the pin must be a released
version, and `uv.lock` must record the `rbln` index (`pypi.rbln.ai`) as the
source of `rebel-compiler` on x86_64. On aarch64, `[tool.uv.sources]` takes it
from `rbln-internal`, where the aarch64 wheels of a build are published, so its
lock entry names that index instead. Release candidates may keep a development
build. If `uv.lock` was generated before the release reached the `rbln` index,
`uv lock` alone keeps the old entry; update it with
`uv lock --upgrade-package rebel-compiler`.
