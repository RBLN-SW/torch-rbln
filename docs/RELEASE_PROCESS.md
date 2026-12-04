# Release Process

This document describes how PyTorch RBLN releases are prepared, validated, and
published. For CI/CD pipeline internals, see [Pipelines](PIPELINES.md); for pull
request and merge policies, see [Contributing Guide](CONTRIBUTING.md).

## Overview

PyTorch RBLN maintains a single long-lived branch, `main`. Every change reaches
it through a squash-merged pull request. Release checks validate `main` daily
against the release test suite, and the release pipeline tags a validated commit
and publishes its wheels.

```text
                   ┌─ pre-merge checks
                   │
feature        ●───●
              ╱     ╲ squash merge
main  ───────●───────●───────────────────────●───►
                     │                       │
                     └─ post-merge checks    ├─ release checks
                                             └─ version tag ───► publish
```

## Branch and tag protection

Separate
[GitHub repository rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets)
apply to the `main` branch and to the version tags.

`main` accepts changes only through pull requests, which must have the required
approvals and passing status checks. Repository admins can bypass the merge
requirements, but not even they can push to `main` directly.

The tag ruleset prevents a version tag from being moved or deleted, so a
published version always points at the same commit.

## Versioning

Each PyTorch RBLN release version matches the corresponding [RBLN SDK](https://docs.rbln.ai/) version.

Versions are derived from Git tags using
[`setuptools-scm`](https://setuptools-scm.readthedocs.io/). Tags use the format
`v<major>.<minor>.<patch>` with an optional `a<N>` (alpha), `rc<N>` (release
candidate), `.post<N>` (post-release), or `.dev0` (development start) suffix:

| Source                     | Example tag         | Resulting version            |
| -------------------------- | ------------------- | ---------------------------- |
| On a development start     | `v0.10.0.dev0`      | `0.10.0.dev0`                |
| On an alpha                | `v0.10.0a1`         | `0.10.0a1`                   |
| On a release candidate     | `v0.10.0rc0`        | `0.10.0rc0`                  |
| On a release tag           | `v0.10.0`           | `0.10.0`                     |
| On a post-release          | `v0.10.0.post0`     | `0.10.0.post0`               |
| 5 commits past a start     | `v0.10.0.dev0` + 5  | `0.10.0.dev5+g1a2b3c4`       |
| 5 commits past an alpha    | `v0.10.0a1` + 5     | `0.10.0a2.dev5+g1a2b3c4`     |
| 5 commits past a candidate | `v0.10.0rc0` + 5    | `0.10.0rc1.dev5+g1a2b3c4`    |
| 5 commits past a release   | `v0.10.0` + 5       | `0.10.1.dev5+g1a2b3c4`       |
| 5 commits past a post      | `v0.10.0.post0` + 5 | `0.10.0.post1.dev5+g1a2b3c4` |

Development builds between tags carry a `.devN+g<sha>` suffix and sort below the
release they anticipate.

The first alpha of a version, such as `v0.10.0a0`, shares its commit with the
`.dev0` tag of that version, which the release pipeline adds. On that commit
setuptools-scm reads the `.dev0` tag, so the development builds that follow
count from `.dev0`, and the release pipeline gives each wheel the version of its
own tag.

## Release lifecycle

### 1. Integration on `main`

Pre-merge checks validate each pull request, and post-merge checks repeat that
validation on the resulting `main` commit, giving it a test result of its own.

`main` is expected to stay release-ready. When a post-merge run fails, the
change is reverted or fixed forward rather than left for the next release.

### 2. Release validation

Release checks run the release test suite against the current `main` commit and
record the outcome there. They run daily and can also be started manually.

### 3. Tagging and publication

For a final release or a post-release, the release manager first confirms that
the `rebel-compiler` pin meets the
[release requirement](THIRD_PARTY_UPDATE.md#release-requirement).

The release manager starts the [release pipeline](PIPELINES.md#release) on the
validated commit. The pipeline tags the commit and publishes its wheels. For a
final release or a post-release, it also creates a
[GitHub Release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
for the tag. The automatically generated release notes list the pull requests
merged since the previous final release or post-release.

## Hotfix

When a critical issue in a released version cannot wait for the next release, a
hotfix takes the ordinary path: a pull request to `main`. After it merges, the
release manager starts release checks on `main` and, once they pass, cuts a
patch release (e.g. `v0.10.0` → `v0.10.1`) following the tagging and publication
steps above.
