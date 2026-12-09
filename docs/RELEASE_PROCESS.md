# Release Process

This document describes how PyTorch RBLN releases are prepared, validated, and
published. For CI/CD pipeline internals, see [Pipelines](PIPELINES.md); for pull
request and merge policies, see [Contributing Guide](CONTRIBUTING.md).

## Overview

PyTorch RBLN develops on `main`, its long-lived branch. Every change reaches it
through a squash-merged pull request. Release checks validate a branch against
the release test suite, and the release pipeline tags a validated commit and
publishes its wheels. Alpha releases are tagged on `main`.

```text
                   ┌─ pre-merge checks
                   │
feature        ●───●
              ╱     ╲ squash merge
main  ───────●───────●───────────────────────●───►
                     │                       │
                     └─ post-merge checks    ├─ release checks
                                             └─ alpha tag ───► publish
```

When a version is ready to stabilize, a release branch
`release-v<major>.<minor>.<patch>` is cut from `main`. Its release candidates and
final release are tagged on that branch, while `main` moves on to the next
version:

```text
                   cut
main             ───●───────●──────────────────●───►
                     ╲      │                  │
                      ╲     └─ v0.13.0a0       └─ v0.13.0a1
                       ╲       + v0.13.0.dev0
                        ╲      (dummy commit)
release-v0.12.1          ●──────●──────────────●───►
                                │              │
                                └─ v0.12.1rc0  └─ v0.12.1
```

## Branch and tag protection

Separate
[GitHub repository rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets)
apply to the `main` branch, to the `release-v*` branches, and to the version
tags.

`main` accepts changes only through pull requests, which must have the required
approvals and passing status checks. Repository admins can bypass the merge
requirements, but not even they can push to `main` directly.

A release branch has the same pull request requirements, and only repository
admins can create one or merge into it.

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

### 2. Alpha releases

Release checks run the release test suite against the current `main` commit and
record the outcome there. They run daily and can also be started manually.

The release manager starts the [release pipeline](PIPELINES.md#release) on a
validated `main` commit with an alpha tag, such as `v0.13.0a1`. Alpha releases
are what the `dev` branches of dependent repositories pin; see
[Post-release pin updates](PIPELINES.md#post-release-pin-updates).

### 3. Cutting a release branch

When a version is ready to stabilize, the release manager cuts
`release-v<major>.<minor>.<patch>` from `main`, such as `release-v0.12.1`.
`main` then moves on to the next version: a dummy commit on `main` is released
with that version's first alpha tag, such as `v0.13.0a0`. The release pipeline
also tags that commit with the version's `.dev0` tag, such as `v0.13.0.dev0`,
so later development builds on `main` count toward the next version.

### 4. Stabilization on the release branch

Changes reach a release branch through pull requests to it, such as
`rebel-compiler` pin updates toward the release. A fix that both branches need
goes to each through its own pull request. Release checks can be started on the
release branch to validate it.

### 5. Tagging and publication

For a final release or a post-release, the release manager first confirms that
the `rebel-compiler` pin meets the
[release requirement](THIRD_PARTY_UPDATE.md#release-requirement).

The release manager starts the release pipeline on a validated commit of the
release branch with a release candidate tag, such as `v0.12.1rc0`, or a final
tag, such as `v0.12.1`. The pipeline tags the commit and publishes its wheels.
For a final release or a post-release, it also creates a
[GitHub Release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
for the tag. The automatically generated release notes list the pull requests
merged since the previous final release or post-release.

## Hotfix

When a critical issue in a released version cannot wait for the next release, a
pull request takes the fix to `main`, and another takes it to the release
branch of that version. After it merges there, the release manager starts
release checks on the release branch and, once they pass, tags a post-release
(e.g. `v0.10.0` → `v0.10.0.post0`) on it following the tagging and publication
steps above.
