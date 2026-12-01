#!/usr/bin/env -S uv run --isolated --only-group ci --locked python
"""Print a release of a package on pypi.org.

With --version, print that version if it is a release, and fail otherwise.
Without it, print the latest release. With --alpha, only alpha releases count.

A release has at least one file that is not yanked. Pre-releases count;
development releases and versions that are not in normalized public form do
not. PyPI's own `info.version` leaves out pre-releases, so this reads every
release instead.
"""

from __future__ import annotations

import argparse

import requests
from packaging.version import InvalidVersion, Version


PYPI_JSON_URL = "https://pypi.org/pypi/{package}/json"


def releases(package: str, *, alpha: bool) -> dict[Version, str]:
    try:
        response = requests.get(PYPI_JSON_URL.format(package=package), timeout=30)
        response.raise_for_status()
        listed = response.json()["releases"]
    except (requests.RequestException, ValueError, KeyError) as error:
        msg = f"Could not read the releases of {package} from pypi.org: {error}"
        raise SystemExit(msg) from None
    found = {}
    for text, files in listed.items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if version.is_devrelease or version.local is not None or str(version) != text:
            continue
        if alpha and (version.pre is None or version.pre[0] != "a"):
            continue
        if any(not file.get("yanked", False) for file in files):
            found[version] = text
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", required=True)
    parser.add_argument("--version", help="the release to check for, in normalized form")
    parser.add_argument("--alpha", action="store_true", help="count only alpha releases")
    args = parser.parse_args()
    found = releases(args.package, alpha=args.alpha)
    kind = "alpha release" if args.alpha else "release"
    if args.version is not None:
        if args.version not in found.values():
            msg = f"pypi.org has no {kind} {args.version} of {args.package}"
            raise SystemExit(msg)
        print(args.version)
        return
    if not found:
        msg = f"pypi.org has no {kind} of {args.package}"
        raise SystemExit(msg)
    print(found[max(found)])


if __name__ == "__main__":
    main()
