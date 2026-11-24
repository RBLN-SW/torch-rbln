"""Dispatch the GitHub workflow that reports the finished nightly build."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path


log = logging.getLogger(__name__)


def nightly_conclusion(wheel_step: str, test_build: str) -> str:
    steps = [
        "upload-wheel-build-steps-x86_64-Release",
        wheel_step,
        "upload-python-test-steps-x86_64-Release-RBLN-CR13",
        f"run-python-tests-{test_build}-RBLN-CR13-core-0-npus",
        f"run-python-tests-{test_build}-RBLN-CR13-core-1-npu",
        f"run-python-tests-{test_build}-RBLN-CR13-core-2-npus",
    ]
    for step in steps:
        outcome = subprocess.check_output(  # noqa: S603
            ["buildkite-agent", "step", "get", "outcome", "--step", step],  # noqa: S607
            text=True,
        ).strip()
        if outcome in {"hard_failed", "soft_failed", "errored"}:
            log.info("Nightly step %s finished with %s.", step, outcome)
            return "failure"
        if outcome != "passed":
            msg = f"Unexpected outcome {outcome!r} for nightly step {step}."
            raise SystemExit(msg)
    return "success"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    test_build = f"py{os.environ['TORCH_RBLN_PYTHON_VERSION']}-x86_64-Release"
    wheel_step = f"build-wheel-{test_build}-nightly-torch"
    # The agent omits artifacts from earlier attempts of a retried job.
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run(  # noqa: S603
            ["buildkite-agent", "artifact", "download", "nightly-pytorch-sha", directory, "--step", wheel_step],  # noqa: S607
            check=True,
        )
        torch_sha = (Path(directory) / "nightly-pytorch-sha").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", torch_sha):
        msg = "The nightly wheel job did not provide a valid PyTorch commit SHA."
        raise SystemExit(msg)
    conclusion = nightly_conclusion(wheel_step, test_build)
    token = os.environ.get("GH_TOKEN")
    if not token:
        msg = "The nightly reporting job requires GH_TOKEN with Actions write permission."
        raise SystemExit(msg)
    request = urllib.request.Request(
        "https://api.github.com/repos/RBLN-SW/torch-rbln/actions/workflows/report-nightly-crcr.yml/dispatches",
        data=json.dumps({"ref": "main", "inputs": {"pytorch-sha": torch_sha, "conclusion": conclusion}}).encode(),
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        if response.status not in {200, 204}:
            msg = f"GitHub did not accept the nightly report dispatch (HTTP {response.status})."
            raise SystemExit(msg)
    log.info("Dispatched the nightly CRCR report for PyTorch %s (%s).", torch_sha, conclusion)


if __name__ == "__main__":
    main()
