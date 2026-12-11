"""Dispatch the workflow that reports the finished nightly build and wait for it."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

# The nightly reporting step installs this dependency in its own environment.
from defusedxml.ElementTree import parse  # pyrefly: ignore[missing-import]


log = logging.getLogger(__name__)

ACTIONS_API = "https://api.github.com/repos/RBLN-SW/torch-rbln/actions"
POLL_INTERVAL_SECONDS = 10
# A GitHub-hosted runner can wait in the queue before the short report job starts.
RUN_TIMEOUT_SECONDS = 600


def nightly_conclusion(wheel_step: str, test_steps: list[str]) -> str:
    steps = [
        "upload-wheel-build-steps-x86_64-Release",
        wheel_step,
        "upload-python-test-steps-x86_64-Release-RBLN-CR13",
        *test_steps,
    ]
    for step in steps:
        # Obedients has no "outcome" step attribute, so read the job state.
        state = subprocess.check_output(  # noqa: S603
            ["buildkite-agent", "step", "get", "state", "--step", step],  # noqa: S607
            text=True,
        ).strip()
        log.info("Nightly step %s is %s.", step, state)
        if state in {"failed", "timed_out"}:
            return "failure"
        if state != "passed":
            msg = f"Unexpected state {state!r} for nightly step {step}."
            raise SystemExit(msg)
    return "success"


def nightly_test_results(test_steps: list[str]) -> dict[str, int] | None:
    counts = dict.fromkeys(("tests", "failures", "errors", "skipped"), 0)
    download = ["buildkite-agent", "artifact", "download", "test-reports/junit-*.xml"]
    with tempfile.TemporaryDirectory() as directory:
        for step in test_steps:
            destination = Path(directory) / step
            destination.mkdir()
            downloaded = subprocess.run([*download, str(destination), "--step", step], check=False)  # noqa: S603
            reports = list(destination.rglob("junit-*.xml"))
            # One report for the serial tests and one for the parallel tests.
            if downloaded.returncode != 0 or len(reports) != 2:
                log.warning("Nightly step %s has no complete JUnit reports; the report omits the test counts.", step)
                return None
            for report in reports:
                # The test steps of this build wrote these files.
                for suite in parse(report, forbid_dtd=True).iter("testsuite"):
                    for name in counts:
                        counts[name] += int(suite.get(name, "0"))
    failed = counts["failures"] + counts["errors"]
    passed = counts["tests"] - failed - counts["skipped"]
    return {"passed": passed, "failed": failed, "skipped": counts["skipped"], "total": counts["tests"]}


def github(token: str, method: str, path: str, payload: dict | None = None) -> dict:
    request = urllib.request.Request(  # noqa: S310
        f"{ACTIONS_API}/{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method=method,
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        if response.status != 200:
            msg = f"GitHub answered {method} {path} with HTTP {response.status}."
            raise SystemExit(msg)
        return json.load(response)


def wait_for_run(token: str, run_id: int, run_url: str) -> str:
    deadline = time.monotonic() + RUN_TIMEOUT_SECONDS
    while True:
        run = github(token, "GET", f"runs/{run_id}")
        if run["status"] == "completed":
            return run["conclusion"]
        if time.monotonic() >= deadline:
            msg = f"The nightly report workflow {run_url} did not finish in {RUN_TIMEOUT_SECONDS} seconds."
            raise SystemExit(msg)
        time.sleep(POLL_INTERVAL_SECONDS)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    python_version = os.environ["TORCH_RBLN_PYTHON_VERSION"]
    test_build = f"py{python_version}-x86_64-Release"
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
    test_steps = [f"run-python-tests-{test_build}-RBLN-CR13-core-{npus}" for npus in ("0-npus", "1-npu", "2-npus")]
    conclusion = nightly_conclusion(wheel_step, test_steps)
    # The HUD column and part of the row key; a new name starts a new column.
    job_name = f"linux-x86_64-py{python_version}-rbln-cr13 / test (core)"
    inputs = {"pytorch-sha": torch_sha, "conclusion": conclusion, "job-name": job_name}
    test_results = nightly_test_results(test_steps)
    if test_results is not None:
        inputs["test-results"] = json.dumps(test_results, separators=(",", ":"))
    token = os.environ.get("GH_TOKEN")
    if not token:
        msg = "The nightly reporting job requires GH_TOKEN with Actions write permission."
        raise SystemExit(msg)
    dispatch = github(
        token,
        "POST",
        "workflows/report-nightly-crcr.yml/dispatches",
        {
            "ref": "main",
            "inputs": inputs,
            "return_run_details": True,
        },
    )
    run_url = dispatch["html_url"]
    log.info("Dispatched the nightly CRCR report %s: %s", inputs, run_url)
    run_conclusion = wait_for_run(token, dispatch["workflow_run_id"], run_url)
    if run_conclusion != "success":
        msg = f"The nightly report workflow {run_url} finished with {run_conclusion}."
        raise SystemExit(msg)
    log.info("The nightly report workflow %s succeeded.", run_url)


if __name__ == "__main__":
    main()
