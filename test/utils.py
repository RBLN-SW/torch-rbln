import ast
import multiprocessing
import os
import random
import subprocess
import sys
from contextlib import contextmanager

import numpy as np
import pytest
import torch

from torch_rbln import _C
from torch_rbln._internal.device_arch_utils import is_atom_device, is_rebel_device
from torch_rbln._internal.ops_utils import SupportedDtypes
from torch_rbln._internal.rdma_env import apply_default_rbln_network_environment


DISPATCH_DTYPES = list(SupportedDtypes.dispatch)
# get_device_capability() returns a set, whose order changes between processes.
# Sort it so that every pytest-xdist worker collects the tests in one order.
SUPPORTED_DTYPES = sorted(torch.accelerator.get_device_capability()["supported_dtypes"], key=str)

FP32_DEVICE_RANGE = (2.0**-29, 8.0e9)

COMP_DTYPE_ULP = 2.0**-9

_DEFAULT_DISTRIBUTED_MASTER_PORT = "29604"


def configure_rbln_network_for_autoport_tests() -> None:
    """Set ``RBLN_*`` IP defaults for autoport tests that spawn fresh Python processes.

    Must run in the parent test process **before** ``subprocess.run`` so children
    inherit ``RBLN_LOCAL_IP``, ``RBLN_ROOT_IP``, and optionally probed
    ``RBLN_RDMA_IP`` when ``torch_rbln`` / ``librbln`` load in the subprocess.
    See :mod:`torch_rbln._internal.rdma_env`.
    """
    apply_default_rbln_network_environment()


def configure_master_port_for_rccl_tests(default_port: str = _DEFAULT_DISTRIBUTED_MASTER_PORT) -> None:
    """Apply MASTER_PORT policy for RBLN distributed tests.

    When RCCL_PORT_GEN=1, RCCL uses the autoport / unique-id init path; the
    process group still needs MASTER_PORT for the TCP store. In that case the
    user must set MASTER_PORT in the environment. Otherwise we set a default
    port (without clobbering an existing MASTER_PORT).
    """
    if os.environ.get("RCCL_PORT_GEN") == "1":
        if not os.environ.get("MASTER_PORT"):
            sys.exit(
                "RCCL_PORT_GEN=1 requires MASTER_PORT to be set in the environment "
                f"(e.g. export MASTER_PORT=29500). Unset RCCL_PORT_GEN or set it to "
                f"empty to use the test default ({default_port})."
            )
        return
    os.environ.setdefault("MASTER_PORT", default_port)


def assert_device_resident_dtype(dtype: torch.dtype) -> None:
    """Fail unless the device advertises `dtype` as device-resident.

    Only fp16/bf16/fp32 are (`kCapabilityDtypes`); another dtype accepts
    ``device="rbln"`` but stays host-backed, so an ordering test written on it would run
    entirely on the host and pass with a broken fence. Per-tensor byte counting cannot
    stand in for this: allocation is lazy and small elementwise ops take CPU fast paths.
    """
    advertised = torch.accelerator.get_device_capability()["supported_dtypes"]
    assert dtype in advertised, f"{dtype} is not device-resident; advertised: {advertised}"


def assert_rounding_close(actual: torch.Tensor, expected: torch.Tensor, x: torch.Tensor) -> None:
    """Compare `ceil`/`floor` exactly, except ±1 near an integer or below fp32 range."""
    x = x.detach().cpu().float()
    actual, expected = actual.cpu(), expected.cpu()
    loose = ((x - x.round()).abs() <= x.abs() * COMP_DTYPE_ULP) | (x.abs() < FP32_DEVICE_RANGE[0])
    torch.testing.assert_close(actual[~loose], expected[~loose], rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(actual[loose], expected[loose], rtol=0, atol=1, equal_nan=True)


def assert_extrema_grads_close(actual, expected, *, a, b, is_max, atol, rtol, equal_nan):
    """Check routing of the unit gradients supplied by check_backward_formula."""
    grads = tuple(t.cpu() for t in actual)
    refs = tuple(t.cpu() for t in expected)
    gap = (a - b).abs()
    near_tie = (gap > 0) & (gap <= torch.maximum(a.abs(), b.abs()) * COMP_DTYPE_ULP)
    if not near_tie.any() or not (a.isfinite().all() and b.isfinite().all()):
        torch.testing.assert_close(grads, refs, atol=atol, rtol=rtol, equal_nan=equal_nan)
        return

    wins = torch.gt if is_max else torch.lt
    for grad, ref, x, other in zip(grads, refs, (a, b), (b, a), strict=True):
        if grad.shape != x.shape or ref.shape != x.shape:
            msg = f"Expected gradients of shape {x.shape}, got {grad.shape} and {ref.shape}"
            raise AssertionError(msg)
        count = near_tie.float().sum_to_size(x.shape)
        fixed = (wins(x, other) & ~near_tie).float() + 0.5 * (x == other)
        lower = fixed.sum_to_size(x.shape)
        affected = count > 0
        torch.testing.assert_close(grad[~affected], ref[~affected], atol=atol, rtol=rtol, equal_nan=equal_nan)
        # Each near-tie contributes 0, 0.5 or 1 before broadcast gradients are reduced.
        routed = grad[affected] - lower[affected]
        allowed = torch.minimum((routed * 2).round().clamp_min(0) / 2, count[affected])
        torch.testing.assert_close(routed, allowed, atol=0, rtol=0)

    # Broadcast backward retains independent totals along the shared dimensions.
    common_rank = min(a.ndim, b.ndim)
    shared_shape = tuple(a.shape[d] if a.shape[d] == b.shape[d] else 1 for d in range(-common_rank, 0))
    total = grads[0].sum_to_size(shared_shape) + grads[1].sum_to_size(shared_shape)
    units = torch.ones_like(gap).sum_to_size(shared_shape)
    torch.testing.assert_close(total, units, atol=0, rtol=0)


def set_deterministic_seeds(seed: int):
    """Set deterministic seeds for reproducibility.

    Note: In multiprocessing contexts (e.g., mp.spawn), each child process
    starts with a fresh random state. This function must be called within
    each spawned process to ensure reproducibility, as seeds set in the
    parent process are not inherited by child processes.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    random.seed(seed)


def xfail_atom(reason: str):
    """Strict xfail on ATOM, inert elsewhere.

    An unexpected pass fails the suite, signaling the marker can be removed once ATOM
    gains support.
    """
    return pytest.mark.xfail(condition=is_atom_device(), reason=reason, strict=True)


def xfail_rebel(reason: str):
    """Strict xfail on REBEL, inert elsewhere.

    An unexpected pass fails the suite, signaling the marker can be removed once REBEL
    gains support.
    """
    return pytest.mark.xfail(condition=is_rebel_device(), reason=reason, strict=True)


def spawn_target_with_clean_exit(rank: int, test_func, *args) -> None:
    """Run ``test_func`` under ``mp.spawn`` and force a clean exit on success.

    mp.spawn reports worker exit code as ProcessExitedException on SIGSEGV.
    Python teardown in a worker that has compiled any module via rebel-compiler
    segfaults in unloaded JIT .so destructors, so skip Python shutdown on
    success. Exceptions still propagate to mp.spawn for normal failure
    reporting.

    Use as the first positional argument to ``mp.spawn`` and pass the real
    target plus its args via ``args=(test_func, *test_args)``.
    """
    test_func(rank, *args)
    os._exit(0)


def _run_rank_in_env(rank: int, env: dict[str, str], test_func, *args) -> None:
    os.environ.clear()
    os.environ.update(env)
    spawn_target_with_clean_exit(rank, test_func, *args)


def run_ranks(test_func, args: tuple, nprocs: int) -> None:
    """Run ``test_func(rank, *args)`` on ``nprocs`` ranks, as ``mp.spawn`` does.

    The ranks fork from a forkserver that has imported ``torch`` -- and with it
    ``torch_rbln`` -- and has never touched a device, so a rank pays for neither the
    imports nor inherited device state. A rank would otherwise keep the environment the
    server started with, so it first takes the caller's. A value read before that still
    comes from the server's: what ``torch_rbln`` reads at import, and what the test
    module's top level reads, since a rank imports it while unpickling ``test_func``. A
    test that varies such a variable uses ``mp.spawn`` with
    ``spawn_target_with_clean_exit``.
    """
    multiprocessing.set_forkserver_preload(["torch"])
    torch.multiprocessing.start_processes(
        _run_rank_in_env,
        args=(dict(os.environ), test_func, *args),
        nprocs=nprocs,
        join=True,
        start_method="forkserver",
    )


def run_snippet(code: str, *, env: dict[str, str] | None = None, unset: tuple[str, ...] = (), timeout: int = 600):
    """Run ``code`` in a fresh interpreter; return its printed ``RESULT <literal>``.

    ``env`` is applied (and ``unset`` names removed) before the child imports anything,
    which is how import-time settings like ``TORCH_RBLN_DISPATCH_DTYPES`` must be set.
    The child must exit 0; the literal on its last ``RESULT`` line comes back parsed.
    """
    child_env = {k: v for k, v in os.environ.items() if k not in unset}
    child_env.update(env or {})
    proc = subprocess.run(
        [sys.executable, "-c", code], check=False, env=child_env, capture_output=True, text=True, timeout=timeout
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, proc.stderr[-2000:]
    return ast.literal_eval(lines[-1][len("RESULT ") :])


def run_in_isolated_process(func, *args):
    """Run `func` in a freshly spawned process and propagate failures.

    Useful when a test requires a clean process state (e.g. fresh device
    counters, singleton re-initialization, or module-level C++ state).
    The "spawn" start method guarantees no inherited state from the parent.

    `func` and every element of `args` must be picklable (module-level
    functions, primitive types, dataclasses, etc.).
    """
    ctx = multiprocessing.get_context("spawn")
    p = ctx.Process(target=func, args=args)
    p.start()
    p.join()
    if p.exitcode != 0:
        msg = f"{func.__name__} failed with exit code {p.exitcode}"
        raise RuntimeError(msg)


# =============================================================================
# CPU fallback report: the window a test opens around the op under test
# =============================================================================

CpuFallbackCounts = dict[tuple[str, str], int]

# Set by the --fallback-report plugin (test/conftest.py) around each test call.
_cpu_fallback_recorder = None


def set_cpu_fallback_recorder(recorder) -> None:
    global _cpu_fallback_recorder
    _cpu_fallback_recorder = recorder


def _cpu_fallback_counts() -> CpuFallbackCounts:
    """The per-op counts every CPU fallback path records."""
    return {(op, reason): n for op, reason, n in _C._dispatch_fallback_by_op_reason()}


class CpuFallbackRecorder:
    """The CPU fallbacks of one test, summed over the windows it opened."""

    def __init__(self):
        self.windows = 0
        self.windows_with_fallback = 0
        self.reasons_by_op: dict[str, dict[str, int]] = {}
        self.reset_detected = False

    def add(self, before: CpuFallbackCounts, after: CpuFallbackCounts) -> None:
        self.windows += 1
        fell_back = False
        for (op, reason), n in after.items():
            delta = n - before.get((op, reason), 0)
            if delta > 0:
                fell_back = True
                by_reason = self.reasons_by_op.setdefault(op, {})
                by_reason[reason] = by_reason.get(reason, 0) + delta
        self.windows_with_fallback += fell_back
        # A count below where the window started: the test reset the counters inside it.
        self.reset_detected |= any(after.get(key, 0) < n for key, n in before.items())

    def record(self) -> dict:
        return {
            "windows_total": self.windows,
            "windows_with_fallbacks": self.windows_with_fallback,
            "cpu_fallback": sum(n for reasons in self.reasons_by_op.values() for n in reasons.values()),
            "cpu_fallback_reasons_by_op": self.reasons_by_op,
            "cpu_fallback_reset_detected": self.reset_detected,
        }


@contextmanager
def measure_cpu_fallbacks():
    """Attribute the CPU fallbacks inside the block to the running test's entry in the
    ``--fallback-report`` (test/conftest.py); a no-op when no report is written.

    Put it around the op under test only, not around input generation or the
    comparison, so the record names the op's fallbacks and not the harness's. A
    fallback is counted when the op dispatches, on the calling thread, so the block
    needs no synchronization and device work still pending from before it is not
    counted.
    """
    recorder = _cpu_fallback_recorder
    if recorder is None:
        yield
        return
    before = _cpu_fallback_counts()
    try:
        yield
    finally:
        recorder.add(before, _cpu_fallback_counts())
