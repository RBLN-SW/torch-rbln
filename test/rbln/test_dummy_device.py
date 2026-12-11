# Owner(s): ["module: PrivateUse1"]

"""Dummy device contract (RBLN_DUMMY_DEVICE=1).

Dummy mode is an explicit opt-in that lets torch-rbln construct device tensors
and run memory transfers with no NPU present, so a model can be traced/compiled
on a host without hardware. Allocations and copies are backed by rebel's
v-memory host mirror through a dummy runtime context; torch adds no host-memory
shim of its own. It is forced regardless of physical NPU presence.

Dummy mode registers the device against RBLN_FORCE_NPU_NAME (there is no NPU to
probe for the SoC), so RBLN_FORCE_NPU_NAME must be set alongside RBLN_DUMMY_DEVICE.

RBLN_DUMMY_DEVICE must be set before ``import torch_rbln`` (the device-mapping
singleton reads it once at init), so each case runs in a fresh subprocess with
the env set.
"""

import concurrent.futures
import os
import subprocess
import sys
import textwrap

import pytest
from torch.testing._internal.common_utils import run_tests

from test.utils import is_rebel_device
from torch_rbln._internal.torch_compile_patch_helpers import DUMMY_EXECUTION_WARNING


def _clean_env() -> dict:
    """A hermetic env copy for subprocess tests.

    Strips external state these tests must not inherit:
      - TORCH_RBLN_DIAGNOSE: a test module that gates backend init sets it at import
        and may leak it into the pytest process and then into ``os.environ`` here.
      - RBLN_DEVICE_MAP / RBLN_NPUS_PER_DEVICE: a parent shell/CI mapping would
        change the dummy logical device count; tests assume the default of 1 and
        set their own map via ``env_extra`` when they need one.
      - RBLN_FORCE_NPU_NAME / RBLN_DEVICES: both feed get_npu_name() and thus the
        resolved compile target; a parent-set value would flip the no-NPU cases
        below. Tests set these explicitly via ``env_extra`` when they need them.
      - TORCH_RBLN_DISPATCH_DTYPES: an extended catalog would add dtypes to
        ``SupportedDtypes.dispatch``, which tests below iterate as the dispatch
        dtypes.
    """
    env = dict(os.environ)
    for key in (
        "TORCH_RBLN_DIAGNOSE",
        "RBLN_DEVICE_MAP",
        "RBLN_NPUS_PER_DEVICE",
        "RBLN_FORCE_NPU_NAME",
        "RBLN_DEVICES",
        "TORCH_RBLN_DISPATCH_DTYPES",
    ):
        env.pop(key, None)
    return env


def _real_npu_env() -> dict:
    """A non-dummy env that keeps the caller's RBLN_DEVICES.

    `_clean_env` drops RBLN_DEVICES so dummy cases resolve their own target, but a run
    on real hardware must stay on the NPU this test was given; without it the run
    opens physical NPU 0, which may belong to another job.
    """
    env = _clean_env()
    env.pop("RBLN_DUMMY_DEVICE", None)
    if "RBLN_DEVICES" in os.environ:
        env["RBLN_DEVICES"] = os.environ["RBLN_DEVICES"]
    return env


def _run_with_dummy(snippet: str, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = _clean_env()
    env["RBLN_DUMMY_DEVICE"] = "1"
    # Dummy mode registers the device with the runtime, which resolves the target
    # SoC from RBLN_FORCE_NPU_NAME (no NPU to probe). Provide a default; tests may
    # override via env_extra.
    env["RBLN_FORCE_NPU_NAME"] = "RBLN-CA25"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(snippet)],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        errors="replace",  # compiler logs may contain non-UTF-8 bytes
    )


def _assert_ok(proc: subprocess.CompletedProcess) -> None:
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_reports_logical_device_but_no_physical():
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        # default count is 1 (no RBLN_DEVICE_MAP set)
        assert torch.rbln.device_count() == 1, torch.rbln.device_count()
        assert torch.rbln.is_available() is True
        # physical count must not query the runtime in dummy mode; reports 0.
        assert torch.rbln.physical_device_count() == 0, torch.rbln.physical_device_count()
        print("OK")
        """
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_construct_device_tensor_with_value():
    # The exact pattern that fails on a no-NPU host without dummy mode:
    # torch.tensor(-inf, device='rbln:0') in vLLM's logits processor __init__.
    proc = _run_with_dummy(
        """
        import math, torch, torch_rbln
        t = torch.tensor(-math.inf, device="rbln:0")
        assert t.device.type == "rbln"
        back = t.cpu().item()
        assert math.isinf(back) and back < 0, back
        # device='rbln' (no index) resolves to the current device
        t2 = torch.tensor([1.0, 2.0, 3.0], device="rbln")
        assert t2.cpu().tolist() == [1.0, 2.0, 3.0]
        print("OK")
        """
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_factories_and_scalar_readback():
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        assert torch.zeros(4, device="rbln:0").cpu().tolist() == [0.0, 0.0, 0.0, 0.0]
        assert torch.full((2, 2), 7.0, device="rbln:0").cpu().tolist() == [[7.0, 7.0], [7.0, 7.0]]
        assert torch.arange(0, 5, device="rbln:0").cpu().tolist() == [0, 1, 2, 3, 4]
        assert torch.tensor(42, device="rbln:0").item() == 42
        x = torch.full((2,), 3.0, device="rbln:0")
        assert x.clone().cpu().tolist() == [3.0, 3.0]
        print("OK")
        """
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_set_device_and_context_do_not_raise():
    # With device_count() >= 1 the count-guards in torch_rbln.device pass exactly
    # like a real device, so no dummy-specific Python branch is needed.
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        torch.rbln.set_device(0)
        assert torch.rbln.current_device() == 0
        with torch.rbln.device(0):
            _ = torch.tensor(1.0, device="rbln")
        print("OK")
        """
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_device_count_honors_device_map_group_count():
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        # 3 logical-device groups -> 3 dummy logical devices.
        assert torch.rbln.device_count() == 3, torch.rbln.device_count()
        torch.tensor(1.0, device="rbln:2")  # highest index must be usable
        print("OK")
        """,
        env_extra={"RBLN_DEVICE_MAP": "[0],[1],[2]"},
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_device_map_preserves_tp_shape():
    # RBLN_DEVICE_MAP group sizes must survive so torch.compile's auto TP sizing
    # still works (topology keeps non-empty physical-id lists in dummy mode).
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        from torch_rbln._internal.rsd_utils import (
            auto_determine_num_devices,
            get_physical_device_ids,
        )
        assert get_physical_device_ids(0) == [0, 1], get_physical_device_ids(0)
        assert auto_determine_num_devices(0) == 2
        assert auto_determine_num_devices(1) == 2
        print("OK")
        """,
        env_extra={"RBLN_DEVICE_MAP": "[0,1],[2,3]"},
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_boolean_spellings():
    # RBLN_DUMMY_DEVICE is a boolean flag (shared with the rebel runtime); the
    # logical count comes from RBLN_DEVICE_MAP (default 1), not this value. Cover
    # the full truthy/falsy spellings the parser recognizes.
    #
    # The flag is sealed at startup, so every spelling needs its own interpreter -- but
    # they are independent, so they run at once instead of importing torch twelve times
    # in a row.
    truthy = ("1", "true", "t", "on", "yes", "y")
    falsy = ("0", "false", "f", "off", "no", "n")

    def run_truthy(value):
        return _run_with_dummy(
            "import torch, torch_rbln; "
            "assert torch.rbln.is_dummy_device() is True; "
            "assert torch.rbln.device_count() == 1; print('OK')",
            env_extra={"RBLN_DUMMY_DEVICE": value},
        )

    def run_falsy(value):
        env = _clean_env()
        env["RBLN_DUMMY_DEVICE"] = value
        return subprocess.run(
            [
                sys.executable,
                "-c",
                "import torch, torch_rbln; assert torch.rbln.is_dummy_device() is False; print('OK')",
            ],
            check=False,
            env=env,
            capture_output=True,
            text=True,
        )

    # Threads, because each call blocks in subprocess.run; bounded, because each child
    # costs what a torch import costs in memory.
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for spellings, run in ((truthy, run_truthy), (falsy, run_falsy)):
            for value, proc in zip(spellings, pool.map(run, spellings), strict=True):
                _assert_ok(proc)
                assert "OK" in proc.stdout, value


@pytest.mark.parametrize("invalid", ["4", "2", "maybe"])
def test_invalid_value_fails_fast(invalid):
    # RBLN_DUMMY_DEVICE is boolean, NOT an integer device count. A non-boolean
    # value is rejected loudly by the rebel runtime at startup (process aborts on
    # import) rather than silently disabling dummy mode — pin that contract.
    env = _clean_env()
    env["RBLN_DUMMY_DEVICE"] = invalid
    proc = subprocess.run(
        [sys.executable, "-c", "import torch, torch_rbln"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "boolean" in (proc.stdout + proc.stderr).lower()


def test_is_dummy_device_api():
    proc = _run_with_dummy("import torch, torch_rbln; assert torch.rbln.is_dummy_device() is True; print('OK')")
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_is_dummy_device_false_without_env():
    env = _clean_env()
    env.pop("RBLN_DUMMY_DEVICE", None)
    proc = subprocess.run(
        [sys.executable, "-c", "import torch, torch_rbln; assert torch.rbln.is_dummy_device() is False; print('OK')"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


# A malformed map is surfaced by the point-of-use entry point, not by device_count():
# enumeration is a quiet probe that reports 0 (see test_privateuse1_contract.py), while
# device_count_ensure_non_zero() -- the torch.rbln.current_device() / set_device() /
# allocation path -- raises with the detail. Both cases below are rejectable without
# hardware, which is why they can assert under dummy.


def test_device_map_rejects_duplicate_physical_id():
    # Duplicate ids are rejectable without hardware; dummy must reject like real.
    proc = _run_with_dummy(
        "import torch, torch_rbln; torch_rbln._C.device_count_ensure_non_zero()",
        env_extra={"RBLN_DEVICE_MAP": "[0],[0]"},
    )
    assert proc.returncode != 0
    assert "more than one logical device" in (proc.stdout + proc.stderr).lower()


def test_device_map_rejects_invalid_group_size():
    # TP=3 is not an allowed group size; dummy must reject it like real hardware
    # so a config that compiles under dummy also runs on an NPU.
    proc = _run_with_dummy(
        "import torch, torch_rbln; torch_rbln._C.device_count_ensure_non_zero()",
        env_extra={"RBLN_DEVICE_MAP": "[0,1,2]"},
    )
    assert proc.returncode != 0
    assert "valid sizes" in (proc.stdout + proc.stderr).lower()


def test_device_count_stays_quiet_on_a_malformed_map():
    # The counterpart: the same malformed map must NOT make enumeration raise, or every
    # co-tenant that merely asks whether an NPU exists inherits the failure.
    proc = _run_with_dummy(
        "import torch, torch_rbln; print('COUNT', torch.rbln.device_count(), torch.rbln.is_available())",
        env_extra={"RBLN_DEVICE_MAP": "[0,1,2]"},
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "COUNT 0 False" in proc.stdout


def test_torch_compile_tracing_smoke():
    # Dummy mode's purpose is the no-NPU compile path. A custom backend that does
    # not lower to the device confirms dynamo can fakify and trace over dummy rbln
    # tensors (full rebel compilation is execution-triggered and validated via the
    # vLLM VLLM_RBLN_COMPILE_ONLY flow, which writes artifacts without executing).
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        def backend(gm, example_inputs):
            return gm.forward  # eager replay; ops fall back to CPU in dummy mode
        f = torch.compile(lambda x: x * 2 + 1, backend=backend, fullgraph=True)
        x = torch.ones(4, device="rbln:0", dtype=torch.float64)
        assert f(x).cpu().tolist() == [3.0, 3.0, 3.0, 3.0]
        print("OK")
        """
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_offload_runs_in_dummy_mode():
    # torch.rbln.offload() flips a runtime flag; on the dummy context it is a safe
    # no-op and tensor allocation inside the block still works.
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        with torch.rbln.offload():
            t = torch.tensor([1.0, 2.0], device="rbln:0")
        assert t.cpu().tolist() == [1.0, 2.0]
        print("OK")
        """
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_cache_management_reaches_runtime_in_dummy_mode():
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        t = torch.zeros(1 << 20, device="rbln:0")  # marks the device context initialized
        del t
        torch.rbln.empty_cache(0)
        torch.accelerator.empty_cache()
        torch.rbln.reset_accumulated_memory_stats(0)
        torch.rbln.reset_peak_memory_stats(0)
        print("OK")
        """
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


@pytest.mark.parametrize("npus_per_device", [1, 2, 4, 8])
def test_npus_per_device_sets_single_group_tp(npus_per_device):
    # RBLN_NPUS_PER_DEVICE=N (no RBLN_DEVICE_MAP) -> one logical device of size N
    # (TP=N). Sizes valid on both dev and deploy builds; the group is host-only indices
    # in dummy mode, so no NPU is needed to materialize a width-N device.
    proc = _run_with_dummy(
        """
        import os
        import torch, torch_rbln
        from torch_rbln._internal.rsd_utils import auto_determine_num_devices, get_physical_device_ids
        n = int(os.environ["RBLN_NPUS_PER_DEVICE"])
        assert torch.rbln.device_count() == 1, torch.rbln.device_count()
        assert get_physical_device_ids(0) == list(range(n)), get_physical_device_ids(0)
        assert auto_determine_num_devices(0) == n
        torch.tensor(1.0, device="rbln:0")  # device of size N is usable
        print("OK")
        """,
        env_extra={"RBLN_NPUS_PER_DEVICE": str(npus_per_device)},
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


@pytest.mark.parametrize(
    ("device_map", "expected_count", "expected_ids0"),
    [
        ("[0]", 1, [0]),  # single device, TP=1
        ("[0],[1]", 2, [0]),  # two devices, TP=1 each
        ("[0,1]", 1, [0, 1]),  # single device, TP=2
        ("[0,1,2,3]", 1, [0, 1, 2, 3]),  # single device, TP=4
        ("[0,1],[2,3]", 2, [0, 1]),  # two devices, TP=2 each
    ],
)
def test_device_map_shapes(device_map, expected_count, expected_ids0):
    # RBLN_DEVICE_MAP shape must survive into the dummy topology: the logical-device
    # count and per-device TP shape (physical ids of device 0) match real hardware,
    # so a config that compiles under dummy also runs on an NPU.
    proc = _run_with_dummy(
        """
        import os
        import torch, torch_rbln
        from torch_rbln._internal.rsd_utils import get_physical_device_ids
        count = int(os.environ["EXP_COUNT"])
        ids0 = [int(x) for x in os.environ["EXP_IDS0"].split(",")]
        assert torch.rbln.device_count() == count, torch.rbln.device_count()
        assert get_physical_device_ids(0) == ids0, get_physical_device_ids(0)
        torch.tensor(1.0, device=f"rbln:{count - 1}")  # highest index is usable
        print("OK")
        """,
        env_extra={
            "RBLN_DEVICE_MAP": device_map,
            "EXP_COUNT": str(expected_count),
            "EXP_IDS0": ",".join(str(i) for i in expected_ids0),
        },
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


# A physical device id past any realistic host's range. With RBLN_FORCE_NPU_NAME set,
# dummy registration takes the SoC from the env instead of probing hardware, so
# this id is a pure shape marker and no real NPU is ever touched -- the no-device
# path is exercised even on a machine that physically has NPUs.
_NO_NPU_MAP = "[99]"


_COMPILE_ONLY_SNIPPET = """
import glob, os, tempfile
import torch, torch_rbln

cache = tempfile.mkdtemp(prefix="rbln_dummy_compile_")
opts = {"mode": ["compile_only"], "cache_dir": cache}
npu = os.environ.get("RBLN_DUMMY_TEST_NPU")
if npu:
    opts["npu"] = npu


class Net(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x) * 2.0 + 1.0


m = Net().eval().to("rbln:0")
x = torch.tensor([-1.0, 0.0, 1.0, 2.0], device="rbln:0")
# compile_only writes the artifact and returns placeholder outputs without executing.
out = torch.compile(m, backend="rbln", dynamic=False, options=opts)(x)
assert out.device.type == "rbln" and tuple(out.shape) == (4,), (out.device, out.shape)
arts = glob.glob(os.path.join(cache, "*.rbln"))
assert len(arts) == 1 and os.path.getsize(arts[0]) > 0, arts
print("OK")
"""


def test_compile_only_uses_force_npu_name_when_no_npu_option():
    # No `npu` option: the compile target is resolved from RBLN_FORCE_NPU_NAME (the SoC
    # dummy mode registers against), and a .rbln artifact is written for it.
    proc = _run_with_dummy(
        _COMPILE_ONLY_SNIPPET,
        env_extra={
            "RBLN_FORCE_NPU_NAME": "RBLN-CA25",
            "RBLN_DEVICE_MAP": _NO_NPU_MAP,
            # Pin the level so the result does not depend on the caller's shell: an
            # inherited ERROR hides the warning, and the no-warning check below would
            # pass even if the compile_only exemption broke.
            "TORCH_RBLN_LOG_LEVEL": "WARNING",
        },
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout
    # Compiled for the registered SoC, no mismatch warning.
    out = proc.stdout + proc.stderr
    assert "Target NPU: RBLN-CA25" in out, proc.stderr
    assert "differs from" not in out, proc.stderr
    # A compile_only build runs nothing on the device, so it must not log the warning.
    assert DUMMY_EXECUTION_WARNING not in proc.stderr, proc.stderr


def test_compile_only_npu_option_overrides_force_npu_name():
    # An explicit `npu` option wins over RBLN_FORCE_NPU_NAME: the artifact targets the
    # requested SoC and rebel warns that it differs from the registered machine SoC.
    proc = _run_with_dummy(
        _COMPILE_ONLY_SNIPPET,
        env_extra={
            "RBLN_FORCE_NPU_NAME": "RBLN-CA25",
            "RBLN_DUMMY_TEST_NPU": "RBLN-CR03",
            "RBLN_DEVICE_MAP": _NO_NPU_MAP,
        },
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout
    out = proc.stdout + proc.stderr
    assert "Target NPU: RBLN-CR03" in out, proc.stderr
    assert "differs from" in out, proc.stderr


# The three ways torch.compile reaches CompiledFunctionWrapper: model positionally, the
# factory/decorator form (no model in *args), and model= as a keyword. Each must come
# back wrapped, or RBLN failover and CPU fallback do not apply to it.
_COMPILE_FORMS = {
    "positional": 'torch.compile(m, backend="rbln", dynamic=False, options={"npu": "RBLN-CA25"})',
    "decorator": 'torch.compile(backend="rbln", dynamic=False, options={"npu": "RBLN-CA25"})(m)',
    "keyword": 'torch.compile(model=m, backend="rbln", dynamic=False, options={"npu": "RBLN-CA25"})',
}


@pytest.mark.parametrize("form", list(_COMPILE_FORMS))
def test_compiled_graph_executes_on_dummy_context(form):
    # Dummy mode runs a compiled graph without error but computes nothing, so only the
    # output's device and shape are checked. No _NO_NPU_MAP: running an op needs the
    # default device map, and dummy mode already keeps it off any real NPU.
    proc = _run_with_dummy(
        f"""
        import torch, torch_rbln
        from torch_rbln._internal.torch_compile_patch_helpers import CompiledFunctionWrapper
        m = torch.nn.Linear(4, 4).eval().to("rbln:0")
        f = {_COMPILE_FORMS[form]}
        assert isinstance(f, CompiledFunctionWrapper), type(f)
        out = f(torch.ones(1, 4, device="rbln:0"))
        assert out.device.type == "rbln" and tuple(out.shape) == (1, 4), (out.device, out.shape)
        print("OK")
        """,
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_compile_only_decorator_form_is_allowed():
    # A compile_only build through the decorator form writes the artifact, mirroring
    # the positional compile_only path.
    proc = _run_with_dummy(
        """
        import glob, os, tempfile
        import torch, torch_rbln

        cache = tempfile.mkdtemp(prefix="rbln_dummy_compile_")
        opts = {"mode": ["compile_only"], "cache_dir": cache, "npu": "RBLN-CA25"}
        m = torch.nn.Linear(4, 4).eval().to("rbln:0")
        f = torch.compile(backend="rbln", dynamic=False, options=opts)(m)
        out = f(torch.ones(1, 4, device="rbln:0"))
        assert out.device.type == "rbln" and tuple(out.shape) == (1, 4), (out.device, out.shape)
        arts = glob.glob(os.path.join(cache, "*.rbln"))
        assert len(arts) == 1 and os.path.getsize(arts[0]) > 0, arts
        print("OK")
        """,
        env_extra={"RBLN_DEVICE_MAP": _NO_NPU_MAP},
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_eager_dispatch_dtype_ops_return_rbln_metadata_in_dummy_mode():
    # Dummy mode exposes output metadata for dispatch dtypes. int64 is included
    # because the pinned compiler accepts it and keeps arithmetic on the host.
    # No _NO_NPU_MAP, as in test_compiled_graph_executes_on_dummy_context.
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        from torch_rbln._internal.ops_utils import SupportedDtypes
        for dt in SupportedDtypes.dispatch:
            for shape in [(4, 64), (4, 8)]:  # aligned and unaligned last dim
                a = torch.ones(*shape, device="rbln:0", dtype=dt)
                b = torch.ones(*shape, device="rbln:0", dtype=dt)
                outs = (torch.softmax(a, dim=-1), a + b) if dt.is_floating_point else (a + b,)
                for out in outs:
                    assert out.device.type == "rbln", (dt, shape, out.device)
                    assert out.dtype == dt and tuple(out.shape) == shape, (dt, shape, out.dtype, out.shape)
        print("OK")
        """,
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


# Each snippet runs more than one program, so a warning per program shows up as a
# count above one.
_DEVICE_RUN_SNIPPETS = {
    "eager": """
        import torch, torch_rbln
        a = torch.ones(4, 64, device="rbln:0", dtype=torch.float16)
        a + a
        torch.softmax(a, dim=-1)
        print("OK")
        """,
    "graph": """
        import torch, torch_rbln
        m = torch.nn.Linear(4, 4).eval().to("rbln:0")
        f = torch.compile(m, backend="rbln", dynamic=False, options={"npu": "RBLN-CA25"})
        f(torch.ones(1, 4, device="rbln:0"))
        f(torch.ones(2, 4, device="rbln:0"))
        print("OK")
        """,
}


@pytest.mark.parametrize("path", list(_DEVICE_RUN_SNIPPETS))
def test_device_run_warns_once_on_dummy_context(path):
    # Pin the level so the result does not depend on the caller's shell: an inherited
    # ERROR hides the warning, and this test would fail with correct code.
    proc = _run_with_dummy(_DEVICE_RUN_SNIPPETS[path], env_extra={"TORCH_RBLN_LOG_LEVEL": "WARNING"})
    _assert_ok(proc)
    count = proc.stderr.count(DUMMY_EXECUTION_WARNING)
    assert count == 1, f"expected the warning once, got {count}:\n{proc.stderr}"


def test_op_under_remapped_device_map_runs_on_device():
    # Under a remapped map the inputs sit on the mapped device, and the op must run
    # there too (#344). A runtime built on any other device rejects the inputs, and
    # with CPU fallback on that is silent (correct values, wrong place), so this
    # relies on the suite disabling compile_error fallback.
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        a = torch.ones(4, 64, device="rbln:0", dtype=torch.float16)
        a + a
        m = torch.nn.Linear(4, 4).eval().to("rbln:0")
        torch.compile(m, backend="rbln", dynamic=False, options={"npu": "RBLN-CA25"})(torch.ones(1, 4, device="rbln:0"))
        print("OK")
        """,
        env_extra={"RBLN_DEVICE_MAP": _NO_NPU_MAP},
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_eager_host_dtype_op_runs_on_cpu():
    # A host dtype (fp64) never runs on the NPU -- even on real hardware it
    # CPU-falls-back. Dummy mode must keep that behavior (not reject it), so the result
    # matches CPU.
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        a = torch.ones(4, 8, device="rbln:0", dtype=torch.float64)
        assert (a + a).cpu().tolist() == [[2.0] * 8] * 4
        print("OK")
        """,
        env_extra={"RBLN_DEVICE_MAP": _NO_NPU_MAP},
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


def test_set_device_layout_like_raises_in_dummy_without_materialized_ref():
    # Not special-cased for dummy: a plain tensor has no device physical view, so the op
    # raises a catchable RuntimeError (same precondition a real NPU raises), not a
    # no-op.
    proc = _run_with_dummy(
        """
        import torch, torch_rbln
        a = torch.empty(64, device="rbln:0", dtype=torch.float16)
        b = torch.empty(64, device="rbln:0", dtype=torch.float16)
        try:
            torch.rbln.set_device_layout_like(a, b)
        except RuntimeError as e:
            assert "physical view" in str(e) or "set_device_alloc_layout_like" in str(e), str(e)
            print("OK")
        else:
            raise AssertionError("expected RuntimeError (ref has no materialized physical view)")
        """,
        env_extra={"RBLN_DEVICE_MAP": _NO_NPU_MAP},
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


# An out-of-range system device id: RBLN_DEVICES remaps user device 0 onto it, the
# probe misses, and 0 logical devices remain (distinct from RBLN_DEVICE_MAP, which
# declares a logical device that only fails when actually opened).
_NO_NPU_DEVICES = "999"


def test_dummy_is_required_no_silent_cpu():
    # The out-of-range RBLN_DEVICES leaves 0 logical devices. WITHOUT dummy mode
    # the first device op must fail loudly (no silent host fallback) -- dummy is
    # an explicit opt-in, not an implicit no-NPU shim.
    env = _clean_env()
    env.pop("RBLN_DUMMY_DEVICE", None)
    env["RBLN_DEVICES"] = _NO_NPU_DEVICES
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import torch, torch_rbln
                try:
                    torch.tensor([1.0], device="rbln:0")
                except RuntimeError as e:
                    assert "no logical device" in str(e), str(e)
                    print("OK")
                else:
                    raise AssertionError("expected RuntimeError: no logical device")
                """
            ),
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


# Decoder (embedding + causal self-attention with a KV cache + MLP + LM head)
# shared by the compile (dummy) and run (real device) steps below. Same seed =>
# identical weights in both subprocesses, so the NPU argmax can be checked against
# the CPU reference. Two graphs mirror real inference: prefill (whole prompt) and
# decode (one token, consuming the prefill KV cache).
_DECODER_MODEL = """
torch.manual_seed(0)
_VOCAB, _D, _H, _HD, _L = 64, 32, 4, 8, 6


class _Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(_VOCAB, _D)
        self.ln = torch.nn.LayerNorm(_D)
        self.qkv = torch.nn.Linear(_D, 3 * _D)
        self.o = torch.nn.Linear(_D, _D)
        self.ln2 = torch.nn.LayerNorm(_D)
        self.fc1 = torch.nn.Linear(_D, 4 * _D)
        self.fc2 = torch.nn.Linear(4 * _D, _D)
        self.lnf = torch.nn.LayerNorm(_D)
        self.head = torch.nn.Linear(_D, _VOCAB)

    def _qkv(self, h):
        b, t = h.shape[0], h.shape[1]
        q, k, v = self.qkv(h).split(_D, dim=2)
        return tuple(z.view(b, t, _H, _HD).transpose(1, 2) for z in (q, k, v))

    def _tail(self, x, a):
        b, t = a.shape[0], a.shape[2]
        x = x + self.o(a.transpose(1, 2).reshape(b, t, _D))
        x = x + self.fc2(torch.nn.functional.gelu(self.fc1(self.ln2(x))))
        return self.head(self.lnf(x))

    def prefill(self, ids):
        x = self.emb(ids)
        q, k, v = self._qkv(self.ln(x))
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self._tail(x, a), k, v

    def decode(self, ids, past_k, past_v):
        x = self.emb(ids)
        q, k, v = self._qkv(self.ln(x))
        k = torch.cat([past_k, k], dim=2)
        v = torch.cat([past_v, v], dim=2)
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self._tail(x, a), k, v


_IDS = [list(range(1, _L + 1))]
_DTOK = [[7]]
"""

_DECODER_COMPILE = (
    """
import glob, os
import torch, torch_rbln
from rebel._C import get_npu_name

npu = get_npu_name(0)  # dummy mode: resolves to RBLN_FORCE_NPU_NAME (the real machine SoC)
print("NPU", npu)
"""
    + _DECODER_MODEL
    + """
m = _Decoder().eval().to("rbln:0")
opt = {{"mode": ["compile_only"], "cache_dir": {cache!r}, "npu": npu}}
try:  # compile_only writes each artifact; the call itself errors (no real device)
    torch.compile(m.prefill, backend="rbln", dynamic=False, options=opt)(
        torch.tensor(_IDS, device="rbln:0"))
except Exception:
    pass
try:  # distinct past_k/past_v so the graph matches the run (aliasing would specialize)
    pk = torch.zeros(1, _H, _L, _HD, device="rbln:0")
    pv = torch.zeros(1, _H, _L, _HD, device="rbln:0")
    torch.compile(m.decode, backend="rbln", dynamic=False, options=opt)(
        torch.tensor(_DTOK, device="rbln:0"), pk, pv)
except Exception:
    pass
assert len(glob.glob(os.path.join({cache!r}, "*.rbln"))) == 2, "expected 2 artifacts (prefill+decode)"
print("OK")
"""
)

_DECODER_RUN = (
    """
import glob, os
import torch, torch_rbln
"""
    + _DECODER_MODEL
    + """
m = _Decoder().eval()
# CPU reference (same seed => same weights as the compiled model)
lp, k, v = m.prefill(torch.tensor(_IDS))
ld, _, _ = m.decode(torch.tensor(_DTOK), k, v)
want = (int(lp[0, -1].argmax()), int(ld[0, -1].argmax()))

m = m.to("rbln:0")
opt = {{"cache_dir": {cache!r}, "npu": {npu!r}}}
prefill = torch.compile(m.prefill, backend="rbln", dynamic=False, options=opt)
decode = torch.compile(m.decode, backend="rbln", dynamic=False, options=opt)
before = set(glob.glob(os.path.join({cache!r}, "*.rbln")))
lp2, k2, v2 = prefill(torch.tensor(_IDS, device="rbln:0"))
ld2, _, _ = decode(torch.tensor(_DTOK, device="rbln:0"), k2, v2)
after = set(glob.glob(os.path.join({cache!r}, "*.rbln")))
assert not (after - before), "recompiled instead of loading the dummy-built artifacts"
got = (int(lp2[0, -1].argmax().cpu()), int(ld2[0, -1].argmax().cpu()))
assert got == want, (got, want)
print("OK")
"""
)


@pytest.mark.serial
@pytest.mark.npu(count=1)
# Not xfail_rebel(): that helper is strict, and the fault sits in the pinned compiler,
# so a rebel-compiler that compiles this decoder again must not fail the job on XPASS.
# `-rEfX` still reports the XPASS, which is the signal to drop this marker.
@pytest.mark.xfail(
    condition=is_rebel_device(),
    reason="known issue: the pinned rebel-compiler does not compile this decoder for the REBEL "
    "target; drop once the pin carries a build that does",
    strict=False,
)
def test_dummy_compiled_prefill_decode_runs_on_real_npu(tmp_path):
    # End-to-end purpose of dummy mode: prefill/decode graphs compiled with no NPU
    # (allocations host-backed by rebel v-memory, no device opened) must load and run
    # correctly on a real NPU. Detect the real NPU first (non-dummy probe), compile
    # both graphs for exactly that SoC in a dummy subprocess, then load + run
    # prefill->decode (KV cache handed from prefill into decode) on the real device
    # and check the argmax equals the CPU reference.
    probe = subprocess.run(
        [sys.executable, "-c", "from rebel._C import get_npu_name; print(get_npu_name(0) or '')"],
        check=False,
        env=_real_npu_env(),
        capture_output=True,
        text=True,
        errors="replace",
    )
    npu = probe.stdout.strip()

    cache = str(tmp_path / "cache")
    # Dummy compile targets the real machine SoC via RBLN_FORCE_NPU_NAME; no NPU is
    # opened.
    proc = _run_with_dummy(_DECODER_COMPILE.format(cache=cache), env_extra={"RBLN_FORCE_NPU_NAME": npu})
    _assert_ok(proc)
    assert "OK" in proc.stdout

    env = _real_npu_env()  # non-dummy: the real NPU loads and runs the dummy-built graphs
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_DECODER_RUN.format(cache=cache, npu=npu))],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
    )
    _assert_ok(proc)
    assert "OK" in proc.stdout


if __name__ == "__main__":
    run_tests()
