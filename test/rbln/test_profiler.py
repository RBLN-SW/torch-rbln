# Owner(s): ["module: PrivateUse1"]

"""User-level tests for ``torch.rbln.explain()`` — the hidden-overhead profiler.

A normal PyTorch op can silently round-trip the host or fall back to CPU for
reasons the user never asked for. These tests drive real ops on the ``rbln``
device and assert the profiler surfaces those hidden events, and ONLY those.

Mapping to the profiler signal taxonomy discussed in design (A-E):

  * copy host-bounce  -> ``hidden_host_bounce``   (torch-side) [core]
  * A recompile       -> ``dispatch.recompile_miss`` (torch-side)
  * B cpu_fallback    -> ``dispatch.cpu_fallback``    (torch-side)
  * runtime hidden-d2h cause -> ``runtime_residency`` (rebel runtime) [core]
  * C device idle / D command-stream / leaf-byte host-traffic -> deliberately
                         EXCLUDED. They are a different profiler's job
                         (dispatch/utilization, à la torch.profiler/nsys), out of
                         this profiler's hidden-overhead scope, and on the
                         executed path live in the TVM runtime where they read ~0
                         -- surfacing them would mislead. The one hidden signal
                         still missing (side-effect host-sync on the TVM
                         graph-exec path) is a tracked follow-up, not these.
  * E memory gauge    -> ``device_memory`` (rebel runtime). NOT a hidden-overhead
                         signal; kept only because it is accurate and complete
                         (every device alloc routes through BufferAllocator).

These tests therefore assert the profiler's *honesty and scope* — that it
carries the hidden-overhead signals plus the memory gauge, and EXCLUDES the
out-of-scope dispatch/utilization counters.
"""

import os
import types
from unittest import mock

import pytest
import torch
from torch.testing._internal.common_utils import run_tests, TestCase

from torch_rbln import _C, profiler as _prof
from torch_rbln.profiler import (
    _BOUNCE_SITES,
    _fix,
    _fmt_time,
    _fyi,
    _read_bounces,
    _read_rt_timing,
    _read_runtime,
    _RT_PRIMS,
    _RUNTIME_REASONS,
    _table,
)


DEV = "rbln"


@pytest.mark.npu(count=1)
class TestProfilerCopyBounce(TestCase):
    """The core signal: a hidden host round-trip behind a plain ``copy_``."""

    def test_contiguous_copy_no_torch_side_bounce(self):
        # A contiguous same-shape/dtype copy_ does NOT take torch-rbln's own host
        # path (no torch-side bounce). NOTE: the runtime residency witness may
        # still flag a hidden d2h if device residency isn't established for these
        # freshly-created tensors — that is a real finding, not a test failure —
        # so we assert only the torch-side invariant here, and let
        # test_empty_region_is_clean cover the unconditional-clean case.
        with torch.rbln.explain() as p:
            x = torch.randn(64, 64, device=DEV, dtype=torch.float16)
            y = torch.empty(64, 64, device=DEV, dtype=torch.float16)
            y.copy_(x)
        self.assertEqual(p.dump()["hidden_host_bounce"]["total_count"], 0)

    def test_d2d_int_cast_bounces_with_bytes(self):
        # An int-dtype device->device cast (int64->int32) cannot use the fp16 on-device
        # v2v engine, so it round-trips the host -> explain shows copy_d2d_host_bounce
        # with bytes, so the region is not clean. (A plain non-contiguous fp16 slice
        # copy no longer bounces here -- the runtime's strided v2v now handles it
        # on-device.)
        s = torch.tensor([3, 4, 5, 6], dtype=torch.int64).to(DEV)
        with torch.rbln.explain() as p:
            _ = s.to(torch.int32)
        hb = p.dump()["hidden_host_bounce"]
        self.assertGreaterEqual(hb["by_site"]["copy_d2d_host_bounce"]["count"], 1)
        self.assertGreater(hb["total_bytes"], 0)  # real bytes were moved through host
        self.assertFalse(p.verdict()["clean"])  # a host bounce fired -> not clean


def _fired(p):
    return {k: v["count"] for k, v in p.dump()["hidden_host_bounce"]["by_site"].items() if v["count"]}


@pytest.mark.npu(count=1)
class TestProfilerCopyFallbackSites(TestCase):
    """Copy paths that leave the direct runtime memcpy, each under its own site."""

    def test_d2d_bounce_bytes_cover_stride_span(self):
        q = torch.tensor([3, 4, 5, 6, 7], dtype=torch.int64).to(DEV)
        with torch.rbln.explain() as p:
            r = q[::2].to(torch.int32)
        site = p.dump()["hidden_host_bounce"]["by_site"]["copy_d2d_host_bounce"]
        self.assertEqual((site["count"], site["bytes"]), (1, 5 * 8))  # 3 elements span all 5
        self.assertEqual(r.cpu().tolist(), [3, 5, 7])

    def test_d2h_staging_counted(self):
        a = torch.randn(256, 512).to(DEV) + 0
        with torch.rbln.explain() as p:
            c = a[:, :256].cpu()
        self.assertEqual(_fired(p), {"copy_d2h_staging": 1})
        site = p.dump()["hidden_host_bounce"]["by_site"]["copy_d2h_staging"]
        self.assertEqual(site["bytes"], (255 * 512 + 256) * 4)
        self.assertEqual(p.dump()["hidden_host_bounce"]["total_count"], 1)
        self.assertIn("host_bounce/d2h_staging", p.report())
        self.assertEqual(c, a.cpu()[:, :256])

    def test_foreach_copy_list_overlap_counted(self):
        k = torch.randn(2, 64, 8, 16, 64).to(torch.bfloat16).to(DEV) + 0
        expected = k.cpu()
        expected[:, 10], expected[:, 11] = expected[:, 1].clone(), expected[:, 2].clone()
        with torch.rbln.explain() as p:
            torch._foreach_copy_([k[:, 10], k[:, 11]], [k[:, 1], k[:, 2]])
        self.assertEqual(_fired(p), {"foreach_copy_list_overlap": 1})
        self.assertEqual(p.dump()["copy_demotion"]["total_count"], 1)
        self.assertIn("copy_demotion/foreach_copy_list_overlap", p.report())
        self.assertEqual(k.cpu(), expected)

    def test_foreach_copy_per_pair_reasons_counted(self):
        d, s = torch.zeros(8).to(DEV) + 0, torch.randn(8).to(DEV) + 0
        a = torch.randn(64, 64).to(DEV) + 0
        cases = {
            "foreach_copy_pair_convert": ([torch.zeros(8, dtype=torch.float16).to(DEV)], [s]),
            "foreach_copy_pair_self_overlap": (
                [torch.zeros(32).to(DEV).as_strided((4, 4), (2, 1))],
                [s.view(2, 4).repeat(2, 1)],
            ),
            "foreach_copy_pair_noncontig_host": ([torch.empty(64, 32)], [a[:, :32]]),
        }
        for site, (dsts, srcs) in cases.items():
            with self.subTest(site=site):
                with torch.rbln.explain() as p:
                    torch._foreach_copy_([d, *dsts], [s, *srcs])
                fired = _fired(p)
                self.assertEqual(fired.get(site), 1)
                self.assertFalse(any(k.startswith("foreach_copy_") and k != site for k in fired), fired)

    def test_d2h_dtype_convert_of_contiguous_src_not_counted(self):
        x = torch.randn(64, 64).to(torch.bfloat16).to(DEV) + 0
        with torch.rbln.explain() as p:
            y = x.to("cpu", torch.float32)
        self.assertEqual(_fired(p), {})
        self.assertEqual(y, x.cpu().float())

    def test_help_resolves_display_labels(self):
        with torch.rbln.explain() as p:
            pass
        self.assertEqual(p.help("host_bounce/d2h_staging"), _prof._REMEDY["copy_d2h_staging"])
        self.assertEqual(p.help("host_bounce/d2d_copy"), _prof._REMEDY["copy_d2d_host_bounce"])

    def test_foreach_copy_disjoint_batch_not_counted(self):
        base = torch.zeros(32).to(DEV) + 0
        s = torch.randn(8).to(DEV) + 0
        with torch.rbln.explain() as p:
            torch._foreach_copy_([base[:8], base[8:16]], [s, s])
        self.assertEqual(_fired(p), {})

    def test_index_copy_duplicate_index_counted(self):
        x = torch.zeros(8, 16).to(DEV) + 0
        src = torch.randn(4, 16).to(DEV) + 0
        with torch.rbln.explain() as p:
            x.index_copy(0, torch.tensor([1, 3, 5, 7]).to(DEV), src)
        self.assertEqual(_fired(p), {})
        with torch.rbln.explain() as p:
            y = x.index_copy(0, torch.tensor([1, 1, 3, 5]).to(DEV), src)
        self.assertEqual(_fired(p), {"index_copy_dup_runs": 1})
        self.assertEqual(y.cpu()[[3, 5]], src.cpu()[[2, 3]])


@pytest.mark.npu(count=1)
class TestProfilerDispatchSignals(TestCase):
    """A (recompile) and B (cpu_fallback) read from the existing dispatch counters."""

    def test_cpu_fallback_counted(self):
        with torch.rbln.explain() as p:
            a = torch.ones(32, 32, device=DEV, dtype=torch.int32)  # non-fp16 -> CPU fallback
            _ = a + a
        disp = p.dump()["dispatch"]
        self.assertGreaterEqual(disp["cpu_fallback"], 1)
        # COST is surfaced too (wall ns spent in cpu_fallback), so a report can tell
        # many-cheap fallbacks from few-expensive ones. >= 0 (0 only on a _C predating
        # it).
        self.assertIn("cpu_fallback_ns", disp)
        self.assertGreaterEqual(disp["cpu_fallback_ns"], 0)
        self.assertFalse(p.verdict()["clean"])  # ran on CPU -> not clean

    def test_recompile_counted(self):
        # First use of an unusual shape forces a compile; the profiler must count
        # it as a recompile/miss (the actionable "you are recompiling" signal).
        # NOTE: whether a *repeat* is served from warm cache is a property of the
        # warm cache, not of the profiler, so it is deliberately not asserted here.
        with torch.rbln.explain() as p:
            x = torch.randn(29, 31, device=DEV, dtype=torch.float16)
            _ = x + x
        self.assertGreaterEqual(p.dump()["dispatch"]["recompile_miss"], 1)
        self.assertFalse(p.verdict()["clean"])  # a compile happened -> not clean


@pytest.mark.npu(count=1)
class TestProfilerFallbackRegimes(TestCase):
    """explain must render each dispatch regime distinctly. The decode-path study
    showed a CPU fallback is NOT automatically a host transfer: int arithmetic on a
    contiguous, host-resident tensor falls back per op but stays host-resident (lazy
    v-mem, borrow chain) — so its only cost is fallback wall-time, not d2h/bounce.
    A non-contiguous input can't be borrowed and DOES round-trip host. These lock
    that distinction so a regression can't silently turn one regime into another.
    (host-bounce WITHOUT fallback is covered by TestProfilerCopyBounce.)
    """

    def test_device_run_no_fallback_no_bounce(self):
        # Contiguous fp16 elementwise runs on-device: no CPU fallback, no host
        # bounce. (A one-time recompile may still occur; not asserted here.)
        x = torch.randn(64, 64, device=DEV, dtype=torch.float16)
        for _ in range(3):
            _ = x * 2  # warm
        with torch.rbln.explain() as p:
            _ = x * 2
        d = p.dump()
        self.assertEqual(d["dispatch"]["cpu_fallback"], 0)
        self.assertEqual(d["hidden_host_bounce"]["total_count"], 0)

    def test_fallback_without_transfer(self):
        # int ops on a CONTIGUOUS host-resident tensor fall back EVERY op but stay
        # host-resident -> NO host bounce, NO hidden d2h. explain surfaces the
        # cpu_fallback count + its wall-time, and zero transfer signals.
        a = torch.arange(256, dtype=torch.int32).to(DEV)

        def chain():
            r = a
            for _ in range(8):
                r = r - 1
            return r

        chain()  # warm
        with torch.rbln.explain() as p:
            chain()
        d = p.dump()
        self.assertGreaterEqual(d["dispatch"]["cpu_fallback"], 8)
        self.assertIn("cpu_fallback_ns", d["dispatch"])  # COST is surfaced
        self.assertEqual(d["hidden_host_bounce"]["total_count"], 0)  # contiguous -> borrowed, no copy
        if d["runtime_residency"]["available"]:
            self.assertEqual(d["runtime_residency"]["total_count"], 0)

    def test_fallback_with_transfer(self):
        # An int op on a NON-CONTIGUOUS tensor cannot be borrowed (borrow rejects
        # non-contig), so the fallback routes through a real host copy -> explain
        # shows BOTH a cpu_fallback AND a host bounce with bytes.
        m = torch.arange(256, dtype=torch.int32).reshape(16, 16).to(DEV)
        _ = m.t() - 1  # warm
        with torch.rbln.explain() as p:
            _ = m.t() - 1
        d = p.dump()
        self.assertGreaterEqual(d["dispatch"]["cpu_fallback"], 1)
        self.assertGreaterEqual(d["hidden_host_bounce"]["total_count"], 1)
        self.assertGreater(d["hidden_host_bounce"]["total_bytes"], 0)


class TestProfilerTruthfulnessAndScope(TestCase):
    """The verdict must never claim more truth than it has (C/E), and must not
    carry signals the user cannot act on (D).
    """

    @pytest.mark.npu(count=1)
    def test_runtime_signals_present_or_honestly_pending(self):
        # When the loaded librbln exposes the runtime counters, the in-scope
        # sections (hidden-d2h residency + the device-memory gauge) must be
        # present. The out-of-scope dispatch/utilization counters (leaf-byte
        # traffic, command streams, device idle) must NOT be surfaced. On an
        # older runtime, the profiler must HONESTLY mark them pending — never a
        # false clean.
        with torch.rbln.explain() as p:
            _ = torch.randn(8, 8, device=DEV, dtype=torch.float16)
        d = p.dump()
        rr = d["runtime_residency"]
        if rr["available"]:
            self.assertIn("total_count", rr)
            self.assertIn("by_reason", rr)
            self.assertIn("device_memory", d)  # E (resource gauge, kept)
            # out of hidden-overhead scope — must not be surfaced:
            self.assertNotIn("runtime_host_traffic", d)  # leaf bytes
            self.assertNotIn("command_streams", d)  # D
            self.assertNotIn("device_idle", d)  # C
        else:
            pending = " ".join(d["pending_runtime_signals"]).lower()
            self.assertIn("d2h", pending)

    @pytest.mark.npu(count=1)
    def test_device_memory_gauge(self):
        # Pure allocation (no compute) — the gauge is the device BufferAllocator's
        # reserved high-water mark, so it reads a sane non-zero peak >= current.
        with torch.rbln.explain() as p:
            _ = torch.empty(2048, 2048, device=DEV, dtype=torch.float16)
        d = p.dump()
        if not d["runtime_residency"]["available"]:
            self.skipTest("runtime gauge not exposed by the loaded librbln")
        m = d["device_memory"]
        self.assertGreaterEqual(m["peak_bytes"], m["current_bytes"])
        self.assertGreater(m["peak_bytes"], 0)

    @pytest.mark.npu(count=1)
    def test_runtime_hidden_d2h_is_cause_tagged(self):
        # Deterministic witness for the runtime hidden-d2h path. Pin lazy allocation
        # (delenv EAGER_MALLOC) so a freshly-created host-latest src forces the
        # runtime's src_not_on_device v2v hidden d2h; under eager-malloc the copy
        # completes on-device with 0 hidden d2h, so this must not depend on ambient env.
        # Assert the profiler both counts the incident AND attributes every one to a
        # named reason (no unattributed).
        with mock.patch.dict(os.environ):
            os.environ.pop("TORCH_RBLN_EAGER_MALLOC", None)
            with torch.rbln.explain() as p:
                x = torch.randn(256, 256, device=DEV, dtype=torch.float16)
                y = torch.empty(256, 256, device=DEV, dtype=torch.float16)
                y.copy_(x)
        rr = p.dump()["runtime_residency"]
        if not rr["available"]:
            self.skipTest("runtime residency counter not exposed by the loaded librbln")
        self.assertGreaterEqual(rr["total_count"], 1)
        attributed = sum(v["count"] for v in rr["by_reason"].values())
        self.assertEqual(attributed, rr["total_count"])  # every hidden d2h is cause-tagged
        self.assertTrue(any(v["count"] > 0 for v in rr["by_reason"].values()))

    @pytest.mark.npu(count=1)
    def test_runtime_h2d_push_counted(self):
        # A device op (matmul) consuming host-latest inputs must push them to the
        # device -> the manager-emitted real_host_sync_h2d counter fires. Symmetric
        # to the d2h counter; without it the push direction (the lazy push at the
        # device-consume boundary) is invisible. A host-served write never reaches it.
        a = torch.randn(256, 256, dtype=torch.float16).to(DEV)  # host-latest (USER_VIEW)
        b = torch.randn(256, 256, dtype=torch.float16).to(DEV)
        _ = (a @ b).to("cpu")  # warm: compile/recompile out of the measured region
        a = torch.randn(256, 256, dtype=torch.float16).to(DEV)
        b = torch.randn(256, 256, dtype=torch.float16).to(DEV)
        with torch.rbln.explain() as p:
            _ = (a @ b).to("cpu")
        rr = p.dump()["runtime_residency"]
        if not rr.get("available") or "real_host_sync_h2d" not in rr:
            self.skipTest("runtime h2d counter not exposed by the loaded librbln")
        # both operands are host-latest -> each is pushed to device for the matmul.
        self.assertGreaterEqual(rr["real_host_sync_h2d"]["count"], 1)
        self.assertGreater(rr["real_host_sync_h2d"]["bytes"], 0)
        self.assertIn("host->device push", p.report())

    @pytest.mark.npu(count=1)
    def test_command_stream_is_not_a_verdict_signal(self):
        # Command-stream count / structural padding are intentionally excluded
        # from the verdict (measurable but not user-actionable).
        with torch.rbln.explain() as p:
            _ = torch.randn(8, 8, device=DEV, dtype=torch.float16)
        keys = set(p.verdict().keys())
        for forbidden in ("command_stream", "cs_count", "padding", "fragmentation"):
            self.assertNotIn(forbidden, keys)

    def test_empty_region_is_clean(self):
        # No hidden event fired -> clean. ``clean`` is a FACT ("did anything fire"),
        # not a RED/AMBER/GREEN severity grade (the tool observes, it does not grade).
        with torch.rbln.explain() as p:
            pass
        self.assertTrue(p.verdict()["clean"])
        self.assertEqual(p.verdict()["hidden_host_bounces"], 0)

    @pytest.mark.npu(count=1)
    def test_regions_are_independent_deltas(self):
        with torch.rbln.explain() as p1:
            s = torch.tensor([3, 4, 5, 6], dtype=torch.int64).to(DEV)
            _ = s.to(torch.int32)  # int d2d cast -> host bounce (fp16 v2v can't serve int)
        self.assertGreaterEqual(p1.dump()["hidden_host_bounce"]["total_count"], 1)
        # a fresh region must not inherit the previous region's incidents.
        with torch.rbln.explain() as p2:
            x = torch.randn(64, 64, device=DEV, dtype=torch.float16)
            y = torch.empty(64, 64, device=DEV, dtype=torch.float16)
            y.copy_(x)
        self.assertEqual(p2.dump()["hidden_host_bounce"]["total_count"], 0)


class TestProfilerApi(TestCase):
    @pytest.mark.npu(count=1)
    def test_report_is_str_and_dump_shape(self):
        with torch.rbln.explain() as p:
            _ = torch.randn(8, 8, device=DEV, dtype=torch.float16)
        self.assertIsInstance(p.report(), str)
        d = p.dump()
        self.assertIn("hidden_host_bounce", d)
        self.assertIn("dispatch", d)
        self.assertIn("runtime_residency", d)
        self.assertIn("pending_runtime_signals", d)

    @pytest.mark.npu(count=1)
    def test_verdict_is_factual_not_graded(self):
        # The tool OBSERVES; it does not grade. verdict() carries a factual ``clean``
        # flag (+ ``reasons``) and NO RED/AMBER/GREEN ``status``. report() shows a
        # factual [clean]/[overhead] marker, never a severity color.
        with torch.rbln.explain() as p:
            a = torch.ones(16, 16, device=DEV, dtype=torch.int32)  # int32 -> cpu_fallback
            _ = a + a
        v = p.verdict()
        self.assertIn("clean", v)
        self.assertNotIn("status", v)  # no RED/AMBER/GREEN grade
        self.assertIsInstance(v["clean"], bool)
        self.assertFalse(v["clean"])  # a fallback fired
        rep = p.report()
        self.assertIn("[overhead:", rep)  # marker carries a factual signal count, e.g. "[overhead: 1 signal]"
        for banned in ("[ OK ]", "[WARN]", "[BAD ]", "RBLN EXPLAIN - RED", "GREEN", "AMBER"):
            self.assertNotIn(banned, rep)

    @pytest.mark.npu(count=1)
    def test_explain_steady_isolates_cold_compile(self):
        # explain_steady profiles the WARM (steady-state) call. A stable-shape op
        # compiles once (cold) then hits the warm cache, so steady-state recompile
        # must be <= the cold sample's. This is the one-time-vs-every-step split.
        a = torch.randn(48, 48, device=DEV, dtype=torch.float16)
        cold, warm = torch.rbln.explain_steady(lambda: a + a, warmup=3, return_cold=True)
        self.assertLessEqual(warm.dump()["dispatch"]["recompile_miss"], cold.dump()["dispatch"]["recompile_miss"])
        self.assertIsInstance(warm.verdict()["clean"], bool)

    @pytest.mark.npu(count=1)
    def test_where_traceback_is_opt_in(self):
        # (A) WHERE: default explain() captures NO call-site (opt-in => adds
        # nothing); explain(with_stack=True) captures the Python call-site of the op.
        def _do_fallback():
            a = torch.ones(16, 16, device=DEV, dtype=torch.int32)  # int32 -> cpu_fallback
            return a + a

        with torch.rbln.explain() as off:
            _do_fallback()
        self.assertEqual(off.dump()["trace_by_op"], {})  # nothing unless asked

        if not hasattr(_C, "_explain_set_trace"):
            self.skipTest("trace capture not exposed by this _C build")
        with torch.rbln.explain(with_stack=True) as on:
            _do_fallback()
        tbo = on.dump()["trace_by_op"]
        self.assertIn("aten::add.out", tbo)
        self.assertIn("_do_fallback", tbo["aten::add.out"])  # the user's call-site frame

    @pytest.mark.npu(count=1)
    def test_python_path_fallback_shows_its_call_site(self):
        # An unaligned last dim falls back on the Python path. It must be counted under
        # the shim op's schema name, the key with_stack captures the call-site under, so
        # the report's fallback row says where it happened.
        def _unaligned_logical_not():
            a = torch.ones(4, 3, device=DEV, dtype=torch.bfloat16)
            return torch.logical_not(a)

        if not hasattr(_C, "_explain_set_trace"):
            self.skipTest("trace capture not exposed by this _C build")
        with torch.rbln.explain(with_stack=True) as e:
            _unaligned_logical_not()
        d = e.dump()
        self.assertIn("aten::logical_not.out", d["cpu_fallback_by_op"])
        self.assertIn("_unaligned_logical_not", d["trace_by_op"]["aten::logical_not.out"])
        rows = [ln for ln in e.report().splitlines() if ln.strip().startswith("aten::logical_not.out")]
        self.assertTrue(any(" at " in ln for ln in rows), rows)

    def test_with_stack_trace_is_deprecated_alias(self):
        # with_stack= is the torch-parity name; trace= is kept as a back-compat alias
        # and must set the same capture gate.
        self.assertTrue(torch.rbln.explain(trace=True)._trace)
        self.assertTrue(torch.rbln.explain(with_stack=True)._trace)
        self.assertFalse(torch.rbln.explain()._trace)

    @pytest.mark.npu(count=1)
    def test_where_traces_bounce_site(self):
        # (A) WHERE also covers host BOUNCES (not just cpu_fallback/recompile): with
        # with_stack=True the bounced copy's Python call-site is captured under the site
        # name, so the report can point at the offending copy. Previously a bounce was
        # counted but unlocatable. OFF by default (a plain region captures nothing).
        if not hasattr(_C, "_explain_set_trace"):
            self.skipTest("trace capture not exposed by this _C build")

        def _do_bounce():
            s = torch.tensor([7, 8], dtype=torch.int64).to(DEV)
            return s.to(torch.int32)  # int d2d cast -> copy_d2d_host_bounce

        with torch.rbln.explain() as off:
            _do_bounce()
        self.assertEqual(off.dump()["trace_by_op"], {})  # opt-in: nothing unless asked

        with torch.rbln.explain(with_stack=True) as on:
            _do_bounce()
        d = on.dump()
        if d["hidden_host_bounce"]["by_site"]["copy_d2d_host_bounce"]["count"] < 1:
            self.skipTest("int cast did not bounce on this runtime")
        tbo = d["trace_by_op"]
        self.assertIn("copy_d2d_host_bounce", tbo)  # the bounce site was captured
        self.assertIn("_do_bounce", tbo["copy_d2d_host_bounce"])  # user's call-site frame
        rep = on.report()
        self.assertIn("host_bounce/d2d_copy:", rep)  # grouped detail block header (display label)
        self.assertIn("_do_bounce", rep)  # the captured call-site is shown under it

    @pytest.mark.npu(count=1)
    def test_where_traces_a_fallback_the_shim_never_saw(self):
        # A fallback the shim's checks did not decide (flip is registered straight to
        # the boxed fallback; the strided copy retry is another) is still a fallback,
        # so with_stack=True captures its call-site under its op, like the shim's own.
        if not hasattr(_C, "_explain_set_trace"):
            self.skipTest("trace capture not exposed by this _C build")

        def _do_flip():
            a = torch.randn(8, 8, device=DEV, dtype=torch.float16)
            return torch.flip(a, [0])  # registered -> boxed cpu_fallback_rbln

        with torch.rbln.explain() as off:
            _do_flip()
        self.assertEqual(off.dump()["trace_by_op"], {})  # opt-in: nothing unless asked

        with torch.rbln.explain(with_stack=True) as on:
            _do_flip()
        d = on.dump()
        self.assertEqual(d["cpu_fallback_reasons_by_op"].get("aten::flip"), {"registered": 1})
        self.assertIn("_do_flip", d["trace_by_op"]["aten::flip"])  # the user's call-site frame
        rows = [ln for ln in on.report().splitlines() if ln.strip().startswith("aten::flip")]
        self.assertTrue(any(" at " in ln and "_do_flip" in ln for ln in rows), rows)

    @pytest.mark.npu(count=1)
    def test_diff_reports_only_what_changed_between_two_regions(self):
        # explain doesn't know lifecycle; diff compares two regions the USER places.
        # int32 add falls back EVERY call -> persists; a stable fp16 shape compiles
        # once then hits warm cache -> its recompile is gone in the later region.
        a = torch.randn(40, 40, device=DEV, dtype=torch.float16)
        i = torch.ones(16, 16, device=DEV, dtype=torch.int32)
        with torch.rbln.explain() as r1:  # "early": first use of the fp16 shape
            _ = a + a
            _ = i + i
        for _ in range(2):
            _ = a + a  # warm the fp16 shape (USER-supplied structure)
        with torch.rbln.explain() as r2:  # "later": fp16 shape now warm
            _ = a + a
            _ = i + i
        dd = r1.diff(r2).dump()
        # int32 fallback recurs across both -> persists; recompile does not grow.
        self.assertGreaterEqual(dd["signals"]["cpu_fallback"]["b"], 1)
        self.assertIn("cpu_fallback", dd["persists"])
        self.assertLessEqual(dd["signals"]["recompile"]["b"], dd["signals"]["recompile"]["a"])
        self.assertIsInstance(r1.diff(r2).report(), str)


@pytest.mark.npu(count=1)
class TestProfilerHostCostContext(TestCase):
    """Host-cost context signals: (A) which fallback ops lack a fast-path handler,
    (E) host CPU oversubscription, (B) rebel-runtime (librbln) boundary time vs
    torch-side dispatch.
    """

    def test_unaccelerated_lists_only_unhandled_fallback_ops(self):
        if not hasattr(_C, "_cpu_fast_path_registered"):
            self.skipTest("fast-path registry query not exposed by this _C build")
        a = torch.tensor([5, 3, 9, 1], dtype=torch.int32).to(DEV)
        b = torch.tensor([1, 2, 3, 4], dtype=torch.int32).to(DEV)
        with torch.rbln.explain() as p:
            _ = a - b  # int -> cpu_fallback
        d = p.dump()
        fbo = d["cpu_fallback_by_op"]
        unaccel = d.get("cpu_fallback_unaccelerated", [])
        # self-consistency (robust to handlers landing later): every listed op is a
        # fallback op with no registered handler; any handled fallback op is excluded.
        for op in unaccel:
            self.assertIn(op, fbo)
            self.assertFalse(_C._cpu_fast_path_registered(op))
        for op in fbo:
            if _C._cpu_fast_path_registered(op):
                self.assertNotIn(op, unaccel)
        if unaccel:
            self.assertIn("no fast-path handler", p.report())

    def test_host_threads_resource_fact(self):
        with torch.rbln.explain() as p:
            _ = torch.randn(8, 8, device=DEV, dtype=torch.float16)
        ht = p.dump()["host_threads"]
        self.assertGreaterEqual(ht["cores"], 1)
        self.assertIsInstance(ht["oversubscribed"], bool)
        # oversubscribed iff intended host parallelism exceeds the allowed cores.
        self.assertEqual(ht["oversubscribed"], ht["cores"] > 0 and ht["intended_threads"] > ht["cores"])

    def test_rebel_runtime_time_split(self):
        if not hasattr(_C, "_rt_timing_get"):
            self.skipTest("rt-timing not exposed by this _C build")
        a = torch.tensor([5, 3, 9, 1], dtype=torch.int32).to(DEV)
        b = torch.tensor([1, 2, 3, 4], dtype=torch.int32).to(DEV)
        with torch.rbln.explain() as p:
            for _ in range(20):
                _ = (a - b).cpu()  # exercises borrow / return / acquire / v2h boundary calls
        rt = p.dump().get("rebel_runtime")
        self.assertIsNotNone(rt)
        self.assertGreaterEqual(rt["total_ns"], 0)
        self.assertGreaterEqual(rt["wall_fraction"], 0.0)
        self.assertLessEqual(rt["wall_fraction"], 1.0)
        prims = {"v2v", "v2v_multi", "borrow", "acquire", "return", "v2h", "h2v", "v2h_multi", "h2v_multi"}
        for prim, vv in rt["by_primitive"].items():
            self.assertIn(prim, prims)
            self.assertGreater(vv["calls"], 0)
        self.assertTrue(rt["by_primitive"])  # boundary calls happened -> recorded
        self.assertIn("rebel runtime", p.report())

    def test_gated_off_outside_region(self):
        # ON==OFF guard: librbln work OUTSIDE any explain region must NOT be counted
        # (the timers are gated off + reset at region entry).
        if not hasattr(_C, "_rt_timing_get"):
            self.skipTest("rt-timing not exposed by this _C build")
        a = torch.tensor([1, 2], dtype=torch.int32).to(DEV)
        _ = (a - a).cpu()  # boundary calls OUTSIDE a region -> gate off -> uncounted
        with torch.rbln.explain() as p:
            pass  # empty region
        rt = p.dump().get("rebel_runtime")
        self.assertIsNotNone(rt)
        self.assertEqual(rt["total_ns"], 0)


class TestProfilerReportFormat(TestCase):
    """Output-format contract: torch.profiler-style, ASCII, torch-parity time units."""

    def test_fmt_time_matches_torch_format_time(self):
        # Adaptive us/ms/s with 3 decimals, no space, ASCII "us" -- byte-identical to
        # torch.autograd.profiler_util._format_time (explain reads like a torch table).
        self.assertEqual(_fmt_time(500), "0.500us")
        self.assertEqual(_fmt_time(190_000), "190.000us")
        self.assertEqual(_fmt_time(66_430_000), "66.430ms")
        self.assertEqual(_fmt_time(5_790_680_000), "5.791s")

    def test_note_prefixes_split_action_from_fact(self):
        self.assertEqual(_fix("make contiguous"), "try: make contiguous")
        self.assertEqual(_fyi("served on host"), "fyi: served on host")
        self.assertEqual(_fix(""), "")  # empty note stays empty (no bare prefix)
        self.assertEqual(_fyi(""), "")

    def test_table_uses_double_dash_for_na_and_is_ascii(self):
        out = "\n".join(
            _table(
                ["Signal", "Count", "Bytes", "Note"],
                [["dispatch/cpu_fallback", "3", "--", "try: graph mode"]],
                ["l", "r", "r", "l"],
            )
        )
        self.assertIn("--", out)  # torch's not-applicable token
        self.assertTrue(out.isascii())  # no Unicode glyphs (log/Slack safe)

    def test_repr_before_stop_is_placeholder_not_report(self):
        # __repr__ mirrors torch._dynamo.explain's ExplainOutput (object renders as its
        # report), but a still-open region has no data yet -> a safe placeholder, no
        # crash.
        p = torch.rbln.explain()
        self.assertIn("active", repr(p))

    def test_str_equals_report_after_region(self):
        with torch.rbln.explain() as p:
            pass
        self.assertEqual(str(p), p.report())  # print(p) == print(p.report())

    @pytest.mark.npu(count=1)
    def test_report_is_ascii_and_header_labels(self):
        with torch.rbln.explain() as p:
            x = torch.randn(8, 8, device=DEV, dtype=torch.float16)
            _ = x + 1
        rep = p.report()
        self.assertTrue(rep.isascii())  # P6: ASCII-only output
        self.assertIn("RBLN EXPLAIN", rep)
        self.assertIn("region wall", rep)  # P1-5: the wall label carries the 'region' qualifier
        if "mem " in rep:
            self.assertIn("peak, reserved", rep)  # P0-3: device BufferAllocator reserved footprint, labeled

    def test_report_format_contract(self):
        # Lock the P1 report shape without needing hardware: feed a canned dump through
        # the real verdict()/report() and assert the structural contract (grouped
        # blocks, the >> witness line, fixed row order, region-wall label, thousands
        # separators).
        gb, kb = 1024**3, 1024
        dump = {
            "wall_ns": 5_791_000_000,
            "device_memory": {"peak_bytes": 5 * gb, "current_bytes": 4 * gb},
            "host_threads": {"oversubscribed": True, "intended_threads": 8, "cores": 1},
            "rebel_runtime": {
                "total_ns": 24_673_000,
                "wall_fraction": 0.004,
                "by_primitive": {"h2v": {"ns": 7_289_000, "calls": 3600}, "acquire": {"ns": 5_455_000, "calls": 2400}},
            },
            "hidden_host_bounce": {
                "by_site": {"copy_d2d_host_bounce": {"count": 1600, "bytes": 12 * kb}},
                "total_count": 1600,
                "total_bytes": 12 * kb,
            },
            "runtime_residency": {
                "available": True,
                "total_count": 796,
                "by_reason": {"src_not_on_device": {"count": 796, "bytes": 0}},
                "real_host_sync_d2h": {"count": 0, "bytes": 0},
                "reject": {"user_actionable": {}, "internal_fallback": {"count": 796, "bytes": 0}},
            },
            "dispatch": {"cpu_fallback": 1600, "recompile_miss": 0, "cpu_fallback_ns": 41_084_000},
            "cpu_fallback_by_op": {"aten::sub.out": 800, "aten::index_copy.out": 1},
            "cpu_fallback_reasons_by_op": {
                "aten::sub.out": {"dtype": 800},
                "aten::index_copy.out": {"strided_copy_error": 1},
            },
            "trace_by_op": {},
            "notes": [],
        }
        o = types.SimpleNamespace()
        o.dump = lambda: dump
        o.verdict = types.MethodType(_prof.RBLNExplain.verdict, o)
        rep = _prof.RBLNExplain.report(o)

        self.assertTrue(rep.isascii())
        self.assertIn("[overhead: 3 signals]", rep)  # marker carries a factual signal-kind count
        self.assertIn("region wall", rep)  # P1-5
        self.assertIn("device mem 5.00 GB peak, reserved", rep)  # P0-3
        self.assertIn("host_bounce/d2d_copy", rep)  # P1-6 trimmed label
        self.assertIn("1,600", rep)  # P1-7 thousands separators
        self.assertIn("no DMA (low cost)", rep)  # P1-2 cost verdict leads the Note
        self.assertIn(">> physical d2h (real transfer): 0", rep)  # P1-3 promoted witness line
        self.assertIn("dispatch/cpu_fallback:", rep)  # P1-1 grouped detail block
        # reasons summed over ops, in the record's own names; a reason whose fix is not
        # the row's carries its own
        self.assertIn("why: dtype 800, strided_copy_error 1 (try: lower outer_count / fatter inner)", rep)
        # P1-4 fixed category order (NOT sorted by cost): host_bounce -> runtime ->
        # dispatch
        self.assertLess(rep.index("host_bounce/d2d_copy"), rep.index("runtime/v2v_slow"))
        self.assertLess(rep.index("runtime/v2v_slow"), rep.index("dispatch/cpu_fallback"))

    def test_copy_demotion_row(self):
        # A demotion flips the marker and gets its own row, without the physical-d2h
        # verdict or the >> witness line: it lost a batch or async overlap, it added no
        # crossing.
        dump = {
            "wall_ns": 1_000_000,
            "hidden_host_bounce": {
                "by_site": {"nb_copy_sync_pageable_host": {"count": 3, "bytes": 48 * 1024}},
                "total_count": 0,
                "total_bytes": 0,
            },
            "copy_demotion": {"total_count": 3, "total_bytes": 48 * 1024},
            "runtime_residency": {"available": False},
            "dispatch": {"cpu_fallback": 0, "recompile_miss": 0},
            "trace_by_op": {},
            "notes": [],
        }
        o = types.SimpleNamespace()
        o.dump = lambda: dump
        o.verdict = types.MethodType(_prof.RBLNExplain.verdict, o)
        v = o.verdict()
        self.assertFalse(v["clean"])
        self.assertEqual(v["copy_demotions"], 3)
        rep = _prof.RBLNExplain.report(o)
        self.assertIn("[overhead: 1 signal]", rep)
        self.assertIn("copy_demotion/nb_copy_sync_pageable_host", rep)
        self.assertIn("try: pin the host tensor", rep)
        self.assertNotIn(">> physical d2h", rep)
        self.assertNotIn("host_bounce/", rep)
        del dump["copy_demotion"]  # a dump saved before the key existed
        self.assertEqual(o.verdict()["copy_demotions"], 3)


class TestProfilerRegionSafety(TestCase):
    """Regions own process-global instrumentation, so they must not overlap. A guard
    raises on overlap, and cleanup is guaranteed on any error (failed start OR
    mid-region raise).
    """

    @pytest.mark.npu(count=1)
    def test_region_released_on_exception(self):
        # start()+stop() release the global guard/gate via try/finally even if the body
        # raises, so instrumentation never leaks ON into the next region.
        self.assertFalse(_prof._active)
        with self.assertRaises(ValueError), torch.rbln.explain():
            _ = torch.ones(4, 4, device=DEV, dtype=torch.int32) + 1
            msg = "boom"
            raise ValueError(msg)
        self.assertFalse(_prof._active)  # released despite the exception

    def test_overlapping_region_raises(self):
        # Regions must not overlap: a nested (or concurrent) region raises rather than
        # silently corrupting the open region's timer/trace/counters. The outer region
        # still releases the guard on the way out.
        self.assertFalse(_prof._active)
        with self.assertRaises(RuntimeError), torch.rbln.explain():
            self.assertTrue(_prof._active)
            with torch.rbln.explain():  # overlap -> raises on start
                pass
        self.assertFalse(_prof._active)  # outer released on the way out


class TestProfilerRuntimeContract(TestCase):
    """Guard the positional contracts with the (closed) rebel-compiler runtime. If a
    probe's cardinality drifts (a reason/primitive/site added or removed), these FAIL in
    CI -- *detection* -- instead of the Python mapping silently truncating (zip) or
    mislabelling counts. An equal-cardinality reorder is NOT catchable from here; that
    still relies on the rebel-compiler pin keeping the wheel's headers and runtime in
    lockstep.
    """

    def test_positional_axis_lengths_match_runtime(self):
        # BounceSite: core binding, always present.
        self.assertEqual(
            len(_read_bounces()), len(_BOUNCE_SITES), "BounceSite count drifted; sync _BOUNCE_SITES with RBLNProfiler.h"
        )
        # RtIdx primitives (if the (B) timer binding is present).
        rt = _read_rt_timing()
        if rt is not None:
            self.assertEqual(len(rt), len(_RT_PRIMS), "RtIdx count drifted; sync _RT_PRIMS with RBLNFunctions.cpp")
        # runtime hidden-d2h reason axis (if the runtime exposes it): our names must
        # cover it exactly -- dump() fails fast on any mismatch (see the unit test
        # below).
        rtd = _read_runtime()
        if rtd is not None:
            self.assertEqual(
                len(rtd["hidden_count"]),
                len(_RUNTIME_REASONS),
                "runtime hidden-reason count drifted; sync _RUNTIME_REASONS with the runtime axis",
            )

    def test_dump_fails_fast_on_runtime_reason_axis_drift(self):
        # The hidden-reason axis is a positional ABI contract: report keys like
        # src_not_on_device are only truthful if count/order/meaning line up 1:1 with
        # _RUNTIME_REASONS. If the loaded librbln reports a different reason count,
        # dump() must fail loudly (this build and the runtime are out of sync) rather
        # than truncate or mislabel. Device-free: inject internal state and read dump()
        # directly.
        p = torch.rbln.explain()
        p._bounces = [(0, 0)] * len(_BOUNCE_SITES)
        p._dispatch = (0, 0, 0, 0, 0, 0, 0)
        p._fallback_by_op, p._recompile_by_op, p._fallback_reasons_by_op = {}, {}, {}
        p._trace_by_op, p._rt_timing, p._wall_ns = {}, None, 1
        drifted = len(_RUNTIME_REASONS) + 1  # runtime enum grew past what this build names
        p._rt = {"hidden_count": [0] * drifted, "hidden_bytes": [0] * drifted}
        with self.assertRaisesRegex(RuntimeError, "out of sync"):
            p.dump()

    def test_dump_fails_fast_on_bounce_site_drift(self):
        p = torch.rbln.explain()
        p._bounces = [(0, 0)] * (len(_BOUNCE_SITES) + 1)
        p._dispatch = (0, 0, 0, 0, 0, 0, 0)
        p._fallback_by_op, p._recompile_by_op, p._fallback_reasons_by_op = {}, {}, {}
        p._trace_by_op, p._rt_timing, p._wall_ns, p._rt = {}, None, 1, None
        with self.assertRaisesRegex(RuntimeError, "out of sync"):
            p.dump()

    def test_dump_maps_every_named_runtime_reason(self):
        # The happy path: an exactly-matching axis maps 1:1 to named reasons, nothing
        # dropped.
        p = torch.rbln.explain()
        p._bounces = [(0, 0)] * len(_BOUNCE_SITES)
        p._dispatch = (0, 0, 0, 0, 0, 0, 0)
        p._fallback_by_op, p._recompile_by_op, p._fallback_reasons_by_op = {}, {}, {}
        p._trace_by_op, p._rt_timing, p._wall_ns = {}, None, 1
        n = len(_RUNTIME_REASONS)
        counts = list(range(1, n + 1))
        p._rt = {"hidden_count": counts, "hidden_bytes": [c * 10 for c in counts]}
        rr = p.dump()["runtime_residency"]
        self.assertEqual(set(rr["by_reason"]), {name for name, _fix in _RUNTIME_REASONS})
        self.assertEqual(sum(v["count"] for v in rr["by_reason"].values()), rr["total_count"])


if __name__ == "__main__":
    run_tests()
