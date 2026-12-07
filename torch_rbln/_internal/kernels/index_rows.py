"""Row kernel for ``x[(rows, cols)]`` on a 2-D tensor.

Serves ``x[(r, c)]``, ``x[(r, c)] = v`` (one value per point) and
``x.index_put_((r, c), v, accumulate=True)`` for the form ``try_index_rows`` in
RBLNTensorAdvancedIndexing.cpp lets through.

``x`` [B, V] is viewed as [B, V/64, 64]. A host plan, built when a pair of index
tensors is first seen and reused while neither changes, maps the K points onto
per-batch-row slots:

  idx    [B, T]          the rows each batch row touches, each named once: points
                         that share a row share a slot, and unused slots name
                         distinct untouched rows.
  lane   [J, B, T, 64]   layer j marks the lane of the j-th point, in index order,
                         that falls in a slot. J is the most points one slot holds,
                         rounded up to a power of two (empty layers change nothing)
                         so that few programs are compiled; a later layer overrides
                         an earlier one, so the last write to a point wins, as on
                         the CPU. Puts only, built on the first put.
  perm   [J, B*T]        the value each layer of a slot takes.
  eslot, elane [Kp, ...] each point's slot and lane, for the gather.

Values stay on the device: the program places them by gathering rows of the
values expanded to 64 lanes. One program per (kind, B, V/64, T, J, Kp) shape.

The program computes on the device, which rounds float16 to a shorter mantissa
as any compiled op does: a float16 value the device did not produce can change
in its last bit, anywhere in ``x`` for a put. Device-produced values (a model's
logits) and bfloat16 are unchanged.
"""

from __future__ import annotations

import threading
import weakref
from collections import OrderedDict
from typing import Any

import torch

import torch_rbln._C
from torch_rbln._internal.compile_cache import compile_rbln_cached_entry
from torch_rbln._internal.env_utils import use_device_group_num_devices
from torch_rbln._internal.log_utils import rbln_log_debug
from torch_rbln._internal.ops_utils import _graph_input_order


_LANES = 64
# IndexRowsKind in RBLNTensorAdvancedIndexing.h
_GATHER, _PUT, _PUT_ACCUMULATE = 0, 1, 2
# Plans kept for distinct index pairs; vLLM holds one pair per logits processor.
_MAX_PLANS = 16
# Most points one 64-wide row takes in a put: each unrolls a layer into the
# program and adds B*T*64 bytes to ``lane``. More go point by point.
_MAX_LAYERS = 16


# --- Programs -------------------------------------------------------------------


def _row_index(data, idx):
    # The compiler maps gather/scatter with this expanded index (not ``repeat``)
    # onto its batched row kernels.
    return idx.long().unsqueeze(-1).expand(-1, -1, data.shape[2])


def _gather_rows(data, idx):
    return torch.gather(data, 1, _row_index(data, idx))


def _scatter_rows(data, idx, src):
    return data.scatter(1, _row_index(data, idx), src)


def _scatter_add_rows(data, idx, src):
    return data.scatter_add(1, _row_index(data, idx), src)


def _place(values, perm_j, shape):
    """Rows ``shape`` [B, T, L] holding ``values[perm_j[s]]`` in every lane."""
    n = values.shape[0]
    rows = _gather_rows(values.view(1, n, 1).expand(1, n, _LANES), perm_j.view(1, -1))
    return rows.view(shape)


def _gather_program(x3, idx, eslot, elane):
    b, t = idx.shape
    rows = _gather_rows(x3, idx).view(1, b * t, _LANES)
    picked = _gather_rows(rows, eslot.view(1, -1)).view(-1, _LANES)
    zero = torch.zeros((), dtype=x3.dtype, device=x3.device)
    # keepdim keeps the sum on the device.
    return torch.where(elane, picked, zero).sum(-1, keepdim=True).view(-1)


def _put_program(x3, idx, lane, perm, values):
    rows = _gather_rows(x3, idx)
    for j in range(lane.shape[0]):
        rows = torch.where(lane[j], _place(values, perm[j], rows.shape), rows)
    return _scatter_rows(x3, idx, rows)


def _put_accumulate_program(x3, idx, lane, perm, values):
    zero = torch.zeros((), dtype=values.dtype, device=values.device)
    update = None
    for j in range(lane.shape[0]):
        layer = torch.where(lane[j], _place(values, perm[j], lane[j].shape), zero)
        update = layer if update is None else update + layer
    return _scatter_add_rows(x3, idx, update)


_PROGRAMS = {_GATHER: _gather_program, _PUT: _put_program, _PUT_ACCUMULATE: _put_accumulate_program}


# Graph input order of each compiled program, by its cache key.
_input_orders: dict[tuple, tuple[int, ...]] = {}


def _run(kind, args, out):
    """Run the program for ``kind`` into ``out`` (no copy after the first call)."""
    options: dict[str, Any] = {"disable_logger": True, "_runtime_holder": []}
    if not use_device_group_num_devices():
        options["num_devices"] = 1
    key = (kind, out.device.index, *((tuple(a.shape), a.dtype) for a in args))
    entry = compile_rbln_cached_entry(_PROGRAMS[kind], dynamic=False, options=options, device_cache_key=key)
    runtime = entry.runtime()
    order = _input_orders.get(key)
    if runtime is not None and order is not None:
        runtime.run(*(args[i] for i in order), out=[out])
        return
    result = entry.compiled(*args)
    runtime = entry.runtime()
    if runtime is not None:
        order = _graph_input_order(runtime, list(args))
        if order is not None:
            _input_orders[key] = order
    out.copy_(result)


# --- Host plan ------------------------------------------------------------------


def _next_pow2(n: int, floor: int) -> int:
    return max(floor, 1 << (n - 1).bit_length())


def _host_index(index: torch.Tensor, size: int, dim: int) -> torch.Tensor:
    if index.numel() and (index.min() < -size or index.max() >= size):
        bad = index[(index < -size) | (index >= size)][0].item()
        msg = f"index {bad} is out of bounds for dimension {dim} with size {size}"
        raise IndexError(msg)
    return torch.where(index < 0, index + size, index)


class _Plan:
    __slots__ = (
        "device",
        "elane",
        "eslot",
        "idx",
        "j",
        "k",
        "kp",
        "lane",
        "layer",
        "perm",
        "perm_zero",
        "point_lane",
        "point_slot",
        "repeats",
    )

    def __init__(self, device, k, kp, idx, eslot, elane, *, j, layer, point_slot, point_lane, repeats):
        self.device = device
        self.k, self.kp = k, kp
        self.idx, self.eslot, self.elane = idx, eslot, elane
        self.j, self.repeats = j, repeats
        self.layer, self.point_slot, self.point_lane = layer, point_slot, point_lane
        self.lane: torch.Tensor | None = None
        self.perm: torch.Tensor | None = None
        self.perm_zero: torch.Tensor | None = None

    def layers(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``lane`` and the ``perm`` for these values, built on the first put."""
        if self.lane is None or self.perm is None:
            b, t = self.idx.shape
            lane = torch.zeros(self.j, b * t, _LANES, dtype=torch.bool)
            lane[self.layer, self.point_slot, self.point_lane] = True
            perm = torch.zeros(self.j, b * t, dtype=torch.int32)
            perm[self.layer, self.point_slot] = torch.arange(self.k, dtype=torch.int32)
            self.lane, self.perm = lane.view(self.j, b, t, _LANES).to(self.device), perm.to(self.device)
        if values.numel() == self.k:
            return self.lane, self.perm
        if self.perm_zero is None:
            self.perm_zero = torch.zeros(self.perm.shape, dtype=torch.int32).to(self.device)
        return self.lane, self.perm_zero


def _build_plan(rows: torch.Tensor, cols: torch.Tensor, b: int, v: int, device: torch.device) -> _Plan | None:
    """The plan for host int64 indices.

    None when a batch row touches more rows than ``x`` has.
    """
    r = _host_index(rows, b, 0)
    c = _host_index(cols, v, 1)
    k = r.numel()
    nrows = v // _LANES
    key = r * nrows + c // _LANES
    slot_key, slot_of = torch.unique(key, return_inverse=True)
    slot_b, slot_row = slot_key // nrows, slot_key % nrows
    count = torch.bincount(slot_b, minlength=b)
    # The compiler's row scatter needs at least 64 rows per batch row.
    t = _next_pow2(int(count.max()), 64)
    if t > nrows:
        return None
    slot_t = torch.arange(slot_key.numel()) - (count.cumsum(0) - count)[slot_b]
    idx = torch.empty(b, t, dtype=torch.int32)
    idx[slot_b, slot_t] = slot_row.to(torch.int32)
    # Fill each batch row's unused slots with its first untouched rows.
    free = torch.ones(b, nrows, dtype=torch.bool)
    free[slot_b, slot_row] = False
    rank = free.cumsum(1)
    pad_b, pad_row = (free & (rank <= (t - count).unsqueeze(1))).nonzero(as_tuple=True)
    idx[pad_b, count[pad_b] + rank[pad_b, pad_row] - 1] = pad_row.to(torch.int32)

    eslot = (slot_b * t + slot_t)[slot_of]
    sorted_slot, order = torch.sort(eslot, stable=True)
    layer = torch.empty(k, dtype=torch.long)
    layer[order] = torch.arange(k) - torch.searchsorted(sorted_slot, sorted_slot)
    j = _next_pow2(int(layer.max()) + 1, 1)
    lane_of = c % _LANES

    kp = _next_pow2(k, 16)
    eslot_p = torch.zeros(kp, dtype=torch.int32)
    eslot_p[:k] = eslot.to(torch.int32)
    elane = torch.zeros(kp, _LANES, dtype=torch.bool)
    elane[torch.arange(k), lane_of] = True

    rbln_log_debug(f"index_rows plan: shape=({b}, {v}) points={k} T={t} J={j} Kp={kp}")
    return _Plan(
        device,
        k,
        kp,
        idx.to(device),
        eslot_p.to(device),
        elane.to(device),
        j=j,
        layer=layer,
        point_slot=eslot,
        point_lane=lane_of,
        repeats=torch.unique(r * v + c).numel() < k,
    )


class _CachedPlan:
    __slots__ = ("cols", "cols_ref", "plan", "rows", "rows_ref", "versions")

    def __init__(self, rows, cols, host_rows, host_cols, versions, plan):
        self.rows_ref, self.cols_ref = weakref.ref(rows), weakref.ref(cols)
        self.rows, self.cols = host_rows, host_cols
        self.versions = versions
        self.plan = plan


def _versions(rows: torch.Tensor, cols: torch.Tensor) -> tuple[int, int] | None:
    """The index tensors' version counters, or None when one has none (an
    inference tensor, as vLLM's are), so a write to it cannot be seen.
    """
    if rows.is_inference() or cols.is_inference():
        return None
    return rows._version, cols._version


_plans_lock = threading.Lock()
# (id(rows), id(cols), shape, device) -> _CachedPlan
_plans: OrderedDict[tuple, _CachedPlan] = OrderedDict()


def _plan_for(self: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> _Plan | None:
    """The plan for these indices: reused while both index tensors are unchanged.

    The version counters tell; without them the indices are read back and
    compared, which is what the point-by-point path does on every call anyway.
    """
    key = (id(rows), id(cols), tuple(self.shape), self.device)
    versions = _versions(rows, cols)
    with _plans_lock:
        hit = _plans.get(key)
    if hit is not None and (hit.rows_ref() is not rows or hit.cols_ref() is not cols):
        hit = None
    if hit is not None and versions is not None and hit.versions == versions:
        return hit.plan
    # copy=True: a host int64 index comes back as is, and the cache would alias it.
    host_rows, host_cols = rows.to("cpu", torch.long, copy=True), cols.to("cpu", torch.long, copy=True)
    if hit is not None and versions is None and torch.equal(hit.rows, host_rows) and torch.equal(hit.cols, host_cols):
        return hit.plan
    plan = _build_plan(host_rows, host_cols, self.shape[0], self.shape[1], self.device)
    with _plans_lock:
        _plans[key] = _CachedPlan(rows, cols, host_rows, host_cols, versions, plan)
        _plans.move_to_end(key)
        while len(_plans) > _MAX_PLANS:
            _plans.popitem(last=False)
    return plan


def _padded_values(values: torch.Tensor, plan: _Plan) -> torch.Tensor:
    if values.numel() != plan.k:
        return values.reshape(1)
    if plan.k == plan.kp:
        return values
    # Per call, as calls may overlap. The padding is never read: perm only names points.
    buf = torch.empty(plan.kp, dtype=values.dtype, device=values.device)
    buf[: plan.k].copy_(values)
    return buf


# --- Entry point (installed into the C++ kernels) ----------------------------------


def _index_rows(kind: int, self: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor, values_or_out) -> bool:
    plan = _plan_for(self, rows, cols)
    if plan is None:
        return False
    x3 = self.view(self.shape[0], -1, _LANES)
    if kind == _GATHER:
        out = values_or_out
        if plan.k == plan.kp:
            _run(kind, (x3, plan.idx, plan.eslot, plan.elane), out)
        else:
            full = torch.empty(plan.kp, dtype=out.dtype, device=out.device)
            _run(kind, (x3, plan.idx, plan.eslot, plan.elane), full)
            out.copy_(full[: plan.k])
        return True
    # The program sums a repeated point's values before adding x, which can
    # overflow where the point-by-point path does not.
    if plan.j > _MAX_LAYERS or (kind == _PUT_ACCUMULATE and plan.repeats):
        return False
    values = values_or_out
    lane, perm = plan.layers(values)
    _run(kind, (x3, plan.idx, lane, perm, _padded_values(values, plan)), x3)
    return True


torch_rbln._C._set_index_rows_kernel(_index_rows)
