"""torch_rbln Python bindings for memory management.

This module provides functions for managing RBLN device memory, including
cache management, memory statistics, and memory monitoring capabilities.
"""

import contextlib
import math
import operator
import os
import sys
import threading
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import torch

import torch_rbln._C
from torch_rbln._host_registration import (
    HostMemoryRegistration,
    is_registered,
    register_managed,
    register_strict,
    unregister_strict,
)


__all__ = [
    "DevicePlacement",
    "HostMemoryRegistration",
    "bind_device_memory",
    "empty_cache",
    "host_register",
    "host_register_memory",
    "host_unregister",
    "huge_host_empty",
    "is_host_memory_registered",
    "max_memory_allocated",
    "max_memory_reserved",
    "mem_get_info",
    "mem_get_info_per_chiplet",
    "memory_allocated",
    "memory_reserved",
    "memory_stats",
    "memory_stats_per_chiplet",
    "memory_summary",
    "offload",
    "release_offload_temp_storage",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
    "set_device_alloc",
    "set_device_layout_like",
    "ViewLayout",
    "view_layout",
    "set_view_layout",
    "get_view_layout",
    "mark_multi_view",
    "copy_",
    "foreach_copy_",
    "to_host",
]


class DevicePlacement(NamedTuple):
    """A tensor slice on a node within its logical device and a chiplet.

    ``slice_axes`` contains ``(axis, begin, end)`` triples with exclusive ends.
    An empty tuple places the whole tensor. Node IDs index the physical NPUs
    assigned to the tensor's logical device, not system-wide device IDs.
    """

    node_id: int
    chiplet_id: int
    slice_axes: tuple[tuple[int, int, int], ...] = ()


def set_device_alloc(
    tensor: torch.Tensor,
    placements: Sequence[DevicePlacement],
    *,
    physical_dtype: torch.dtype | None = None,
) -> None:
    """Configure a tensor's device placement.

    ``tensor`` must be contiguous and cover its whole storage. Placements must
    split the same axes and cover the tensor exactly, without overlap or gaps.
    The runtime derives allocation sizes and copy mappings; ``physical_dtype``
    defaults to the tensor's dtype. Existing aliases share the new layout.

    For example, split a ``(4, 8)`` tensor across two chiplets::

        torch.rbln.set_device_alloc(tensor, [
            torch.rbln.DevicePlacement(0, 0, ((0, 0, 2),)),
            torch.rbln.DevicePlacement(0, 1, ((0, 2, 4),)),
        ])
    """
    torch_rbln._C._set_device_alloc(tensor, placements, tensor.dtype if physical_dtype is None else physical_dtype)


class ViewLayout(NamedTuple):
    """How a ``(dtype, shape)`` view of a storage lies on the storage's device memory.

    One KV buffer can be read by layers that view it with different shapes, and the
    compiler can cut each view on a different axis. The storage keeps one device
    layout (the view it was bound with); a ``ViewLayout`` names another view's.
    """

    id: int
    dtype: torch.dtype
    shape: tuple[int, ...]
    placements: tuple[DevicePlacement, ...]


def view_layout(dtype: torch.dtype, shape: Sequence[int], placements: Sequence[DevicePlacement]) -> ViewLayout:
    """Register the layout of a view that covers a whole storage as ``(dtype, shape)``.

    ``placements`` follow :func:`set_device_alloc`. They must name the same
    ``(node, chiplet)`` areas, of the same sizes, as the storage's bound layout.
    """
    placements = tuple(DevicePlacement(*p) for p in placements)
    layout_id = torch_rbln._C._create_view_layout(dtype, list(shape), placements)
    return ViewLayout(layout_id, dtype, tuple(shape), placements)


def mark_multi_view(tensor: torch.Tensor) -> None:
    """Mark ``tensor``'s storage as read through more than one view layout.

    From then on a partial copy of it that names no layout raises, instead of
    moving bytes through the bound layout.
    """
    torch_rbln._C._mark_multi_view(tensor)


def set_view_layout(tensor: torch.Tensor, layout: ViewLayout | None) -> None:
    """Tag ``tensor`` so that copies of it, and of every view derived from it, use ``layout``.

    Plain ``copy_``, ``_foreach_copy_``, ``clone``, ``.cpu()`` and ``.to()`` read the
    tag. Tagging also marks the storage as multi-view. ``None`` clears the tag.
    """
    if layout is None:
        torch_rbln._C._set_view_layout(tensor, 0)
        return
    _check_layout_covers(tensor, layout)
    torch_rbln._C._set_view_layout(tensor, layout.id)
    torch_rbln._C._mark_multi_view(tensor)


def get_view_layout(tensor: torch.Tensor) -> int:
    """Return the view layout id ``tensor`` is tagged with, 0 when untagged."""
    return torch_rbln._C._get_view_layout(tensor)


def _check_layout_covers(tensor: torch.Tensor, layout: ViewLayout) -> None:
    nbytes = math.prod(layout.shape) * torch.empty((), dtype=layout.dtype).element_size()
    if nbytes != tensor.untyped_storage().nbytes():
        msg = f"view layout covers {nbytes} bytes, the tensor's storage has {tensor.untyped_storage().nbytes()}"
        raise ValueError(msg)


def _layout_id(layout: ViewLayout | int | None) -> int:
    if layout is None:
        return 0
    return layout if isinstance(layout, int) else layout.id


def copy_(
    dst: torch.Tensor,
    src: torch.Tensor,
    layout: ViewLayout | None = None,
    *,
    src_layout: ViewLayout | None = None,
) -> torch.Tensor:
    """Copy ``src`` into ``dst`` with the RBLN sides read through ``layout``.

    ``layout`` applies to both sides; ``src_layout`` overrides it for the source.
    Tags on the tensors are ignored. Same dtype and shape only.
    """
    torch_rbln._C._layout_copy_(dst, src, _layout_id(layout), _layout_id(src_layout or layout))
    return dst


def foreach_copy_(
    dsts: Sequence[torch.Tensor],
    srcs: Sequence[torch.Tensor],
    layouts: Sequence[ViewLayout | None],
) -> None:
    """Batched device-to-device :func:`copy_`, one layout per pair, one runtime call."""
    ids = [_layout_id(layout) for layout in layouts]
    torch_rbln._C._layout_foreach_copy_(list(dsts), list(srcs), ids, ids)


def to_host(tensor: torch.Tensor, layout: ViewLayout | None) -> torch.Tensor:
    """Read ``tensor`` to a new CPU tensor through ``layout``."""
    host = torch.empty(tensor.shape, dtype=tensor.dtype)
    torch_rbln._C._layout_copy_(host, tensor, 0, _layout_id(layout))
    return host


def _normalize_device(device: int | str | torch.device | None) -> torch.device:
    """Normalize a device argument to a concrete ``rbln`` ``torch.device``.

    ``None``, ``"rbln"``, and ``torch.device("rbln")`` resolve to the current
    device. A bare int is treated as an ``rbln`` index. Non-``rbln`` devices
    (``"cpu"``, ``"cuda:0"``, …) and out-of-range indices are rejected.
    """
    if device is None:
        return torch.device("rbln", torch_rbln._C.current_device())
    if isinstance(device, bool):  # bool is an int subclass; reject to avoid rbln:0/1 surprises
        msg = f"device must be None, int, str, or torch.device, not bool ({device!r})"
        raise TypeError(msg)

    # torch.device's index field is an int8_t, so torch.device("rbln", 256) silently
    # wraps to rbln:0 and would slip past the range check below. Read the index from the
    # raw int or the original string suffix rather than a constructed device's .index.
    # (A torch.device passed in has already wrapped and cannot be recovered, so it is
    # validated as-is.)
    if isinstance(device, int):
        dtype, index = "rbln", device
    elif isinstance(device, str):
        # torch.device validates the canonical grammar (rejects "rbln:", "rbln:00",
        # "rbln: 0", "rbln:0_0", … that int() would silently accept); the index still
        # comes from the raw suffix so "rbln:256" is range-checked, not wrap-normalized.
        try:
            dtype = torch.device(device).type
        except RuntimeError:
            msg = f"Invalid device string {device!r}"
            raise ValueError(msg) from None
        _, sep, suffix = device.partition(":")
        index = int(suffix) if sep else None
    elif isinstance(device, torch.device):
        dtype, index = device.type, device.index
    else:
        msg = f"device must be None, int, str, or torch.device, got {type(device).__name__}"
        raise TypeError(msg)

    if dtype != "rbln":
        msg = f"Expected an 'rbln' device, got '{dtype}' (from {device!r})"
        raise ValueError(msg)
    if index is None:
        index = torch_rbln._C.current_device()

    # Only range-check when devices exist; on a no-device host callers no-op.
    count = torch_rbln._C.device_count()
    if count > 0 and not (0 <= index < count):
        msg = f"rbln device index {index} is out of range [0, {count})"
        raise ValueError(msg)
    return torch.device("rbln", index)


def set_device_layout_like(target: torch.Tensor, ref: torch.Tensor) -> None:
    """Configure ``target``'s device-allocation layout to match ``ref`` (no copy).

    Both must be RBLN tensors with the same dtype, on the same device, and each
    covering its whole storage.  ``ref`` must be device-resident.
    ``target`` adopts ``ref``'s layout and dtype while keeping its own size; no
    data is transferred.  A subsequent device-to-device copy between ``target``
    and ``ref`` then stays on the fast path.

    Typical use: make a host→device staging buffer match a KV cache's layout so
    the bulk upload and the per-slot device-to-device scatter are both fast.
    """
    torch_rbln._C._set_device_layout_like(target, ref)


def _no_rbln_device() -> bool:
    """No RBLN device available; memory-management ops no-op when True (torch.cuda
    parity).
    """
    return torch_rbln._C.device_count() == 0


def empty_cache(device: int | str | torch.device | None = None) -> None:
    """Release all unoccupied cached memory currently held by the caching allocator.

    This function releases cached memory blocks that are not currently in use,
    allowing them to be used by other applications or returned to the system.

    Unlike the generic ``torch.accelerator.empty_cache()`` (which drains only the
    caching allocator), this also drops the device's WarmCache entries and the
    view-recipe cache, so it releases everything the caller is not still holding.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to empty cache for.
            If None, uses the current device. Defaults to None.
    """
    device = _normalize_device(device)
    # WarmCache holds strong refs to DynamoRuntime instances and the rbln
    # runtime buffers behind them. empty_cache() means "let go of everything
    # the user isn't holding"; if we kept warm entries the freed bytes would
    # show up unchanged in memory_stats. Only this device's entries go, matching
    # the allocator flush below; another device's ops keep hitting.
    torch_rbln._C._warmcache_clear(device.index)
    # The view-recipe cache holds only metadata-derived recipes (no device
    # buffers), so it never shows up in memory_stats — but it has no eviction
    # and grows once per distinct view geometry, so clear it here too to keep
    # "let go of everything the user isn't holding" complete and to bound it
    # under variable-shape workloads. Lazy import avoids a load-time cycle
    # (ops_utils imports broadly).
    from torch_rbln._internal.ops_utils import view_recipe_cache_reset  # noqa: PLC0415

    view_recipe_cache_reset()
    # NB: the SDPA attn-weights cache is deliberately NOT flushed here. A pending
    # backward's entry is still live and needed, so a global flush would silently
    # downgrade a forward -> empty_cache() -> backward sequence to a CPU recompute.
    # Inference never caches (the forward caches only when a backward may run), so there
    # is no inference leak to reclaim; a grad-forward-with-no-backward entry lingers
    # only until the next forward that reuses its output address overwrites or discards
    # it -- see kernels/sdpa.py.
    # No NPU: host caches above still dropped, but skip the device-side flush.
    if _no_rbln_device():
        return
    torch_rbln._C.empty_cache(device)


def memory_stats(device: int | str | torch.device | None = None) -> dict[str, int]:
    """Return a dictionary of accelerator device memory allocator statistics.

    The returned dictionary contains various memory statistics. Keys are the
    RBLN allocator's dotted names, e.g.:
    - allocated.current, allocated.peak, allocated.total_allocated,
      allocated.total_freed
    - reserved.current, reserved.peak, reserved.total_allocated, reserved.total_freed
    - active.current, active.peak

    Scope, same as ``torch.cuda.memory_stats``: the caching allocator of the context
    **this process** holds on ``device``. Other direct device allocations are not
    counted, and a second process on the same NPU is invisible here -- these numbers
    are not the NPU's occupancy. For that, use ``rbln-smi``.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to query.
            If None, uses the current device. Defaults to None.

    Returns:
        Dict[str, int]: A dictionary containing memory statistics.
    """
    # No NPU: no allocator -> empty stats (memory_allocated() etc. then read 0).
    if _no_rbln_device():
        return {}
    device = _normalize_device(device)
    return torch_rbln._C.memory_stats(device)


def memory_stats_per_chiplet(
    device: int | str | torch.device | None = None,
) -> dict[str, int]:
    """Return memory allocator statistics broken down per chiplet.

    Same keys as :func:`memory_stats`, each prefixed with ``npu.<n>.chiplet.<c>.`` --
    e.g. ``npu.0.chiplet.0.allocated.current``. A device runs out on its heaviest
    chiplet, which the aggregate :func:`memory_stats` hides.

    ``npu.<n>`` is the n-th physical NPU of this logical device
    (``RBLN_NPUS_PER_DEVICE`` / ``RBLN_DEVICE_MAP``), not a physical NPU id; a 1:1
    mapping yields ``npu.0`` only. Same scope as :func:`memory_stats`.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to query.
            If None, uses the current device. Defaults to None.

    Returns:
        Dict[str, int]: A dictionary containing per-chiplet memory statistics.
    """
    if _no_rbln_device():
        return {}
    device = _normalize_device(device)
    return torch_rbln._C.memory_stats_per_chiplet(device)


def memory_summary(device: int | str | torch.device | None = None) -> str:
    """Return a human-readable printout of the current memory allocator statistics.

    Rows are per (NPU, chiplet), so an imbalance is visible at a glance. The scope line
    under the title names what the numbers cover: they are this process's allocator, not
    the NPU's occupancy (see :func:`memory_stats`). The ``npu`` column is the physical
    NPU id as :func:`torch.rbln.device_summary` prints it: relative to
    ``RBLN_VISIBLE_DEVICES``, so it differs from ``rbln-smi`` when that variable is set.
    A logical device grouping several NPUs (``RBLN_NPUS_PER_DEVICE`` /
    ``RBLN_DEVICE_MAP``) gets one row per NPU.

    Peaks are tracked per chiplet, so the peak columns of the ``total`` row bound the
    joint peak from above rather than reporting it. :func:`memory_stats` carries the
    exact joint peak.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to query.
            If None, uses the current device. Defaults to None.

    Returns:
        str: The formatted table, or a short notice when no stats are available.
    """
    no_stats = "torch_rbln memory summary: no statistics (no RBLN device or allocator uninitialized)\n"
    if _no_rbln_device():
        return no_stats
    # Resolve once: the header must name the device the numbers came from, and on the
    # device=None path a second resolution could land on a different current device.
    device = _normalize_device(device)
    per_chiplet = memory_stats_per_chiplet(device)
    if not per_chiplet:
        return no_stats

    rows = sorted({(int(k.split(".")[1]), int(k.split(".")[3])) for k in per_chiplet})
    columns = [
        ("allocated.current", "allocated"),
        ("allocated.peak", "alloc peak"),
        ("reserved.current", "reserved"),
        ("reserved.peak", "resv peak"),
        ("active.current", "active"),
        ("cached.current", "cached"),
    ]

    def mib(value: int) -> str:
        return f"{value / 1024**2:.1f}"

    def stat(npu: int, chiplet: int, key: str) -> int:
        return per_chiplet.get(f"npu.{npu}.chiplet.{chiplet}.{key}", 0)

    # Local import: rsd_utils pulls in torch_rbln.device, which star-imports this
    # module.
    from torch_rbln._internal.rsd_utils import get_physical_device_ids  # noqa: PLC0415

    # Stats keys carry the NPU's position within the logical device; print the physical
    # id device_summary() shows instead, falling back to the position if unmapped.
    physical = get_physical_device_ids(device.index) or []

    def npu_id(npu: int) -> int:
        return physical[npu] if npu < len(physical) else npu

    header = f"{'npu':>5}{'chiplet':>9}" + "".join(f"{label:>13}" for _, label in columns)
    lines = [
        f"torch_rbln memory summary (device={device}, MiB)",
        f"scope: pid {os.getpid()} -- caching allocator only, this process only",
        "npu: physical NPU id as in device_summary() (relative to RBLN_VISIBLE_DEVICES, may differ from rbln-smi)",
        header,
        "-" * len(header),
    ]
    for npu, chiplet in rows:
        cells = "".join(f"{mib(stat(npu, chiplet, key)):>13}" for key, _ in columns)
        lines.append(f"{npu_id(npu):>5}{chiplet:>9}" + cells)
    totals = "".join(f"{mib(sum(stat(npu, chiplet, key) for npu, chiplet in rows)):>13}" for key, _ in columns)
    lines.append("-" * len(header))
    lines.append(f"{'total':>14}" + totals)

    retries = sum(stat(npu, chiplet, "num_alloc_retries") for npu, chiplet in rows)
    ooms = sum(stat(npu, chiplet, "num_ooms") for npu, chiplet in rows)
    lines.append(f"alloc retries: {retries}   ooms: {ooms}")
    return "\n".join(lines) + "\n"


def memory_allocated(device: int | str | torch.device | None = None) -> int:
    """Return the current accelerator device memory occupied by tensors in bytes.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to query.
            If None, uses the current device. Defaults to None.

    Returns:
        int: The current memory allocated in bytes.
    """
    return memory_stats(device).get("allocated.current", 0)


def max_memory_allocated(device: int | str | torch.device | None = None) -> int:
    """Return the current accelerator maximum device memory occupied by tensors in
    bytes.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to query.
            If None, uses the current device. Defaults to None.

    Returns:
        int: The maximum memory allocated in bytes.
    """
    return memory_stats(device).get("allocated.peak", 0)


def memory_reserved(device: int | str | torch.device | None = None) -> int:
    """Return the current accelerator device memory managed by the caching allocator in
    bytes.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to query.
            If None, uses the current device. Defaults to None.

    Returns:
        int: The current memory reserved in bytes.
    """
    return memory_stats(device).get("reserved.current", 0)


def max_memory_reserved(device: int | str | torch.device | None = None) -> int:
    """Return the current accelerator maximum device memory managed by the caching
    allocator in bytes.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to query.
            If None, uses the current device. Defaults to None.

    Returns:
        int: The maximum memory reserved in bytes.
    """
    return memory_stats(device).get("reserved.peak", 0)


def mem_get_info(device: int | str | torch.device | None = None) -> tuple[int, int]:
    """Return the free and total device DRAM of ``device`` in bytes, as
    ``(free, total)``.

    Same contract as :func:`torch.cuda.mem_get_info`, and what
    :func:`torch.accelerator.get_memory_info` reports for ``rbln``: the NPU's figures as
    the kernel driver sees them, across every process -- not this process's caching
    allocator, which :func:`memory_stats` covers. ``total`` is the pool the driver can
    hand out, so it sits below the part's nominal DRAM. A logical device spanning
    several physical NPUs (``RBLN_NPUS_PER_DEVICE`` / ``RBLN_DEVICE_MAP``) reports their
    sum; one tensor still lives on one NPU. A reading, not a reservation: another
    process may allocate right after.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to query.
            If None, uses the current device. Defaults to None.

    Returns:
        tuple[int, int]: ``(free, total)`` in bytes.

    Raises:
        RuntimeError: no RBLN device, ``RBLN_DUMMY_DEVICE`` set, or the installed
            UMD/KMD does not provide the device memory query (older drivers).
    """
    device = _normalize_device(device)
    free, total = torch_rbln._C.mem_get_info(device)
    return free, total


def mem_get_info_per_chiplet(
    device: int | str | torch.device | None = None,
) -> dict[str, int]:
    """Return the driver's device DRAM usage of ``device`` broken down per chiplet, in
    bytes.

    Same figures as :func:`mem_get_info` before summation, keyed like
    :func:`memory_stats_per_chiplet`:
    ``npu.<n>.chiplet.<c>.{total,used,free,largest_free, largest_free_huge}`` for each
    chiplet, and ``npu.<n>.{total,used,free,granularity, huge_granularity}`` for each
    physical NPU of the logical device. ``npu.<n>`` is the NPU's position within the
    logical device, not a physical NPU id.

    Each chiplet allocates from its own pool, so a physically contiguous buffer is
    bounded by one chiplet's ``largest_free`` (``largest_free_huge`` for the huge
    granule; 0 where the part has none), which the device-wide ``free`` hides.
    ``largest_free`` may exceed ``free`` in the same reply: both are estimates from a
    lock-free walk.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to query.
            If None, uses the current device. Defaults to None.

    Returns:
        Dict[str, int]: A map from key to bytes.

    Raises:
        RuntimeError: same conditions as :func:`mem_get_info`.
    """
    device = _normalize_device(device)
    return torch_rbln._C.mem_get_info_per_chiplet(device)


def reset_accumulated_memory_stats(device: int | str | torch.device | None = None) -> None:
    """Reset the "accumulated" (historical) stats tracked by the current accelerator
    memory allocator.

    This resets the accumulated counters for allocated, freed, and other historical
    statistics.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to reset stats for.
            If None, uses the current device. Defaults to None.
    """
    if _no_rbln_device():
        return
    device = _normalize_device(device)
    torch_rbln._C.reset_accumulated_memory_stats(device)


def reset_peak_memory_stats(device: int | str | torch.device | None = None) -> None:
    """Reset the "peak" stats tracked by the current accelerator memory allocator.

    This resets the peak memory usage counters to their current values.

    Args:
        device (Optional[Union[int, str, torch.device]]): The device to reset stats for.
            If None, uses the current device. Defaults to None.
    """
    if _no_rbln_device():
        return
    device = _normalize_device(device)
    torch_rbln._C.reset_peak_memory_stats(device)


_offload_lock = threading.Lock()
_offload_depth = 0


def bind_device_memory(tensor: torch.Tensor) -> None:
    """Materialize ``tensor``'s device allocation instead of leaving it lazy.

    A device allocation reserves a virtual address and materializes the physical
    memory behind it on first use through a torch op. A consumer that reads those
    physical buffers *out of band* -- a collective library, direct storage (NVMe)
    DMA -- never runs such an op, so it would find nothing there. Call this after
    allocating a buffer you are handing to one.

    The region is laid out flat and 1:1 with no dtype transform, on the device's
    main node -- what a consumer treating it as bytes expects. Use
    :func:`set_device_layout_like` instead when the layout has to match another
    tensor's. Binding an already-bound region is allowed.

    Args:
        tensor: An RBLN tensor covering its whole storage: contiguous, with zero
            storage offset. A view that still spans the whole storage is fine; a
            slice or an interior view is not, since its address is not the
            allocation's.

    Raises:
        RuntimeError: if ``tensor`` is not an RBLN tensor, does not cover its
            whole storage, or the runtime rejects the allocation.

    Example::

        staging = torch.empty(nbytes, dtype=torch.uint8, device="rbln:0")
        torch.rbln.bind_device_memory(staging)
    """
    torch_rbln._C._bind_device_memory(tensor)


def huge_host_empty(nbytes: int) -> torch.Tensor:
    """Allocate a host buffer the device can DMA into without a staging copy.

    An ordinary CPU tensor is 64 B aligned; the runtime's copy path stages any
    host address that is not page aligned through a bounce buffer, and even an
    aligned one pays a page fault per 4 KiB the first time the runtime resolves
    its host addresses -- which lands in the transfer, not in setup. This returns
    2 MiB-aligned memory instead, prefaulted, so neither happens. It also asks
    for transparent huge pages, but that part is best effort: with THP disabled
    the alignment still holds and nothing is huge-page backed.

    The buffer is released when the last reference to the returned tensor (or to
    a view of it) goes away.

    Args:
        nbytes: Size of the buffer in bytes. Must be in ``1..sys.maxsize``.

    Returns:
        torch.Tensor: A zero-filled 1-D ``uint8`` CPU tensor of ``nbytes`` bytes,
        sharing the buffer's memory rather than copying it.

    Raises:
        TypeError: if ``nbytes`` is not an integer.
        ValueError: if ``nbytes`` is outside ``1..sys.maxsize``.
        MemoryError: if the allocation fails.

    Example::

        slab = torch.rbln.huge_host_empty(1 << 30)
        slab.view(...)  # hand to whatever consumes the host side
    """
    # Third Party
    from rebel.host_memory import HugeHostBuffer  # noqa: PLC0415

    # Bound the request to what a size_t can carry. Past that the provider's
    # round-up to the alignment wraps to zero, which allocates nothing and then
    # prefaults the original size over it -- a segfault instead of an error.
    # Reported upstream; this is the range check this API owes its callers either
    # way. `operator.index` rather than `int()`, so a float is a TypeError rather
    # than a silent truncation.
    nbytes = operator.index(nbytes)
    if not 0 < nbytes <= sys.maxsize:
        msg = f"nbytes must be in 1..{sys.maxsize}, but got {nbytes}"
        raise ValueError(msg)

    # frombuffer takes a buffer-protocol reference, which is what keeps the
    # allocation alive for as long as the tensor is: HugeHostBuffer frees itself
    # on collection and nothing else holds it.
    return torch.frombuffer(HugeHostBuffer(nbytes), dtype=torch.uint8)


def host_register(ptr: int, nbytes: int, device: int | str | torch.device | None = None) -> bool:
    """Pin a caller-owned host range for DMA on ``device``; the counterpart of
    ``cudaHostRegister``.

    Copies whose host side is 4 KiB aligned and contained in one admitted
    registration can DMA directly instead of using a runtime bounce buffer.
    Registration itself is costly, so register reused buffers once, not per transfer.

    The caller keeps ownership: call :func:`host_unregister` before freeing the memory.
    Register on each device the range is copied to or from.

    Args:
        ptr: Start of the range, e.g. ``tensor.data_ptr()``. Any alignment.
        nbytes: Length in bytes, e.g. ``tensor.untyped_storage().nbytes()``.
        device (Optional[Union[int, str, torch.device]]): The device to register on.
            If None, uses the current device. Defaults to None.

    Returns:
        bool: True only if the whole range is registered. False if admission
        exceeds the temporary page-table budget, no RBLN device is present,
        or the runtime does not support registration. False leaves no successful
        partial registration behind. Copies over an unregistered range still work.

        A large range may use multiple native registrations. A transfer crossing
        their boundary uses the ordinary copy path. Use :func:`host_register_memory`
        for explicit partial coverage and automatic ownership of a CPU tensor.
        The opt-in ``TORCH_RBLN_HOST_REGISTRATION_PROFILE=driver`` bypasses the
        temporary admission limits and submits the whole range to the runtime.
        See docs/CONFIGURATION.md before using it to validate a fixed driver.

    Raises:
        TypeError: if ``ptr`` or ``nbytes`` is not an integer.
        ValueError: if ``ptr`` or ``nbytes`` is not positive.
        RuntimeError: if the runtime refuses the range, e.g. it overlaps a
            registered range.

    Example::

        slab = torch.rbln.huge_host_empty(1 << 30)
        registered = torch.rbln.host_register(slab.data_ptr(), slab.numel())
        ...
        if registered:
            torch.rbln.host_unregister(slab.data_ptr())
    """
    ptr = operator.index(ptr)
    nbytes = operator.index(nbytes)
    if ptr <= 0:
        msg = f"ptr must be positive, but got {ptr}"
        raise ValueError(msg)
    if nbytes <= 0:
        msg = f"nbytes must be positive, but got {nbytes}"
        raise ValueError(msg)
    if _no_rbln_device():
        return False
    device = _normalize_device(device)
    if ptr > sys.maxsize or nbytes > sys.maxsize - ptr:
        msg = "Host range exceeds the process address space"
        raise ValueError(msg)
    return register_strict(ptr, nbytes, device.index)


def host_unregister(ptr: int, device: int | str | torch.device | None = None) -> None:
    """Unpin a range registered with :func:`host_register`. A synchronization point:
    waits for the device's pending transfers first. A no-op when there is no RBLN
    device.

    Args:
        ptr: The ``ptr`` passed to :func:`host_register`.
        device (Optional[Union[int, str, torch.device]]): The device it was registered
            on. If None, uses the current device. Defaults to None.

    Raises:
        TypeError: if ``ptr`` is not an integer.
        RuntimeError: if ``ptr`` is not the start of a range registered on ``device``.
    """
    ptr = operator.index(ptr)
    if _no_rbln_device():
        return
    device = _normalize_device(device)
    unregister_strict(ptr, device.index)


def host_register_memory(
    buffer: torch.Tensor, device: int | str | torch.device | None = None
) -> HostMemoryRegistration:
    """Register as much of a CPU buffer as the device's page-table budget permits.

    Returns a HostMemoryRegistration with explicit registered_ranges,
    registered_bytes, fully_registered, covers(ptr, size), and close(). The
    result retains the tensor until all registered ranges are unregistered.
    Unregistered portions remain usable through ordinary transfers.

    This is opt-in partial registration. host_register retains its whole-range
    success/failure contract. See docs/CONFIGURATION.md for the qualified THP
    mapping profile and the temporary old-driver registration limits.
    With the explicit ``driver`` profile, the whole buffer is submitted in one
    native registration, without page inspection or partial admission. Ownership
    and close semantics are unchanged; runtime errors still propagate.
    """
    if not isinstance(buffer, torch.Tensor) or buffer.device.type != "cpu" or not buffer.is_contiguous():
        msg = "Host registration requires a contiguous CPU tensor"
        raise ValueError(msg)
    size = buffer.numel() * buffer.element_size()
    if size <= 0:
        msg = "Host registration requires a non-empty buffer"
        raise ValueError(msg)
    normalized = _normalize_device(device)
    return register_managed(buffer.data_ptr(), size, normalized.index, buffer, available=not _no_rbln_device())


def is_host_memory_registered(ptr: int, nbytes: int, device: int | str | torch.device | None = None) -> bool:
    """Whether one live registration covers a host transfer on the device."""
    ptr, nbytes = operator.index(ptr), operator.index(nbytes)
    if ptr <= 0 or nbytes <= 0 or _no_rbln_device():
        return False
    return is_registered(ptr, nbytes, _normalize_device(device).index)


@contextlib.contextmanager
def offload() -> Iterator[None]:
    """Context manager that enables RBLN file offloading for its scope.

    Inside the ``with`` block, the process-wide file offloading switch is on, so
    host-side regions backing RBLN tensors allocated within the block may be paged
    out to disk. Use this around code paths that allocate large host-resident
    tensors (for example, KV-cache initialization) where host RAM pressure
    matters.

    Nested ``offload`` blocks are tracked via a thread-safe depth counter; the
    switch is flipped back off only when the outermost context exits.

    Example::

        with torch.rbln.offload():
            tensor = torch.zeros(1 << 30, device="rbln:0")  # offloaded
    """
    global _offload_depth
    with _offload_lock:
        _offload_depth += 1
        if _offload_depth == 1:
            torch_rbln._C._set_file_offloading_enabled(enabled=True)
    try:
        yield
    finally:
        with _offload_lock:
            _offload_depth -= 1
            if _offload_depth == 0:
                torch_rbln._C._set_file_offloading_enabled(enabled=False)


def release_offload_temp_storage() -> int:
    """Remove this process's file offloading temp files and directories.

    :func:`offload` writes into a per-process directory under ``RBLN_OFFLOAD_DIR``
    (default ``$HOME/.cache/rbln_cache/offload``) that the runtime removes on teardown.
    Call this on a shutdown path that may be killed first. Offloaded tensors must not be
    used afterwards.

    Returns:
        int: The number of temp files removed.
    """
    return torch_rbln._C._release_offload_temp_storage()
