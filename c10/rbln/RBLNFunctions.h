#pragma once

#include <c10/core/CachingDeviceAllocator.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>
#include <c10/core/Stream.h>
#include <c10/rbln/RBLNMacros.h>
#include <rebel/runtime/api/rbln_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace c10::rbln {

/**
 * @brief Converts a PyTorch data type to the corresponding RBLN data type.
 *
 * @param dtype The PyTorch data type to convert.
 * @return The corresponding RBLN data type.
 */
C10_RBLN_API ::rbln::DataType to_rbln_dtype(c10::ScalarType dtype);

/**
 * @brief Converts memory information to a human-readable string.
 *
 * @param memory_info The memory information to convert.
 * @return A string representation of the memory information.
 */
C10_RBLN_API std::string to_string(const ::rbln::MemoryInfo& memory_info);

/**
 * @brief Returns the number of available RBLN devices in the system.
 *
 * This function queries the system to determine how many RBLN devices are
 * available for use. The returned count can be used to iterate through
 * available devices or validate device indices.
 *
 * @return The number of available RBLN devices (non-negative integer).
 */
C10_RBLN_API c10::DeviceIndex get_device_count();

/**
 * @brief Returns the number of physical NPUs visible to this process.
 *
 * Queries the runtime for how many physical NPUs are available, regardless of
 * RSD mode. Unlike get_device_count() (logical device count), this returns
 * the actual physical NPU count; get_device_count() may return 1 when RSD is
 * active.
 *
 * @return The number of physical NPUs (non-negative integer).
 */
C10_RBLN_API c10::DeviceIndex get_physical_device_count();

/**
 * @brief What the NPUs behind one logical device are.
 *
 * total_memory sums the device's physical NPUs; num_chiplet and
 * memory_per_chiplet stay per NPU.
 */
struct C10_RBLN_API DeviceProperties {
  std::string name;
  uint64_t total_memory = 0;
  uint64_t memory_per_chiplet = 0;
  uint32_t num_chiplet = 0;
  uint32_t npu_count = 0;
};

/**
 * @brief Reports what the logical device at device_index is, summed over its
 * NPUs.
 *
 * Needs real hardware: raises in dummy mode, when no NPU is mapped to the
 * index, when the runtime cannot answer for one of them, or when the mapping
 * aggregates unlike NPUs.
 */
C10_RBLN_API DeviceProperties
get_device_properties(c10::DeviceIndex device_index);

/**
 * @brief Returns the currently active RBLN device.
 *
 * This function retrieves the device that is currently set as the active
 * device for RBLN operations. All subsequent device operations will use
 * this device unless explicitly changed.
 *
 * @return The currently active RBLN device.
 */
C10_RBLN_API c10::DeviceIndex get_device_index();

/**
 * @brief Sets the current active RBLN device.
 *
 * This function changes the active device to the specified device. All
 * subsequent device operations (memory allocation, kernel launches, etc.)
 * will use this device until changed again.
 *
 * @param device_index The RBLN device to set as the current active device.
 */
C10_RBLN_API void set_device_index(c10::DeviceIndex device_index);

/**
 * @brief Atomically sets the current device and returns the previous device.
 *
 * This function performs an atomic exchange operation: it sets the current
 * active device to the specified device and returns the device that was
 * previously active. This is useful for temporarily switching devices and
 * restoring the original device later.
 *
 * @param device_index The RBLN device to set as the current active device.
 * @return The device that was active before this call.
 */
C10_RBLN_API c10::DeviceIndex exchange_device_index(
    c10::DeviceIndex device_index);

/**
 * @brief Returns the PyTorch device id backing a device pointer.
 *
 * Lightweight counterpart to get_memory_info() for the common case where only
 * the owning device is needed: it calls rbln_get_torch_device_id_from_vaddr()
 * directly and avoids the full VMemory JSON round-trip that get_memory_info()
 * performs. Prefer this on performance hot paths.
 *
 * @param data A pointer to device memory.
 * @return The PyTorch device id (as a c10::DeviceIndex) backing the pointer.
 */
C10_RBLN_API c10::DeviceIndex get_torch_device_id(const void* data);

/**
 * @brief Retrieves memory information for a given data pointer.
 *
 * @note This performs a full VMemory JSON round-trip and is expensive — keep it
 *     off performance hot paths. When only the owning device is needed, use
 *     get_torch_device_id() instead.
 *
 * @param data A pointer to device memory.
 * @return Memory information associated with the given data pointer.
 */
C10_RBLN_API ::rbln::MemoryInfo get_memory_info(const void* data);

/**
 * @brief Checks if RBLN uses eager memory allocation.
 *
 * @return true if eager memory allocation is enabled, false otherwise.
 */
C10_RBLN_API bool is_eager_malloc();

/**
 * @brief Give the vmem region at ``rbln_data`` a flat single-node device
 * allocation.
 *
 * A device allocation reserves a virtual address and materializes the physical
 * memory behind it lazily, on first use through a PyTorch op. A consumer that
 * reads those physical buffers out of band -- a collective library, direct
 * storage (NVMe) DMA -- never runs such an op, so it would find nothing there.
 * This materializes the allocation up front.
 *
 * The layout is flat and 1:1, with no dtype transform, on the device's main
 * node: the shape a consumer that treats the region as bytes expects. Use
 * set_device_layout_like() instead when the region has to match another
 * tensor's layout.
 *
 * Re-binding an already-bound region is allowed and is what the collective path
 * does before every operation.
 *
 * @param rbln_data Base pointer of an RBLN allocation (not an interior
 *     address).
 * @param nbytes Size of the allocation in bytes. Must be positive.
 */
C10_RBLN_API void bind_device_memory(void* rbln_data, size_t nbytes);

/**
 * @brief Configure ``target``'s device allocation to match ``ref``'s layout and
 * dtype, without copying data.
 *
 * A subsequent device-to-device copy between ``target`` and ``ref`` then stays
 * on the fast path. ``ref`` must already be device-resident. Used to make a
 * staging buffer match a KV cache's layout so the upload and the per-slot
 * device-to-device scatter are both fast.
 *
 * @param target_data Destination tensor's device pointer to configure.
 * @param ref_data Reference tensor's device pointer whose layout is mirrored.
 */
C10_RBLN_API void set_device_layout_like(
    void* target_data,
    const void* ref_data);

C10_RBLN_API void set_device_alloc(
    void* data,
    c10::ScalarType user_dtype,
    c10::ScalarType physical_dtype,
    const std::vector<int64_t>& shape,
    const std::vector<::rbln::DevicePlacement>& placements);

/**
 * @brief Pin a caller-owned host range for DMA on one device
 * (cudaHostRegister's counterpart).
 *
 * Copies whose host operand is 4 KiB aligned and inside the range then DMA it
 * directly instead of staging through a bounce buffer. The caller keeps
 * ownership: unregister before freeing the pages.
 *
 * @return False, with a warning, if the runtime cannot register host memory
 *     (unsupported UMD or dummy device). Copies over the range still work.
 * @throws c10::Error on a null host_ptr, zero nbytes or an invalid device, or
 *     if the runtime refuses the range (e.g. it overlaps a registered one).
 */
C10_RBLN_API bool host_register(
    c10::DeviceIndex device_index,
    const void* host_ptr,
    size_t nbytes);

/**
 * @brief Unpin a range registered with host_register(). A synchronization
 * point: drains the device first. No-op during shutdown, where context teardown
 * releases every range.
 */
C10_RBLN_API void host_unregister(
    c10::DeviceIndex device_index,
    const void* host_ptr);

/**
 * @brief Whether RBLN_DUMMY_DEVICE mode is active: a host-backed logical device
 * with no NPU, so tensors can be built and compiled without hardware (execution
 * still needs one). Cached after the first call.
 */
C10_RBLN_API bool is_dummy_device();

/**
 * @brief Nothrow view of get_device_count() (returns 0 on any failure). Warns
 * with the first line of the error only, on every failure.
 *
 * Backs torch.rbln.device_count(). ATen/DeviceAccelerator.h: deviceCount() "is
 * *REQUIRED* to not raise any exception".
 */
C10_RBLN_API c10::DeviceIndex get_device_count_nothrow() noexcept;

/**
 * @brief Throwing counterpart, named after
 * c10::cuda::device_count_ensure_non_zero().
 *
 * Raises the detailed RBLN_* configuration error, or a clear "no devices"
 * message. Use at the point where a device is actually required; never on a
 * probe path.
 */
C10_RBLN_API c10::DeviceIndex device_count_ensure_non_zero();

/**
 * @brief Claim the planned logical devices with the runtime
 * (rbln_register_device_id).
 *
 * Idempotent, and normally unnecessary: to_device_id() already does it. Call it
 * explicitly only on a path that hands a device index to the runtime while
 * bypassing to_device_id(), such as RCCL init in ProcessGroupRBLN. Raises on an
 * invalid mapping.
 */
C10_RBLN_API void commit_device_mapping();

/**
 * @brief Single source of truth: is RBLN usable as an accelerator right now?
 *
 * Runtime loaded, not shutting down, and at least one usable logical device --
 * dummy included, since it host-backs through the runtime and still needs a
 * valid mapping. Never throws. Bound to both Python is_available() and
 * RBLNHooksInterface::hasRBLN(), so the two cannot diverge.
 */
C10_RBLN_API bool runtime_available() noexcept;

/**
 * @brief Mark the runtime as shutting down so late frees / best-effort ops stop
 * dispatching into a possibly-unmapped runtime. Wired to a Python atexit hook.
 */
C10_RBLN_API void set_runtime_shutting_down(bool value) noexcept;

/**
 * @brief Per-process device-context tracking (CUDA parity with
 * device_allocator).
 *
 * mark_device_context_initialized() records that THIS process has successfully
 * allocated device memory on a logical device; the query functions report
 * whether such allocator/context state exists. They gate the best-effort memory
 * ops and back initialized()/hasPrimaryContext(), so a process with the
 * runtime + a device mapping but no live context (e.g. a vLLM EngineCore
 * parent) is correctly reported as uninitialized. Set-once, monotonic, nothrow.
 * RBLN device use after fork is unsupported; bad-fork detection is not
 * implemented yet.
 */
C10_RBLN_API void mark_device_context_initialized(
    c10::DeviceIndex device_index) noexcept;
C10_RBLN_API bool device_context_initialized(
    c10::DeviceIndex device_index) noexcept;
C10_RBLN_API bool any_device_context_initialized() noexcept;

/**
 * @brief Logical device indices this process has initialized (a live context
 * on).
 *
 * The set of devices the device-less torch.accelerator.empty_cache() must flush
 * — every initialized device, not just the current one (CUDA/XPU parity).
 * Extracted as a seam so the "span all initialized devices" selection is
 * unit-testable without observing per-device runtime state (the runtime exposes
 * memory stats for node 0 only). Empty when no context is initialized. Order is
 * ascending by index.
 */
C10_RBLN_API std::vector<c10::DeviceIndex> initialized_device_indices();

/**
 * @brief Allocates memory on the specified RBLN device.
 *
 * This function allocates a contiguous block of memory on the given RBLN
 * device. The allocated memory is uninitialized and must be freed using
 * the corresponding free() function when no longer needed.
 *
 * @param device_index The RBLN device on which to allocate memory.
 * @param nbytes The number of bytes to allocate (must be positive).
 * @return A pointer to the allocated device memory, or nullptr on failure.
 */
C10_RBLN_API void* malloc(c10::DeviceIndex device_index, size_t nbytes);

/**
 * @brief Marks the virtual memory as logically zero-initialized.
 *
 * Sets the VMemory sync state to EMPTY_INIT_WITH_ZERO without allocating host
 * memory or performing any device transfer. On the next device read, zeros are
 * transferred via a temporary buffer; on the next device write, the transfer is
 * skipped entirely.
 *
 * This is the preferred implementation of aten::zero_ for RBLN tensors. It
 * avoids host memory allocation, which is critical for large tensors such as
 * KV-cache.
 *
 * @param rbln_data Pointer to the RBLN virtual memory (tensor data_ptr).
 */
C10_RBLN_API void mark_zeros(const void* rbln_data);

/**
 * @brief Frees memory allocated on an RBLN device.
 *
 * This function deallocates memory that was previously allocated using
 * malloc(). The device index is automatically determined from the pointer.
 *
 * @param data A pointer to device memory previously allocated by malloc().
 */
C10_RBLN_API void free(void* data);

/**
 * @brief Cross-process handle of an exportable RBLN allocation.
 *
 * `payload` is opaque to the caller (it carries the physical layout). `fds[i]`
 * is a dma-buf of one physical area; the caller owns them.
 */
struct DeviceMemoryExport {
  uint64_t size;
  std::vector<uint8_t> payload;
  std::vector<int> fds;
};

/**
 * @brief Exports the allocation backing `rbln_data`, which must come from
 * malloc_exportable().
 *
 * The layout is pinned from then on. The exporter must keep the tensor alive
 * while any importer uses it.
 */
C10_RBLN_API DeviceMemoryExport export_device_memory(const void* rbln_data);

/**
 * @brief Allocates `nbytes` that export_device_memory() can export. Release it
 * with free().
 *
 * Requires the device's DRM accel node to be openable by this process.
 */
C10_RBLN_API void* malloc_exportable(
    c10::DeviceIndex device_index,
    size_t nbytes);

/**
 * @brief Rebuilds memory exported by another process on the same device.
 *
 * `fds` are not consumed. Release the result with free(). Requires the device's
 * DRM accel node to be openable by this process.
 */
C10_RBLN_API void* import_device_memory(
    c10::DeviceIndex device_index,
    size_t nbytes,
    const std::vector<uint8_t>& payload,
    const std::vector<int>& fds);

/**
 * @brief Finds the logical device of this process that holds the NPUs an
 * export came from.
 *
 * Raises when no device or several devices qualify.
 */
C10_RBLN_API c10::DeviceIndex resolve_import_device(
    const std::vector<uint8_t>& payload);

/**
 * @brief Non-throwing free() for `noexcept` contexts (the c10 DataPtr deleter).
 *
 * The deleter runs in a noexcept destructor, so a throwing free() would
 * std::terminate; this logs on failure instead.
 */
C10_RBLN_API void free_nothrow(void* data) noexcept;

/**
 * @brief Copies data from host memory to device memory.
 *
 * This function performs a synchronous copy operation from host memory to
 * device memory.
 *
 * @param rbln_dst_data A pointer to the destination device memory.
 * @param cpu_src_data A pointer to the source host memory.
 * @param nbytes The number of bytes to copy (must be positive).
 */
C10_RBLN_API void memcpy_h2v(
    void* rbln_dst_data,
    const void* cpu_src_data,
    size_t nbytes);

/**
 * @brief Copies data from device memory to host memory.
 *
 * This function performs a synchronous copy operation from device memory
 * to host memory.
 *
 * @param cpu_dst_data A pointer to the destination host memory.
 * @param rbln_src_data A pointer to the source device memory.
 * @param nbytes The number of bytes to copy (must be positive).
 */
C10_RBLN_API void memcpy_v2h(
    void* cpu_dst_data,
    const void* rbln_src_data,
    size_t nbytes);

/**
 * @brief Copies data from device memory to device memory.
 *
 * This function performs a synchronous copy operation between two device
 * memory locations. The source and destination can be on the same or different
 * devices.
 *
 * @param rbln_dst_data A pointer to the destination device memory.
 * @param rbln_src_data A pointer to the source device memory.
 * @param nbytes The number of bytes to copy (must be positive).
 */
C10_RBLN_API void memcpy_v2v(
    void* rbln_dst_data,
    const void* rbln_src_data,
    size_t nbytes);

/**
 * @brief Asynchronously copies data from host memory to device memory.
 *
 * Falls back to synchronous copy when async is not possible (e.g., when the
 * vmem entry does not have a simple device layout).
 *
 * @param rbln_dst_data A pointer to the destination device memory.
 * @param cpu_src_data A pointer to the source host memory.
 * @param nbytes The number of bytes to copy (must be positive).
 */
C10_RBLN_API void memcpy_h2v_async(
    void* rbln_dst_data,
    const void* cpu_src_data,
    size_t nbytes);

/**
 * @brief Asynchronously copies data from device memory to host memory.
 *
 * Falls back to synchronous copy when async is not possible (e.g., when the
 * vmem entry does not have a simple device layout).
 *
 * @param cpu_dst_data A pointer to the destination host memory.
 * @param rbln_src_data A pointer to the source device memory.
 * @param nbytes The number of bytes to copy (must be positive).
 */
C10_RBLN_API void memcpy_v2h_async(
    void* cpu_dst_data,
    const void* rbln_src_data,
    size_t nbytes);

/**
 * @brief Asynchronously copies data between two device memory regions.
 *
 * Same-device copies use the async runtime entrypoint. Cross-device copies
 * fall back to synchronous memcpy_v2v (host-bounce), matching the sync
 * version's case split.
 *
 * @param rbln_dst_data A pointer to the destination device memory.
 * @param rbln_src_data A pointer to the source device memory.
 * @param nbytes The number of bytes to copy (must be positive).
 */
C10_RBLN_API void memcpy_v2v_async(
    void* rbln_dst_data,
    const void* rbln_src_data,
    size_t nbytes);

/**
 * @brief Blocks the host until the device is idle: waits the device's pending
 * async transfers, then drains every stream on it. Wider than
 * synchronize_stream(), which drains one stream and leaves work issued on
 * another stream in flight.
 *
 * @param device_index The RBLN device to synchronize.
 */
C10_RBLN_API void synchronize(c10::DeviceIndex device_index);

// Streams / events (torch.Stream / torch.Event). A c10::Stream carries the
// per-device stream id as its StreamId (StreamId 0 is the default stream). An
// event surfaces as its opaque handle, which is non-zero for a valid event (so
// it never aliases nullptr).

/**
 * @brief Returns the current stream for the device (default stream if none
 * set).
 */
C10_RBLN_API c10::Stream get_current_stream(c10::DeviceIndex device_index);

/**
 * @brief Returns the device's default stream (StreamId 0).
 */
C10_RBLN_API c10::Stream get_default_stream(c10::DeviceIndex device_index);

/**
 * @brief Returns a stream from a fixed per-device round-robin pool, filled one
 * slot at a time. Past the pool size, requests reuse earlier streams.
 * Priorities do not exist on RBLN and are not part of this API.
 */
C10_RBLN_API c10::Stream get_stream_from_pool(c10::DeviceIndex device_index);

/**
 * @brief Makes `stream` the current stream on its device (thread-local).
 */
C10_RBLN_API void set_current_stream(c10::Stream stream);

/**
 * @brief Non-blocking: true iff all work submitted to `stream` has completed.
 */
C10_RBLN_API bool query_stream(c10::Stream stream);

/**
 * @brief Blocks the host until all work on `stream` has completed.
 */
C10_RBLN_API void synchronize_stream(c10::Stream stream);

/**
 * @brief Creates an event on the device and returns its opaque uint64 handle.
 */
C10_RBLN_API uint64_t event_create(c10::DeviceIndex device_index);

/**
 * @brief Destroys an event. Never throws (called from destructors); no-op on 0.
 */
C10_RBLN_API void event_destroy(uint64_t event) noexcept;

/**
 * @brief Snapshots `stream`'s current position into the event (re-record
 * overwrites).
 */
C10_RBLN_API void event_record(uint64_t event, c10::Stream stream);

/**
 * @brief Makes `stream` wait for `event`. Same-device: does not block the host.
 * Cross-device waits are not supported and degrade to a host-side wait on the
 * event (correct, but serializes the host).
 */
C10_RBLN_API void event_block(c10::Stream stream, uint64_t event);

/**
 * @brief Non-blocking: true iff the work recorded into the event has completed.
 */
C10_RBLN_API bool event_query(uint64_t event);

/**
 * @brief Blocks the host until the work recorded into the event has completed.
 */
C10_RBLN_API void event_synchronize(uint64_t event);

/**
 * @brief Descriptor for one device-to-device slab copy used by
 * memcpy_v2v_multi.
 */
struct C10_RBLN_API V2VCopyOp {
  void* dst;
  const void* src;
  size_t nbytes;
};

/**
 * @brief Batched device-to-device copy through rbln_memcpy_v2v_multi.
 *
 * Empty input is a no-op. Each entry must have nbytes > 0 and non-null dst/src.
 *
 * Caller contract (NOT validated): every entry's src AND dst must reside on the
 * same RBLN device. The bulk runtime entrypoint targets one device per call and
 * does NOT host-bounce cross-device entries — mixing devices yields silent
 * wrong results. Callers with heterogeneous inputs should partition up front or
 * use memcpy_v2v per entry; V2VBatch handles this internally via fallback.
 *
 * The runtime may parallelize or reorder entries, so overlapping ranges across
 * entries yield undefined behavior.
 */
C10_RBLN_API void memcpy_v2v_multi(const std::vector<V2VCopyOp>& copies);

/**
 * @brief One N-d strided device-to-device copy: one `chunk_bytes` block per
 *        index of `sizes`, at dst/src + sum(index[d] * dst/src_strides[d]).
 *        `sizes`, `src_strides` and `dst_strides` have the same length.
 */
struct C10_RBLN_API V2VStridedNdCopyOp {
  void* dst;
  const void* src;
  size_t chunk_bytes;
  std::vector<int64_t> sizes;
  std::vector<int64_t> src_strides;
  std::vector<int64_t> dst_strides;
};

/**
 * @brief Batched N-d strided device-to-device copy through
 * rbln_memcpy_v2v_strided_nd. The runtime picks the dim each descriptor walks
 * and splits at its own limits.
 *
 * Same caller contract as memcpy_v2v_multi. Strides must be non-negative.
 */
C10_RBLN_API void memcpy_v2v_strided_nd(
    const std::vector<V2VStridedNdCopyOp>& copies);

/**
 * @brief Device descriptors memcpy_v2v_strided_nd plans for `copy`
 * (rbln_v2v_strided_nd_descriptor_count): strided descriptors when the runtime
 * can walk a dim, else one per chunk. nullopt when the runtime rejects the
 * copy; the reason goes to the debug log.
 */
C10_RBLN_API std::optional<size_t> v2v_strided_nd_descriptor_count(
    const V2VStridedNdCopyOp& copy);

/**
 * @brief Whether the device runs strided v2v descriptors (REBEL). copy_ keeps
 * its unaligned-run bounce cap to these devices, where it was measured.
 */
C10_RBLN_API bool memcpy_v2v_strided_supported(c10::DeviceIndex device);

/**
 * @brief Descriptor for one host-to-device slab copy used by memcpy_h2v_multi.
 *
 * Layout matches V2VCopyOp / V2HCopyOp; the type is distinct on purpose. On
 * LP64 the three runtime tuple signatures are indistinguishable, so a mixed-up
 * list would compile and DMA a host address as a device vaddr. Separate named
 * types make that a compile error.
 */
struct C10_RBLN_API H2VCopyOp {
  void* dst; // device (rbln virtual address)
  const void* src; // host
  size_t nbytes;
};

/**
 * @brief Descriptor for one device-to-host slab copy used by memcpy_v2h_multi.
 *
 * See H2VCopyOp for why this is a distinct type rather than a shared struct.
 */
struct C10_RBLN_API V2HCopyOp {
  void* dst; // host
  const void* src; // device (rbln virtual address)
  size_t nbytes;
};

/**
 * @brief Batched host-to-device copy through rbln_memcpy_h2v_multi.
 *
 * Empty input is a no-op. Each entry needs nbytes > 0 and non-null dst/src.
 *
 * Caller contract, none of it validated by the runtime:
 *   - every `dst` on the same RBLN device (H2VBatch partitions to hold this)
 *   - `dst` ranges mutually disjoint; `src` ranges may repeat or overlap
 *   - every `src` valid and unchanged until this call returns
 *
 * Entries are unordered and a failed call may have applied some of them (no
 * rollback).
 */
C10_RBLN_API void memcpy_h2v_multi(const std::vector<H2VCopyOp>& copies);

/**
 * @brief Batched device-to-host copy through rbln_memcpy_v2h_multi.
 *
 * Roles swapped: `src` (device) anchors homogeneity, `dst` host ranges must be
 * disjoint, `src` device ranges may repeat. Same unordered / no-rollback
 * semantics and the same lifetime requirement, here on `dst`.
 */
C10_RBLN_API void memcpy_v2h_multi(const std::vector<V2HCopyOp>& copies);

/**
 * @brief Result of a borrow_host_ptr / acquire_host_ptr_for_overwrite call.
 *
 * The borrow id MUST be passed back to `return_borrowed` exactly once to
 * release the underlying virtual-memory entry. A successful borrow always
 * returns a non-zero `borrow_id`; the value `0` is reserved as a sentinel
 * meaning "no live borrow" so cleanup paths can pre-fill a zero in a vector
 * and call `return_borrowed` unconditionally for skipped entries.
 */
struct BorrowedHostPtr {
  uintptr_t host_ptr;
  uint64_t borrow_id;
};

/**
 * @brief Borrow a host pointer into the rbln virtual memory backing
 * `rbln_data`. Triggers a device→host sync if the device view is currently
 * authoritative; allocates host backing if none exists. After this call the
 * host buffer is read-ready.
 *
 * `rbln_data` may be an interior vaddr — a view into the middle of an
 * allocation (e.g. a tensor with a non-zero storage offset). The borrow is
 * offset-correct: the runtime resolves it against the enclosing allocation and
 * returns `host_ptr = allocation_base + (rbln_data - allocation_base)`. The
 * range `[rbln_data, rbln_data + nbytes)` must fit within that allocation, else
 * the borrow fails.
 *
 * The borrow MUST be released via `return_borrowed(result.borrow_id, ...)`.
 *
 * @param rbln_data A pointer to rbln-device memory (typically tensor data_ptr;
 *     an interior/offset vaddr is fine). Must not be nullptr.
 * @param nbytes Number of bytes to borrow. Must be positive — callers with a
 *     legitimate zero-byte case must short-circuit before invoking.
 * @return Host pointer + non-zero borrow id; throws c10::Error via RBLN_CHECK
 *     on failure (invalid args, rebel-side error).
 */
C10_RBLN_API BorrowedHostPtr
borrow_host_ptr(const void* rbln_data, size_t nbytes);

/**
 * @brief Non-throwing variant of `borrow_host_ptr`. Returns `std::nullopt` when
 * the runtime rejects the borrow (e.g. the backing entry is in a sub-state with
 * no host-mappable user view), instead of throwing. Use this where a borrow
 * failure is an expected, recoverable condition with a copy-based fallback —
 * it scopes failure handling to exactly the borrow call (other errors still
 * surface normally) rather than swallowing a broad c10::Error catch.
 *
 * @return Host pointer + non-zero borrow id on success; `std::nullopt` if the
 *     runtime could not provide an in-place host view. Invalid args (nullptr /
 *     zero nbytes) also return `std::nullopt`.
 */
C10_RBLN_API std::optional<BorrowedHostPtr> try_borrow_host_ptr(
    const void* rbln_data,
    size_t nbytes);

/**
 * @brief Acquire a host pointer for **overwrite-only** access into the rbln
 * virtual memory backing `rbln_data`. Same lifecycle as `borrow_host_ptr`,
 * but the device→host transfer is skipped even when the entry is
 * physical-latest.
 *
 * IMPORTANT: callers MUST overwrite **the entire borrowed region** before
 * `return_borrowed(..., updated=true)`; otherwise the region surfaces stale
 * bytes to subsequent device consumers. Use `borrow_host_ptr` instead if a
 * partial overwrite is intended.
 *
 * @param rbln_data A pointer to rbln-device memory. Must not be nullptr.
 * @param nbytes Number of bytes to acquire (must be positive).
 * @return Host pointer + non-zero borrow id; throws c10::Error via RBLN_CHECK
 *     on failure.
 */
C10_RBLN_API BorrowedHostPtr
acquire_host_ptr_for_overwrite(void* rbln_data, size_t nbytes);

/**
 * @brief Non-throwing variant of `acquire_host_ptr_for_overwrite`. Returns
 * `std::nullopt` when the runtime rejects the acquire (same recoverable
 * sub-states as `try_borrow_host_ptr`) instead of throwing. Use this where the
 * caller has a copy-based fallback (e.g. a fresh `at::empty` + writeback).
 *
 * @return Host pointer + non-zero borrow id on success; `std::nullopt` if the
 *     runtime could not provide an in-place host view. Invalid args (nullptr /
 *     zero nbytes) also return `std::nullopt`.
 */
C10_RBLN_API std::optional<BorrowedHostPtr> try_acquire_host_ptr_for_overwrite(
    void* rbln_data,
    size_t nbytes);

/**
 * @brief Release a previously borrowed host pointer.
 *
 * @param borrow_id The id returned from `borrow_host_ptr` /
 *     `acquire_host_ptr_for_overwrite`. The value `0` is the "no live borrow"
 *     sentinel and is treated as a no-op so cleanup paths can release vectors
 *     of optional borrows uniformly.
 * @param updated If true, marks the host view as the latest source of truth;
 *     the next device consumer performs a lazy host→device copy. Must be true
 *     after a successful `acquire_host_ptr_for_overwrite` write sequence;
 *     otherwise the overwritten bytes are discarded.
 */
C10_RBLN_API void return_borrowed(uint64_t borrow_id, bool updated);

/**
 * @brief Returns comprehensive device memory statistics.
 *
 * Retrieves all memory metrics from the RBLN runtime in a single call and
 * returns a fully populated c10::CachingDeviceAllocator::DeviceStats.
 *
 * @param device The input device.
 * @return A populated DeviceStats snapshot for the device.
 */
C10_RBLN_API c10::CachingDeviceAllocator::DeviceStats get_device_stats(
    const c10::Device& device);

/**
 * @brief Releases all unoccupied cached memory currently held by the caching
 * allocator.
 *
 * @param device The input device.
 */
C10_RBLN_API void empty_cache(const c10::Device& device);

/**
 * @brief Returns a dictionary of accelerator device memory allocator
 * statistics.
 *
 * Scope is the caching allocator of the context THIS process holds on `device`,
 * the same scope torch.cuda.memory_stats() reports. It counts every physical
 * NPU the logical device maps to, but not direct device allocations (weights),
 * and not another process using the same NPU. For a device-wide figure, use
 * rbln-smi.
 *
 * @param device The input device.
 * @return A map containing memory statistics.
 */
C10_RBLN_API std::map<std::string, uint64_t> memory_stats(
    const c10::Device& device);

/**
 * @brief Returns memory allocator statistics broken down per chiplet.
 *
 * Same keys as memory_stats(), each prefixed with "npu.<n>.chiplet.<c>.". A
 * device runs out on its heaviest chiplet, which the aggregate memory_stats()
 * hides. npu.<n> is the n-th physical NPU of this logical device (see
 * RBLN_NPUS_PER_DEVICE), so a 1:1 mapping yields npu.0 only.
 *
 * Scope is the caching allocator of this process's context on `device`. Other
 * direct device allocations are not counted, and a second process on the same
 * NPU is invisible here -- see memory_stats().
 *
 * @param device The input device.
 * @return A map containing per-chiplet memory statistics.
 */
C10_RBLN_API std::map<std::string, uint64_t> memory_stats_per_chiplet(
    const c10::Device& device);

/**
 * @brief Resets the "accumulated" (historical) stats tracked by the current
 * accelerator memory allocator.
 *
 * @param device The input device.
 */
C10_RBLN_API void reset_accumulated_memory_stats(const c10::Device& device);

/**
 * @brief Resets the "peak" stats tracked by the current accelerator memory
 * allocator.
 *
 * Peak memory statistics represent the maximum (highest) memory usage values
 * that have been reached since the last reset.
 *
 * This function resets all peak statistics (such as peak allocated memory and
 * peak reserved memory) to their current values, effectively starting a new
 * tracking period from the current memory state. This is useful for measuring
 * memory usage during specific phases of execution or after certain operations.
 *
 * @param device The input device.
 */
C10_RBLN_API void reset_peak_memory_stats(const c10::Device& device);

/**
 * @brief Returns the free and total device DRAM of `device` in bytes, as (free,
 * total).
 *
 * The kernel driver's figure for the NPU as a whole -- every process, not this
 * process's caching allocator (see memory_stats()) -- which is what
 * torch.cuda.mem_get_info() reports on CUDA. Summed over the physical NPUs of
 * the logical device; one tensor still lives on one NPU. A reading, not a
 * reservation.
 *
 * Raises when the installed UMD/KMD does not provide the query or under
 * RBLN_DUMMY_DEVICE: there is no figure to report, and a guess here would size
 * a KV cache wrong.
 *
 * @param device The input device.
 * @return (free bytes, total bytes).
 */
C10_RBLN_API std::pair<size_t, size_t> mem_get_info(const c10::Device& device);

/**
 * @brief Returns the driver's device-wide DRAM usage of `device` broken down
 * per chiplet.
 *
 * Keys "npu.<n>.chiplet.<c>.{total,used,free,largest_free,largest_free_huge}"
 * plus "npu.<n>.{total,used,free,granularity,huge_granularity}" for each
 * physical NPU of the logical device; npu.<n> is the NPU's position as in
 * memory_stats_per_chiplet(). Same scope and failure modes as mem_get_info(). A
 * physically contiguous buffer is bounded by one chiplet's largest_free, which
 * the device total hides.
 *
 * @param device The input device.
 * @return A map from key to bytes.
 */
C10_RBLN_API std::map<std::string, uint64_t> mem_get_info_per_chiplet(
    const c10::Device& device);

/**
 * @brief Lays out the runtime's per-NPU memory replies as the
 * mem_get_info_per_chiplet() map.
 *
 * `replies[n]` becomes the "npu.<n>." entries; only the first `chiplet_cnt`
 * chiplets of each reply are emitted. Pure; this is the key/field mapping
 * mem_get_info_per_chiplet() returns.
 *
 * @param replies One RBLNDeviceMemoryInfo per physical NPU of a logical device,
 *     in mapping order.
 * @return A map from key to bytes.
 */
C10_RBLN_API std::map<std::string, uint64_t> per_chiplet_memory_map(
    const std::vector<RBLNDeviceMemoryInfo>& replies);

/**
 * @brief Enables or disables process-wide file offloading for RBLN virtual
 * memory.
 *
 * When enabled, host-side regions backing RBLN tensors may be paged out to disk
 * to reduce host memory pressure. The setting applies to all RBLN devices
 * initialized in the current process and takes effect for subsequent vmemory
 * operations; existing user views are not migrated by the toggle itself.
 *
 * @param enabled If true, enable file offloading; if false, disable it.
 */
C10_RBLN_API void set_file_offloading_enabled(bool enabled);

/**
 * @brief Removes this process's file-offloading temp files and directories.
 *
 * Runtime teardown does this too, so call it only when shutdown may be killed
 * first. Offloaded RBLN tensors must not be used afterwards.
 *
 * @return The number of temp files removed; 0 when the runtime is unavailable.
 */
C10_RBLN_API uint64_t release_offload_temp_storage();

/**
 * @brief Diagnostic: time spent inside `librbln` boundary calls (borrow / v2v /
 * h2v / ...), so a profiler can split host overhead into "rebel runtime" vs
 * "torch-side dispatch". Gated: when disabled each boundary call pays only one
 * relaxed atomic load (no clock read), preserving ON==OFF latency; an explain
 * region flips it on for its duration. ``rt_timing_get`` fills
 * ``2 * kRtTimingN`` uint64 slots as ``[ns, calls]`` per primitive (order
 * matches the internal RtIdx enum: v2v, v2v_multi, borrow, acquire, return,
 * v2h, h2v, v2h_multi, h2v_multi, v2v_strided_nd). New primitives are
 * appended so existing slot indices stay put.
 */
constexpr std::size_t kRtTimingN = 10;
C10_RBLN_API void rt_timing_enable(bool on);
C10_RBLN_API void rt_timing_reset();
C10_RBLN_API void rt_timing_get(uint64_t* out);

// torch.rbln.explain() runtime-counter reads — thin pass-throughs to
// `librbln`'s public C-API (see rebel/runtime/api/rbln_runtime_api.h).
// Process-global, lazy. These are LINKED (not dlsym'd): a `librbln` lacking
// them fails extension load. Build-time headers and library are resolved from
// the same source -- the `rebel-compiler` wheel or a REBEL_HOME tree -- so the
// linked ABI matches. The per-reason axes are positional; their meaning is
// interpreted Python-side, so no internal classification name crosses this
// boundary.
C10_RBLN_API uint32_t rt_prof_hidden_num();
C10_RBLN_API void rt_prof_hidden_get(
    uint64_t* counts,
    uint64_t* bytes,
    uint32_t n);
C10_RBLN_API uint32_t rt_prof_reject_num();
C10_RBLN_API void rt_prof_reject_get(
    uint64_t* counts,
    uint64_t* bytes,
    uint32_t n);
C10_RBLN_API void rt_prof_host_sync_d2h(uint64_t* count, uint64_t* bytes);
C10_RBLN_API void rt_prof_host_sync_h2d(uint64_t* count, uint64_t* bytes);
C10_RBLN_API void rt_prof_memory(uint64_t* current, uint64_t* peak);
C10_RBLN_API void rt_prof_reset();

} // namespace c10::rbln
