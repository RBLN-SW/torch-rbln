#pragma once

#include <c10/rbln/RBLNMacros.h>
#include <c10/util/ArrayRef.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace c10::rbln {

/**
 * @brief Byte offsets of dst and src from the start of their device
 * allocations. The runtime checks strided descriptor alignment against these;
 * it hands out vaddrs with a bump allocator, so the pointers themselves say
 * nothing about alignment.
 */
struct V2VAllocOffsets {
  int64_t dst;
  int64_t src;
};

/**
 * @brief Buffered batch of pending device-to-device (v2v) copies.
 *
 * Isolates callers from the rebel runtime's v2v API. enqueue() /
 * enqueue_strided() record copy requests; submit() flushes them through
 * rbln_memcpy_v2v_multi (flat entries) and rbln_memcpy_v2v_strided_multi
 * (strided descriptors) when every entry shares one device — in calls of at
 * most ::rbln::kMaxV2VMultiCopies entries, the most one call dispatches on the
 * device — or falls back to per-entry memcpy_v2v (which host-bounces
 * cross-device entries). The path is decided from bookkeeping kept at enqueue
 * time, so submit() is O(N) with no extra lookups.
 *
 * Lifetime: callers must invoke submit() on success. The destructor never
 * issues backend calls (a rejection during unwind would terminate the process);
 * it just warns when pending entries remain on a normal path.
 *
 * Threading: not thread-safe — one batch per thread.
 */
class C10_RBLN_API V2VBatch {
 public:
  V2VBatch();
  ~V2VBatch();

  V2VBatch(const V2VBatch&) = delete;
  V2VBatch& operator=(const V2VBatch&) = delete;
  V2VBatch(V2VBatch&&) = delete;
  V2VBatch& operator=(V2VBatch&&) = delete;

  /**
   * @brief Enqueue one contiguous slab copy.
   *
   * @param dst Destination device pointer (rbln virtual address).
   * @param src Source device pointer (rbln virtual address).
   * @param nbytes Slab size in bytes. Must be > 0; an nbytes==0 call is a
   *     no-op.
   */
  void enqueue(void* dst, const void* src, size_t nbytes);

  /**
   * @brief Enqueue a strided range — `prod(outer_sizes)` copies of
   * `inner_block_bytes` each, walking outer_sizes in row-major order.
   *
   * For outer iteration index `idx[]` the k-th call has:
   *   dst_off = sum_d idx[d] * dst_byte_strides[d]
   *   src_off = sum_d idx[d] * src_byte_strides[d]
   *
   * outer_sizes / src_byte_strides / dst_byte_strides must have identical
   * length. When that length is zero this degenerates to a single
   * enqueue(dst, src, inner_block_bytes).
   *
   * Where the runtime can run the copy as strided descriptors (see
   * v2v_descriptor_count), the outer dim that needs the fewest descriptors
   * (innermost on a tie) is forwarded as descriptors of up to 4096 chunks and
   * only the other dims are walked here. Otherwise, or without
   * `alloc_offsets`, this expands into `prod(outer_sizes)` flat entries.
   *
   * The IntArrayRefs are read during this call only; the caller does not need
   * to keep them alive past return.
   */
  void enqueue_strided(
      void* dst,
      const void* src,
      size_t inner_block_bytes,
      c10::IntArrayRef outer_sizes,
      c10::IntArrayRef src_byte_strides,
      c10::IntArrayRef dst_byte_strides,
      std::optional<V2VAllocOffsets> alloc_offsets = std::nullopt);

  /**
   * @brief Flush queued operations to the backend. Idempotent.
   */
  void submit();

  /**
   * @brief Number of pending (un-submitted) copies, counting each strided
   *        chunk as one entry. For tests / debug.
   */
  size_t pending_count() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/**
 * @brief Device copy descriptors V2VBatch::enqueue_strided issues for this
 * description: strided descriptors where the runtime can run it as such (REBEL,
 * 128 B aligned chunk, strides and allocation offsets, one side contiguous
 * along the walked dim), else one per outer index.
 */
C10_RBLN_API size_t v2v_descriptor_count(
    const void* dst,
    const void* src,
    size_t inner_block_bytes,
    c10::IntArrayRef outer_sizes,
    c10::IntArrayRef src_byte_strides,
    c10::IntArrayRef dst_byte_strides,
    std::optional<V2VAllocOffsets> alloc_offsets = std::nullopt);

/**
 * @brief Whether every device copy descriptor V2VBatch::enqueue_strided issues
 * for this description is 128 B aligned (chunk, strides, allocation offsets).
 */
C10_RBLN_API bool v2v_descriptors_aligned(
    size_t inner_block_bytes,
    c10::IntArrayRef outer_sizes,
    c10::IntArrayRef src_byte_strides,
    c10::IntArrayRef dst_byte_strides,
    std::optional<V2VAllocOffsets> alloc_offsets = std::nullopt);

} // namespace c10::rbln
