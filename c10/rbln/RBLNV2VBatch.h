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
 * allocations, for v2v_descriptors_aligned. The runtime hands out vaddrs with a
 * bump allocator, so the pointers themselves say nothing about alignment.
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
 * rbln_memcpy_v2v_strided_nd (ranges the runtime walks as strided descriptors)
 * and rbln_memcpy_v2v_multi (flat entries, in calls of at most
 * ::rbln::kMaxV2VMultiCopies, the most one call dispatches on the device) when
 * every entry shares one device, or falls back to per-entry memcpy_v2v (which
 * host-bounces cross-device entries). The path is decided from bookkeeping kept
 * at enqueue time, so submit() is O(N) with no extra lookups.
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
   * Where the runtime walks the range as strided descriptors (see
   * v2v_descriptor_count), the range goes to it whole. Otherwise this expands
   * into `prod(outer_sizes)` flat entries: an unwalked range past 1024 chunks
   * would copy on the host inside the runtime.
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
      c10::IntArrayRef dst_byte_strides);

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
 * description: the runtime's strided descriptor count where it walks a dim
 * (v2v_strided_nd_descriptor_count), else one per outer index.
 */
C10_RBLN_API size_t v2v_descriptor_count(
    void* dst,
    const void* src,
    size_t inner_block_bytes,
    c10::IntArrayRef outer_sizes,
    c10::IntArrayRef src_byte_strides,
    c10::IntArrayRef dst_byte_strides);

/**
 * @brief Whether the chunk, every walked stride and both allocation offsets
 * are 128 B aligned, the DMA alignment the runtime's strided descriptors need.
 * copy_ keeps its unaligned-run bounce cap to copies that fail this.
 */
C10_RBLN_API bool v2v_descriptors_aligned(
    size_t inner_block_bytes,
    c10::IntArrayRef outer_sizes,
    c10::IntArrayRef src_byte_strides,
    c10::IntArrayRef dst_byte_strides,
    std::optional<V2VAllocOffsets> alloc_offsets = std::nullopt);

} // namespace c10::rbln
