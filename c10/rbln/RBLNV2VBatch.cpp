#include <c10/core/Device.h>
#include <c10/rbln/RBLNFunctions.h>
#include <c10/rbln/RBLNLogging.h>
#include <c10/rbln/RBLNProfiler.h>
#include <c10/rbln/RBLNV2VBatch.h>
#include <c10/rbln/detail/RBLNCopyBatchImpl.h>
#include <c10/util/ScopeExit.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace c10::rbln {

namespace {
// Both ends of a v2v copy are device memory, so both must agree on the device.
constexpr auto kAnchor = detail::DeviceAnchor::kBothEnds;
constexpr const char* kWho = "V2VBatch";

// DMA alignment of the runtime's strided descriptors; see
// v2v_descriptors_aligned.
constexpr int64_t kStridedAlign = 128;

// The N-d description of a same-device strided range, or nullopt for one the
// flat path must validate, expand or route per entry (empty, non-positive size,
// negative stride, cross-device).
std::optional<::rbln::V2VStridedNdCopy> strided_nd_op(
    const void* dst,
    const void* src,
    size_t inner_block_bytes,
    c10::IntArrayRef outer_sizes,
    c10::IntArrayRef src_byte_strides,
    c10::IntArrayRef dst_byte_strides) {
  if (outer_sizes.empty() || dst == nullptr || src == nullptr ||
      inner_block_bytes == 0 || outer_sizes.size() != src_byte_strides.size() ||
      outer_sizes.size() != dst_byte_strides.size()) {
    return std::nullopt;
  }
  ::rbln::V2VStridedNdCopy op{
      .src_vaddr = reinterpret_cast<uint64_t>(src),
      .dst_vaddr = reinterpret_cast<uint64_t>(dst),
      .chunk_size = static_cast<uint64_t>(inner_block_bytes)};
  for (size_t d = 0; d < outer_sizes.size(); ++d) {
    if (outer_sizes[d] <= 0 || src_byte_strides[d] < 0 ||
        dst_byte_strides[d] < 0) {
      return std::nullopt;
    }
    op.sizes.push_back(static_cast<uint64_t>(outer_sizes[d]));
    op.src_strides.push_back(static_cast<uint64_t>(src_byte_strides[d]));
    op.dst_strides.push_back(static_cast<uint64_t>(dst_byte_strides[d]));
  }
  if (get_torch_device_id(src) != get_torch_device_id(dst)) {
    return std::nullopt;
  }
  return op;
}

template <typename Sizes>
size_t chunk_count(const Sizes& sizes) {
  int64_t n = 1;
  for (const auto s : sizes) {
    n *= static_cast<int64_t>(s);
  }
  return static_cast<size_t>(std::max<int64_t>(n, 0));
}

// Descriptors the runtime plans for `op` when it walks a dim, nullopt when it
// would copy chunk by chunk. A walk always needs fewer descriptors than chunks.
std::optional<size_t> walked_descriptors(const ::rbln::V2VStridedNdCopy& op) {
  const size_t chunks = chunk_count(op.sizes);
  if (chunks < 2) {
    return std::nullopt;
  }
  const size_t count = v2v_strided_nd_descriptor_count(op);
  if (count >= chunks) {
    return std::nullopt;
  }
  return count;
}

// Per-chunk memcpy_v2v of one N-d range, for the per-entry paths of submit().
void copy_per_chunk(const ::rbln::V2VStridedNdCopy& op) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  auto* dst = reinterpret_cast<uint8_t*>(op.dst_vaddr);
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  const auto* src = reinterpret_cast<const uint8_t*>(op.src_vaddr);
  const std::vector<int64_t> sizes(op.sizes.begin(), op.sizes.end());
  std::vector<int64_t> idx(sizes.size(), 0);
  const size_t chunks = chunk_count(sizes);
  for (size_t i = 0; i < chunks; ++i) {
    uint64_t src_off = 0;
    uint64_t dst_off = 0;
    for (size_t d = 0; d < idx.size(); ++d) {
      src_off += static_cast<uint64_t>(idx[d]) * op.src_strides[d];
      dst_off += static_cast<uint64_t>(idx[d]) * op.dst_strides[d];
    }
    memcpy_v2v(
        dst + dst_off, src + src_off, static_cast<size_t>(op.chunk_size));
    detail::advance_index(idx, sizes);
  }
}
} // namespace

size_t v2v_descriptor_count(
    const void* dst,
    const void* src,
    size_t inner_block_bytes,
    c10::IntArrayRef outer_sizes,
    c10::IntArrayRef src_byte_strides,
    c10::IntArrayRef dst_byte_strides) {
  const auto op = strided_nd_op(
      dst,
      src,
      inner_block_bytes,
      outer_sizes,
      src_byte_strides,
      dst_byte_strides);
  if (op) {
    if (const auto walked = walked_descriptors(*op)) {
      return *walked;
    }
  }
  return chunk_count(outer_sizes);
}

bool v2v_descriptors_aligned(
    size_t inner_block_bytes,
    c10::IntArrayRef outer_sizes,
    c10::IntArrayRef src_byte_strides,
    c10::IntArrayRef dst_byte_strides,
    std::optional<V2VAllocOffsets> alloc_offsets) {
  const auto aligned = [](int64_t v) { return v % kStridedAlign == 0; };
  if (outer_sizes.size() != src_byte_strides.size() ||
      outer_sizes.size() != dst_byte_strides.size() ||
      !aligned(static_cast<int64_t>(inner_block_bytes)) || !alloc_offsets ||
      !aligned(alloc_offsets->dst) || !aligned(alloc_offsets->src)) {
    return false;
  }
  for (size_t d = 0; d < outer_sizes.size(); ++d) {
    // A size-1 dim is never walked, so its stride is free (any value is legal).
    if (outer_sizes[d] > 1 &&
        (!aligned(src_byte_strides[d]) || !aligned(dst_byte_strides[d]))) {
      return false;
    }
  }
  return true;
}

struct V2VBatch::Impl {
  detail::BatchState<V2VCopyOp> st;
  std::vector<::rbln::V2VStridedNdCopy> strided;
  size_t strided_rows = 0;

  void reset() noexcept {
    st.reset();
    strided.clear();
    strided_rows = 0;
  }
};

V2VBatch::V2VBatch() : impl_(std::make_unique<Impl>()) {}

V2VBatch::~V2VBatch() {
  if (impl_) {
    detail::warn_if_unsubmitted(impl_->st, kWho);
    if (impl_->st.pending.empty() && !impl_->strided.empty() &&
        std::uncaught_exceptions() == 0) {
      RBLN_LOG_WARN(
          "{} destroyed with {} pending strided entries — missing submit()",
          kWho,
          impl_->strided.size());
    }
  }
}

void V2VBatch::enqueue(void* dst, const void* src, size_t nbytes) {
  detail::enqueue_one<V2VCopyOp, kAnchor>(impl_->st, kWho, dst, src, nbytes);
}

void V2VBatch::enqueue_strided(
    void* dst,
    const void* src,
    size_t inner_block_bytes,
    c10::IntArrayRef outer_sizes,
    c10::IntArrayRef src_byte_strides,
    c10::IntArrayRef dst_byte_strides) {
  auto op = strided_nd_op(
      dst,
      src,
      inner_block_bytes,
      outer_sizes,
      src_byte_strides,
      dst_byte_strides);
  if (!op || !walked_descriptors(*op)) {
    detail::enqueue_strided_impl<V2VCopyOp, kAnchor>(
        impl_->st,
        kWho,
        dst,
        src,
        inner_block_bytes,
        outer_sizes,
        src_byte_strides,
        dst_byte_strides);
    return;
  }
  detail::update_homogeneity<kAnchor>(
      impl_->st.homogeneous, impl_->st.anchor, src, dst);
  impl_->strided_rows += chunk_count(outer_sizes);
  impl_->strided.push_back(std::move(*op));
}

void V2VBatch::submit() {
  if (!impl_ || (impl_->st.pending.empty() && impl_->strided.empty())) {
    return;
  }
  // RAII guard: reset batch state on any exit so the destructor's
  // "missing submit()" warning fires only when submit() was genuinely skipped.
  const auto guard = c10::make_scope_exit([this] { impl_->reset(); });

  const auto& all = impl_->st.pending;
  const auto& strided = impl_->strided;

  if (!impl_->st.homogeneous) {
    // Heterogeneous — per-entry memcpy_v2v handles host-bounce internally and
    // tolerates any ordering between entries.
    RBLN_LOG_DEBUG(
        "V2VBatch::submit draining {} entries (per-entry, cross-device)",
        pending_count());
    for (const auto& e : all) {
      memcpy_v2v(e.dst, e.src, e.nbytes);
    }
    for (const auto& s : strided) {
      copy_per_chunk(s);
    }
    return;
  }

  // Strided ranges go out first in one call; the runtime splits at its own
  // descriptor limits. Per-entry on rejection, for the same reason as the flat
  // calls below.
  if (!strided.empty()) {
    RBLN_LOG_DEBUG(
        "V2VBatch::submit draining {} strided ranges (batched)",
        strided.size());
    try {
      memcpy_v2v_strided_nd(strided);
    } catch (const c10::Error& e) {
      c10::rbln::prof::record_bounce(
          c10::rbln::prof::BounceSite::kV2VBatchToPerEntry, 0);
      RBLN_LOG_WARN(
          "V2VBatch::submit strided path rejected ({} ranges) — falling back to per-entry: {}",
          strided.size(),
          e.what_without_backtrace());
      for (const auto& s : strided) {
        copy_per_chunk(s);
      }
    }
  }
  if (all.empty()) {
    return;
  }

  // Submit `all[begin, end)` as one bulk call, per-entry on rejection.
  //
  // The runtime's ``CopyVirtualToVirtualMulti`` enforces stricter no-overlap
  // invariants between concurrent sub-copies than the per-entry path needs
  // (writes can be observed out-of-order across the batch), and some strided
  // patterns we emit from ``strided_v2v_copy`` — e.g. multi-slab ``cat`` into a
  // non-contig output where each slab fans out to thousands of narrow
  // sub-copies — hit that check even though no two sub-copies actually alias
  // each other. Catch the rejection and fall back to the per-entry path, which
  // has no such inter-copy ordering constraint. Replay is sound under an API
  // documenting no rollback because a copy is idempotent: a plain write, never
  // a read-modify-write, so a re-applied entry writes the same bytes. Retrying
  // one call's range rather than the whole batch keeps a rejection local to the
  // group that caused it.
  const auto submit_one_call = [&all](size_t begin, size_t end) {
    try {
      if (begin == 0 && end == all.size()) {
        memcpy_v2v_multi(
            all); // whole batch fits one call — submit it as is, no copy
      } else {
        memcpy_v2v_multi(std::vector<V2VCopyOp>(
            all.begin() + static_cast<std::ptrdiff_t>(begin),
            all.begin() + static_cast<std::ptrdiff_t>(end)));
      }
      return;
    } catch (const c10::Error& e) {
      // PROFILER (cold branch): batched v2v rejected by the runtime's
      // no-overlap check; the per-entry loop below has no inter-copy
      // constraint.
      c10::rbln::prof::record_bounce(
          c10::rbln::prof::BounceSite::kV2VBatchToPerEntry, 0);
      RBLN_LOG_WARN(
          "V2VBatch::submit batched path rejected ({} entries) — falling back to per-entry: {}",
          end - begin,
          e.what_without_backtrace());
    }
    for (size_t i = begin; i < end; ++i) {
      memcpy_v2v(all[i].dst, all[i].src, all[i].nbytes);
    }
  };

  // Work one bulk call may carry: the runtime's former per-call cap
  // (::rbln::kMaxV2VMultiCopies). The runtime no longer host-syncs past it, but
  // splitting keeps a rejection's per-entry replay local to its own call;
  // entries of one batch are disjoint by contract, so the split result is the
  // same.
  constexpr size_t kMaxBulkEntries = ::rbln::kMaxV2VMultiCopies;
  if (all.size() <= kMaxBulkEntries) {
    RBLN_LOG_DEBUG(
        "V2VBatch::submit draining {} entries (batched)", all.size());
    submit_one_call(0, all.size());
    return;
  }
  RBLN_LOG_DEBUG(
      "V2VBatch::submit splitting {} entries to stay under the cap ({} entries)",
      all.size(),
      kMaxBulkEntries);
  for (size_t begin = 0; begin < all.size(); begin += kMaxBulkEntries) {
    submit_one_call(begin, std::min(begin + kMaxBulkEntries, all.size()));
  }
}

size_t V2VBatch::pending_count() const {
  return impl_ ? impl_->st.pending.size() + impl_->strided_rows : 0;
}

} // namespace c10::rbln
