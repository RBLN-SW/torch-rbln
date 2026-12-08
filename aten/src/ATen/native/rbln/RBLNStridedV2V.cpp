#include <ATen/native/rbln/RBLNStridedV2V.h>

#include <ATen/EmptyTensor.h>
#include <ATen/native/rbln/RBLNStrideUtils.h>
#include <ATen/native/rbln/RBLNTensorUtils.h>
#include <c10/rbln/RBLNFallbackConfig.h>
#include <c10/rbln/RBLNFunctions.h>
#include <c10/rbln/RBLNLogging.h>
#include <c10/util/Exception.h>
#include <rebel/runtime/api/rbln_runtime_api.h>

#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace at::native::rbln {

namespace {

struct StridedV2VDesc {
  size_t inner_block_bytes;
  std::vector<int64_t> outer_sizes;
  std::vector<int64_t> src_byte_strides;
  std::vector<int64_t> dst_byte_strides;
};

StridedV2VDesc describe_strided_v2v(
    const at::Tensor& dst,
    const at::Tensor& src) {
  const auto rank = dst.dim();
  const auto elm = static_cast<size_t>(dst.element_size());
  const auto sizes = dst.sizes();
  const auto src_strides = src.strides();
  const auto dst_strides = dst.strides();

  const int64_t inner_start =
      common_inner_start(sizes, src_strides, dst_strides);

  // Inner block size = product of dims [inner_start, rank). May be 1 if no
  // joint contig suffix exists (e.g. both sides non-contig at the innermost
  // non-size-1 dim) — that is correct, just slow.
  int64_t inner_block_elems = 1;
  for (int64_t i = inner_start; i < rank; ++i) {
    inner_block_elems *= sizes[i];
  }
  const size_t inner_block_bytes = static_cast<size_t>(inner_block_elems) * elm;

  // Outer description (dims [0, inner_start)). Byte-strides; stride 0
  // (broadcast) is preserved verbatim so the same source memory replicates
  // across writes.
  std::vector<int64_t> outer_sizes_vec(
      sizes.begin(), sizes.begin() + inner_start);
  std::vector<int64_t> src_byte_strides(inner_start);
  std::vector<int64_t> dst_byte_strides(inner_start);
  const int64_t elm_signed = static_cast<int64_t>(elm);
  int64_t outer_count = 1;
  for (int64_t i = 0; i < inner_start; ++i) {
    src_byte_strides[i] = src_strides[i] * elm_signed;
    dst_byte_strides[i] = dst_strides[i] * elm_signed;
    outer_count *= sizes[i];
  }

  RBLN_LOG_DEBUG(
      "strided_v2v_copy: sizes={} src_strides={} dst_strides={} inner_start={} inner_block_bytes={} outer_count={}",
      c10::str(sizes),
      c10::str(src_strides),
      c10::str(dst_strides),
      inner_start,
      inner_block_bytes,
      outer_count);

  return {
      .inner_block_bytes = inner_block_bytes,
      .outer_sizes = std::move(outer_sizes_vec),
      .src_byte_strides = std::move(src_byte_strides),
      .dst_byte_strides = std::move(dst_byte_strides)};
}

// The allocator gives each storage its own runtime allocation.
c10::rbln::V2VAllocOffsets alloc_offsets(
    const at::Tensor& dst,
    const at::Tensor& src) {
  const auto offset = [](const at::Tensor& t) {
    return static_cast<int64_t>(
        static_cast<const char*>(t.data_ptr()) -
        static_cast<const char*>(t.storage().data()));
  };
  return {.dst = offset(dst), .src = offset(src)};
}

} // namespace

void strided_v2v_copy(
    const at::Tensor& dst,
    const at::Tensor& src,
    c10::rbln::V2VBatch& batch) {
  RBLN_SCOPE_GUARD();

  RBLN_CHECK(
      dst.device().is_privateuseone() && src.device().is_privateuseone(),
      "strided_v2v_copy: both tensors must be on an RBLN (PrivateUse1) device, got dst={} src={}",
      c10::str(dst.device()),
      c10::str(src.device()));
  RBLN_CHECK(
      dst.device() == src.device(),
      "strided_v2v_copy: dst and src must be on the same RBLN device, got dst={} src={}",
      c10::str(dst.device()),
      c10::str(src.device()));
  RBLN_CHECK(
      dst.scalar_type() == src.scalar_type(),
      "strided_v2v_copy: dtype mismatch (dst={} src={})",
      c10::str(dst.scalar_type()),
      c10::str(src.scalar_type()));
  RBLN_CHECK(
      dst.sizes() == src.sizes(),
      "strided_v2v_copy: shape mismatch (dst={} src={})",
      c10::str(dst.sizes()),
      c10::str(src.sizes()));
  RBLN_CHECK(
      dst.numel() > 0,
      "strided_v2v_copy: numel must be > 0 (caller should short-circuit)");

  // Self-copy on the same view is a no-op (and would issue an aliased v2v).
  // Sizes already validated above, so is_same_view fully characterizes
  // identity.
  if (is_same_view(dst, src)) {
    RBLN_LOG_DEBUG("strided_v2v_copy: identity copy, no-op");
    return;
  }

  const auto rank = dst.dim();
  const auto elm = static_cast<size_t>(dst.element_size());

  // Fast path: both fully contiguous → single v2v.
  if (dst.is_contiguous() && src.is_contiguous()) {
    batch.enqueue(
        dst.data_ptr(), src.data_ptr(), static_cast<size_t>(dst.numel()) * elm);
    return;
  }

  // 0-D fast path. is_contiguous() above already covers this for both sides,
  // but defending here in case future contig semantics change.
  if (rank == 0) {
    batch.enqueue(dst.data_ptr(), src.data_ptr(), elm);
    return;
  }

  const auto desc = describe_strided_v2v(dst, src);
  batch.enqueue_strided(
      dst.data_ptr(),
      src.data_ptr(),
      desc.inner_block_bytes,
      c10::IntArrayRef(desc.outer_sizes),
      c10::IntArrayRef(desc.src_byte_strides),
      c10::IntArrayRef(desc.dst_byte_strides),
      alloc_offsets(dst, src));
}

namespace {

// Measured: the device path costs a fixed launch plus a term per unaligned
// descriptor; the host bounce costs a fixed launch plus a term per byte moved.
// The byte cap sits well below the per-descriptor break-even, for margin.
constexpr size_t kMaxUnalignedDeviceDescriptors = 8;
constexpr size_t kMaxBounceBytesPerDescriptor = size_t{128} * 1024;

size_t span_bytes(const at::Tensor& t) {
  return at::detail::computeStorageNbytes(
      t.sizes(), t.strides(), t.element_size());
}

} // namespace

bool strided_v2v_stays_on_device(const at::Tensor& dst, const at::Tensor& src) {
  if (is_same_view(dst, src)) {
    return true;
  }
  const auto desc = describe_strided_v2v(dst, src);
  const auto offsets = alloc_offsets(dst, src);
  const size_t count = c10::rbln::v2v_descriptor_count(
      dst.data_ptr(),
      src.data_ptr(),
      desc.inner_block_bytes,
      c10::IntArrayRef(desc.outer_sizes),
      c10::IntArrayRef(desc.src_byte_strides),
      c10::IntArrayRef(desc.dst_byte_strides),
      offsets);
  // V2VBatch::submit would split past this cap, but where that stops beating
  // the bounce is unmeasured.
  if (count > ::rbln::kMaxV2VMultiCopies) {
    return false;
  }
  if (count <= kMaxUnalignedDeviceDescriptors ||
      !c10::rbln::memcpy_v2v_strided_supported(dst.device().index()) ||
      c10::rbln::v2v_descriptors_aligned(
          desc.inner_block_bytes,
          c10::IntArrayRef(desc.outer_sizes),
          c10::IntArrayRef(desc.src_byte_strides),
          c10::IntArrayRef(desc.dst_byte_strides),
          offsets)) {
    return true;
  }
  const size_t dst_bytes = dst.is_contiguous()
      ? static_cast<size_t>(dst.numel()) * dst.element_size()
      : 2 * span_bytes(dst);
  return span_bytes(src) + dst_bytes > count * kMaxBounceBytesPerDescriptor;
}

void strided_v2v_copy(
    const at::Tensor& dst,
    const at::Tensor& src,
    const char* op_name) {
  c10::rbln::V2VBatch batch;
  strided_v2v_copy(dst, src, batch);
  submit_or_fallback(batch, op_name, [&] { dst.copy_(src.cpu()); });
}

void submit_or_fallback(
    c10::rbln::V2VBatch& batch,
    const char* op_name,
    const std::function<void()>& cpu_fallback) {
  try {
    batch.submit();
  } catch (const c10::Error& e) {
    const std::string_view error_message = e.what();
    // TODO: Replace substring match with a typed exception when the wrapper API
    // allows. Route both v2v backend rejections to the CPU fallback: the
    // batched path throws "rbln_memcpy_v2v_multi failed", and when it drains
    // per-entry the same-device path throws "rbln_memcpy_v2v failed". (The
    // runtime rejects v2v into interior offsets of large untyped pool
    // allocations — e.g. vLLM's KV cache; the host-bounce CPU fallback writes
    // those correctly.)
    if (error_message.find("rbln_memcpy_v2v_multi failed") ==
            std::string_view::npos &&
        error_message.find("rbln_memcpy_v2v failed") ==
            std::string_view::npos) {
      throw; // validation error — propagate
    }
    if (c10::rbln::is_fallback_disabled("strided_copy_error")) {
      throw;
    }
    RBLN_LOG_WARN(
        "{}: batched strided copy failed — falling back to CPU op. "
        "Underlying error: {}",
        op_name,
        error_message);
    const c10::rbln::CpuFallbackScope fallback(
        op_name,
        c10::rbln::CpuFallbackPath::kStridedCopy,
        c10::rbln::CpuFallbackReason::kStridedCopyError);
    cpu_fallback();
  }
}

} // namespace at::native::rbln
