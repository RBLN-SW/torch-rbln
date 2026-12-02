#include <ATen/native/rbln/RBLNViewLayout.h>

#include <ATen/native/rbln/RBLNStrideUtils.h>
#include <ATen/native/rbln/RBLNStridedV2V.h>
#include <ATen/ops/empty.h>
#include <c10/rbln/RBLNHostBatch.h>
#include <c10/rbln/RBLNLogging.h>
#include <c10/rbln/RBLNV2VBatch.h>

namespace at::native::rbln {

namespace {

struct ViewLayoutMeta final : c10::BackendMeta {
  explicit ViewLayoutMeta(uint64_t layout) : layout(layout) {}
  uint64_t layout;
};

// Runs of `a` paired with runs of a same-shape contiguous `b`, as enqueue_strided
// wants them: (inner block bytes, outer sizes, a byte strides, b byte strides).
struct Runs {
  size_t inner_bytes;
  std::vector<int64_t> outer_sizes;
  std::vector<int64_t> a_strides;
  std::vector<int64_t> b_strides;
};

Runs runs_against_contiguous(const at::Tensor& a, const at::Tensor& b) {
  const auto sizes = a.sizes();
  const int64_t inner = common_inner_start(sizes, a.strides(), b.strides());
  int64_t inner_elems = 1;
  for (int64_t i = inner; i < a.dim(); ++i) {
    inner_elems *= sizes[i];
  }
  const int64_t elm = a.element_size();
  Runs r{static_cast<size_t>(inner_elems * elm), {}, {}, {}};
  for (int64_t i = 0; i < inner; ++i) {
    r.outer_sizes.push_back(sizes[i]);
    r.a_strides.push_back(a.stride(i) * elm);
    r.b_strides.push_back(b.stride(i) * elm);
  }
  return r;
}

void check_pair(const at::Tensor& dst, const at::Tensor& src) {
  RBLN_CHECK(
      dst.scalar_type() == src.scalar_type() && dst.sizes() == src.sizes(),
      "view-layout copy needs the same dtype and shape (dst={} {}, src={} {})",
      c10::str(dst.scalar_type()),
      c10::str(dst.sizes()),
      c10::str(src.scalar_type()),
      c10::str(src.sizes()));
}

} // namespace

uint64_t view_layout_of(const at::Tensor& t) {
  if (!t.defined() || !t.device().is_privateuseone()) {
    return 0;
  }
  auto* meta = t.unsafeGetTensorImpl()->get_backend_meta();
  if (meta == nullptr) {
    return 0;
  }
  auto* layout = dynamic_cast<ViewLayoutMeta*>(meta);
  return layout == nullptr ? 0 : layout->layout;
}

void set_view_layout(const at::Tensor& t, uint64_t layout) {
  t.unsafeGetTensorImpl()->set_backend_meta(
      c10::make_intrusive<ViewLayoutMeta>(layout));
}

at::Tensor inherit_view_layout(at::Tensor out, const at::Tensor& self) {
  if (self.unsafeGetTensorImpl()->get_backend_meta() != nullptr) {
    out.unsafeGetTensorImpl()->set_backend_meta(
        self.unsafeGetTensorImpl()->get_backend_meta_intrusive_ptr());
  }
  return out;
}

void layout_copy(
    const at::Tensor& dst,
    const at::Tensor& src,
    uint64_t dst_layout,
    uint64_t src_layout) {
  check_pair(dst, src);
  if (dst.numel() == 0) {
    return;
  }
  const bool dst_dev = dst.device().is_privateuseone();
  const bool src_dev = src.device().is_privateuseone();
  if (dst_dev && src_dev) {
    c10::rbln::V2VBatch batch;
    batch.set_layouts(src_layout, dst_layout);
    strided_v2v_copy(dst, src, batch);
    batch.submit();
    return;
  }
  if (src_dev) {
    auto host = at::empty(src.sizes(), src.options().device(at::kCPU));
    const auto r = runs_against_contiguous(src, host);
    c10::rbln::V2HBatch batch;
    batch.set_layouts(src_layout, 0);
    batch.enqueue_strided(
        host.data_ptr(),
        src.data_ptr(),
        r.inner_bytes,
        r.outer_sizes,
        r.a_strides,
        r.b_strides);
    batch.submit();
    dst.copy_(host);
    return;
  }
  RBLN_CHECK(dst_dev, "view-layout copy needs an RBLN side");
  const auto host = src.contiguous();
  const auto r = runs_against_contiguous(dst, host);
  c10::rbln::H2VBatch batch;
  batch.set_layouts(0, dst_layout);
  batch.enqueue_strided(
      dst.data_ptr(),
      host.data_ptr(),
      r.inner_bytes,
      r.outer_sizes,
      r.b_strides,
      r.a_strides);
  batch.submit();
}

void layout_foreach_copy(
    at::TensorList dsts,
    at::TensorList srcs,
    const std::vector<uint64_t>& dst_layouts,
    const std::vector<uint64_t>& src_layouts) {
  RBLN_CHECK(
      dsts.size() == srcs.size() && dsts.size() == dst_layouts.size() &&
          dsts.size() == src_layouts.size(),
      "layout_foreach_copy: list lengths differ");
  c10::rbln::V2VBatch batch;
  for (size_t i = 0; i < dsts.size(); ++i) {
    const auto& dst = dsts[i];
    const auto& src = srcs[i];
    check_pair(dst, src);
    RBLN_CHECK(
        dst.device().is_privateuseone() && src.device() == dst.device(),
        "layout_foreach_copy: pairs must be on one RBLN device");
    if (dst.numel() == 0) {
      continue;
    }
    batch.set_layouts(src_layouts[i], dst_layouts[i]);
    strided_v2v_copy(dst, src, batch);
  }
  batch.submit();
}

} // namespace at::native::rbln
