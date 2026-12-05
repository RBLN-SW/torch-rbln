#pragma once

#include <ATen/core/Tensor.h>
#include <c10/rbln/RBLNMacros.h>

#include <cstdint>
#include <vector>

namespace at::native::rbln {

// View layout tag of an RBLN tensor; 0 when untagged. A tagged view's device
// bytes are read through that layout instead of the storage's bound one.
C10_RBLN_API uint64_t view_layout_of(const at::Tensor& t);
C10_RBLN_API void set_view_layout(const at::Tensor& t, uint64_t layout);

// Copies the tag of `self` onto `out`, a view of it. Returns `out`.
C10_RBLN_API at::Tensor inherit_view_layout(at::Tensor out, const at::Tensor& self);

// Copies dst <- src with each RBLN side read through its layout (0 = bound
// layout). Same dtype and shape only; a CPU side carries no layout.
C10_RBLN_API void layout_copy(
    const at::Tensor& dst,
    const at::Tensor& src,
    uint64_t dst_layout,
    uint64_t src_layout);

// Batched rbln->rbln layout_copy: one runtime call for every pair.
C10_RBLN_API void layout_foreach_copy(
    at::TensorList dsts,
    at::TensorList srcs,
    const std::vector<uint64_t>& dst_layouts,
    const std::vector<uint64_t>& src_layouts);

} // namespace at::native::rbln
