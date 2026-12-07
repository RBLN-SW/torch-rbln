#pragma once

#include <c10/rbln/RBLNMacros.h>
#include <c10/rbln/RBLNProfiler.h>

#include <cstdint>
#include <string>
#include <string_view>

namespace c10::rbln {

/**
 * @brief Checks if a specific fallback category is disabled.
 *
 * Parses the `TORCH_RBLN_DISABLE_FALLBACK` environment variable
 * (comma-separated) and returns true if the given category or 'all' is present.
 *
 * Valid categories: all, compile_error, non_blocking_copy, strided_copy_error,
 *                   unsupported_op
 *
 * @param category The fallback category to check.
 * @return true if the category is disabled, false otherwise.
 */
C10_RBLN_API bool is_fallback_disabled(const std::string& category);

/**
 * @brief Records a non_blocking copy that is about to run synchronously.
 *
 * Raises instead when `non_blocking_copy` is disabled.
 */
C10_RBLN_API void demote_non_blocking_copy(
    prof::BounceSite site,
    std::string_view reason,
    uint64_t nbytes);

} // namespace c10::rbln
