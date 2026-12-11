#include <c10/rbln/RBLNLogging.h>
#include <c10/util/ScopeExit.h>
#include <spdlog/pattern_formatter.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace c10::rbln {

namespace {

enum class ScopeLogType : uint8_t { NONE, ENTER, EXIT };
thread_local ScopeLogType scope_log_type_ = ScopeLogType::NONE;
thread_local int scope_depth_ = 0;

/**
 * @brief Custom spdlog flag formatter that generates hierarchical tree prefixes
 * based on thread-local scope depth and log type.
 *
 * Tree prefix rules:
 *   ENTER: scope_depth_ x │ + ┌─   (depth is the value BEFORE increment)
 *   EXIT:  scope_depth_ x │ + └─   (depth is the value AFTER decrement)
 *   NONE (inside scope): (scope_depth_ - 1) x │ + ├─
 *   NONE (outside scope): no prefix
 */
class TreePrefixFormatter : public spdlog::custom_flag_formatter {
 public:
  void format(
      const spdlog::details::log_msg& /*msg*/,
      const std::tm& /*tm_time*/,
      spdlog::memory_buf_t& dest) override {
    int pipes = 0;
    std::string_view connector;

    switch (scope_log_type_) {
      case ScopeLogType::ENTER:
        pipes = scope_depth_;
        connector = "\xe2\x94\x8c\xe2\x94\x80"; // ┌─
        break;
      case ScopeLogType::EXIT:
        pipes = scope_depth_;
        connector = "\xe2\x94\x94\xe2\x94\x80"; // └─
        break;
      case ScopeLogType::NONE:
        if (scope_depth_ > 0) {
          pipes = scope_depth_ - 1;
          connector = "\xe2\x94\x9c\xe2\x94\x80"; // ├─
        }
        break;
    }

    if (pipes == 0 && connector.empty()) {
      return;
    }

    static constexpr std::string_view pipe{"\xe2\x94\x82"}; // │
    for (int i = 0; i < pipes; ++i) {
      dest.append(pipe.data(), pipe.data() + pipe.size());
    }
    dest.append(connector.data(), connector.data() + connector.size());
  }

  std::unique_ptr<custom_flag_formatter> clone() const override {
    return spdlog::details::make_unique<TreePrefixFormatter>();
  }
};

spdlog::level::level_enum get_log_level() {
  static const auto log_level = []() {
    const auto* env_level = std::getenv("TORCH_RBLN_LOG_LEVEL");
    const auto* env_legacy = std::getenv("TORCH_RBLN_LOG");

    // `TORCH_RBLN_LOG_LEVEL` takes precedence over deprecated `TORCH_RBLN_LOG`.
    std::string level = "WARNING";
    if (env_level != nullptr) {
      level = std::string(env_level);
    } else if (env_legacy != nullptr) {
      TORCH_WARN_ONCE(
          "The environment variable `TORCH_RBLN_LOG` is deprecated, please use `TORCH_RBLN_LOG_LEVEL` instead");
      level = std::string(env_legacy);
    }

    if (level == "DEBUG") {
      return spdlog::level::debug;
    } else if (level == "INFO") {
      return spdlog::level::info;
    } else if (level == "WARNING") {
      return spdlog::level::warn;
    } else if (level == "ERROR") {
      return spdlog::level::err;
    }
    TORCH_CHECK(
        false,
        "Invalid TORCH_RBLN_LOG_LEVEL `",
        level,
        "`, expected one of: DEBUG, INFO, WARNING, ERROR");
  }();
  return log_level;
}

std::filesystem::path get_log_file_path() {
  static const auto log_file_path = []() {
    const auto* env = std::getenv("TORCH_RBLN_LOG_PATH");
    return (env != nullptr) ? std::filesystem::path(std::string(env))
                            : std::filesystem::path("./torch_rbln.log");
  }();
  return log_file_path;
}

std::vector<spdlog::sink_ptr> get_user_sinks() {
  std::vector<spdlog::sink_ptr> user_sinks;

  const auto user_log_level = spdlog::level::info;
  // [date time][level] message
  const std::string user_log_pattern = "[%Y-%m-%d %H:%M:%S.%e][%^%L%$] %v";

  auto user_stdout_sink =
      std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
  user_stdout_sink->set_level(user_log_level);
  user_stdout_sink->set_pattern(user_log_pattern);
  user_sinks.push_back(user_stdout_sink);

  return user_sinks;
}

std::unique_ptr<spdlog::pattern_formatter> create_developer_formatter() {
  // [datetime][level][thread]<tree_prefix>[file:line (func)] message
  const std::string developer_log_pattern =
      "[%Y-%m-%d %H:%M:%S.%e][%^%L%$][%t]%*[%s:%# (%!)] %v";

  auto formatter = std::make_unique<spdlog::pattern_formatter>();
  formatter->add_flag<TreePrefixFormatter>('*');
  formatter->set_pattern(developer_log_pattern);
  return formatter;
}

std::vector<spdlog::sink_ptr> get_developer_sinks() {
  std::vector<spdlog::sink_ptr> developer_sinks;

  const auto developer_log_level = spdlog::level::debug;

  auto developer_stdout_sink =
      std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
  developer_stdout_sink->set_level(developer_log_level);
  developer_stdout_sink->set_formatter(create_developer_formatter());
  developer_sinks.push_back(developer_stdout_sink);

  // Log file is always created in debug builds.
  // Its path can be configured via `TORCH_RBLN_LOG_PATH` environment variable.
  const auto log_file_path = get_log_file_path();
  auto developer_file_sink =
      std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_file_path, true);
  developer_file_sink->set_level(developer_log_level);
  developer_file_sink->set_formatter(create_developer_formatter());
  developer_sinks.push_back(developer_file_sink);

  return developer_sinks;
}

} // namespace

class RBLNLogger final {
 public:
  static RBLNLogger& get_instance() {
    static RBLNLogger instance;
    return instance;
  }

  void debug(detail::LogSourceLocation location, std::string_view message) {
    log(spdlog::level::debug, location, message);
  }

  void info(detail::LogSourceLocation location, std::string_view message) {
    log(spdlog::level::info, location, message);
  }

  void warn(detail::LogSourceLocation location, std::string_view message) {
    log(spdlog::level::warn, location, message);
  }

  void error(detail::LogSourceLocation location, std::string_view message) {
    log(spdlog::level::err, location, message);
  }

 private:
  RBLNLogger() {
    std::vector<spdlog::sink_ptr> sinks;
#ifdef NDEBUG
    sinks = get_user_sinks();
#else
    sinks = get_developer_sinks();
#endif

    logger_ = std::make_shared<spdlog::logger>(
        "torch-rbln", sinks.begin(), sinks.end());
    const auto log_level = get_log_level();
    logger_->set_level(log_level);
    logger_->flush_on(spdlog::level::err);
  }

  void log(
      spdlog::level::level_enum level,
      detail::LogSourceLocation location,
      std::string_view message) {
    logger_->log(
        spdlog::source_loc{location.file, location.line, location.function},
        level,
        spdlog::string_view_t{message.data(), message.size()});
  }

  std::shared_ptr<spdlog::logger> logger_;
};

namespace detail {

void log_debug_message(LogSourceLocation location, std::string_view message) {
#ifdef NDEBUG
  (void)location;
  (void)message;
#else
  RBLNLogger::get_instance().debug(location, message);
#endif
}

void log_info_message(LogSourceLocation location, std::string_view message) {
  RBLNLogger::get_instance().info(location, message);
}

void log_warn_message(LogSourceLocation location, std::string_view message) {
  RBLNLogger::get_instance().warn(location, message);
}

void log_error_message(LogSourceLocation location, std::string_view message) {
  RBLNLogger::get_instance().error(location, message);
}

} // namespace detail

namespace {
void log_scope_marker(
    detail::LogSourceLocation location,
    std::string_view marker) {
  detail::log_debug_message(location, marker);
}
} // namespace

RBLNScopeGuard::RBLNScopeGuard(const char* file, int line, const char* func)
    : file_(file), line_(line), func_(func) {
  scope_log_type_ = ScopeLogType::ENTER;
  const auto reset_log_type =
      c10::make_scope_exit([] { scope_log_type_ = ScopeLogType::NONE; });
  log_scope_marker(
      detail::LogSourceLocation{
          .file = file_, .line = line_, .function = func_},
      "[ENTER]");
  scope_depth_++;
}

RBLNScopeGuard::~RBLNScopeGuard() noexcept {
  scope_depth_--;
  try {
    scope_log_type_ = ScopeLogType::EXIT;
    log_scope_marker(
        detail::LogSourceLocation{
            .file = file_, .line = line_, .function = func_},
        "[EXIT]");
  } catch (...) {
    (void)0;
  }
  scope_log_type_ = ScopeLogType::NONE;
}

namespace {

// Leaky: a fallback during interpreter teardown can still reach a
// CpuFallbackScope after static destructors would have run.
std::mutex& cpu_fallback_mutex() {
  static auto* m = new std::mutex();
  return *m;
}

struct CpuFallbackRecord {
  uint64_t count = 0;
  bool boxed = false; // recorded at least once through CpuFallbackPath::kBoxed
  // Indexed by the reason's enum value.
  std::array<uint64_t, kNumCpuFallbackReasons> by_reason{};
};

std::map<std::string, CpuFallbackRecord, std::less<>>& cpu_fallback_records() {
  static auto* m = new std::map<std::string, CpuFallbackRecord, std::less<>>();
  return *m;
}

std::atomic<uint64_t> g_cpu_fallback_ns{0};

// WHERE hook; null unless the shim installed it (= with_stack on).
std::atomic<CpuFallbackCaptureFn> g_cpu_fallback_capture_fn{nullptr};

// CpuFallbackScopes open on this thread; only the outermost adds its time.
thread_local int t_cpu_fallback_depth = 0;

uint64_t steady_now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

void count_and_log_cpu_fallback(
    std::string_view full_op_name,
    CpuFallbackPath path,
    CpuFallbackReason reason) {
  {
    std::lock_guard<std::mutex> lk(cpu_fallback_mutex());
    auto& records = cpu_fallback_records();
    auto it = records.find(full_op_name);
    if (it == records.end()) {
      it = records.emplace(full_op_name, CpuFallbackRecord{}).first;
    }
    ++it->second.count;
    it->second.boxed |= path == CpuFallbackPath::kBoxed;
    ++it->second.by_reason.at(static_cast<size_t>(reason));
  }

  // At the default level the count above is all the work: nothing is logged.
  if (get_log_level() > spdlog::level::info) {
    return;
  }

  detail::log_info_message(
      detail::LogSourceLocation{
          .file = __FILE__, .line = __LINE__, .function = __func__},
      std::string("`") + std::string(full_op_name) +
          "` op ran on CPU instead of RBLN");

  // Emit a trace marker via Python warnings.
  const auto warning_ = c10::Warning(
      c10::UserWarning(),
      c10::SourceLocation{
          .function = __func__,
          .file = __FILE__,
          .line = static_cast<uint32_t>(__LINE__)},
      WARNING_MESSAGE_STRING("TRACE"),
      false);
  detail::log_warn_message(
      detail::LogSourceLocation{
          .file = __FILE__, .line = __LINE__, .function = __func__},
      warning_.msg());
  c10::warn(warning_);
}

// Counts and logs a fallback, then opens its scope; true if it is the
// outermost on this thread. Counting comes first: if logging throws (warnings
// as errors), no scope was opened and the destructor does not run.
bool open_cpu_fallback(
    std::string_view full_op_name,
    CpuFallbackPath path,
    CpuFallbackReason reason) {
  count_and_log_cpu_fallback(full_op_name, path, reason);
  if (auto fn = g_cpu_fallback_capture_fn.load(std::memory_order_relaxed)) {
    fn(full_op_name, path);
  }
  return t_cpu_fallback_depth++ == 0;
}

// Indexed by the reason's enum value. to_array sizes it from the entries, so a
// reason without a name, or a name without a reason, fails the static_assert.
constexpr auto kCpuFallbackReasonNames = std::to_array<std::string_view>({
    "dispatch_mode",
    "trace",
    "reentrant",
    "dtype",
    "scalar",
    "storage_offset",
    "nan_inf",
    "align",
    "compile_error",
    "unsupported_op",
    "strided_copy_error",
    "registered",
    "out_dtype",
    "index_pattern",
    "div_rounding",
    "non_integer_exponent",
    "unsupported_input",
    "attn_weights_cache_miss",
    "tensor_subclass",
});
static_assert(
    kCpuFallbackReasonNames.size() == kNumCpuFallbackReasons,
    "every CpuFallbackReason needs a name in kCpuFallbackReasonNames");

} // namespace

std::string_view cpu_fallback_reason_name(CpuFallbackReason reason) {
  return kCpuFallbackReasonNames.at(static_cast<size_t>(reason));
}

std::optional<CpuFallbackReason> parse_cpu_fallback_reason(
    std::string_view name) {
  for (size_t i = 0; i < kCpuFallbackReasonNames.size(); ++i) {
    if (kCpuFallbackReasonNames[i] == name) {
      return static_cast<CpuFallbackReason>(i);
    }
  }
  return std::nullopt;
}

std::vector<std::string_view> cpu_fallback_reason_names() {
  return {kCpuFallbackReasonNames.begin(), kCpuFallbackReasonNames.end()};
}

void set_cpu_fallback_capture_fn(CpuFallbackCaptureFn fn) noexcept {
  g_cpu_fallback_capture_fn.store(fn, std::memory_order_relaxed);
}

CpuFallbackScope::CpuFallbackScope(
    std::string_view full_op_name,
    CpuFallbackPath path,
    CpuFallbackReason reason)
    : outermost_(open_cpu_fallback(full_op_name, path, reason)),
      start_ns_(steady_now_ns()) {}

CpuFallbackScope::~CpuFallbackScope() {
  --t_cpu_fallback_depth;
  if (outermost_) {
    g_cpu_fallback_ns.fetch_add(
        steady_now_ns() - start_ns_, std::memory_order_relaxed);
  }
}

std::vector<std::pair<std::string, uint64_t>> cpu_fallback_counts() {
  std::lock_guard<std::mutex> lk(cpu_fallback_mutex());
  std::vector<std::pair<std::string, uint64_t>> out;
  for (const auto& [name, record] : cpu_fallback_records()) {
    out.emplace_back(name, record.count);
  }
  return out;
}

std::vector<std::tuple<std::string, std::string, uint64_t>>
cpu_fallback_reason_counts() {
  std::lock_guard<std::mutex> lk(cpu_fallback_mutex());
  std::vector<std::tuple<std::string, std::string, uint64_t>> out;
  for (const auto& [name, record] : cpu_fallback_records()) {
    for (size_t i = 0; i < kNumCpuFallbackReasons; ++i) {
      if (record.by_reason[i] != 0) {
        out.emplace_back(
            name, std::string(kCpuFallbackReasonNames[i]), record.by_reason[i]);
      }
    }
  }
  return out;
}

uint64_t cpu_fallback_ns() {
  return g_cpu_fallback_ns.load(std::memory_order_relaxed);
}

void reset_cpu_fallback_counts() {
  std::lock_guard<std::mutex> lk(cpu_fallback_mutex());
  cpu_fallback_records().clear();
  g_cpu_fallback_ns.store(0, std::memory_order_relaxed);
}

std::vector<std::string> boxed_cpu_fallback_ops() {
  std::lock_guard<std::mutex> lk(cpu_fallback_mutex());
  std::vector<std::string> out;
  for (const auto& [name, record] : cpu_fallback_records()) {
    if (record.boxed) {
      out.push_back(name);
    }
  }
  return out;
}

int get_scope_depth() {
  return scope_depth_;
}

} // namespace c10::rbln
