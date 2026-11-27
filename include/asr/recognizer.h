#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace asr {
struct Config;
template <typename T>
class span;
}  // namespace asr

namespace asr {

class RecognizerBusyError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

class Recognizer {
 public:
  explicit Recognizer(const Config& cfg);
  ~Recognizer();

  // Non-copyable, non-movable (pool internals are non-trivial)
  Recognizer(const Recognizer&)            = delete;
  Recognizer& operator=(const Recognizer&) = delete;
  Recognizer(Recognizer&&)                 = delete;
  Recognizer& operator=(Recognizer&&)      = delete;

  // Thread-safe: acquires a free pool slot, decodes, releases it
  std::string               recognize(span<const float> audio, int sample_rate = 16000);
  [[nodiscard]] bool        ready() const noexcept;
  [[nodiscard]] const char* model_name() const noexcept;

 private:
  struct Slot;

  std::vector<Slot>       slots_;
  std::mutex              pool_mutex_;
  std::condition_variable pool_cv_;

  size_t wait_timeout_ms_ = 30000;
};

}  // namespace asr
