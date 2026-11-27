#include "asr/recognizer.h"

#include <onnxruntime_cxx_api.h>
#include <sherpa-onnx/c-api/c-api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <ratio>
#include <stdexcept>

#include "asr/audio.h"
#include "asr/config.h"
#include "asr/metrics.h"
#include "asr/span.h"
#include "asr/string_utils.h"

namespace asr {
namespace {

struct GigaAMv4 {
  GigaAMv4(const std::string& path, const std::string& provider, int threads) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    if (provider == "cuda") {
      options.AppendExecutionProvider_CUDA(OrtCUDAProviderOptions{});
    }
    session = Ort::Session(env, path.c_str(), options);
  }

  std::string recognize(span<const float> audio, int sample_rate) {
    constexpr int kSampleRate = 16000;
    if (sample_rate <= 0) {
      throw std::invalid_argument("sample rate must be positive");
    }
    if (sample_rate != kSampleRate) {
      StreamResampler    resampler(sample_rate, kSampleRate);
      const auto         part = resampler.process(audio);
      std::vector<float> converted(part.begin(), part.end());
      const auto         tail = resampler.flush();
      converted.insert(converted.end(), tail.begin(), tail.end());
      return recognize(converted, kSampleRate);
    }
    // The v4 STFT needs one complete 20 ms frame. CTC can emit punctuation on digital silence.
    if (audio.size() < 320 || std::all_of(audio.begin(), audio.end(), [](float x) { return x == 0; })) {
      return {};
    }
    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(audio.size())};
    auto input = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(audio.data()), audio.size(),
                                                 shape.data(), shape.size());
    constexpr std::array<const char*, 1> inputs{"waveform"}, outputs{"transcript_utf8"};
    auto       result = session.Run(Ort::RunOptions{nullptr}, inputs.data(), &input, 1, outputs.data(), 1);
    const auto size   = result[0].GetTensorTypeAndShapeInfo().GetElementCount();
    if (size == 0) {
      return {};
    }
    const auto* bytes = result[0].GetTensorData<uint8_t>();
    return trim_ascii({reinterpret_cast<const char*>(bytes), size});
  }

  Ort::Env        env{ORT_LOGGING_LEVEL_WARNING, "gigaam-v4"};
  Ort::Session    session{nullptr};
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
};

}  // namespace

struct Recognizer::Slot {
  std::unique_ptr<GigaAMv4> v4;
  std::unique_ptr<const SherpaOnnxOfflineRecognizer, decltype(&SherpaOnnxDestroyOfflineRecognizer)>
       transducer{nullptr, &SherpaOnnxDestroyOfflineRecognizer};
  bool in_use = false;
};

Recognizer::Recognizer(const Config& cfg) : wait_timeout_ms_(cfg.recognizer_wait_timeout_ms) {
  const int pool_size        = cfg.recognizer_pool_size > 0 ? cfg.recognizer_pool_size : 1;
  const int threads_per_slot = std::max(1, cfg.num_threads / pool_size);

  slots_.resize(static_cast<size_t>(pool_size));

  const auto ctc_path = cfg.model_dir + "/ctc.int8.onnx";
  const bool use_v4   = std::filesystem::is_regular_file(ctc_path);
  const auto encoder  = cfg.model_dir + "/encoder.int8.onnx";
  const auto decoder  = cfg.model_dir + "/decoder.onnx";
  const auto joiner   = cfg.model_dir + "/joiner.onnx";
  const auto tokens   = cfg.model_dir + "/tokens.txt";
  for (auto& slot : slots_) {
    if (use_v4) {
      slot.v4 = std::make_unique<GigaAMv4>(ctc_path, cfg.provider, threads_per_slot);
      continue;
    }
    SherpaOnnxOfflineRecognizerConfig c{};

    // Transducer model config
    c.model_config.transducer.encoder = encoder.c_str();
    c.model_config.transducer.decoder = decoder.c_str();
    c.model_config.transducer.joiner  = joiner.c_str();

    // General model config
    c.model_config.tokens      = tokens.c_str();
    c.model_config.num_threads = threads_per_slot;
    c.model_config.provider    = cfg.provider.c_str();
    c.model_config.model_type  = "nemo_transducer";
    c.model_config.debug       = 0;

    // Feature config
    c.feat_config.sample_rate = cfg.sample_rate;
    c.feat_config.feature_dim = cfg.feature_dim;

    // Decoding config
    c.decoding_method = "greedy_search";

    slot.transducer.reset(SherpaOnnxCreateOfflineRecognizer(&c));
    if (!slot.transducer) {
      throw std::runtime_error("Failed to create sherpa-onnx offline recognizer (provider=" + cfg.provider +
                               ", model_dir=" + cfg.model_dir +
                               "). Check that model files exist and provider is available.");
    }
  }

  spdlog::info("Recognizer pool initialized: pool_size={}, threads_per_slot={}, provider={}", pool_size,
               threads_per_slot, cfg.provider);
}

Recognizer::~Recognizer() = default;

std::string Recognizer::recognize(span<const float> audio, int sample_rate) {
  if (audio.empty()) {
    return {};
  }

  struct SlotLease {
    Recognizer* owner    = nullptr;
    size_t      slot_idx = 0;

    ~SlotLease() {
      if (owner == nullptr) {
        return;
      }
      {
        const std::scoped_lock lock(owner->pool_mutex_);
        owner->slots_[slot_idx].in_use = false;
      }
      owner->pool_cv_.notify_one();
    }
  };

  size_t     slot_idx     = 0;
  const auto wait_started = std::chrono::steady_clock::now();
  {
    std::unique_lock lock(pool_mutex_);
    const bool       acquired =
        pool_cv_.wait_for(lock, std::chrono::milliseconds(wait_timeout_ms_), [this, &slot_idx]() {
          const auto it =
              std::find_if(slots_.begin(), slots_.end(), [](const Slot& slot) { return !slot.in_use; });
          if (it == slots_.end()) {
            return false;
          }
          slot_idx = static_cast<size_t>(std::distance(slots_.begin(), it));
          return true;
        });
    const auto wait_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wait_started).count();
    ASRMetrics::instance().observe_recognizer_wait(wait_sec, !acquired);
    if (!acquired) {
      throw RecognizerBusyError("Recognizer pool is saturated");
    }
    slots_[slot_idx].in_use = true;
  }
  SlotLease slot_lease{this, slot_idx};
  auto&     slot = slots_[slot_idx];
  if (slot.v4) {
    return slot.v4->recognize(audio, sample_rate);
  }
  const auto* handle = slot.transducer.get();

  using StreamHandle =
      std::unique_ptr<const SherpaOnnxOfflineStream, decltype(&SherpaOnnxDestroyOfflineStream)>;
  using ResultHandle = std::unique_ptr<const SherpaOnnxOfflineRecognizerResult,
                                       decltype(&SherpaOnnxDestroyOfflineRecognizerResult)>;

  StreamHandle stream(SherpaOnnxCreateOfflineStream(handle), &SherpaOnnxDestroyOfflineStream);
  if (stream == nullptr) {
    spdlog::error("Failed to create offline stream");
    return {};
  }

  SherpaOnnxAcceptWaveformOffline(stream.get(), sample_rate, audio.data(),
                                  static_cast<int32_t>(audio.size()));
  SherpaOnnxDecodeOfflineStream(handle, stream.get());

  ResultHandle result(SherpaOnnxGetOfflineStreamResult(stream.get()),
                      &SherpaOnnxDestroyOfflineRecognizerResult);

  std::string text;
  if (result != nullptr && result->text != nullptr) {
    text = result->text;
    // Trim in-place — avoids substr allocation
    auto end = text.find_last_not_of(" \t\n\r");
    if (end != std::string::npos) {
      text.erase(end + 1);
    } else {
      text.clear();
    }
    auto start = text.find_first_not_of(" \t\n\r");
    if (start != std::string::npos && start > 0) {
      text.erase(0, start);
    }
  }

  return text;
}

bool Recognizer::ready() const noexcept {
  return std::all_of(slots_.begin(), slots_.end(),
                     [](const Slot& slot) { return slot.v4 || slot.transducer; });
}

const char* Recognizer::model_name() const noexcept {
  return slots_.front().v4 ? "gigaam-v4-ctc" : "nemo-transducer";
}

}  // namespace asr
