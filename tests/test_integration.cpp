#include <gtest/gtest.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "asr/audio.h"
#include "asr/config.h"
#include "asr/handler.h"
#include "asr/recognizer.h"
#include "asr/span.h"
#include "asr/vad.h"

namespace asr {
namespace {

constexpr const char* kModelDir = "models/gigaam-v4-ctc";
constexpr const char* kVadModel = "models/silero_vad.onnx";
constexpr const char* kTestWav =
    "models/sherpa-onnx-nemo-transducer-punct-giga-am-v3-russian-2025-12-16/test_wavs/example.wav";

bool models_exist() {
  const std::ifstream f1(std::string(kModelDir) + "/ctc.int8.onnx");
  const std::ifstream f2(kVadModel);
  return f1.good() && f2.good();
}

bool test_wav_exists() {
  const std::ifstream f(kTestWav);
  return f.good();
}

Config make_config() {
  Config cfg;
  cfg.model_dir         = kModelDir;
  cfg.vad_model         = kVadModel;
  cfg.provider          = "cpu";
  cfg.num_threads       = 2;
  cfg.sample_rate       = 16000;
  cfg.feature_dim       = 64;
  cfg.vad_threshold     = 0.5f;
  cfg.vad_min_silence   = 0.5f;
  cfg.vad_min_speech    = 0.25f;
  cfg.vad_max_speech    = 20.0f;
  cfg.vad_window_size   = 512;
  cfg.vad_context_size  = 64;
  cfg.silence_threshold = 0.008f;
  cfg.min_audio_sec     = 0.5f;
  cfg.max_audio_sec     = 30.0f;
  return cfg;
}

VadConfig make_vad_config(const Config& cfg) {
  VadConfig vc;
  vc.model_path           = cfg.vad_model;
  vc.threshold            = cfg.vad_threshold;
  vc.min_silence_duration = cfg.vad_min_silence;
  vc.min_speech_duration  = cfg.vad_min_speech;
  vc.max_speech_duration  = cfg.vad_max_speech;
  vc.sample_rate          = cfg.sample_rate;
  vc.window_size          = cfg.vad_window_size;
  vc.context_size         = cfg.vad_context_size;
  return vc;
}

std::vector<uint8_t> read_file(const char* path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

TEST(Integration, WavFileToText) {
  if (!models_exist() || !test_wav_exists())
    GTEST_SKIP() << "Models or test WAV not found";

  auto cfg = make_config();

  // Decode WAV
  auto wav_data = read_file(kTestWav);
  ASSERT_FALSE(wav_data.empty());

  auto audio = decode_wav(wav_data, cfg.sample_rate);
  EXPECT_GT(audio.duration_sec, 0.0f);
  EXPECT_FALSE(audio.samples.empty());

  // Recognize directly
  Recognizer rec(cfg);
  auto       text = rec.recognize(audio.samples, cfg.sample_rate);
  EXPECT_NE(text.find("лукоморья"), std::string::npos);
  const auto telephone = decode_wav(wav_data, 8000);
  EXPECT_NE(rec.recognize(telephone.samples, 8000).find("дуб"), std::string::npos);
  spdlog::info("Integration test recognized: '{}'", text);
}

TEST(Integration, EmptyFileError) {
  const span<const uint8_t> empty;
  EXPECT_THROW(decode_wav(empty), AudioError);
}

TEST(Integration, StreamingSimulation) {
  if (!models_exist() || !test_wav_exists())
    GTEST_SKIP() << "Models or test WAV not found";

  auto cfg                    = make_config();
  cfg.live_flush_interval_sec = 5.0f;
  auto vad_cfg                = make_vad_config(cfg);
  vad_cfg.prefix_padding_ms   = 300;
  Recognizer rec(cfg);
  ASRSession session(rec, vad_cfg, cfg, "realtime_websocket");

  // Decode test WAV
  auto wav_data = read_file(kTestWav);
  auto audio    = decode_wav(wav_data, cfg.sample_rate);
  audio.samples.resize(audio.samples.size() + static_cast<size_t>(cfg.sample_rate), 0.0f);

  constexpr size_t         kChunkSize = 3200;  // 200 ms at 16 kHz
  std::vector<std::string> finals;
  auto                     collect_finals = [&](span<const ASRSession::OutMessage> messages) {
    for (const auto& msg : messages) {
      if (msg.type == ASRSession::OutMessage::Final) {
        finals.push_back(msg.text);
      }
    }
  };

  for (size_t offset = 0; offset < audio.samples.size(); offset += kChunkSize) {
    const size_t remaining = std::min(kChunkSize, audio.samples.size() - offset);
    auto         chunk     = span<const float>(audio.samples.data() + offset, remaining);
    collect_finals(session.on_audio(chunk));
  }

  auto final_msgs = session.on_recognize();
  collect_finals(final_msgs);
  ASSERT_FALSE(final_msgs.empty());
  EXPECT_EQ(final_msgs.back().type, ASRSession::OutMessage::Done);
  ASSERT_FALSE(finals.empty());
  // The pause before «У лукоморья дуб зелёный» resets the periodic flush timer.
  EXPECT_NE(finals.back().find("морья"), std::string::npos) << finals.back();
  EXPECT_NE(finals.back().find("дуб"), std::string::npos) << finals.back();
}

}  // namespace
}  // namespace asr
