#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace ntsc_crt {

inline constexpr int kNesWidth = 256;
inline constexpr int kNesHeight = 240;
inline constexpr int kSamplesPerPixel = 4;
inline constexpr int kCompositeWidth = kNesWidth * kSamplesPerPixel; // 1024

enum class DemodMode {
  Notch1D,
  Comb2D,
};

enum class BackendMode {
  CpuSingle,
  CpuMulti,
  CudaNaiveGlobal,
  CudaSharedTiled,
  CudaAsyncStreams,
};

inline const char* backend_name(BackendMode mode) noexcept {
  switch (mode) {
    case BackendMode::CpuSingle: return "CPU Single";
    case BackendMode::CpuMulti: return "CPU Multi";
    case BackendMode::CudaNaiveGlobal: return "CUDA Naive Global";
    case BackendMode::CudaSharedTiled: return "CUDA Shared Tiled";
    case BackendMode::CudaAsyncStreams: return "CUDA Async Streams";
  }
  return "Unknown";
}

inline bool is_cuda_backend(BackendMode mode) noexcept {
  return mode == BackendMode::CudaNaiveGlobal || mode == BackendMode::CudaSharedTiled ||
         mode == BackendMode::CudaAsyncStreams;
}

inline bool cuda_available() noexcept {
#if defined(NTSC_CRT_HAS_CUDA)
  return true;
#else
  return false;
#endif
}

struct SignalParams {
  DemodMode demod = DemodMode::Comb2D;
  float phase_offset_deg = 0.0f;
  float chroma_saturation = 0.85f;
  float rf_noise_sigma = 0.012f;
  float ghost_gain = 0.06f;
  int ghost_delay_samples = 9;

  float scanline_sigma_min = 0.24f;
  float scanline_sigma_max = 0.44f;
  float phosphor_tau_r = 1.60f;
  float phosphor_tau_g = 1.35f;
  float phosphor_tau_b = 1.15f;
  float aperture_grille = 0.20f;
  float halation_strength = 0.22f;
  int halation_radius = 6;
  float halation_sigma = 2.6f;
  float curvature_k1 = 0.06f;
  float vignette_strength = 0.22f;

  int out_width = 1024;
  int out_height = 896;
};

struct NesFrame {
  std::array<std::uint8_t, kNesWidth * kNesHeight> palette_indices{};
  std::uint32_t frame_index = 0;
};

struct FrameRGB8 {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> rgb; // packed RGB888
};

struct PipelineTiming {
  double encode_ms = 0.0;
  double decode_ms = 0.0;
  double crt_ms = 0.0;
  double halation_ms = 0.0;
  double total_ms = 0.0;
};

} // namespace ntsc_crt
