#pragma once

#include "ntsc_crt/nes_palette.hpp"
#include "ntsc_crt/platform.hpp"
#include "ntsc_crt/types.hpp"

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace ntsc_crt {

// Pure __host__ __device__ signal math shared between CPU reference and CUDA kernels.

CRT_HD CRT_FORCE_INLINE int sample_phase12(int sx, int y, std::uint32_t frame_index) noexcept {
  const int f_off = static_cast<int>(frame_index % 3u) * 4;
  return (sx * 2 + y * 4 + f_off) % 12;
}

CRT_HD CRT_FORCE_INLINE float deterministic_rf_noise(int sx, int y, std::uint32_t frame_index) noexcept {
  std::uint32_t h = static_cast<std::uint32_t>(sx) * 747796405u ^
                    static_cast<std::uint32_t>(y) * 2891336453u ^
                    (frame_index * 277803737u + 0x9E3779B9u);
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  const float u1 = static_cast<float>(h & 0xFFFFu) * (1.0f / 65535.0f);
  const float u2 = static_cast<float>((h >> 16) & 0xFFFFu) * (1.0f / 65535.0f);
  // Triangular zero-mean [-1, 1] distribution
  return (u1 - u2);
}

CRT_HD CRT_FORCE_INLINE float encode_2c02_sample(const std::uint8_t* CRT_RESTRICT palette_indices,
                                                  int sx,
                                                  int y,
                                                  std::uint32_t frame_index,
                                                  const SignalParams& params) noexcept {
  const int px = sx >> 2; // sx / 4
  const int ph = sample_phase12(sx, y, frame_index);
  float sig = nes_2c02_voltage(palette_indices[y * kNesWidth + px], ph);

  if (params.ghost_gain > 0.0f && params.ghost_delay_samples > 0) {
    const int gx = sx - params.ghost_delay_samples;
    if (gx >= 0) {
      const int gpx = gx >> 2;
      const int gph = sample_phase12(gx, y, frame_index);
      sig += params.ghost_gain * nes_2c02_voltage(palette_indices[y * kNesWidth + gpx], gph);
    }
  }
  if (params.rf_noise_sigma > 0.0f) {
    sig += params.rf_noise_sigma * deterministic_rf_noise(sx, y, frame_index);
  }
  return sig;
}

CRT_HD CRT_FORCE_INLINE float notch_y_at(const float* CRT_RESTRICT row_ptr,
                                         int local_sx,
                                         int local_width) noexcept {
  const float kW[7] = {0.5f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f,
                     1.0f / 6.0f, 1.0f / 6.0f, 0.5f / 6.0f};
  float sum = 0.0f;
  for (int k = -3; k <= 3; ++k) {
    const int x = local_sx + k;
    const int cx = (x < 0) ? 0 : (x >= local_width ? (local_width - 1) : x);
    sum += kW[k + 3] * row_ptr[cx];
  }
  return sum;
}

CRT_HD CRT_FORCE_INLINE void decode_sample_from_rows(const float* CRT_RESTRICT row_prev,
                                                     const float* CRT_RESTRICT row_curr,
                                                     const float* CRT_RESTRICT row_next,
                                                     int local_sx,
                                                     int local_width,
                                                     int global_sx,
                                                     int y,
                                                     std::uint32_t frame_index,
                                                     const SignalParams& params,
                                                     float& out_r,
                                                     float& out_g,
                                                     float& out_b) noexcept {
  const float kW[7] = {0.5f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f,
                     1.0f / 6.0f, 1.0f / 6.0f, 0.5f / 6.0f};
  const float y_notch = notch_y_at(row_curr, local_sx, local_width);
  float y_out = y_notch;

  float comb_weight = 0.0f;
  if (params.demod == DemodMode::Comb2D && y > 0 && y < kNesHeight - 1) {
    const float y_prev = notch_y_at(row_prev, local_sx, local_width);
    const float y_next = notch_y_at(row_next, local_sx, local_width);
    const float vert_diff = std::fabs(y_prev - y_notch) + std::fabs(y_next - y_notch);
    // Use 3-line comb where vertical luma is smooth; fall back cleanly on horizontal edges.
    comb_weight = std::exp(-14.0f * vert_diff);
    const float y_comb = (row_prev[local_sx] + row_curr[local_sx] + row_next[local_sx]) * (1.0f / 3.0f);
    y_out = lerpf(y_notch, y_comb, comb_weight);
  }

  float u = 0.0f;
  float v = 0.0f;
  const float phase_rad_off = params.phase_offset_deg * (kPi / 180.0f);

  for (int k = -3; k <= 3; ++k) {
    const int lx = local_sx + k;
    const int clx = (lx < 0) ? 0 : (lx >= local_width ? (local_width - 1) : lx);
    const int gx = global_sx + k;
    const int cgx = (gx < 0) ? 0 : (gx >= kCompositeWidth ? (kCompositeWidth - 1) : gx);

    const float s_curr = row_curr[clx];
    float chroma_sig = s_curr;
    if (comb_weight > 0.0f) {
      const float y_vert = (row_prev[clx] + s_curr + row_next[clx]) * (1.0f / 3.0f);
      const float c_comb = s_curr - y_vert;
      chroma_sig = lerpf(s_curr, c_comb, comb_weight);
    }
    const int ph = sample_phase12(cgx, y, frame_index);
    const float angle = (static_cast<float>(ph) - 5.0f) * (2.0f * kPi / 12.0f) + phase_rad_off;
    const float w = kW[k + 3] * 2.0f * params.chroma_saturation;
    u += chroma_sig * std::cos(angle) * w;
    v += chroma_sig * std::sin(angle) * w;
  }

  yuv_to_linear_rgb(y_out, u, v, out_r, out_g, out_b);
}

CRT_HD CRT_FORCE_INLINE void eval_crt_pixel(const float* CRT_RESTRICT ph_r,
                                            const float* CRT_RESTRICT ph_g,
                                            const float* CRT_RESTRICT ph_b,
                                            int ox,
                                            int oy,
                                            const SignalParams& params,
                                            float& out_r,
                                            float& out_g,
                                            float& out_b) noexcept {
  const float u = (static_cast<float>(ox) + 0.5f) / static_cast<float>(params.out_width);
  const float v = (static_cast<float>(oy) + 0.5f) / static_cast<float>(params.out_height);

  // Subtle CRT barrel distortion
  const float nx = u * 2.0f - 1.0f;
  const float ny = v * 2.0f - 1.0f;
  const float r2 = nx * nx + ny * ny;
  const float warp = 1.0f + params.curvature_k1 * r2;
  const float su = (nx * warp) * 0.5f + 0.5f;
  const float sv = (ny * warp) * 0.5f + 0.5f;

  if (su < 0.0f || su >= 1.0f || sv < 0.0f || sv >= 1.0f) {
    out_r = 0.0f;
    out_g = 0.0f;
    out_b = 0.0f;
    return;
  }

  const float sx_f = su * static_cast<float>(kCompositeWidth - 1);
  const int sx0 = static_cast<int>(sx_f);
  const int sx1 = (sx0 + 1 < kCompositeWidth) ? (sx0 + 1) : sx0;
  const float fx = sx_f - static_cast<float>(sx0);

  const float sy_f = sv * static_cast<float>(kNesHeight) - 0.5f;
  const int base_y = static_cast<int>(std::floor(sy_f + 0.5f));

  float acc_r = 0.0f;
  float acc_g = 0.0f;
  float acc_b = 0.0f;
  for (int dy = -1; dy <= 1; ++dy) {
    const int ly = base_y + dy;
    if (ly < 0 || ly >= kNesHeight) continue;
    const int idx0 = ly * kCompositeWidth + sx0;
    const int idx1 = ly * kCompositeWidth + sx1;
    const float lr = lerpf(ph_r[idx0], ph_r[idx1], fx);
    const float lg = lerpf(ph_g[idx0], ph_g[idx1], fx);
    const float lb = lerpf(ph_b[idx0], ph_b[idx1], fx);

    const float luma = clampf(0.2126f * lr + 0.7152f * lg + 0.0722f * lb, 0.0f, 1.0f);
    const float sigma = lerpf(params.scanline_sigma_min, params.scanline_sigma_max, std::sqrt(luma));
    const float dist = sy_f - static_cast<float>(ly);
    const float beam = std::exp(-0.5f * (dist * dist) / (sigma * sigma));
    acc_r += lr * beam;
    acc_g += lg * beam;
    acc_b += lb * beam;
  }

  // Aperture grille (RGB phosphor triads across output columns)
  const int sub = ox % 3;
  const float g_lo = 1.0f - params.aperture_grille;
  const float g_hi = 1.0f + 0.5f * params.aperture_grille;
  const float mr = (sub == 0) ? g_hi : g_lo;
  const float mg = (sub == 1) ? g_hi : g_lo;
  const float mb = (sub == 2) ? g_hi : g_lo;

  // Vignette darkening near corners
  const float vig = clampf(1.0f - params.vignette_strength * r2 * 0.45f, 0.0f, 1.0f);

  out_r = acc_r * mr * vig;
  out_g = acc_g * mg * vig;
  out_b = acc_b * mb * vig;
}

class NtscCrtPipeline {
public:
  struct CudaImpl;

  explicit NtscCrtPipeline(BackendMode mode, SignalParams params = {}, int cpu_threads = 0);
  ~NtscCrtPipeline();

  NtscCrtPipeline(const NtscCrtPipeline&) = delete;
  NtscCrtPipeline& operator=(const NtscCrtPipeline&) = delete;

  BackendMode mode() const noexcept { return mode_; }
  const SignalParams& params() const noexcept { return params_; }

  void reset_phosphor();
  PipelineTiming process_frame(const NesFrame& frame, FrameRGB8& out_rgb);

  // Processes a batch of frames (uses double-buffered CUDA streams in CudaAsyncStreams mode).
  std::vector<PipelineTiming> process_sequence(const std::vector<NesFrame>& frames,
                                               std::vector<FrameRGB8>& out_frames);

  // Renders clean ideal-palette nearest-neighbor 4x RGB for visual comparison.
  static FrameRGB8 render_raw_rgb(const NesFrame& frame, int out_width, int out_height, float saturation = 0.85f);

private:
  BackendMode mode_;
  SignalParams params_;
  int threads_;

  // Host buffers (CPU pipeline)
  std::vector<float> composite_;
  std::vector<float> dec_r_, dec_g_, dec_b_;
  std::vector<float> ph_r_, ph_g_, ph_b_;
  std::vector<float> hdr_r_, hdr_g_, hdr_b_;
  std::vector<float> hal_tmp_r_, hal_tmp_g_, hal_tmp_b_;

  CudaImpl* cuda_ = nullptr;
};

namespace detail {
NtscCrtPipeline::CudaImpl* cuda_create(BackendMode mode, const SignalParams& params);
void cuda_destroy(NtscCrtPipeline::CudaImpl* impl) noexcept;
void cuda_reset_phosphor(NtscCrtPipeline::CudaImpl* impl);
PipelineTiming cuda_process_frame(NtscCrtPipeline::CudaImpl* impl, const NesFrame& frame, FrameRGB8& out_rgb);
std::vector<PipelineTiming> cuda_process_sequence(NtscCrtPipeline::CudaImpl* impl,
                                                  const std::vector<NesFrame>& frames,
                                                  std::vector<FrameRGB8>& out_frames);
} // namespace detail

} // namespace ntsc_crt
