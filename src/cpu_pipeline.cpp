#include "ntsc_crt/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ntsc_crt {

namespace {

template <typename Fn>
void parallel_rows(int total_rows, int threads, Fn&& fn) {
  if (total_rows <= 0) return;
  const int n_threads = std::max(1, std::min(threads, total_rows));
  if (n_threads == 1) {
    fn(0, total_rows);
    return;
  }

  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(n_threads - 1));
  const int base = total_rows / n_threads;
  const int rem = total_rows % n_threads;
  int y0 = 0;
  for (int t = 0; t < n_threads; ++t) {
    const int len = base + (t < rem ? 1 : 0);
    const int y1 = y0 + len;
    if (t + 1 == n_threads) {
      fn(y0, y1);
    } else {
      workers.emplace_back([&, y0, y1]() { fn(y0, y1); });
    }
    y0 = y1;
  }
  for (auto& w : workers) w.join();
}

std::vector<float> build_halation_weights(int radius, float sigma) {
  const int r = std::max(0, std::min(16, radius));
  std::vector<float> w(static_cast<std::size_t>(r + 1), 0.0f);
  const float s2 = 2.0f * sigma * sigma;
  float sum = 0.0f;
  for (int k = 0; k <= r; ++k) {
    const float v = std::exp(-(static_cast<float>(k * k)) / s2);
    w[static_cast<std::size_t>(k)] = v;
    sum += (k == 0) ? v : (2.0f * v);
  }
  for (float& x : w) x /= sum;
  return w;
}

inline std::uint8_t linear_to_srgb_u8(float v) noexcept {
  const float c = clampf(v, 0.0f, 1.0f);
  const float s = std::pow(c, 1.0f / 2.2f);
  return static_cast<std::uint8_t>(std::lround(s * 255.0f));
}

} // namespace

NtscCrtPipeline::NtscCrtPipeline(BackendMode mode, SignalParams params, int cpu_threads)
    : mode_(mode),
      params_(params),
      threads_(cpu_threads <= 0 ? static_cast<int>(std::max(1u, std::thread::hardware_concurrency())) : cpu_threads) {
  if (params_.out_width <= 0 || params_.out_height <= 0) {
    throw std::invalid_argument("Output resolution must be positive");
  }
  if (is_cuda_backend(mode_)) {
#if defined(NTSC_CRT_HAS_CUDA)
    cuda_ = detail::cuda_create(mode_, params_);
#else
    throw std::runtime_error("CUDA backend requested, but ntsc_crt_cuda was built with NTSC_CRT_ENABLE_CUDA=OFF");
#endif
  } else {
    const std::size_t comp_n = static_cast<std::size_t>(kCompositeWidth) * kNesHeight;
    const std::size_t out_n = static_cast<std::size_t>(params_.out_width) * params_.out_height;
    composite_.assign(comp_n, 0.0f);
    dec_r_.assign(comp_n, 0.0f);
    dec_g_.assign(comp_n, 0.0f);
    dec_b_.assign(comp_n, 0.0f);
    ph_r_.assign(comp_n, 0.0f);
    ph_g_.assign(comp_n, 0.0f);
    ph_b_.assign(comp_n, 0.0f);
    hdr_r_.assign(out_n, 0.0f);
    hdr_g_.assign(out_n, 0.0f);
    hdr_b_.assign(out_n, 0.0f);
    hal_tmp_r_.assign(out_n, 0.0f);
    hal_tmp_g_.assign(out_n, 0.0f);
    hal_tmp_b_.assign(out_n, 0.0f);
  }
}

NtscCrtPipeline::~NtscCrtPipeline() {
  if (cuda_) {
    detail::cuda_destroy(cuda_);
    cuda_ = nullptr;
  }
}

void NtscCrtPipeline::reset_phosphor() {
  if (is_cuda_backend(mode_)) {
    detail::cuda_reset_phosphor(cuda_);
    return;
  }
  std::fill(ph_r_.begin(), ph_r_.end(), 0.0f);
  std::fill(ph_g_.begin(), ph_g_.end(), 0.0f);
  std::fill(ph_b_.begin(), ph_b_.end(), 0.0f);
}

PipelineTiming NtscCrtPipeline::process_frame(const NesFrame& frame, FrameRGB8& out_rgb) {
  if (is_cuda_backend(mode_)) {
    return detail::cuda_process_frame(cuda_, frame, out_rgb);
  }

  const int run_threads = (mode_ == BackendMode::CpuSingle) ? 1 : threads_;
  PipelineTiming tm;
  const auto t_start = std::chrono::steady_clock::now();

  // Stage 1: Encode 256x240 NES palette indices into 1024x240 composite NTSC samples
  const auto t_enc0 = std::chrono::steady_clock::now();
  parallel_rows(kNesHeight, run_threads, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      float* dst = composite_.data() + static_cast<std::size_t>(y) * kCompositeWidth;
      for (int sx = 0; sx < kCompositeWidth; ++sx) {
        dst[sx] = encode_2c02_sample(frame.palette_indices.data(), sx, y, frame.frame_index, params_);
      }
    }
  });
  const auto t_enc1 = std::chrono::steady_clock::now();
  tm.encode_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();

  // Stage 2: Demodulate composite NTSC (1D Notch or 2D 3-line Comb) + update phosphor decay
  const float decay_r = (params_.phosphor_tau_r > 0.0f) ? std::exp(-1.0f / params_.phosphor_tau_r) : 0.0f;
  const float decay_g = (params_.phosphor_tau_g > 0.0f) ? std::exp(-1.0f / params_.phosphor_tau_g) : 0.0f;
  const float decay_b = (params_.phosphor_tau_b > 0.0f) ? std::exp(-1.0f / params_.phosphor_tau_b) : 0.0f;

  const auto t_dec0 = std::chrono::steady_clock::now();
  parallel_rows(kNesHeight, run_threads, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const int yp = (y > 0) ? (y - 1) : 0;
      const int yn = (y + 1 < kNesHeight) ? (y + 1) : (kNesHeight - 1);
      const float* row_prev = composite_.data() + static_cast<std::size_t>(yp) * kCompositeWidth;
      const float* row_curr = composite_.data() + static_cast<std::size_t>(y) * kCompositeWidth;
      const float* row_next = composite_.data() + static_cast<std::size_t>(yn) * kCompositeWidth;
      const std::size_t row_off = static_cast<std::size_t>(y) * kCompositeWidth;

      for (int sx = 0; sx < kCompositeWidth; ++sx) {
        float r = 0.0f, g = 0.0f, b = 0.0f;
        decode_sample_from_rows(
            row_prev, row_curr, row_next, sx, kCompositeWidth, sx, y, frame.frame_index, params_, r, g, b);
        const std::size_t idx = row_off + static_cast<std::size_t>(sx);
        dec_r_[idx] = r;
        dec_g_[idx] = g;
        dec_b_[idx] = b;
        ph_r_[idx] = std::max(r, ph_r_[idx] * decay_r);
        ph_g_[idx] = std::max(g, ph_g_[idx] * decay_g);
        ph_b_[idx] = std::max(b, ph_b_[idx] * decay_b);
      }
    }
  });
  const auto t_dec1 = std::chrono::steady_clock::now();
  tm.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();

  // Stage 3: CRT scanline beam, aperture grille, curvature, and vignette upscale
  const auto t_crt0 = std::chrono::steady_clock::now();
  parallel_rows(params_.out_height, run_threads, [&](int y0, int y1) {
    for (int oy = y0; oy < y1; ++oy) {
      const std::size_t row_off = static_cast<std::size_t>(oy) * params_.out_width;
      for (int ox = 0; ox < params_.out_width; ++ox) {
        float r = 0.0f, g = 0.0f, b = 0.0f;
        eval_crt_pixel(ph_r_.data(), ph_g_.data(), ph_b_.data(), ox, oy, params_, r, g, b);
        const std::size_t idx = row_off + static_cast<std::size_t>(ox);
        hdr_r_[idx] = r;
        hdr_g_[idx] = g;
        hdr_b_[idx] = b;
      }
    }
  });
  const auto t_crt1 = std::chrono::steady_clock::now();
  tm.crt_ms = std::chrono::duration<double, std::milli>(t_crt1 - t_crt0).count();

  // Stage 4: Separable 2-pass halation bloom + sRGB RGB888 output
  const auto t_hal0 = std::chrono::steady_clock::now();
  out_rgb.width = params_.out_width;
  out_rgb.height = params_.out_height;
  out_rgb.rgb.resize(static_cast<std::size_t>(params_.out_width) * params_.out_height * 3u);

  const int rad = std::max(0, std::min(16, params_.halation_radius));
  const std::vector<float> hw = build_halation_weights(rad, params_.halation_sigma);

  // Horizontal pass on excess highlight (> 0.55 linear)
  parallel_rows(params_.out_height, run_threads, [&](int y0, int y1) {
    for (int oy = y0; oy < y1; ++oy) {
      const std::size_t row_off = static_cast<std::size_t>(oy) * params_.out_width;
      for (int ox = 0; ox < params_.out_width; ++ox) {
        float sr = 0.0f, sg = 0.0f, sb = 0.0f;
        for (int k = -rad; k <= rad; ++k) {
          const int cx = std::max(0, std::min(params_.out_width - 1, ox + k));
          const float w = hw[static_cast<std::size_t>(std::abs(k))];
          const std::size_t sidx = row_off + static_cast<std::size_t>(cx);
          sr += std::max(0.0f, hdr_r_[sidx] - 0.55f) * w;
          sg += std::max(0.0f, hdr_g_[sidx] - 0.55f) * w;
          sb += std::max(0.0f, hdr_b_[sidx] - 0.55f) * w;
        }
        const std::size_t oidx = row_off + static_cast<std::size_t>(ox);
        hal_tmp_r_[oidx] = sr;
        hal_tmp_g_[oidx] = sg;
        hal_tmp_b_[oidx] = sb;
      }
    }
  });

  // Vertical pass + add halation + sRGB pack
  parallel_rows(params_.out_height, run_threads, [&](int y0, int y1) {
    for (int oy = y0; oy < y1; ++oy) {
      const std::size_t row_off = static_cast<std::size_t>(oy) * params_.out_width;
      for (int ox = 0; ox < params_.out_width; ++ox) {
        float br = 0.0f, bg = 0.0f, bb = 0.0f;
        for (int k = -rad; k <= rad; ++k) {
          const int cy = std::max(0, std::min(params_.out_height - 1, oy + k));
          const float w = hw[static_cast<std::size_t>(std::abs(k))];
          const std::size_t sidx = static_cast<std::size_t>(cy) * params_.out_width + static_cast<std::size_t>(ox);
          br += hal_tmp_r_[sidx] * w;
          bg += hal_tmp_g_[sidx] * w;
          bb += hal_tmp_b_[sidx] * w;
        }
        const std::size_t idx = row_off + static_cast<std::size_t>(ox);
        const float r = hdr_r_[idx] + params_.halation_strength * br;
        const float g = hdr_g_[idx] + params_.halation_strength * bg;
        const float b = hdr_b_[idx] + params_.halation_strength * bb;
        out_rgb.rgb[idx * 3u + 0u] = linear_to_srgb_u8(r);
        out_rgb.rgb[idx * 3u + 1u] = linear_to_srgb_u8(g);
        out_rgb.rgb[idx * 3u + 2u] = linear_to_srgb_u8(b);
      }
    }
  });

  const auto t_hal1 = std::chrono::steady_clock::now();
  tm.halation_ms = std::chrono::duration<double, std::milli>(t_hal1 - t_hal0).count();
  tm.total_ms = std::chrono::duration<double, std::milli>(t_hal1 - t_start).count();
  return tm;
}

std::vector<PipelineTiming> NtscCrtPipeline::process_sequence(const std::vector<NesFrame>& frames,
                                                              std::vector<FrameRGB8>& out_frames) {
  if (is_cuda_backend(mode_)) {
    return detail::cuda_process_sequence(cuda_, frames, out_frames);
  }
  out_frames.resize(frames.size());
  std::vector<PipelineTiming> timings;
  timings.reserve(frames.size());
  for (std::size_t i = 0; i < frames.size(); ++i) {
    timings.push_back(process_frame(frames[i], out_frames[i]));
  }
  return timings;
}

FrameRGB8 NtscCrtPipeline::render_raw_rgb(const NesFrame& frame,
                                          int out_width,
                                          int out_height,
                                          float saturation) {
  FrameRGB8 out;
  out.width = out_width;
  out.height = out_height;
  out.rgb.resize(static_cast<std::size_t>(out_width) * out_height * 3u);
  for (int oy = 0; oy < out_height; ++oy) {
    const int sy = (oy * kNesHeight) / out_height;
    for (int ox = 0; ox < out_width; ++ox) {
      const int sx = (ox * kNesWidth) / out_width;
      const std::uint8_t idx = frame.palette_indices[static_cast<std::size_t>(sy) * kNesWidth + sx];
      std::uint8_t r = 0, g = 0, b = 0;
      nes_index_to_ideal_rgb(idx, saturation, r, g, b);
      const std::size_t o = (static_cast<std::size_t>(oy) * out_width + ox) * 3u;
      out.rgb[o + 0u] = r;
      out.rgb[o + 1u] = g;
      out.rgb[o + 2u] = b;
    }
  }
  return out;
}

#if !defined(NTSC_CRT_HAS_CUDA)
namespace detail {
NtscCrtPipeline::CudaImpl* cuda_create(BackendMode, const SignalParams&) { return nullptr; }
void cuda_destroy(NtscCrtPipeline::CudaImpl*) noexcept {}
void cuda_reset_phosphor(NtscCrtPipeline::CudaImpl*) {}
PipelineTiming cuda_process_frame(NtscCrtPipeline::CudaImpl*, const NesFrame&, FrameRGB8&) { return {}; }
std::vector<PipelineTiming> cuda_process_sequence(NtscCrtPipeline::CudaImpl*,
                                                  const std::vector<NesFrame>&,
                                                  std::vector<FrameRGB8>&) {
  return {};
}
} // namespace detail
#endif

} // namespace ntsc_crt
