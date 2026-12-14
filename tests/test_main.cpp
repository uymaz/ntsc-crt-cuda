#include "ntsc_crt/image_io.hpp"
#include "ntsc_crt/nes_palette.hpp"
#include "ntsc_crt/pipeline.hpp"
#include "ntsc_crt/test_patterns.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                          \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << " — " #cond " is false\n";         \
      ++g_failures;                                                                                \
    }                                                                                              \
  } while (false)

void test_2c02_voltage_and_phase_wrap() {
  // White ($30) should be near 1.0, Black ($0F) near 0.0
  const float white = ntsc_crt::nes_2c02_voltage(0x30u, 0);
  const float black = ntsc_crt::nes_2c02_voltage(0x0Fu, 0);
  EXPECT_TRUE(white > 0.99f && white <= 1.01f);
  EXPECT_TRUE(std::fabs(black) < 1e-5f);

  // 3-frame phase cycle wraps back cleanly
  EXPECT_TRUE(ntsc_crt::sample_phase12(17, 42, 0u) == ntsc_crt::sample_phase12(17, 42, 3u));
  EXPECT_TRUE(ntsc_crt::sample_phase12(17, 42, 0u) != ntsc_crt::sample_phase12(17, 42, 1u));
}

void test_solid_color_fidelity_and_comb_crosstalk() {
  ntsc_crt::SignalParams params;
  params.rf_noise_sigma = 0.0f;
  params.ghost_gain = 0.0f;
  params.aperture_grille = 0.0f;
  params.curvature_k1 = 0.0f;
  params.vignette_strength = 0.0f;
  params.halation_strength = 0.0f;
  params.out_width = 512;
  params.out_height = 240;

  // Solid red ($16) under Comb2D should have R > G and R > B in the center
  {
    ntsc_crt::NesFrame red_frame;
    red_frame.palette_indices.fill(0x16u);
    params.demod = ntsc_crt::DemodMode::Comb2D;
    ntsc_crt::NtscCrtPipeline pipe(ntsc_crt::BackendMode::CpuSingle, params);
    ntsc_crt::FrameRGB8 out;
    pipe.process_frame(red_frame, out);
    const std::size_t mid = (120u * 512u + 256u) * 3u;
    EXPECT_TRUE(out.rgb[mid + 0u] > out.rgb[mid + 1u] + 40);
    EXPECT_TRUE(out.rgb[mid + 0u] > out.rgb[mid + 2u] + 40);
  }

  // On 1-px vertical B/W stripes, Comb2D must have much lower chroma crosstalk |R - B| than Notch1D
  ntsc_crt::NesFrame stripe_frame;
  for (int y = 0; y < ntsc_crt::kNesHeight; ++y) {
    for (int x = 0; x < ntsc_crt::kNesWidth; ++x) {
      stripe_frame.palette_indices[static_cast<std::size_t>(y) * ntsc_crt::kNesWidth + x] =
          (x & 1) ? 0x30u : 0x0Fu;
    }
  }

  auto measure_chroma_leak = [&](ntsc_crt::DemodMode mode) -> double {
    params.demod = mode;
    ntsc_crt::NtscCrtPipeline pipe(ntsc_crt::BackendMode::CpuSingle, params);
    ntsc_crt::FrameRGB8 out;
    pipe.process_frame(stripe_frame, out);
    double sum_diff = 0.0;
    int cnt = 0;
    for (int y = 20; y < 220; ++y) {
      for (int x = 40; x < 472; ++x) {
        const std::size_t idx = (static_cast<std::size_t>(y) * 512u + x) * 3u;
        const int r = out.rgb[idx + 0u];
        const int g = out.rgb[idx + 1u];
        const int b = out.rgb[idx + 2u];
        sum_diff += std::abs(r - g) + std::abs(g - b) + std::abs(r - b);
        ++cnt;
      }
    }
    return sum_diff / static_cast<double>(cnt);
  };

  const double leak_notch = measure_chroma_leak(ntsc_crt::DemodMode::Notch1D);
  const double leak_comb = measure_chroma_leak(ntsc_crt::DemodMode::Comb2D);
  EXPECT_TRUE(leak_notch > 15.0);
  EXPECT_TRUE(leak_comb < leak_notch * 0.15);
}

void test_phosphor_decay_monotonic() {
  ntsc_crt::SignalParams params;
  params.rf_noise_sigma = 0.0f;
  params.out_width = 256;
  params.out_height = 240;
  params.phosphor_tau_r = 2.0f;
  params.phosphor_tau_g = 1.5f;
  params.phosphor_tau_b = 1.0f;

  ntsc_crt::NtscCrtPipeline pipe(ntsc_crt::BackendMode::CpuSingle, params);
  ntsc_crt::NesFrame white;
  white.palette_indices.fill(0x30u);
  ntsc_crt::NesFrame black;
  black.palette_indices.fill(0x0Fu);

  ntsc_crt::FrameRGB8 f0, f1, f2;
  pipe.process_frame(white, f0);
  black.frame_index = 1;
  pipe.process_frame(black, f1);
  black.frame_index = 2;
  pipe.process_frame(black, f2);

  const std::size_t mid = (120u * 256u + 128u) * 3u;
  EXPECT_TRUE(f0.rgb[mid] > f1.rgb[mid]);
  EXPECT_TRUE(f1.rgb[mid] > f2.rgb[mid]);
  EXPECT_TRUE(f2.rgb[mid] > 0);
  // Red phosphor decays slowest (tau_r > tau_b)
  EXPECT_TRUE(f1.rgb[mid + 0u] > f1.rgb[mid + 2u]);
}

void test_single_vs_multi_parity_and_image_io() {
  const ntsc_crt::NesFrame card = ntsc_crt::make_nes_test_card(1u);
  for (auto mode : {ntsc_crt::DemodMode::Notch1D, ntsc_crt::DemodMode::Comb2D}) {
    ntsc_crt::SignalParams params;
    params.demod = mode;
    ntsc_crt::NtscCrtPipeline p1(ntsc_crt::BackendMode::CpuSingle, params, 1);
    ntsc_crt::NtscCrtPipeline p4(ntsc_crt::BackendMode::CpuMulti, params, 4);

    ntsc_crt::FrameRGB8 o1, o4;
    p1.process_frame(card, o1);
    p4.process_frame(card, o4);
    EXPECT_TRUE(o1.width == o4.width && o1.height == o4.height);
    EXPECT_TRUE(o1.rgb == o4.rgb);

    if (mode == ntsc_crt::DemodMode::Comb2D) {
      const std::string tmp_bmp = "/tmp/ntsc_crt_test.bmp";
      const std::string tmp_ppm = "/tmp/ntsc_crt_test.ppm";
      EXPECT_TRUE(ntsc_crt::write_bmp(tmp_bmp, o1));
      EXPECT_TRUE(ntsc_crt::write_ppm(tmp_ppm, o1));
      const auto bmp_size = std::filesystem::file_size(tmp_bmp);
      EXPECT_TRUE(bmp_size == 54u + static_cast<std::uintmax_t>(o1.width) * o1.height * 3u);
      std::filesystem::remove(tmp_bmp);
      std::filesystem::remove(tmp_ppm);
    }
  }
}

} // namespace

int main() {
  test_2c02_voltage_and_phase_wrap();
  test_solid_color_fidelity_and_comb_crosstalk();
  test_phosphor_decay_monotonic();
  test_single_vs_multi_parity_and_image_io();

  if (g_failures == 0) {
    std::cout << "All ntsc_crt tests PASSED.\n";
    return 0;
  }
  std::cerr << g_failures << " test failure(s).\n";
  return 1;
}
