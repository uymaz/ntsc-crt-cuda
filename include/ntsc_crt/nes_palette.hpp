#pragma once

#include "ntsc_crt/platform.hpp"

#include <cmath>
#include <cstdint>

namespace ntsc_crt {

// Physical NES 2C02 composite voltage synthesizer and ideal RGB reference.
// Models the 12-phase square-wave chroma generator and 4 luma voltage bands.
struct Nes2C02Level {
  float low = 0.312f;
  float high = 0.312f;
  std::uint8_t hue = 0; // 0 = achromatic, 1..12 = chroma phase
};

CRT_HD CRT_FORCE_INLINE Nes2C02Level nes_2c02_levels(std::uint8_t palette_idx) noexcept {
  const float kBlack = 0.312f;
  const float kSuperBlack = 0.228f;
  const float kLow[4] = {0.228f, 0.312f, 0.552f, 0.880f};
  const float kHigh[4] = {0.612f, 0.844f, 1.076f, 1.100f};

  const std::uint8_t idx = palette_idx & 0x3Fu;
  const std::uint8_t luma = (idx >> 4) & 0x03u;
  const std::uint8_t chroma = idx & 0x0Fu;

  if (chroma >= 14u) {
    return {kBlack, kBlack, 0u};
  }
  if (chroma == 13u) {
    const float v = (luma == 0u) ? kSuperBlack : kBlack;
    return {v, v, 0u};
  }
  if (chroma == 0u) {
    return {kHigh[luma], kHigh[luma], 0u};
  }
  return {kLow[luma], kHigh[luma], chroma};
}

// Evaluates raw 2C02 composite voltage in normalized [0, 1] signal units (black = 0, white = 1).
CRT_HD CRT_FORCE_INLINE float nes_2c02_voltage(std::uint8_t palette_idx, int phase12) noexcept {
  constexpr float kBlack = 0.312f;
  constexpr float kWhite = 1.100f;
  constexpr float kSpan = kWhite - kBlack;

  const Nes2C02Level lv = nes_2c02_levels(palette_idx);
  float raw = lv.high;
  if (lv.hue != 0u) {
    const int p = ((phase12 % 12) + 12) % 12;
    const int shifted = (p - static_cast<int>(lv.hue) + 12) % 12;
    raw = (shifted < 6) ? lv.high : lv.low;
  }
  return (raw - kBlack) / kSpan;
}

CRT_HD CRT_FORCE_INLINE void yuv_to_linear_rgb(float y, float u, float v, float& r, float& g, float& b) noexcept {
  const float sr = clampf(y + 1.13983f * v, 0.0f, 1.0f);
  const float sg = clampf(y - 0.39465f * u - 0.58060f * v, 0.0f, 1.0f);
  const float sb = clampf(y + 2.03211f * u, 0.0f, 1.0f);
  // Decode sRGB-like gamma into linear light for physical CRT phosphor & halation passes.
  r = std::pow(sr, 2.2f);
  g = std::pow(sg, 2.2f);
  b = std::pow(sb, 2.2f);
}

CRT_HD CRT_FORCE_INLINE void nes_index_to_ideal_rgb(std::uint8_t palette_idx,
                                                    float saturation,
                                                    std::uint8_t& out_r,
                                                    std::uint8_t& out_g,
                                                    std::uint8_t& out_b) noexcept {
  float y = 0.0f;
  float u = 0.0f;
  float v = 0.0f;
  for (int p = 0; p < 12; ++p) {
    const float s = nes_2c02_voltage(palette_idx, p);
    const float angle = (static_cast<float>(p) - 5.0f) * (2.0f * kPi / 12.0f);
    y += s / 12.0f;
    u += (s * std::cos(angle)) * (2.0f / 12.0f) * saturation;
    v += (s * std::sin(angle)) * (2.0f / 12.0f) * saturation;
  }
  const float sr = clampf(y + 1.13983f * v, 0.0f, 1.0f);
  const float sg = clampf(y - 0.39465f * u - 0.58060f * v, 0.0f, 1.0f);
  const float sb = clampf(y + 2.03211f * u, 0.0f, 1.0f);
  out_r = static_cast<std::uint8_t>(sr * 255.0f + 0.5f);
  out_g = static_cast<std::uint8_t>(sg * 255.0f + 0.5f);
  out_b = static_cast<std::uint8_t>(sb * 255.0f + 0.5f);
}

} // namespace ntsc_crt
