#pragma once

#include "ntsc_crt/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ntsc_crt {

// Generates a 256x240 NES 2C02 test card showcasing:
// - All 64 NES palette swatches (top)
// - High-frequency 1-px vertical stripes & checkerboards (NTSC dot-crawl / comb-filter test)
// - High-contrast bright sprites & diagonals (CRT beam width & halation bloom test)
inline NesFrame make_nes_test_card(std::uint32_t frame_index = 0) {
  NesFrame f;
  f.frame_index = frame_index;
  f.palette_indices.fill(0x0Fu); // black background

  auto set_px = [&](int x, int y, std::uint8_t c) {
    if (x >= 0 && x < kNesWidth && y >= 0 && y < kNesHeight) {
      f.palette_indices[static_cast<std::size_t>(y) * kNesWidth + x] = c;
    }
  };

  // 1. 4x16 NES palette grid (y: 12..75, x: 16..239)
  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < 16; ++col) {
      const std::uint8_t color = static_cast<std::uint8_t>((row << 4) | col);
      const int x0 = 16 + col * 14;
      const int y0 = 12 + row * 16;
      for (int dy = 1; dy < 15; ++dy) {
        for (int dx = 1; dx < 13; ++dx) {
          set_px(x0 + dx, y0 + dy, color);
        }
      }
    }
  }

  // 2. Vertical 1-px & 2-px stripe patterns (y: 88..135)
  for (int y = 88; y < 136; ++y) {
    for (int x = 16; x < 120; ++x) {
      const bool on = (y < 112) ? ((x & 1) == 0) : (((x >> 1) & 1) == 0);
      set_px(x, y, on ? 0x30u : 0x0Fu);
    }
    // 1-px checkerboard (x: 128..239)
    for (int x = 128; x < 240; ++x) {
      const bool on = ((x ^ y) & 1) == 0;
      set_px(x, y, on ? 0x30u : 0x12u);
    }
  }

  // 3. Saturated color bars & high-contrast halation target (y: 148..224)
  const std::uint8_t bars[6] = {0x16u, 0x28u, 0x2Au, 0x2Cu, 0x12u, 0x24u};
  for (int i = 0; i < 6; ++i) {
    const int x0 = 16 + i * 22;
    for (int y = 148; y < 196; ++y) {
      for (int dx = 0; dx < 20; ++dx) {
        set_px(x0 + dx, y, bars[i]);
      }
    }
  }

  // 4. Crisp white & cyan geometric shapes on pure black (halation + scanline test)
  for (int r = 0; r < 24; ++r) {
    set_px(180 + r, 152 + r, 0x30u);
    set_px(204 - r, 152 + r, 0x2Cu);
    set_px(180 + r, 190, 0x27u);
  }
  for (int y = 204; y < 224; ++y) {
    for (int x = 16; x < 240; ++x) {
      if (((x - 16) % 16) < 8) {
        set_px(x, y, (y % 2 == 0) ? 0x30u : 0x10u);
      }
    }
  }

  return f;
}

// Generates an animated NES frame with moving bright sprites for phosphor trail testing.
inline NesFrame make_animated_nes_frame(std::uint32_t frame_index) {
  NesFrame f;
  f.frame_index = frame_index;
  f.palette_indices.fill(0x0Fu);

  auto set_px = [&](int x, int y, std::uint8_t c) {
    if (x >= 0 && x < kNesWidth && y >= 0 && y < kNesHeight) {
      f.palette_indices[static_cast<std::size_t>(y) * kNesWidth + x] = c;
    }
  };

  // Subtle dark-blue grid backdrop
  for (int y = 0; y < kNesHeight; ++y) {
    for (int x = 0; x < kNesWidth; ++x) {
      if ((x % 32 == 0 || y % 32 == 0) && ((x + y) % 4 == 0)) {
        set_px(x, y, 0x01u);
      }
    }
  }

  // Sweeping bright white/red/cyan sprites leaving phosphor trails
  const int cx = 24 + static_cast<int>((frame_index * 11u) % 208u);
  const int cy = 120 + static_cast<int>(std::sin(static_cast<float>(frame_index) * 0.35f) * 65.0f);
  for (int dy = -6; dy <= 6; ++dy) {
    for (int dx = -6; dx <= 6; ++dx) {
      if (dx * dx + dy * dy <= 36) {
        const std::uint8_t c = (dx * dx + dy * dy <= 10) ? 0x30u : 0x16u;
        set_px(cx + dx, cy + dy, c);
      }
    }
  }

  const int bx = 230 - static_cast<int>((frame_index * 8u) % 204u);
  const int by = 60 + static_cast<int>(std::cos(static_cast<float>(frame_index) * 0.45f) * 35.0f);
  for (int dy = -5; dy <= 5; ++dy) {
    for (int dx = -5; dx <= 5; ++dx) {
      set_px(bx + dx, by + dy, (std::abs(dx) <= 2 && std::abs(dy) <= 2) ? 0x30u : 0x2Cu);
    }
  }

  // Moving 1-px vertical stripe bar near bottom
  const int bar_x = 16 + static_cast<int>((frame_index * 5u) % 140u);
  for (int y = 198; y < 224; ++y) {
    for (int x = bar_x; x < bar_x + 64; ++x) {
      set_px(x, y, (x & 1) ? 0x30u : 0x12u);
    }
  }

  return f;
}

} // namespace ntsc_crt
