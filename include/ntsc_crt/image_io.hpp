#pragma once

#include "ntsc_crt/types.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace ntsc_crt {

inline bool write_ppm(const std::string& path, const FrameRGB8& frame) {
  if (frame.width <= 0 || frame.height <= 0 ||
      frame.rgb.size() != static_cast<std::size_t>(frame.width) * frame.height * 3u) {
    return false;
  }
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path());
  }
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) return false;
  ofs << "P6\n" << frame.width << " " << frame.height << "\n255\n";
  ofs.write(reinterpret_cast<const char*>(frame.rgb.data()),
            static_cast<std::streamsize>(frame.rgb.size()));
  return ofs.good();
}

// Writes an uncompressed 24-bit BGR BMP file (top-down via negative height).
inline bool write_bmp(const std::string& path, const FrameRGB8& frame) {
  if (frame.width <= 0 || frame.height <= 0 ||
      frame.rgb.size() != static_cast<std::size_t>(frame.width) * frame.height * 3u) {
    return false;
  }
  const std::filesystem::path p(path);
  if (p.has_parent_path()) {
    std::filesystem::create_directories(p.parent_path());
  }
  std::ofstream ofs(path, std::ios::binary);
  if (!ofs) return false;

  const std::uint32_t w = static_cast<std::uint32_t>(frame.width);
  const std::uint32_t h = static_cast<std::uint32_t>(frame.height);
  const std::uint32_t row_bytes = w * 3u;
  const std::uint32_t row_stride = (row_bytes + 3u) & ~3u;
  const std::uint32_t pixel_bytes = row_stride * h;
  const std::uint32_t file_size = 54u + pixel_bytes;

  auto put16 = [&](std::uint16_t v) {
    const char b[2] = {static_cast<char>(v & 0xFFu), static_cast<char>((v >> 8) & 0xFFu)};
    ofs.write(b, 2);
  };
  auto put32 = [&](std::uint32_t v) {
    const char b[4] = {
        static_cast<char>(v & 0xFFu),
        static_cast<char>((v >> 8) & 0xFFu),
        static_cast<char>((v >> 16) & 0xFFu),
        static_cast<char>((v >> 24) & 0xFFu),
    };
    ofs.write(b, 4);
  };

  // BITMAPFILEHEADER (14 bytes)
  ofs.write("BM", 2);
  put32(file_size);
  put16(0);
  put16(0);
  put32(54u);

  // BITMAPINFOHEADER (40 bytes)
  put32(40u);
  put32(w);
  put32(static_cast<std::uint32_t>(-static_cast<std::int32_t>(h))); // top-down
  put16(1);
  put16(24);
  put32(0);
  put32(pixel_bytes);
  put32(2835u);
  put32(2835u);
  put32(0);
  put32(0);

  std::vector<std::uint8_t> row_buf(row_stride, 0u);
  for (std::uint32_t y = 0; y < h; ++y) {
    const std::uint8_t* src = frame.rgb.data() + static_cast<std::size_t>(y) * row_bytes;
    for (std::uint32_t x = 0; x < w; ++x) {
      row_buf[x * 3u + 0u] = src[x * 3u + 2u]; // B
      row_buf[x * 3u + 1u] = src[x * 3u + 1u]; // G
      row_buf[x * 3u + 2u] = src[x * 3u + 0u]; // R
    }
    ofs.write(reinterpret_cast<const char*>(row_buf.data()), static_cast<std::streamsize>(row_stride));
  }
  return ofs.good();
}

} // namespace ntsc_crt
