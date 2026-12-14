#include "ntsc_crt/pipeline.hpp"
#include "ntsc_crt/test_patterns.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

double compute_rmse(const ntsc_crt::FrameRGB8& a, const ntsc_crt::FrameRGB8& b) {
  if (a.rgb.size() != b.rgb.size() || a.rgb.empty()) return 999.0;
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < a.rgb.size(); ++i) {
    const double d = static_cast<double>(a.rgb[i]) - static_cast<double>(b.rgb[i]);
    sum_sq += d * d;
  }
  return std::sqrt(sum_sq / static_cast<double>(a.rgb.size()));
}

void print_usage() {
  std::cout << "Usage: ntsc_crt_bench [--frames N] [--width W] [--height H] [--threads T] [--mode notch|comb]\n";
}

} // namespace

int main(int argc, char** argv) {
  int num_frames = 16;
  int threads = 0;
  ntsc_crt::SignalParams params;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--frames" && i + 1 < argc) {
      num_frames = std::stoi(argv[++i]);
    } else if (arg == "--width" && i + 1 < argc) {
      params.out_width = std::stoi(argv[++i]);
    } else if (arg == "--height" && i + 1 < argc) {
      params.out_height = std::stoi(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      threads = std::stoi(argv[++i]);
    } else if (arg == "--mode" && i + 1 < argc) {
      const std::string m = argv[++i];
      params.demod = (m == "notch") ? ntsc_crt::DemodMode::Notch1D : ntsc_crt::DemodMode::Comb2D;
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    }
  }

  std::vector<ntsc_crt::NesFrame> frames;
  frames.reserve(static_cast<std::size_t>(num_frames));
  for (int f = 0; f < num_frames; ++f) {
    frames.push_back(ntsc_crt::make_animated_nes_frame(static_cast<std::uint32_t>(f)));
  }

  auto run_mode = [&](ntsc_crt::BackendMode mode, std::vector<ntsc_crt::FrameRGB8>& out) -> double {
    ntsc_crt::NtscCrtPipeline pipe(mode, params, threads);
    const auto t0 = std::chrono::steady_clock::now();
    pipe.process_sequence(frames, out);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  std::vector<ntsc_crt::FrameRGB8> ref_out;
  const double base_ms = run_mode(ntsc_crt::BackendMode::CpuSingle, ref_out);

  struct Row {
    std::string name;
    double ms;
    double rmse;
  };
  std::vector<Row> rows;
  rows.push_back({"CPU Single", base_ms, 0.0});

  auto bench_candidate = [&](ntsc_crt::BackendMode mode) {
    std::vector<ntsc_crt::FrameRGB8> cand_out;
    const double ms = run_mode(mode, cand_out);
    const double rmse = compute_rmse(ref_out.back(), cand_out.back());
    rows.push_back({ntsc_crt::backend_name(mode), ms, rmse});
  };

  bench_candidate(ntsc_crt::BackendMode::CpuMulti);
  if (ntsc_crt::cuda_available()) {
    bench_candidate(ntsc_crt::BackendMode::CudaNaiveGlobal);
    bench_candidate(ntsc_crt::BackendMode::CudaSharedTiled);
    bench_candidate(ntsc_crt::BackendMode::CudaAsyncStreams);
  }

  std::cout << "Output: " << params.out_width << "x" << params.out_height
            << " | Frames: " << num_frames
            << " | Demod: " << (params.demod == ntsc_crt::DemodMode::Comb2D ? "Comb2D" : "Notch1D")
            << " | CUDA: " << (ntsc_crt::cuda_available() ? "enabled" : "disabled") << "\n\n";
  std::cout << "| Backend | Total (ms) | ms / frame | FPS | Speedup vs 1T | RMSE vs 1T |\n";
  std::cout << "|---|---:|---:|---:|---:|---:|\n";
  std::cout << std::fixed << std::setprecision(2);
  for (const auto& r : rows) {
    const double per_frame = r.ms / static_cast<double>(num_frames);
    const double fps = (r.ms > 0.0) ? (static_cast<double>(num_frames) * 1000.0 / r.ms) : 0.0;
    const double speedup = (r.ms > 0.0) ? (base_ms / r.ms) : 0.0;
    std::cout << "| " << r.name << " | " << r.ms << " | " << per_frame << " | " << fps
              << " | " << speedup << "x | " << std::setprecision(4) << r.rmse
              << std::setprecision(2) << " |\n";
  }
  return 0;
}
