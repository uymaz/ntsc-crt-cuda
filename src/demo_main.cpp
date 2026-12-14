#include "ntsc_crt/image_io.hpp"
#include "ntsc_crt/pipeline.hpp"
#include "ntsc_crt/test_patterns.hpp"

#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  std::string out_dir = "output";
  if (argc > 1) {
    out_dir = argv[1];
  }

  const ntsc_crt::BackendMode backend = ntsc_crt::cuda_available()
      ? ntsc_crt::BackendMode::CudaSharedTiled
      : ntsc_crt::BackendMode::CpuMulti;

  ntsc_crt::SignalParams params;
  const ntsc_crt::NesFrame card = ntsc_crt::make_nes_test_card(0u);

  // 1. Ideal nearest-neighbor RGB comparison
  const ntsc_crt::FrameRGB8 raw = ntsc_crt::NtscCrtPipeline::render_raw_rgb(
      card, params.out_width, params.out_height, params.chroma_saturation);
  ntsc_crt::write_bmp(out_dir + "/raw_nes.bmp", raw);

  // 2. 1D Notch Filter + CRT (shows dot crawl & rainbow artifacts on 1-px stripes)
  params.demod = ntsc_crt::DemodMode::Notch1D;
  {
    ntsc_crt::NtscCrtPipeline pipe(backend, params);
    ntsc_crt::FrameRGB8 out;
    const auto tm = pipe.process_frame(card, out);
    ntsc_crt::write_bmp(out_dir + "/ntsc_notch_crt.bmp", out);
    std::cout << "Wrote " << out_dir << "/ntsc_notch_crt.bmp (" << tm.total_ms << " ms)\n";
  }

  // 3. 2D 3-line Adaptive Comb Filter + CRT
  params.demod = ntsc_crt::DemodMode::Comb2D;
  {
    ntsc_crt::NtscCrtPipeline pipe(backend, params);
    ntsc_crt::FrameRGB8 out;
    const auto tm = pipe.process_frame(card, out);
    ntsc_crt::write_bmp(out_dir + "/ntsc_comb_crt.bmp", out);
    std::cout << "Wrote " << out_dir << "/ntsc_comb_crt.bmp (" << tm.total_ms << " ms)\n";
  }

  // 4. Multi-frame animated phosphor trails (8 frames)
  {
    ntsc_crt::NtscCrtPipeline pipe(backend, params);
    std::vector<ntsc_crt::NesFrame> seq;
    for (std::uint32_t f = 0; f < 8; ++f) {
      seq.push_back(ntsc_crt::make_animated_nes_frame(f));
    }
    std::vector<ntsc_crt::FrameRGB8> out_seq;
    pipe.process_sequence(seq, out_seq);
    ntsc_crt::write_bmp(out_dir + "/ntsc_crt_trails.bmp", out_seq.back());
    std::cout << "Wrote " << out_dir << "/ntsc_crt_trails.bmp (8-frame phosphor persistence)\n";
  }

  std::cout << "Backend used: " << ntsc_crt::backend_name(backend) << "\n";
  return 0;
}
