# ntsc-crt-cuda

[![CI](https://github.com/uymaz/ntsc-crt-cuda/actions/workflows/ci.yml/badge.svg)](https://github.com/uymaz/ntsc-crt-cuda/actions/workflows/ci.yml)

most CRT shaders just slap scanlines and a vignette onto an RGB buffer and call it a day. i wanted to model the actual NES 2C02 composite voltage signal first, decode it with either a 1D notch filter or a 3-line 2D comb filter, and then push that through P22 phosphor decay, an aperture grille, and separable halation bloom. includes a CPU reference path and three CUDA kernel tiers to compare bandwidth vs. shared-memory tiling.

## pipeline stages

1. **2C02 composite encoder (`encode_2c02_sample`)**: generates a 4x-oversampled (`1024x240`) composite signal from `256x240` palette indices using the 2C02's 4 luma levels and 12-phase square-wave chroma generator, rotating `+120°` per scanline and `+120°` per frame, plus optional multipath ghosting and RF noise.
2. **NTSC demodulator (`Notch1D` vs. `Comb2D`)**:
   - `Notch1D`: 7-tap horizontal subcarrier filter, keeping authentic dot crawl and rainbow artifacts on 1-pixel vertical stripes.
   - `Comb2D`: adaptive 3-line comb filter that separates vertical chroma without horizontal luma blur, killing rainbow crosstalk on static patterns and falling back at horizontal edges.
3. **P22 phosphor persistence & CRT scanline upscaler (`eval_crt_pixel`)**: tracks per-channel linear phosphor persistence (`tau_r > tau_g > tau_b`) across frames and renders intensity-dependent Gaussian scanlines, an RGB aperture grille, subtle barrel curvature, and corner vignette.
4. **separable halation bloom**: two-pass Gaussian highlight halo (`linear > 0.55`) packed back to sRGB `RGB888`.

## cuda kernel tiers (`src/cuda_pipeline.cu`)

- **`CudaNaiveGlobal`**: straight global-memory reads across every pass (bandwidth baseline).
- **`CudaSharedTiled`**: `decode_ntsc_shared_kernel` stages 3 scanlines x `(128 + 8)` samples in `__shared__` memory; `halation_h_shared_kernel` and `halation_v_shared_kernel` tile the separable Gaussian blur with `+1` column stride padding (`vr_tile[TILE_H + 2*R][TILE_W + 1]`) to avoid shared-memory bank conflicts.
- **`CudaAsyncStreams`**: pairs 2 `cudaStream_t` streams, pinned `cudaMallocHost` buffers, and `cudaEvent_t` sync at the shared phosphor buffer so frame `N+1` H2D/encode overlaps with frame `N` halation/D2H.

## building & running (CPU reference on macOS / Linux)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNTSC_CRT_ENABLE_CUDA=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure

./build/ntsc_crt_bench --frames 16
./build/ntsc_crt_demo
```

## building & profiling (Windows + NVIDIA CUDA)

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DNTSC_CRT_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --parallel
ctest --test-dir build --output-on-failure

.\build\ntsc_crt_bench.exe --frames 60 --width 1920 --height 1080
.\build\ntsc_crt_demo.exe
```

Nsight Compute comparison between Naive Global and Shared-Memory Tiled kernels:

```powershell
ncu --set full --kernel-name-base demangled -k "regex:(decode_ntsc|halation)_(naive|shared)" -o ntsc_crt_profile .\build\ntsc_crt_bench.exe --frames 4 --width 1920 --height 1080
```

---

clean-room 2C02 composite signal model with synthetic test cards; not affiliated with Nintendo. MIT licensed.
