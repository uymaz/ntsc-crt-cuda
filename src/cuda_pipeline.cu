#include "ntsc_crt/pipeline.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ntsc_crt {

#define CRT_CUDA_CHECK(expr)                                                                     \
  do {                                                                                           \
    const cudaError_t err__ = (expr);                                                            \
    if (err__ != cudaSuccess) {                                                                  \
      throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +                  \
                               std::to_string(__LINE__) + " — " + cudaGetErrorString(err__));    \
    }                                                                                            \
  } while (false)

namespace {

__constant__ float d_hal_weights[17];

__device__ __forceinline__ std::uint8_t dev_linear_to_srgb_u8(float v) noexcept {
  const float c = clampf(v, 0.0f, 1.0f);
  const float s = powf(c, 1.0f / 2.2f);
  return static_cast<std::uint8_t>(lrintf(s * 255.0f));
}

__global__ void encode_ntsc_kernel(const std::uint8_t* __restrict__ palette_indices,
                                   float* __restrict__ composite,
                                   std::uint32_t frame_index,
                                   SignalParams params) {
  const int sx = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (sx >= kCompositeWidth || y >= kNesHeight) return;
  composite[y * kCompositeWidth + sx] = encode_2c02_sample(palette_indices, sx, y, frame_index, params);
}

// Tier 1: Naive global-memory NTSC demodulation + phosphor update
__global__ void decode_ntsc_naive_kernel(const float* __restrict__ composite,
                                         float* __restrict__ ph_r,
                                         float* __restrict__ ph_g,
                                         float* __restrict__ ph_b,
                                         std::uint32_t frame_index,
                                         SignalParams params,
                                         float decay_r,
                                         float decay_g,
                                         float decay_b) {
  const int sx = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (sx >= kCompositeWidth || y >= kNesHeight) return;

  const int yp = (y > 0) ? (y - 1) : 0;
  const int yn = (y + 1 < kNesHeight) ? (y + 1) : (kNesHeight - 1);
  const float* row_prev = composite + yp * kCompositeWidth;
  const float* row_curr = composite + y * kCompositeWidth;
  const float* row_next = composite + yn * kCompositeWidth;

  float r = 0.0f, g = 0.0f, b = 0.0f;
  decode_sample_from_rows(row_prev, row_curr, row_next, sx, kCompositeWidth, sx, y, frame_index, params, r, g, b);

  const int idx = y * kCompositeWidth + sx;
  ph_r[idx] = fmaxf(r, ph_r[idx] * decay_r);
  ph_g[idx] = fmaxf(g, ph_g[idx] * decay_g);
  ph_b[idx] = fmaxf(b, ph_b[idx] * decay_b);
}

// Tier 2: Shared-memory tiled 3-line comb/notch decoder
__global__ void decode_ntsc_shared_kernel(const float* __restrict__ composite,
                                          float* __restrict__ ph_r,
                                          float* __restrict__ ph_g,
                                          float* __restrict__ ph_b,
                                          std::uint32_t frame_index,
                                          SignalParams params,
                                          float decay_r,
                                          float decay_g,
                                          float decay_b) {
  constexpr int kTileW = 128;
  constexpr int kHalo = 4;
  constexpr int kSharedW = kTileW + 2 * kHalo; // 136
  __shared__ float tile[3][kSharedW];

  const int tx = threadIdx.x;
  const int y = blockIdx.y;
  const int base_x = blockIdx.x * kTileW;
  const int yp = (y > 0) ? (y - 1) : 0;
  const int yn = (y + 1 < kNesHeight) ? (y + 1) : (kNesHeight - 1);

  for (int i = tx; i < kSharedW; i += kTileW) {
    const int gx = base_x + i - kHalo;
    const int cx = (gx < 0) ? 0 : (gx >= kCompositeWidth ? (kCompositeWidth - 1) : gx);
    tile[0][i] = composite[yp * kCompositeWidth + cx];
    tile[1][i] = composite[y * kCompositeWidth + cx];
    tile[2][i] = composite[yn * kCompositeWidth + cx];
  }
  __syncthreads();

  const int sx = base_x + tx;
  if (sx >= kCompositeWidth || y >= kNesHeight) return;

  float r = 0.0f, g = 0.0f, b = 0.0f;
  decode_sample_from_rows(
      tile[0], tile[1], tile[2], tx + kHalo, kSharedW, sx, y, frame_index, params, r, g, b);

  const int idx = y * kCompositeWidth + sx;
  ph_r[idx] = fmaxf(r, ph_r[idx] * decay_r);
  ph_g[idx] = fmaxf(g, ph_g[idx] * decay_g);
  ph_b[idx] = fmaxf(b, ph_b[idx] * decay_b);
}

__global__ void crt_upscale_kernel(const float* __restrict__ ph_r,
                                   const float* __restrict__ ph_g,
                                   const float* __restrict__ ph_b,
                                   float* __restrict__ hdr_r,
                                   float* __restrict__ hdr_g,
                                   float* __restrict__ hdr_b,
                                   SignalParams params) {
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= params.out_width || oy >= params.out_height) return;

  float r = 0.0f, g = 0.0f, b = 0.0f;
  eval_crt_pixel(ph_r, ph_g, ph_b, ox, oy, params, r, g, b);
  const int idx = oy * params.out_width + ox;
  hdr_r[idx] = r;
  hdr_g[idx] = g;
  hdr_b[idx] = b;
}

__global__ void halation_h_naive_kernel(const float* __restrict__ hdr_r,
                                        const float* __restrict__ hdr_g,
                                        const float* __restrict__ hdr_b,
                                        float* __restrict__ tmp_r,
                                        float* __restrict__ tmp_g,
                                        float* __restrict__ tmp_b,
                                        int width,
                                        int height,
                                        int rad) {
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= width || oy >= height) return;

  const int row_off = oy * width;
  float sr = 0.0f, sg = 0.0f, sb = 0.0f;
  for (int k = -rad; k <= rad; ++k) {
    const int cx = (ox + k < 0) ? 0 : (ox + k >= width ? (width - 1) : (ox + k));
    const float w = d_hal_weights[k < 0 ? -k : k];
    const int sidx = row_off + cx;
    sr += fmaxf(0.0f, hdr_r[sidx] - 0.55f) * w;
    sg += fmaxf(0.0f, hdr_g[sidx] - 0.55f) * w;
    sb += fmaxf(0.0f, hdr_b[sidx] - 0.55f) * w;
  }
  const int oidx = row_off + ox;
  tmp_r[oidx] = sr;
  tmp_g[oidx] = sg;
  tmp_b[oidx] = sb;
}

__global__ void halation_v_naive_kernel(const float* __restrict__ tmp_r,
                                        const float* __restrict__ tmp_g,
                                        const float* __restrict__ tmp_b,
                                        const float* __restrict__ hdr_r,
                                        const float* __restrict__ hdr_g,
                                        const float* __restrict__ hdr_b,
                                        std::uint8_t* __restrict__ out_rgb,
                                        int width,
                                        int height,
                                        int rad,
                                        float strength) {
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= width || oy >= height) return;

  float br = 0.0f, bg = 0.0f, bb = 0.0f;
  for (int k = -rad; k <= rad; ++k) {
    const int cy = (oy + k < 0) ? 0 : (oy + k >= height ? (height - 1) : (oy + k));
    const float w = d_hal_weights[k < 0 ? -k : k];
    const int sidx = cy * width + ox;
    br += tmp_r[sidx] * w;
    bg += tmp_g[sidx] * w;
    bb += tmp_b[sidx] * w;
  }
  const int idx = oy * width + ox;
  out_rgb[idx * 3 + 0] = dev_linear_to_srgb_u8(hdr_r[idx] + strength * br);
  out_rgb[idx * 3 + 1] = dev_linear_to_srgb_u8(hdr_g[idx] + strength * bg);
  out_rgb[idx * 3 + 2] = dev_linear_to_srgb_u8(hdr_b[idx] + strength * bb);
}

__global__ void halation_h_shared_kernel(const float* __restrict__ hdr_r,
                                         const float* __restrict__ hdr_g,
                                         const float* __restrict__ hdr_b,
                                         float* __restrict__ tmp_r,
                                         float* __restrict__ tmp_g,
                                         float* __restrict__ tmp_b,
                                         int width,
                                         int height,
                                         int rad) {
  constexpr int kTileW = 128;
  constexpr int kMaxR = 16;
  constexpr int kSharedW = kTileW + 2 * kMaxR;
  __shared__ float sr_tile[kSharedW];
  __shared__ float sg_tile[kSharedW];
  __shared__ float sb_tile[kSharedW];

  const int tx = threadIdx.x;
  const int oy = blockIdx.y;
  const int base_x = blockIdx.x * kTileW;
  const int row_off = oy * width;

  for (int i = tx; i < kTileW + 2 * rad; i += kTileW) {
    const int gx = base_x + i - rad;
    const int cx = (gx < 0) ? 0 : (gx >= width ? (width - 1) : gx);
    const int sidx = row_off + cx;
    sr_tile[i] = fmaxf(0.0f, hdr_r[sidx] - 0.55f);
    sg_tile[i] = fmaxf(0.0f, hdr_g[sidx] - 0.55f);
    sb_tile[i] = fmaxf(0.0f, hdr_b[sidx] - 0.55f);
  }
  __syncthreads();

  const int ox = base_x + tx;
  if (ox >= width || oy >= height) return;

  float sr = 0.0f, sg = 0.0f, sb = 0.0f;
  const int center = tx + rad;
  for (int k = -rad; k <= rad; ++k) {
    const float w = d_hal_weights[k < 0 ? -k : k];
    sr += sr_tile[center + k] * w;
    sg += sg_tile[center + k] * w;
    sb += sb_tile[center + k] * w;
  }
  const int oidx = row_off + ox;
  tmp_r[oidx] = sr;
  tmp_g[oidx] = sg;
  tmp_b[oidx] = sb;
}

__global__ void halation_v_shared_kernel(const float* __restrict__ tmp_r,
                                         const float* __restrict__ tmp_g,
                                         const float* __restrict__ tmp_b,
                                         const float* __restrict__ hdr_r,
                                         const float* __restrict__ hdr_g,
                                         const float* __restrict__ hdr_b,
                                         std::uint8_t* __restrict__ out_rgb,
                                         int width,
                                         int height,
                                         int rad,
                                         float strength) {
  constexpr int kTileW = 32;
  constexpr int kTileH = 16;
  constexpr int kMaxR = 16;
  // +1 column stride padding prevents shared-memory bank conflicts.
  __shared__ float vr_tile[kTileH + 2 * kMaxR][kTileW + 1];
  __shared__ float vg_tile[kTileH + 2 * kMaxR][kTileW + 1];
  __shared__ float vb_tile[kTileH + 2 * kMaxR][kTileW + 1];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int ox = blockIdx.x * kTileW + tx;
  const int base_y = blockIdx.y * kTileH;
  const int cx = (ox < width) ? ox : (width - 1);

  const int tile_rows = kTileH + 2 * rad;
  for (int r = ty; r < tile_rows; r += kTileH) {
    const int gy = base_y + r - rad;
    const int cy = (gy < 0) ? 0 : (gy >= height ? (height - 1) : gy);
    const int sidx = cy * width + cx;
    vr_tile[r][tx] = tmp_r[sidx];
    vg_tile[r][tx] = tmp_g[sidx];
    vb_tile[r][tx] = tmp_b[sidx];
  }
  __syncthreads();

  const int oy = base_y + ty;
  if (ox >= width || oy >= height) return;

  float br = 0.0f, bg = 0.0f, bb = 0.0f;
  const int cy_local = ty + rad;
  for (int k = -rad; k <= rad; ++k) {
    const float w = d_hal_weights[k < 0 ? -k : k];
    br += vr_tile[cy_local + k][tx] * w;
    bg += vg_tile[cy_local + k][tx] * w;
    bb += vb_tile[cy_local + k][tx] * w;
  }
  const int idx = oy * width + ox;
  out_rgb[idx * 3 + 0] = dev_linear_to_srgb_u8(hdr_r[idx] + strength * br);
  out_rgb[idx * 3 + 1] = dev_linear_to_srgb_u8(hdr_g[idx] + strength * bg);
  out_rgb[idx * 3 + 2] = dev_linear_to_srgb_u8(hdr_b[idx] + strength * bb);
}

} // namespace

struct NtscCrtPipeline::CudaImpl {
  BackendMode mode = BackendMode::CudaSharedTiled;
  SignalParams params{};
  int rad = 6;

  // Double-buffered slots [0..1] for CudaAsyncStreams (slot 0 only for sync modes)
  std::uint8_t* d_palette[2]{};
  float* d_composite[2]{};
  float* d_ph_r = nullptr;
  float* d_ph_g = nullptr;
  float* d_ph_b = nullptr;
  float* d_hdr_r[2]{};
  float* d_hdr_g[2]{};
  float* d_hdr_b[2]{};
  float* d_hal_r[2]{};
  float* d_hal_g[2]{};
  float* d_hal_b[2]{};
  std::uint8_t* d_out_rgb[2]{};

  std::uint8_t* h_pinned_in[2]{};
  std::uint8_t* h_pinned_out[2]{};

  cudaStream_t streams[2]{};
  cudaEvent_t phosphor_done[2]{};

  ~CudaImpl() {
    for (int i = 0; i < 2; ++i) {
      if (phosphor_done[i]) cudaEventDestroy(phosphor_done[i]);
      if (streams[i]) cudaStreamDestroy(streams[i]);
      if (h_pinned_in[i]) cudaFreeHost(h_pinned_in[i]);
      if (h_pinned_out[i]) cudaFreeHost(h_pinned_out[i]);
      if (d_palette[i]) cudaFree(d_palette[i]);
      if (d_composite[i]) cudaFree(d_composite[i]);
      if (d_hdr_r[i]) cudaFree(d_hdr_r[i]);
      if (d_hdr_g[i]) cudaFree(d_hdr_g[i]);
      if (d_hdr_b[i]) cudaFree(d_hdr_b[i]);
      if (d_hal_r[i]) cudaFree(d_hal_r[i]);
      if (d_hal_g[i]) cudaFree(d_hal_g[i]);
      if (d_hal_b[i]) cudaFree(d_hal_b[i]);
      if (d_out_rgb[i]) cudaFree(d_out_rgb[i]);
    }
    if (d_ph_r) cudaFree(d_ph_r);
    if (d_ph_g) cudaFree(d_ph_g);
    if (d_ph_b) cudaFree(d_ph_b);
  }
};

namespace detail {

NtscCrtPipeline::CudaImpl* cuda_create(BackendMode mode, const SignalParams& params) {
  auto* impl = new NtscCrtPipeline::CudaImpl();
  impl->mode = mode;
  impl->params = params;
  impl->rad = std::max(0, std::min(16, params.halation_radius));

  // Upload halation Gaussian weights to constant memory
  float hw[17]{};
  const float s2 = 2.0f * params.halation_sigma * params.halation_sigma;
  float sum = 0.0f;
  for (int k = 0; k <= impl->rad; ++k) {
    const float v = std::exp(-(static_cast<float>(k * k)) / s2);
    hw[k] = v;
    sum += (k == 0) ? v : (2.0f * v);
  }
  for (int k = 0; k <= impl->rad; ++k) hw[k] /= sum;
  CRT_CUDA_CHECK(cudaMemcpyToSymbol(d_hal_weights, hw, sizeof(hw)));

  const std::size_t pal_bytes = static_cast<std::size_t>(kNesWidth) * kNesHeight;
  const std::size_t comp_bytes = static_cast<std::size_t>(kCompositeWidth) * kNesHeight * sizeof(float);
  const std::size_t hdr_bytes = static_cast<std::size_t>(params.out_width) * params.out_height * sizeof(float);
  const std::size_t rgb_bytes = static_cast<std::size_t>(params.out_width) * params.out_height * 3u;

  CRT_CUDA_CHECK(cudaMalloc(&impl->d_ph_r, comp_bytes));
  CRT_CUDA_CHECK(cudaMalloc(&impl->d_ph_g, comp_bytes));
  CRT_CUDA_CHECK(cudaMalloc(&impl->d_ph_b, comp_bytes));
  CRT_CUDA_CHECK(cudaMemset(impl->d_ph_r, 0, comp_bytes));
  CRT_CUDA_CHECK(cudaMemset(impl->d_ph_g, 0, comp_bytes));
  CRT_CUDA_CHECK(cudaMemset(impl->d_ph_b, 0, comp_bytes));

  const int slots = (mode == BackendMode::CudaAsyncStreams) ? 2 : 1;
  for (int s = 0; s < slots; ++s) {
    CRT_CUDA_CHECK(cudaMalloc(&impl->d_palette[s], pal_bytes));
    CRT_CUDA_CHECK(cudaMalloc(&impl->d_composite[s], comp_bytes));
    CRT_CUDA_CHECK(cudaMalloc(&impl->d_hdr_r[s], hdr_bytes));
    CRT_CUDA_CHECK(cudaMalloc(&impl->d_hdr_g[s], hdr_bytes));
    CRT_CUDA_CHECK(cudaMalloc(&impl->d_hdr_b[s], hdr_bytes));
    CRT_CUDA_CHECK(cudaMalloc(&impl->d_hal_r[s], hdr_bytes));
    CRT_CUDA_CHECK(cudaMalloc(&impl->d_hal_g[s], hdr_bytes));
    CRT_CUDA_CHECK(cudaMalloc(&impl->d_hal_b[s], hdr_bytes));
    CRT_CUDA_CHECK(cudaMalloc(&impl->d_out_rgb[s], rgb_bytes));
  }

  if (mode == BackendMode::CudaAsyncStreams) {
    for (int s = 0; s < 2; ++s) {
      CRT_CUDA_CHECK(cudaMallocHost(&impl->h_pinned_in[s], pal_bytes));
      CRT_CUDA_CHECK(cudaMallocHost(&impl->h_pinned_out[s], rgb_bytes));
      CRT_CUDA_CHECK(cudaStreamCreate(&impl->streams[s]));
      CRT_CUDA_CHECK(cudaEventCreateWithFlags(&impl->phosphor_done[s], cudaEventDisableTiming));
    }
  }
  return impl;
}

void cuda_destroy(NtscCrtPipeline::CudaImpl* impl) noexcept {
  delete impl;
}

void cuda_reset_phosphor(NtscCrtPipeline::CudaImpl* impl) {
  const std::size_t comp_bytes = static_cast<std::size_t>(kCompositeWidth) * kNesHeight * sizeof(float);
  CRT_CUDA_CHECK(cudaMemset(impl->d_ph_r, 0, comp_bytes));
  CRT_CUDA_CHECK(cudaMemset(impl->d_ph_g, 0, comp_bytes));
  CRT_CUDA_CHECK(cudaMemset(impl->d_ph_b, 0, comp_bytes));
  CRT_CUDA_CHECK(cudaDeviceSynchronize());
}

static void launch_frame_kernels(NtscCrtPipeline::CudaImpl* impl,
                                 int slot,
                                 std::uint32_t frame_index,
                                 cudaStream_t stream,
                                 const cudaEvent_t* wait_phosphor,
                                 const cudaEvent_t* record_phosphor) {
  const SignalParams& p = impl->params;
  const float decay_r = (p.phosphor_tau_r > 0.0f) ? std::exp(-1.0f / p.phosphor_tau_r) : 0.0f;
  const float decay_g = (p.phosphor_tau_g > 0.0f) ? std::exp(-1.0f / p.phosphor_tau_g) : 0.0f;
  const float decay_b = (p.phosphor_tau_b > 0.0f) ? std::exp(-1.0f / p.phosphor_tau_b) : 0.0f;

  // Stage 1: Encode composite NTSC
  {
    const dim3 block(32, 8);
    const dim3 grid((kCompositeWidth + block.x - 1) / block.x, (kNesHeight + block.y - 1) / block.y);
    encode_ntsc_kernel<<<grid, block, 0, stream>>>(
        impl->d_palette[slot], impl->d_composite[slot], frame_index, p);
  }

  // Enforce sequential order on the shared phosphor buffer across streams
  if (wait_phosphor) {
    CRT_CUDA_CHECK(cudaStreamWaitEvent(stream, *wait_phosphor, 0));
  }

  // Stage 2: Decode + phosphor persistence
  if (impl->mode == BackendMode::CudaNaiveGlobal) {
    const dim3 block(32, 8);
    const dim3 grid((kCompositeWidth + block.x - 1) / block.x, (kNesHeight + block.y - 1) / block.y);
    decode_ntsc_naive_kernel<<<grid, block, 0, stream>>>(
        impl->d_composite[slot], impl->d_ph_r, impl->d_ph_g, impl->d_ph_b,
        frame_index, p, decay_r, decay_g, decay_b);
  } else {
    const dim3 block(128, 1);
    const dim3 grid((kCompositeWidth + 127) / 128, kNesHeight);
    decode_ntsc_shared_kernel<<<grid, block, 0, stream>>>(
        impl->d_composite[slot], impl->d_ph_r, impl->d_ph_g, impl->d_ph_b,
        frame_index, p, decay_r, decay_g, decay_b);
  }

  // Stage 3: CRT scanline & grille upscale (reads d_ph_* while phosphor is locked for this frame)
  {
    const dim3 block(16, 16);
    const dim3 grid((p.out_width + block.x - 1) / block.x, (p.out_height + block.y - 1) / block.y);
    crt_upscale_kernel<<<grid, block, 0, stream>>>(
        impl->d_ph_r, impl->d_ph_g, impl->d_ph_b,
        impl->d_hdr_r[slot], impl->d_hdr_g[slot], impl->d_hdr_b[slot], p);
  }

  if (record_phosphor) {
    CRT_CUDA_CHECK(cudaEventRecord(*record_phosphor, stream));
  }

  // Stage 4: Separable halation bloom + sRGB pack
  if (impl->mode == BackendMode::CudaNaiveGlobal) {
    const dim3 block(16, 16);
    const dim3 grid((p.out_width + block.x - 1) / block.x, (p.out_height + block.y - 1) / block.y);
    halation_h_naive_kernel<<<grid, block, 0, stream>>>(
        impl->d_hdr_r[slot], impl->d_hdr_g[slot], impl->d_hdr_b[slot],
        impl->d_hal_r[slot], impl->d_hal_g[slot], impl->d_hal_b[slot],
        p.out_width, p.out_height, impl->rad);
    halation_v_naive_kernel<<<grid, block, 0, stream>>>(
        impl->d_hal_r[slot], impl->d_hal_g[slot], impl->d_hal_b[slot],
        impl->d_hdr_r[slot], impl->d_hdr_g[slot], impl->d_hdr_b[slot],
        impl->d_out_rgb[slot], p.out_width, p.out_height, impl->rad, p.halation_strength);
  } else {
    {
      const dim3 block(128, 1);
      const dim3 grid((p.out_width + 127) / 128, p.out_height);
      halation_h_shared_kernel<<<grid, block, 0, stream>>>(
          impl->d_hdr_r[slot], impl->d_hdr_g[slot], impl->d_hdr_b[slot],
          impl->d_hal_r[slot], impl->d_hal_g[slot], impl->d_hal_b[slot],
          p.out_width, p.out_height, impl->rad);
    }
    {
      const dim3 block(32, 16);
      const dim3 grid((p.out_width + 31) / 32, (p.out_height + 15) / 16);
      halation_v_shared_kernel<<<grid, block, 0, stream>>>(
          impl->d_hal_r[slot], impl->d_hal_g[slot], impl->d_hal_b[slot],
          impl->d_hdr_r[slot], impl->d_hdr_g[slot], impl->d_hdr_b[slot],
          impl->d_out_rgb[slot], p.out_width, p.out_height, impl->rad, p.halation_strength);
    }
  }
}

PipelineTiming cuda_process_frame(NtscCrtPipeline::CudaImpl* impl, const NesFrame& frame, FrameRGB8& out_rgb) {
  const std::size_t pal_bytes = static_cast<std::size_t>(kNesWidth) * kNesHeight;
  const std::size_t rgb_bytes = static_cast<std::size_t>(impl->params.out_width) * impl->params.out_height * 3u;
  out_rgb.width = impl->params.out_width;
  out_rgb.height = impl->params.out_height;
  out_rgb.rgb.resize(rgb_bytes);

  const auto t0 = std::chrono::steady_clock::now();
  if (impl->mode == BackendMode::CudaAsyncStreams) {
    std::memcpy(impl->h_pinned_in[0], frame.palette_indices.data(), pal_bytes);
    CRT_CUDA_CHECK(cudaMemcpyAsync(
        impl->d_palette[0], impl->h_pinned_in[0], pal_bytes, cudaMemcpyHostToDevice, impl->streams[0]));
    launch_frame_kernels(impl, 0, frame.frame_index, impl->streams[0], nullptr, nullptr);
    CRT_CUDA_CHECK(cudaMemcpyAsync(
        impl->h_pinned_out[0], impl->d_out_rgb[0], rgb_bytes, cudaMemcpyDeviceToHost, impl->streams[0]));
    CRT_CUDA_CHECK(cudaStreamSynchronize(impl->streams[0]));
    std::memcpy(out_rgb.rgb.data(), impl->h_pinned_out[0], rgb_bytes);
  } else {
    CRT_CUDA_CHECK(cudaMemcpy(impl->d_palette[0], frame.palette_indices.data(), pal_bytes, cudaMemcpyHostToDevice));
    launch_frame_kernels(impl, 0, frame.frame_index, 0, nullptr, nullptr);
    CRT_CUDA_CHECK(cudaGetLastError());
    CRT_CUDA_CHECK(cudaMemcpy(out_rgb.rgb.data(), impl->d_out_rgb[0], rgb_bytes, cudaMemcpyDeviceToHost));
  }
  const auto t1 = std::chrono::steady_clock::now();

  PipelineTiming tm;
  tm.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return tm;
}

std::vector<PipelineTiming> cuda_process_sequence(NtscCrtPipeline::CudaImpl* impl,
                                                  const std::vector<NesFrame>& frames,
                                                  std::vector<FrameRGB8>& out_frames) {
  if (impl->mode != BackendMode::CudaAsyncStreams) {
    out_frames.resize(frames.size());
    std::vector<PipelineTiming> timings;
    timings.reserve(frames.size());
    for (std::size_t i = 0; i < frames.size(); ++i) {
      timings.push_back(cuda_process_frame(impl, frames[i], out_frames[i]));
    }
    return timings;
  }

  const std::size_t pal_bytes = static_cast<std::size_t>(kNesWidth) * kNesHeight;
  const std::size_t rgb_bytes = static_cast<std::size_t>(impl->params.out_width) * impl->params.out_height * 3u;
  out_frames.resize(frames.size());
  std::vector<PipelineTiming> timings(frames.size());

  const auto t_seq0 = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < frames.size(); ++i) {
    const int s = static_cast<int>(i & 1u);
    const int prev_s = s ^ 1;
    if (i >= 2) {
      CRT_CUDA_CHECK(cudaStreamSynchronize(impl->streams[s]));
      out_frames[i - 2].width = impl->params.out_width;
      out_frames[i - 2].height = impl->params.out_height;
      out_frames[i - 2].rgb.resize(rgb_bytes);
      std::memcpy(out_frames[i - 2].rgb.data(), impl->h_pinned_out[s], rgb_bytes);
    }

    std::memcpy(impl->h_pinned_in[s], frames[i].palette_indices.data(), pal_bytes);
    CRT_CUDA_CHECK(cudaMemcpyAsync(
        impl->d_palette[s], impl->h_pinned_in[s], pal_bytes, cudaMemcpyHostToDevice, impl->streams[s]));

    const cudaEvent_t* wait_ev = (i > 0) ? &impl->phosphor_done[prev_s] : nullptr;
    const cudaEvent_t* rec_ev = &impl->phosphor_done[s];
    launch_frame_kernels(impl, s, frames[i].frame_index, impl->streams[s], wait_ev, rec_ev);

    CRT_CUDA_CHECK(cudaMemcpyAsync(
        impl->h_pinned_out[s], impl->d_out_rgb[s], rgb_bytes, cudaMemcpyDeviceToHost, impl->streams[s]));
  }

  for (int rem = 0; rem < 2 && rem < static_cast<int>(frames.size()); ++rem) {
    const std::size_t idx = frames.size() - 1u - static_cast<std::size_t>(rem);
    const int s = static_cast<int>(idx & 1u);
    CRT_CUDA_CHECK(cudaStreamSynchronize(impl->streams[s]));
    out_frames[idx].width = impl->params.out_width;
    out_frames[idx].height = impl->params.out_height;
    out_frames[idx].rgb.resize(rgb_bytes);
    std::memcpy(out_frames[idx].rgb.data(), impl->h_pinned_out[s], rgb_bytes);
  }
  const auto t_seq1 = std::chrono::steady_clock::now();
  const double total = std::chrono::duration<double, std::milli>(t_seq1 - t_seq0).count();
  if (!timings.empty()) timings.back().total_ms = total;
  return timings;
}

} // namespace detail

} // namespace ntsc_crt
