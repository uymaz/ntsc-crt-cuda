#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
  #define CRT_HD __host__ __device__
  #define CRT_FORCE_INLINE __forceinline__
  #define CRT_RESTRICT __restrict__
#else
  #define CRT_HD
  #if defined(_MSC_VER)
    #define CRT_FORCE_INLINE __forceinline
    #define CRT_RESTRICT __restrict
  #elif defined(__GNUC__) || defined(__clang__)
    #define CRT_FORCE_INLINE __attribute__((always_inline)) inline
    #define CRT_RESTRICT __restrict__
  #else
    #define CRT_FORCE_INLINE inline
    #define CRT_RESTRICT
  #endif
#endif

namespace ntsc_crt {

inline constexpr float kPi = 3.14159265358979323846f;

CRT_HD CRT_FORCE_INLINE float clampf(float v, float lo, float hi) noexcept {
  return v < lo ? lo : (v > hi ? hi : v);
}

CRT_HD CRT_FORCE_INLINE float lerpf(float a, float b, float t) noexcept {
  return a + (b - a) * t;
}

} // namespace ntsc_crt
