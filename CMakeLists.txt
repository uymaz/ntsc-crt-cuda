cmake_minimum_required(VERSION 3.24)

project(ntsc_crt_cuda
    VERSION 1.0.0
    DESCRIPTION "Physical NES 2C02 composite NTSC & CRT phosphor simulator in C++20 and CUDA"
    LANGUAGES CXX
)

option(NTSC_CRT_ENABLE_CUDA "Build CUDA NTSC/CRT signal processing kernels" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NTSC_CRT_ENABLE_CUDA)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif()
endif()

add_library(ntsc_crt_common INTERFACE)
target_include_directories(ntsc_crt_common INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(MSVC)
    target_compile_options(ntsc_crt_common INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive- /Zc:__cplusplus /EHsc /utf-8>
    )
else()
    target_compile_options(ntsc_crt_common INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
    )
endif()

if(NTSC_CRT_ENABLE_CUDA)
    target_compile_definitions(ntsc_crt_common INTERFACE NTSC_CRT_HAS_CUDA=1)
    if(MSVC)
        target_compile_options(ntsc_crt_common INTERFACE
            $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=/W4>
        )
    else()
        target_compile_options(ntsc_crt_common INTERFACE
            $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        )
    endif()
endif()

set(NTSC_CRT_CORE_SOURCES
    src/cpu_pipeline.cpp
)
if(NTSC_CRT_ENABLE_CUDA)
    list(APPEND NTSC_CRT_CORE_SOURCES src/cuda_pipeline.cu)
endif()

add_library(ntsc_crt_core STATIC ${NTSC_CRT_CORE_SOURCES})
target_link_libraries(ntsc_crt_core PUBLIC ntsc_crt_common)
if(NTSC_CRT_ENABLE_CUDA)
    set_target_properties(ntsc_crt_core PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
endif()

add_executable(ntsc_crt_tests tests/test_main.cpp)
target_link_libraries(ntsc_crt_tests PRIVATE ntsc_crt_core)

add_executable(ntsc_crt_bench src/bench_main.cpp)
target_link_libraries(ntsc_crt_bench PRIVATE ntsc_crt_core)

add_executable(ntsc_crt_demo src/demo_main.cpp)
target_link_libraries(ntsc_crt_demo PRIVATE ntsc_crt_core)

enable_testing()
add_test(NAME ntsc_crt_tests COMMAND ntsc_crt_tests)
