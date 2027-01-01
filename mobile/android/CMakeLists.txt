cmake_minimum_required(VERSION 3.16)
project(tinyvoice C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3 -fPIC -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE")

if(ANDROID_ABI STREQUAL "arm64-v8a")
    # Baseline ARMv8.0-A prevents SIGILL on older/budget 64-bit SoCs (e.g. Cortex-A53).
    # ARMv8.2+ SDOT kernels are isolated in tv_kernels_dotprod.c and selected at runtime.
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=armv8-a")
endif()

add_library(tinyvoice SHARED
    ../../src/tv_cpu.c
    ../../src/tv_pool.c
    ../../src/tv_kernels.c
    ../../src/tv_kernels_dotprod.c
    ../../src/tv_fbank.c
    ../../src/tv_vad.c
    ../../src/tv_tzf.c
    ../../src/tv_zipformer.c
    ../../src/tv_zapformer.c
    ../../src/tv_decoder.c
    ../../src/tv_context.c
    ../../src/tv_punct.c
    ../../src/tv_vocab.c
    ../../src/tv_api.c
    ../../src/tv_wav.c
    ../../src/tv_sha256.c
    ../../src/tv_pack.c
    ../../src/tv_lid.c
    ../../src/tv_itn.c
    tv_jni.c
)

if(ANDROID_ABI STREQUAL "arm64-v8a")
    set_source_files_properties(
        ../../src/tv_kernels_dotprod.c
        PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod"
    )
endif()

target_include_directories(tinyvoice PUBLIC ../../include PRIVATE ../../src)
target_link_libraries(tinyvoice m log)
