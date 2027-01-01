cmake_minimum_required(VERSION 3.16)
project(tinyvoice C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -O3 -fPIC -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE")

if(ANDROID_ABI STREQUAL "arm64-v8a")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=armv8.2-a+dotprod+fp16")
elseif(ANDROID_ABI STREQUAL "armeabi-v7a")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mfpu=neon -mfloat-abi=softfp")
endif()

add_library(tinyvoice SHARED
    ../../src/tv_pool.c
    ../../src/tv_kernels.c
    ../../src/tv_fbank.c
    ../../src/tv_vad.c
    ../../src/tv_tzf.c
    ../../src/tv_zipformer.c
    ../../src/tv_decoder.c
    ../../src/tv_api.c
    ../../src/tv_wav.c
    tv_jni.c
)
target_include_directories(tinyvoice PUBLIC ../../include PRIVATE ../../src)
target_link_libraries(tinyvoice m log)
