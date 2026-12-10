cmake_minimum_required(VERSION 3.16)
project(eeg_dsp_rt VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Debug, Release, RelWithDebInfo)" FORCE)
endif()

option(ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(BUILD_TESTING "Build GoogleTest unit test suite" ON)

# Set optimization flags explicitly for reproducible Release (-O3 -march=native) vs Debug (-O0) benchmarks
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")

# Header-only zero-dependency DSP engine
add_library(eeg_dsp INTERFACE)
target_include_directories(eeg_dsp INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

function(configure_strict_target target_name)
    target_compile_options(${target_name} PRIVATE -Wall -Wextra -Werror)
    if(ENABLE_ASAN)
        target_compile_options(${target_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(${target_name} PRIVATE -fsanitize=address,undefined)
    endif()
endfunction()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")
    add_executable(eeg_stream src/main.cpp)
    target_link_libraries(eeg_stream PRIVATE eeg_dsp)
    configure_strict_target(eeg_stream)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/benchmark.cpp")
    add_executable(eeg_benchmark src/benchmark.cpp)
    target_link_libraries(eeg_benchmark PRIVATE eeg_dsp)
    configure_strict_target(eeg_benchmark)
endif()

if(BUILD_TESTING AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dsp.cpp")
    enable_testing()
    include(FetchContent)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    add_executable(test_dsp tests/test_dsp.cpp)
    target_link_libraries(test_dsp PRIVATE eeg_dsp GTest::gtest_main)
    configure_strict_target(test_dsp)

    add_test(
        NAME dsp_verification
        COMMAND test_dsp
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    )
endif()
