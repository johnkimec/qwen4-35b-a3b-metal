cmake_minimum_required(VERSION 3.25)
project(qwen4_metal LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Executables go in build/<preset>/bin/, apart from CMake's own files.
if(PROJECT_IS_TOP_LEVEL)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

if(NOT APPLE)
  message(FATAL_ERROR "qwen4_metal needs macOS (Metal)")
endif()
# note(johnkimec): the shell sets CXX=g++-15. metal-cpp needs clang (blocks, objc runtime).
# use the presets (cmake --preset debug|release) or CC=clang CXX=clang++.
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  message(FATAL_ERROR "use clang, not ${CMAKE_CXX_COMPILER_ID}: cmake --preset debug, "
                      "or CC=clang CXX=clang++ cmake ...")
endif()

add_compile_options(-Wall -Wextra -Wpedantic -Werror)

option(QWEN4_ASAN "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
if(QWEN4_ASAN)
  add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined
                      -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

# metal-cpp: Apple's header-only C++ wrapper for Metal, pinned to a release tag.
include(FetchContent)
set(METAL_CPP_TAG "release/metal-cpp_macOS26.4_iOS26.4" CACHE STRING "apple/metal-cpp git tag")
FetchContent_Declare(metal_cpp
  GIT_REPOSITORY https://github.com/apple/metal-cpp.git
  GIT_TAG ${METAL_CPP_TAG}
  GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(metal_cpp)

add_library(metal_cpp INTERFACE)
# note(johnkimec): SYSTEM, so Apple's headers raise no -Wpedantic/-Werror or clang-tidy findings.
target_include_directories(metal_cpp SYSTEM INTERFACE "${metal_cpp_SOURCE_DIR}")
target_link_libraries(metal_cpp INTERFACE "-framework Foundation" "-framework Metal")

file(GLOB_RECURSE qwen4_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cxx"
)

add_library(qwen4 ${qwen4_sources})
target_include_directories(qwen4 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(qwen4 PUBLIC metal_cpp PRIVATE "-framework Accelerate")
# note(johnkimec): kernels compile at runtime from src/kernels/*.metal, so no Xcode metal toolchain.
target_compile_definitions(qwen4 PUBLIC
  QWEN4_KERNEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/src/kernels")

# One executable per .cpp file in tools/ and tests/.
file(GLOB qwen4_tools CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cxx"
)

foreach(tool_src IN LISTS qwen4_tools)
  cmake_path(GET tool_src STEM tool_name)
  add_executable("${tool_name}" "${tool_src}")
  target_link_libraries("${tool_name}" PRIVATE qwen4)
endforeach()
# The line editor of macOS.
target_link_libraries(chat PRIVATE edit)
