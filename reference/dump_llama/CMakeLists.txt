# Builds dump_llama and the programs of the other checks against the same llama.cpp checkout the baseline used.
# cmake -S reference/dump_llama -B build/dump_llama -DCMAKE_BUILD_TYPE=Release
#   (CC=clang CXX=clang++ because the shell sets CXX=g++-15)
cmake_minimum_required(VERSION 3.21)
project(dump_llama CXX C)

set(LLAMA_CPP_DIR "$ENV{HOME}/Projects/llama.cpp" CACHE PATH "llama.cpp checkout")

# note(johnkimec): libllama + ggml, and common for its chat templates. no tools, tests, server.
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL        OFF CACHE BOOL "" FORCE)
add_subdirectory(${LLAMA_CPP_DIR} llama.cpp EXCLUDE_FROM_ALL)

foreach(tool dump_llama dump_tokens dump_samples)
  add_executable(${tool} ${tool}.cpp)
  target_link_libraries(${tool} PRIVATE llama ggml)
  target_compile_features(${tool} PRIVATE cxx_std_17)
endforeach()

add_executable(dump_chat dump_chat.cpp)
target_link_libraries(dump_chat PRIVATE llama-common llama ggml)
target_compile_features(dump_chat PRIVATE cxx_std_17)
