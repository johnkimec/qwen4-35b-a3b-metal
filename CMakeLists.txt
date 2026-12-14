cmake_minimum_required(VERSION 3.20)
project(qwen4_metal LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MSVC)
  add_compile_options(/W4 /WX)
else()
  add_compile_options(-Wall -Wextra -Wpedantic -Werror)
endif()

file(GLOB_RECURSE qwen4_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cxx"
)

if(qwen4_sources)
  add_library(qwen4 ${qwen4_sources})
  target_include_directories(qwen4 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
endif()

file(GLOB_RECURSE qwen4_tests CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cc"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cxx"
)

foreach(test_src IN LISTS qwen4_tests)
  cmake_path(GET test_src STEM test_name)
  add_executable("${test_name}" "${test_src}")
  target_include_directories("${test_name}" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  if(TARGET qwen4)
    target_link_libraries("${test_name}" PRIVATE qwen4)
  endif()
endforeach()
