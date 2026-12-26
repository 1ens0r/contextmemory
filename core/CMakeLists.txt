cmake_minimum_required(VERSION 3.20)
project(cmcore CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(CMCORE_AVX2 "Enable AVX2/FMA fast paths" ON)

add_library(cmcore STATIC
  src/index.cpp
  src/store.cpp
)
target_include_directories(cmcore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
# Compiler-portable warnings: GCC/Clang flags are NOT valid for MSVC's
# cl.exe (error D8021). Each toolchain gets its own dialect.
if(MSVC)
  target_compile_options(cmcore PRIVATE /W4 /permissive- /utf-8 /EHsc)
  target_compile_definitions(cmcore PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
else()
  target_compile_options(cmcore PRIVATE -Wall -Wextra -Wpedantic)
  # Note: Do NOT pass unconditional -mavx2 -mfma here — binaries built on an
  # AVX2 host would SIGILL on older CPUs/VMs. index.cpp uses runtime CPU
  # dispatch (__attribute__((target("avx2,fma"))) + __builtin_cpu_supports).
endif()

# --- core test suite (dependency-free) ---
enable_testing()
add_executable(cmcore_test tests/test_core.cpp)
target_link_libraries(cmcore_test PRIVATE cmcore)
add_test(NAME cmcore_test COMMAND cmcore_test)

# --- Python module (built by scikit-build-core; nanobind optional for pure C++ builds) ---
# Use Development.Module (not Development) so manylinux containers without
# libpython.so still discover headers cleanly and compile _core.
if(SKBUILD)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(nanobind CONFIG REQUIRED)
else()
  find_package(Python COMPONENTS Interpreter Development.Module QUIET)
  find_package(nanobind CONFIG QUIET)
endif()
if(nanobind_FOUND AND Python_Development.Module_FOUND)
  nanobind_add_module(_core python/bindings.cpp)
  target_link_libraries(_core PRIVATE cmcore)
  install(TARGETS _core LIBRARY DESTINATION contextmemory)
endif()