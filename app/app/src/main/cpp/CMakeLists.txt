cmake_minimum_required(VERSION 3.22)
project(plant_leaf_gate LANGUAGES C CXX)

include(FetchContent)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Native inference must use optimized kernels even in the demo/debug APK.
add_compile_options("$<$<CONFIG:Debug>:-O2>")
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build the inference dependency statically" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "Build mtmd; only leaf_gate is packaged" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "Upstream tool target definitions depend on common" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "No networking in the runtime" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "Cross compile for the selected Android ABI" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "Avoid an extra native runtime dependency" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_CPU_ARM_ARCH "armv8-a" CACHE STRING "" FORCE)

FetchContent_Declare(llama_cpp
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/v1.1.1
    URL_HASH SHA256=fc070bab744397dba8bff7caf1b14346ff6305418da6a456ac5b74e293e4ed7b
    TLS_VERIFY TRUE
)
FetchContent_MakeAvailable(llama_cpp)
if(NOT TARGET mtmd)
    add_subdirectory(${llama_cpp_SOURCE_DIR}/tools/mtmd ${llama_cpp_BINARY_DIR}/leaf-mtmd EXCLUDE_FROM_ALL)
endif()

add_library(leaf_gate SHARED leaf_gate.cpp)
target_compile_features(leaf_gate PRIVATE cxx_std_17)
target_link_libraries(leaf_gate PRIVATE llama mtmd)
target_link_options(leaf_gate PRIVATE "-Wl,-z,max-page-size=16384")
set_target_properties(leaf_gate PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)

target_link_libraries(leaf_gate PRIVATE log)
