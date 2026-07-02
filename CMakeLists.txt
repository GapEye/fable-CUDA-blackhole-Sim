cmake_minimum_required(VERSION 3.20)
project(accretion LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)   # RTX 4090 (Ada); override with -DCMAKE_CUDA_ARCHITECTURES=<arch>
endif()

find_package(CUDAToolkit REQUIRED)

include(FetchContent)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL        OFF CACHE BOOL "" FORCE)
FetchContent_Declare(glfw
    URL https://github.com/glfw/glfw/archive/refs/tags/3.4.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(glfw)

add_executable(accretion
    src/main.cpp
    src/sim.cu)

if(WIN32)
    target_link_libraries(accretion PRIVATE glfw opengl32 CUDA::cudart)
else()
    target_link_libraries(accretion PRIVATE glfw GL CUDA::cudart)
endif()
