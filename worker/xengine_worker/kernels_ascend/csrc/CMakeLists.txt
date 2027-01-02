cmake_minimum_required(VERSION 3.16)
project(xengine_ascend_ops LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(SOC_VERSION "Ascend910_9362" CACHE STRING "Ascend SoC version")
set(RUN_MODE "npu" CACHE STRING "Ascend C run mode")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
set(ASCEND_PYTHON_EXECUTABLE "python3" CACHE FILEPATH "Python executable")

if(NOT ASCEND_CANN_PACKAGE_PATH)
    if(EXISTS "/usr/local/Ascend/cann")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
else()
    message(FATAL_ERROR "Could not locate ascendc.cmake under ASCEND_CANN_PACKAGE_PATH=${ASCEND_CANN_PACKAGE_PATH}")
endif()

include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

ascendc_library(xengine_dsv41_kernels STATIC
    dsv41_ascend_kernels.cpp
    dsv41_cube_bf16_gemm_kernels.cpp
    dsv41_cube_kernels.cpp
    dsv41_indexer_kernels.cpp
    dsv41_mix_kernels.cpp
    dsv41_mix_mla_kernels.cpp
    dsv41_mix_w8a8_gemm_kernels.cpp
    dsv41_standalone_aiv_kernels.cpp
    qwen4_ascend_kernels.cpp
    qwen4_cube_wy_kernels.cpp
    qwen4_mix_kernels.cpp
    qwen4_mix_prefill_kernels.cpp
)

if(SOC_VERSION MATCHES "^Ascend950")
    ascendc_compile_definitions(xengine_dsv41_kernels PRIVATE XENGINE_ASCEND_950=1)
endif()

add_library(xengine_ascend_ops SHARED
    aclrt_thin_runtime.cpp
    torch_bridge.cpp
)
target_include_directories(xengine_ascend_ops PRIVATE
    ${CMAKE_BINARY_DIR}/include/xengine_dsv41_kernels
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    ${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/include
)
target_link_directories(xengine_ascend_ops PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/lib64
)
target_link_libraries(xengine_ascend_ops PRIVATE
    xengine_dsv41_kernels
    ascendcl
    runtime
    ${CMAKE_DL_LIBS}
)
target_compile_options(xengine_ascend_ops PRIVATE -O3 -fPIC)
target_link_options(xengine_ascend_ops PRIVATE "-Wl,--wrap=RegisterAscendBinary")

# Optional external rawops library (deps/rawops git submodule):
# Imports Zero-SyncAll Cube W8A8 MoE (decode + large-T prefill), BF16 GEMM, and
# Cube GDN/Indexer/QSA Ascend C kernels without duplicating kernel sources in XEngine.
option(XENGINE_USE_RAWOPS "Link external rawops operator library from deps/rawops when present" ON)
set(XENGINE_RAWOPS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../deps/rawops/ascend910c" CACHE PATH "Path to rawops/ascend910c")
if(XENGINE_USE_RAWOPS AND EXISTS "${XENGINE_RAWOPS_DIR}/CMakeLists.txt" AND NOT SOC_VERSION MATCHES "^Ascend950")
    set(RAWOPS_BUILD_BENCH OFF CACHE BOOL "" FORCE)
    set(RAWOPS_BUILD_QWEN4 OFF CACHE BOOL "" FORCE)
    set(RAWOPS_BUILD_Q4_CUBE_STATIC ON CACHE BOOL "" FORCE)
    set(XENGINE_RAWOPS_AIC_CORES 24)
    if(SOC_VERSION MATCHES "^Ascend910B[34]")
        set(XENGINE_RAWOPS_AIC_CORES 20)
    endif()
    add_subdirectory("${XENGINE_RAWOPS_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/rawops_910c")
    target_link_libraries(xengine_ascend_ops PRIVATE rawops_910c_static)
    target_compile_definitions(xengine_ascend_ops PRIVATE
        XENGINE_HAS_RAWOPS=1
        XENGINE_RAWOPS_BUILD_AIC_CORES=${XENGINE_RAWOPS_AIC_CORES}
    )
    if(TARGET rawops_910c_q4_cube_static)
        target_link_libraries(xengine_ascend_ops PRIVATE rawops_910c_q4_cube_static)
        target_compile_definitions(xengine_ascend_ops PRIVATE XENGINE_HAS_RAWOPS_Q4_CUBE=1)
        message(STATUS "XEngine Ascend ops: linked rawops Cube GDN/Indexer/QSA library")
    endif()
    message(STATUS "XEngine Ascend ops: linked external rawops library from ${XENGINE_RAWOPS_DIR}")
endif()
