# SPDX-License-Identifier: Apache-2.0
# 1CatRT 2.0.0 — Pure C++20 / CUDA 12.8 SM70 Build (Zero Torch, Zero Python).
cmake_minimum_required(VERSION 3.20)

# Lock Volta SM70 AOT target before project() initializes CUDA language flags.
set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "Target CUDA architectures (SM70 Volta)" FORCE)

project(onecat_sm70 VERSION 2.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CMake < 3.25.2 does not populate CUDA20 dialect flags for NVCC >= 12.0.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0"
   AND (NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION
        OR CMAKE_CUDA20_STANDARD_COMPILE_OPTION STREQUAL ""))
  set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
  set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
endif()

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit 12.0 REQUIRED)

# L0 Runtime sources
set(ONECAT_RUNTIME_SRCS
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/error.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abi_layout.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/device_session.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/sm_partition.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/vram_pool.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/pinned_ring.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/graph_cache.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abort_coordinator.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/cuda_trace.cpp"
)

# L1 Communicator sources
file(GLOB ONECAT_COMM_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cpp"
)

# L2 Capability-family AOT SM70 kernel sources
file(GLOB_RECURSE ONECAT_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)

# Independent operator experiments. The default build keeps the normal paths.
option(ONECAT_VERIFY_TC "Qualify small-M FP16 projections on Volta" OFF)
option(ONECAT_VERIFY_TOPK "Qualify the bounded FP16 histogram for short verify" OFF)
option(ONECAT_MHC_WAVE26 "Use the 26-warp split-80 mHC finalizer on SM70 M5/M6" OFF)
option(ONECAT_MLA_HIT2 "Use the two-CTA local MLA reuse hit on SM70 M5/M6" OFF)
if(ONECAT_MHC_WAVE26)
  set_property(SOURCE kernels/attention/mla_mhc_split80.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_MHC_WAVE26=1)
endif()
if(ONECAT_MLA_HIT2)
  set_property(SOURCE kernels/attention/mla_attn_reuse.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_MLA_HIT2=1)
endif()
if(ONECAT_VERIFY_TC)
  set_property(SOURCE kernels/gemm/fp16_hmma_decode.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_VERIFY_TC=1)
else()
  list(REMOVE_ITEM ONECAT_KERNEL_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/gemm/fp16_dense_tc.cu")
endif()
if(ONECAT_VERIFY_TOPK)
  set_property(SOURCE kernels/spec_decode/rejection_sampler.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_VERIFY_TOPK=1)
else()
  list(REMOVE_ITEM ONECAT_KERNEL_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/spec_decode/local_topk_fp16.cu")
endif()

add_library(1cat_sm70 SHARED
  ${ONECAT_RUNTIME_SRCS}
  ${ONECAT_COMM_SRCS}
  ${ONECAT_KERNEL_SRCS}
)

set_target_properties(1cat_sm70 PROPERTIES
  OUTPUT_NAME "1cat_sm70"
  CUDA_ARCHITECTURES "70"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

target_include_directories(1cat_sm70
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

# Strict numerical accuracy: NEVER enable --use_fast_math globally.
target_compile_options(1cat_sm70 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
)

# HARD INVARIANT: Link ONLY CUDA runtime, cuBLAS, cuBLASLt, rt, pthread, dl.
# Zero libtorch, zero ATen, zero c10, zero libpython, zero compile-time libnccl.
target_link_libraries(1cat_sm70 PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  rt
  pthread
  dl
)

# ---- CTest Unit, Precision & Roofline Suite ----
enable_testing()

function(onecat_add_test_if_exists target_name base_relpath)
  set(_src "")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
  endif()
  if(_src)
    add_executable(${target_name} "${_src}")
    target_include_directories(${target_name} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
    )
    set_target_properties(${target_name} PROPERTIES
      CUDA_ARCHITECTURES "70"
      BUILD_RPATH "\$ORIGIN"
    )
    target_link_libraries(${target_name} PRIVATE
      1cat_sm70
      CUDA::cudart
      pthread
      m
    )
    add_test(NAME ${target_name} COMMAND ${target_name} ${ARGN})
  endif()
endfunction()

# Separately qualify the short native FP8 and routed EXL3 schedules. Keep
# every other CUDA translation unit and the default dispatch unchanged.
option(ONECAT_TARGET12_FP8 "Qualify the bounded QPN8 decode schedules" OFF)
if(ONECAT_TARGET12_FP8)
  set_property(SOURCE kernels/gemm/dense_fp8_qpn8_sota.cu
               APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_TARGET12_FP8=1)
  onecat_add_test_if_exists(test_mla_reuse "tests/test_mla_reuse")
elseif(ONECAT_MLA_HIT2)
  onecat_add_test_if_exists(test_mla_reuse "tests/test_mla_reuse" --s11)
endif()
if(TARGET test_mla_reuse)
  if(ONECAT_MLA_HIT2)
    target_compile_definitions(test_mla_reuse PRIVATE ONECAT_MLA_HIT2=1)
  endif()
  set_tests_properties(test_mla_reuse PROPERTIES RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()
if(ONECAT_MHC_WAVE26)
  onecat_add_test_if_exists(test_mhc_wave26 "tests/test_mhc_wave26")
  set_tests_properties(test_mhc_wave26 PROPERTIES RUN_SERIAL TRUE TIMEOUT 45 SKIP_RETURN_CODE 77)
endif()
option(ONECAT_TARGET12_EXL3 "Qualify routed short EXL3 schedules" OFF)
if(ONECAT_TARGET12_EXL3)
  set_property(SOURCE kernels/moe/moe_exl3.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_TARGET12_EXL3=1)
endif()

# Restrict the experimental paged scoring kernel to its own translation unit.
option(ONECAT_TARGET_FAST "Qualify B1 short verify index scoring on SM70" OFF)
if(ONECAT_TARGET_FAST)
  set_property(SOURCE kernels/attention/mla_indexer_causal.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_TARGET_FAST=1)
endif()

option(ONECAT_TARGET12_VERIFY2 "Qualify the M5/M6 EXL3 strip decoder" OFF)
if(ONECAT_TARGET12_EXL3 AND ONECAT_TARGET12_VERIFY2)
  set_property(SOURCE kernels/moe/moe_exl3.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_TARGET12_VERIFY2=1)
endif()

option(ONECAT_TARGET12_VERIFY3 "Prefetch both operands on short M5/M6 EXL3" OFF)
if(ONECAT_TARGET12_VERIFY3)
  if(NOT ONECAT_TARGET12_EXL3 OR NOT ONECAT_TARGET12_VERIFY2)
    message(FATAL_ERROR "VERIFY3 requires TARGET12_EXL3 and TARGET12_VERIFY2")
  endif()
  set_property(SOURCE kernels/moe/moe_exl3.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_TARGET12_VERIFY3=1)
endif()

option(ONECAT_EXL3_FLOW_ZIP "Enable combined routing and two-wave short EXL3" OFF)
if(ONECAT_EXL3_FLOW_ZIP)
  if(NOT ONECAT_TARGET12_FP8 OR NOT ONECAT_TARGET12_VERIFY3)
    message(FATAL_ERROR "EXL3_FLOW_ZIP requires TARGET12_FP8 and TARGET12_VERIFY3")
  endif()
  set_property(SOURCE kernels/moe/moe_exl3.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_EXL3_FLOW_ZIP=1)
  onecat_add_test_if_exists(test_exl3_flow "tests/test_exl3_flow")
  set_tests_properties(test_exl3_flow PROPERTIES RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

# Stable FP32 B1 radix scatter. No change to the reduction or exported API.
option(ONECAT_RADIX_FAST "Qualify the warp-partitioned FP32 index selector on SM70" OFF)
if(ONECAT_RADIX_FAST)
  set_property(SOURCE kernels/attention/mla_indexer_causal.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_RADIX_FAST=1)
  onecat_add_test_if_exists(test_radix_b1 "tests/test_radix_b1")
  if(TARGET test_radix_b1)
    add_test(NAME test_radix_parallel COMMAND test_radix_b1 --parallel)
    set_tests_properties(test_radix_parallel PROPERTIES RUN_SERIAL TRUE TIMEOUT 180 SKIP_RETURN_CODE 77)
    set_tests_properties(test_radix_b1 PROPERTIES RUN_SERIAL TRUE TIMEOUT 60 SKIP_RETURN_CODE 77)
  endif()
endif()

# Capture the four existing rank winners in private scratch. No new
# collective, no RNG and no change to the IDs returned by the draft graph.
option(ONECAT_PROPOSAL_SHADOW "Instrument the TP4 B1 proposal for offline qualification" OFF)
if(ONECAT_PROPOSAL_SHADOW)
  set_property(SOURCE kernels/spec_decode/v41_markov_5step.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_PROPOSAL_SHADOW=1)
endif()

# Same B1 five-step top-1 contract and CTest for the scalar and tiled scans.
option(ONECAT_PROPOSAL_TILE4 "Fold four B1 Markov vocab rows per warp on SM70" OFF)
if(ONECAT_PROPOSAL_TILE4)
  set_property(SOURCE kernels/spec_decode/v41_markov_5step.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_PROPOSAL_TILE4=1)
endif()
option(ONECAT_PROPOSAL_GROUPS "Collect grouped TP4 Markov winners for sampled B1" OFF)
if(ONECAT_PROPOSAL_GROUPS)
  set_property(SOURCE kernels/spec_decode/v41_markov_5step.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_PROPOSAL_GROUPS=1)
  # Must be launched explicitly on four reserved NVLink peers, not by CTest.
  add_executable(test_markov_groups EXCLUDE_FROM_ALL tests/test_markov_groups.cu)
  target_include_directories(test_markov_groups PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  set_target_properties(test_markov_groups PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(test_markov_groups PRIVATE 1cat_sm70 CUDA::cudart pthread)
  if(ONECAT_PROPOSAL_SHADOW)
    target_compile_definitions(test_markov_groups PRIVATE ONECAT_PROPOSAL_SHADOW=1)
  endif()
endif()
onecat_add_test_if_exists(test_sparse_q "tests/test_sparse_q")
if(TARGET test_sparse_q)
  set_tests_properties(test_sparse_q PROPERTIES RUN_SERIAL TRUE TIMEOUT 45 SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_markov_tile4 "tests/test_markov_tile4")
if(TARGET test_markov_tile4)
  # The split and persistent scans have different CTA partitions and scratch.
  if(ONECAT_PROPOSAL_GROUPS OR ONECAT_PROPOSAL_SHADOW OR ONECAT_PROPOSAL_TILE4)
    target_compile_definitions(test_markov_tile4 PRIVATE ONECAT_MARKOV_PERSISTENT=1)
  endif()
  set_tests_properties(test_markov_tile4 PROPERTIES RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

# Diagnostic builds only. Profiled graphs use external timing markers; all
# dependency events (including shared-expert fork/join) stay internal.
option(ONECAT_GRAPH_TIMERS "Record timing-enabled events inside diagnostic CUDA graphs" OFF)
if(ONECAT_GRAPH_TIMERS)
  set_property(SOURCE runtime/device_session.cpp APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_GRAPH_TIMERS=1)
  onecat_add_test_if_exists(test_graph_timers "tests/test_graph_timers")
endif()

if(ONECAT_VERIFY_TC)
  onecat_add_test_if_exists(test_fp16_verify_tc "tests/bench_fp16_dense_tc")
endif()
if(ONECAT_VERIFY_TOPK)
  onecat_add_test_if_exists(test_local_topk_ties "tests/test_local_topk_ties")
endif()
onecat_add_test_if_exists(test_abi_layout "tests/test_abi_layout")
onecat_add_test_if_exists(test_runtime_comm "tests/test_runtime_comm")
onecat_add_test_if_exists(test_gemm_moe_norm "tests/test_gemm_moe_norm")
onecat_add_test_if_exists(test_attn_ssm_spec "tests/test_attn_ssm_spec")
onecat_add_test_if_exists(test_qwen4_v41_inkling "tests/test_qwen4_v41_inkling")
onecat_add_test_if_exists(test_vision "tests/test_vision")
onecat_add_test_if_exists(test_wna16 "tests/test_wna16")
onecat_add_test_if_exists(test_gguf "tests/test_gguf")
onecat_add_test_if_exists(test_prefix_numerics "tests/test_prefix_numerics")
onecat_add_test_if_exists(test_gdp_kernel "tests/test_gdp_kernel")
onecat_add_test_if_exists(test_wide_res_router "tests/test_wide_res_router")
onecat_add_test_if_exists(test_dsa_indexer_prep "tests/test_dsa_indexer_prep")
onecat_add_test_if_exists(test_exl3 "tests/test_exl3")
onecat_add_test_if_exists(test_mxfp4_order "tests/test_mxfp4_order")
if(TARGET test_mxfp4_order)
  set_tests_properties(test_mxfp4_order PROPERTIES RUN_SERIAL TRUE TIMEOUT 90 SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_mla_history "tests/test_mla_history")
onecat_add_test_if_exists(test_mla_layout "tests/test_mla_layout")

# Four physical GPUs must be explicitly reserved. Never run in default CTest.
add_executable(test_mla_tp4 EXCLUDE_FROM_ALL tests/test_mla_tp4.cu)
target_include_directories(test_mla_tp4 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(test_mla_tp4 PRIVATE 1cat_sm70 CUDA::cudart pthread)
set_target_properties(test_mla_tp4 PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
option(ONECAT_ORDINAL_VERIFY "Score compact verify keys on their TP4 owner" OFF)
if(ONECAT_ORDINAL_VERIFY)
  if(NOT ONECAT_TARGET_FAST OR NOT ONECAT_RADIX_FAST)
    message(FATAL_ERROR "ORDINAL_VERIFY requires TARGET_FAST and RADIX_FAST")
  endif()
  set_property(SOURCE kernels/attention/mla_indexer_causal.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_ORDINAL_VERIFY=1)
  target_compile_definitions(test_mla_tp4 PRIVATE ONECAT_ORDINAL_VERIFY=1)
endif()
option(ONECAT_ORBIT_SELECT "Partition exact compact verify Top512 by ordinal" OFF)
if(ONECAT_ORBIT_SELECT)
  if(NOT ONECAT_ORDINAL_VERIFY)
    message(FATAL_ERROR "ORBIT_SELECT requires ORDINAL_VERIFY")
  endif()
  set_property(SOURCE kernels/attention/mla_indexer_causal.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_ORBIT_SELECT=1)
  target_compile_definitions(test_mla_tp4 PRIVATE ONECAT_ORBIT_SELECT=1)
endif()
option(ONECAT_TEST_MLA_COMPACT_TP4 "Enable compact MLA CTest on four reserved NVLink SM70s" OFF)
if(ONECAT_TEST_MLA_COMPACT_TP4)
  set_property(TARGET test_mla_tp4 PROPERTY EXCLUDE_FROM_ALL FALSE)
  add_test(NAME test_mla_compact_tp4 COMMAND test_mla_tp4 --tp4-compact)
  set_tests_properties(test_mla_compact_tp4 PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
endif()

if(ONECAT_TARGET_FAST AND ONECAT_TEST_MLA_COMPACT_TP4)
  target_compile_definitions(test_mla_tp4 PRIVATE ONECAT_TARGET_FAST=1)
  add_test(NAME test_mla_index_tp4 COMMAND test_mla_tp4 --tp4-index)
  add_test(NAME test_mla_verify_tp4 COMMAND test_mla_tp4 --tp4-verify)
  add_test(NAME test_mla_owner_tp4 COMMAND test_mla_tp4 --tp4-owner)
  set_tests_properties(test_mla_index_tp4 test_mla_verify_tp4 test_mla_owner_tp4
                       PROPERTIES RUN_SERIAL TRUE TIMEOUT 180)
endif()

# Explicit opt-in microbenchmark: never run as a CTest, no external control
# implementation or comparison weights linked into the production library.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_exl3.cu")
  add_executable(bench_exl3 EXCLUDE_FROM_ALL tests/bench_exl3.cu)
  target_include_directories(bench_exl3 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_link_libraries(bench_exl3 PRIVATE 1cat_sm70 CUDA::cudart)
  set_target_properties(bench_exl3 PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_target12_fp8.cu")
  add_executable(bench_target12_fp8 EXCLUDE_FROM_ALL tests/bench_target12_fp8.cu)
  target_include_directories(bench_target12_fp8 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(bench_target12_fp8 PRIVATE 1cat_sm70 CUDA::cudart CUDA::cublas pthread)
  target_compile_options(bench_target12_fp8 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_target12_fp8 PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
endif()

# ---- Build-Time Hygiene & SM70 Silicon Audit Target ----
get_filename_component(ONECAT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_program(ONECAT_BIN
  NAMES onecat
  HINTS
    "${ONECAT_REPO_ROOT}/crates/target/release"
    "${ONECAT_REPO_ROOT}/target/release"
    "${CMAKE_BINARY_DIR}/../cargo-target/release"
  DOC "Path to compiled 1CatRT 2.0.0 pure-Rust onecat binary"
)
if(NOT ONECAT_BIN)
  set(ONECAT_BIN "onecat" CACHE FILEPATH "Path to compiled 1CatRT 2.0.0 pure-Rust onecat binary" FORCE)
endif()

add_custom_target(v2_audit
  COMMAND bash "${ONECAT_REPO_ROOT}/tools/v2/check_v2_hygiene.sh"
          --all "${ONECAT_REPO_ROOT}" "${CMAKE_BINARY_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:1cat_sm70>:$ENV{LD_LIBRARY_PATH}"
          "${ONECAT_BIN}" audit-ptx "$<TARGET_FILE:1cat_sm70>" --strict
  DEPENDS 1cat_sm70
  WORKING_DIRECTORY "${ONECAT_REPO_ROOT}"
  COMMENT "Running 1Cat v2 source/ELF hygiene gate & SM70 PTX/SASS zero-spill audit"
  VERBATIM
)
