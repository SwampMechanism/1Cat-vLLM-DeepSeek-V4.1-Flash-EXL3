# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# 1CatRT 2.1.0 — Pure C++20 / CUDA 12.8 SM70 Build (Zero Torch, Zero Python).
cmake_minimum_required(VERSION 3.20)

# Lock Volta SM70 AOT target before project() initializes CUDA language flags.
set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "Target CUDA architectures (SM70 Volta)" FORCE)

project(onecat_sm70 VERSION 2.1.0 LANGUAGES CXX CUDA)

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

set(ONECAT_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../core")

# L0 Shared Runtime + Volta SM70 Backend Identity
set(ONECAT_RUNTIME_SRCS
  "${ONECAT_CORE_DIR}/runtime/error.cpp"
  "${ONECAT_CORE_DIR}/runtime/abi_layout.cpp"
  "${ONECAT_CORE_DIR}/runtime/device_session.cpp"
  "${ONECAT_CORE_DIR}/runtime/sm_partition.cpp"
  "${ONECAT_CORE_DIR}/runtime/vram_pool.cpp"
  "${ONECAT_CORE_DIR}/runtime/pinned_ring.cpp"
  "${ONECAT_CORE_DIR}/runtime/graph_cache.cpp"
  "${ONECAT_CORE_DIR}/runtime/abort_coordinator.cpp"
  "${ONECAT_CORE_DIR}/runtime/cuda_trace.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/backend_info.cpp"
)

# L1 Shared Communicator sources
file(GLOB ONECAT_COMM_SRCS CONFIGURE_DEPENDS
  "${ONECAT_CORE_DIR}/comm/*.cu"
  "${ONECAT_CORE_DIR}/comm/*.cpp"
)

# L2 Portable Core + Volta SM70 AOT kernel sources
file(GLOB_RECURSE ONECAT_CORE_KERNEL_SRCS CONFIGURE_DEPENDS
  "${ONECAT_CORE_DIR}/kernels/*.cu"
)
file(GLOB_RECURSE ONECAT_SM70_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)

# Independent operator experiments. The default build keeps the normal paths.
option(ONECAT_ATLAS_FP16 "Preserve the Atlas FP16 reduction order in general GEMMs" OFF)
option(ONECAT_ATLAS_ENGRAM "Keep TP4 QPN8 split and FP32 gate accumulation order" OFF)
option(ONECAT_ATLAS_MOE "Keep legacy router and draft W13 reductions for seeded comparisons" OFF)
if(ONECAT_ATLAS_ENGRAM)
  set_property(SOURCE kernels/gemm/dense_fp8_qpn8_sota.cu
               "${ONECAT_CORE_DIR}/kernels/attention/mla_dspark_engram.cu"
               APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_ATLAS_ENGRAM=1)
endif()
if(ONECAT_ATLAS_MOE)
  set_property(SOURCE kernels/moe/moe_mxfp4_decode.cu kernels/moe/moe_mxfp4_mid_prefill.cu
               APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_ATLAS_MOE=1)
endif()
option(ONECAT_DSPARK_H16 "Use per-head draft attention also for the Atlas H16 control" OFF)
if(ONECAT_ATLAS_FP16 AND NOT ONECAT_DSPARK_H16)
  set_property(SOURCE "${ONECAT_CORE_DIR}/kernels/attention/mla_dspark_engram.cu" APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_ATLAS_DRAFT_H16=1)
endif()
option(ONECAT_INDEX_EMIT "Emit long FP16 prefill top-512 using local counts" OFF)
if(ONECAT_INDEX_EMIT)
  set_property(SOURCE kernels/attention/mla_indexer_causal.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_INDEX_EMIT=1)
endif()
option(ONECAT_VERIFY_TC "Qualify small-M FP16 projections on Volta" OFF)
option(ONECAT_VERIFY_TOPK "Exercise sharded verify shapes in the core FP16 histogram test" OFF)
option(ONECAT_MHC_WAVE26 "Use the 26-warp split-80 mHC finalizer on SM70 M5/M6" OFF)
option(ONECAT_MLA_HIT2 "Use the two-CTA local MLA reuse hit on SM70 M5/M6" OFF)
if(ONECAT_MHC_WAVE26)
  set_property(SOURCE "${ONECAT_CORE_DIR}/kernels/attention/mla_mhc_split80.cu" APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_MHC_WAVE26=1)
endif()
if(ONECAT_MLA_HIT2)
  set_property(SOURCE kernels/attention/mla_attn_reuse.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_MLA_HIT2=1)
endif()
if(ONECAT_ATLAS_FP16 OR ONECAT_VERIFY_TC)
  set_property(SOURCE kernels/gemm/fp16_hmma_decode.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_ATLAS_FP16=1)
endif()
if(ONECAT_VERIFY_TC)
  set_property(SOURCE kernels/gemm/fp16_hmma_decode.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_VERIFY_TC=1)
endif()

add_library(1cat_sm70 SHARED
  ${ONECAT_RUNTIME_SRCS}
  ${ONECAT_COMM_SRCS}
  ${ONECAT_CORE_KERNEL_SRCS}
  ${ONECAT_SM70_KERNEL_SRCS}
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
    "${ONECAT_CORE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${ONECAT_CORE_DIR}"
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
  elseif(EXISTS "${ONECAT_CORE_DIR}/${base_relpath}.cpp")
    set(_src "${ONECAT_CORE_DIR}/${base_relpath}.cpp")
  elseif(EXISTS "${ONECAT_CORE_DIR}/${base_relpath}.cu")
    set(_src "${ONECAT_CORE_DIR}/${base_relpath}.cu")
  endif()
  if(_src)
    add_executable(${target_name} "${_src}")
    target_include_directories(${target_name} PRIVATE
      "${ONECAT_CORE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${ONECAT_CORE_DIR}"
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

# W13 has 20/40 K16 packets per warp, W2 only 8/10. Isolate the
# latency/occupancy tradeoff for each one without a runtime selector.
option(ONECAT_EXL3_ZIP4_W13 "Fetch four routed W13 packets ahead in Flow+ZIP" OFF)
option(ONECAT_EXL3_ZIP4_W2 "Fetch four routed W2 packets ahead in Flow+ZIP" OFF)
foreach(proj W13 W2)
  if(ONECAT_EXL3_ZIP4_${proj})
    if(NOT ONECAT_EXL3_FLOW_ZIP)
      message(FATAL_ERROR "ZIP4_${proj} requires EXL3_FLOW_ZIP")
    endif()
    set_property(SOURCE kernels/moe/moe_exl3.cu APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_EXL3_ZIP4_${proj}=1)
  endif()
endforeach()

# Qualify adjacent routed prefill tiles independently of short Flow+ZIP.
option(ONECAT_EXL3_ELECT_ONCE "Share one router selection per Flow row" OFF)
option(ONECAT_EXL3_SHARED_A "Stage a common prefill activation panel" OFF)
foreach(opt ONECAT_EXL3_ELECT_ONCE ONECAT_EXL3_SHARED_A)
  if(${opt})
    set_property(SOURCE kernels/moe/moe_exl3.cu APPEND PROPERTY COMPILE_DEFINITIONS ${opt}=1)
  endif()
endforeach()
option(ONECAT_EXL3_PANEL32 "Reuse EXL3 strips across up to 32 routed prefill rows" OFF)
if(ONECAT_EXL3_PANEL32)
  set_property(SOURCE kernels/moe/moe_exl3.cu tests/test_exl3.cu
               APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_EXL3_PANEL32=1)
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
  target_include_directories(test_markov_groups PRIVATE "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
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
# One scan + last-CTA exchange per stream-ordered transition. The ordinary
# split implementation is already barrier-free and uses a different layout.
option(ONECAT_PROPOSAL_STEP "Stream-order Markov proposal steps instead of spinning across CTAs" OFF)
if(ONECAT_PROPOSAL_STEP)
  if(NOT (ONECAT_PROPOSAL_GROUPS OR ONECAT_PROPOSAL_SHADOW OR ONECAT_PROPOSAL_TILE4))
    message(FATAL_ERROR "PROPOSAL_STEP requires GROUPS, SHADOW or TILE4")
  endif()
  set_property(SOURCE kernels/spec_decode/v41_markov_5step.cu tests/test_markov_tile4.cu
               APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_PROPOSAL_STEP=1)
endif()
onecat_add_test_if_exists(test_markov_tile4 "tests/test_markov_tile4")
if(TARGET test_markov_tile4)
  # The split and proposal scans have different CTA partitions and scratch.
  if(ONECAT_PROPOSAL_GROUPS OR ONECAT_PROPOSAL_SHADOW OR ONECAT_PROPOSAL_TILE4)
    target_compile_definitions(test_markov_tile4 PRIVATE ONECAT_MARKOV_PROPOSAL=1)
  endif()
  set_tests_properties(test_markov_tile4 PROPERTIES RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()

# Diagnostic builds only. Profiled graphs use external timing markers; all
# dependency events (including shared-expert fork/join) stay internal.
option(ONECAT_GRAPH_TIMERS "Record timing-enabled events inside diagnostic CUDA graphs" OFF)
if(ONECAT_GRAPH_TIMERS)
  set_property(SOURCE "${ONECAT_CORE_DIR}/runtime/device_session.cpp" APPEND PROPERTY COMPILE_DEFINITIONS ONECAT_GRAPH_TIMERS=1)
  onecat_add_test_if_exists(test_graph_timers "tests/test_graph_timers")
endif()

if(ONECAT_VERIFY_TC)
  onecat_add_test_if_exists(test_fp16_verify_tc "tests/bench_fp16_dense_tc")
endif()
onecat_add_test_if_exists(test_abi_layout "tests/test_abi_layout")
onecat_add_test_if_exists(test_comm_abort_rendezvous "tests/test_comm_abort_rendezvous")
onecat_add_test_if_exists(test_runtime_comm "tests/test_runtime_comm")
onecat_add_test_if_exists(test_allreduce_load_reduce "tests/test_allreduce_load_reduce")
if(TEST test_allreduce_load_reduce)
  set_tests_properties(test_allreduce_load_reduce PROPERTIES SKIP_RETURN_CODE 77)
endif()
# Host-mapped group: with direct peer access the aligned calls take the LL kernels instead.
onecat_add_test_if_exists(test_allreduce_own_share "tests/test_allreduce_own_share")
if(TEST test_allreduce_own_share)
  set_tests_properties(test_allreduce_own_share PROPERTIES
    ENVIRONMENT "ONECAT_DISABLE_NVLINK=1" SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_launch_validation "tests/test_launch_validation")
onecat_add_test_if_exists(test_pinned_prefault "tests/test_pinned_prefault")
onecat_add_test_if_exists(test_copy_to_host "tests/test_copy_to_host")
onecat_add_test_if_exists(test_dflash_ar_conv "tests/test_dflash_ar_conv")
onecat_add_test_if_exists(test_gemm_load_code "tests/test_gemm_load_code")
onecat_add_test_if_exists(test_gemm_moe_norm "tests/test_gemm_moe_norm")
onecat_add_test_if_exists(test_fp8_dense_decode "tests/test_fp8_dense_decode")
onecat_add_test_if_exists(test_fp8_per_channel_qpn8 "tests/test_fp8_per_channel_qpn8")
onecat_add_test_if_exists(test_skinny_moe_plan "tests/test_skinny_moe_plan")
onecat_add_test_if_exists(test_moe_router_streams "tests/test_moe_router_streams")
onecat_add_test_if_exists(test_moe_w2_streams "tests/test_moe_w2_streams")
onecat_add_test_if_exists(test_attn_ssm_spec "tests/test_attn_ssm_spec")
onecat_add_test_if_exists(test_prefill_d128 "tests/test_prefill_d128")
onecat_add_test_if_exists(test_tiered_kv "tests/test_tiered_kv")
onecat_add_test_if_exists(test_nvfp4_rows "tests/test_nvfp4_rows")
onecat_add_test_if_exists(test_local_topk_ties "tests/test_local_topk_ties")
if(ONECAT_VERIFY_TOPK)
  target_compile_definitions(test_local_topk_ties PRIVATE ONECAT_VERIFY_TOPK=1)
endif()
onecat_add_test_if_exists(test_qwen4_v41_inkling "tests/test_qwen4_v41_inkling")
onecat_add_test_if_exists(test_vision "tests/test_vision")
onecat_add_test_if_exists(test_dense_vision "tests/test_dense_vision")
onecat_add_test_if_exists(test_dflash2_silu_rows "tests/test_dflash2_silu_rows")
onecat_add_test_if_exists(test_dflash2_silu_variants "tests/test_dflash2_silu_variants")
onecat_add_test_if_exists(test_dflash2_attn_split_counters "tests/test_dflash2_attn_split_counters")
onecat_add_test_if_exists(bench_dflash2_silu_mul "tests/bench_dflash2_silu_mul")
onecat_add_test_if_exists(test_vision_attn_tc "tests/test_vision_attn_tc")
onecat_add_test_if_exists(test_wna16 "tests/test_wna16")
onecat_add_test_if_exists(bench_fp16_dense_tc "tests/bench_fp16_dense_tc")
onecat_add_test_if_exists(test_gguf "tests/test_gguf")
onecat_add_test_if_exists(test_prefix_numerics "tests/test_prefix_numerics")
onecat_add_test_if_exists(test_gdp_kernel "tests/test_gdp_kernel")
onecat_add_test_if_exists(test_wide_res_router "tests/test_wide_res_router")
onecat_add_test_if_exists(test_mhc_mixes_collapse "tests/test_mhc_mixes_collapse")
onecat_add_test_if_exists(test_mla_topk_local "tests/test_mla_topk_local")
onecat_add_test_if_exists(test_dsa_indexer_prep "tests/test_dsa_indexer_prep")
onecat_add_test_if_exists(test_mla_index_h4 "tests/test_mla_index_h4")
onecat_add_test_if_exists(test_wave10_megafused "tests/test_wave10_megafused")
onecat_add_test_if_exists(test_wave10c_tp8_sharded "tests/test_wave10c_tp8_sharded")
onecat_add_test_if_exists(test_wave10_tp4_sharded "tests/test_wave10_tp4_sharded")
onecat_add_test_if_exists(test_tp8_bridge8_pruned "tests/test_tp8_bridge8_pruned")
onecat_add_test_if_exists(test_qsa_fused_prep_index "tests/test_qsa_fused_prep_index")
onecat_add_test_if_exists(test_qsa_index_shard "tests/test_qsa_index_shard")
# Host-mapped group on any machine with two GPUs: the copy path only exists there.
onecat_add_test_if_exists(test_copy_allreduce "tests/test_copy_allreduce")
if(TEST test_copy_allreduce)
  set_tests_properties(test_copy_allreduce PROPERTIES
    ENVIRONMENT "ONECAT_DISABLE_NVLINK=1" SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_comm_allgather_stress "tests/test_comm_allgather_stress")
if(TEST test_comm_allgather_stress)
  set_tests_properties(test_comm_allgather_stress PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_allreduce_uneven_slices "tests/test_allreduce_uneven_slices")
if(TEST test_allreduce_uneven_slices)
  set_tests_properties(test_allreduce_uneven_slices PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_prefill_sandwich_norm "tests/test_prefill_sandwich_norm")
if(TEST test_prefill_sandwich_norm)
  set_tests_properties(test_prefill_sandwich_norm PROPERTIES SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_fp16_gemm_accuracy "tests/test_fp16_gemm_accuracy")
onecat_add_test_if_exists(test_fp8_block_prefill_accuracy "tests/test_fp8_block_prefill_accuracy")
onecat_add_test_if_exists(test_fp8_cached "tests/test_fp8_cached")
onecat_add_test_if_exists(test_moe_nvfp4_group_split "tests/test_moe_nvfp4_group_split")
onecat_add_test_if_exists(test_moe_prefill_tiles "tests/test_moe_prefill_tiles")

# Benchmark (not a CTest): all-reduce of a host-mapped pair on the kernels and on the copy path.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_copy_allreduce.cpp")
  add_executable(bench_copy_allreduce tests/bench_copy_allreduce.cpp)
  target_include_directories(bench_copy_allreduce PRIVATE "${ONECAT_CORE_DIR}/include")
  target_compile_options(bench_copy_allreduce PRIVATE -O3)
  set_target_properties(bench_copy_allreduce PROPERTIES BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_copy_allreduce PRIVATE 1cat_sm70 pthread)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_local_topk.cu")
  add_executable(bench_local_topk tests/bench_local_topk.cu)
  target_include_directories(bench_local_topk PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_local_topk PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_local_topk PROPERTIES
    CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_local_topk PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

# Benchmark (not a CTest): skinny NVFP4 MoE decode (1 .. 512 rows) per call with distinct experts and DRAM-roof bytes.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_moe_skinny_decode.cu")
  add_executable(bench_moe_skinny_decode tests/bench_moe_skinny_decode.cu)
  target_include_directories(bench_moe_skinny_decode PRIVATE
    "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
  target_compile_options(bench_moe_skinny_decode PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  set_target_properties(bench_moe_skinny_decode PROPERTIES
    CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_moe_skinny_decode PRIVATE 1cat_sm70 CUDA::cudart pthread)
endif()

onecat_add_test_if_exists(test_exl3 "tests/test_exl3")
onecat_add_test_if_exists(test_mxfp4_order "tests/test_mxfp4_order")
if(TARGET test_mxfp4_order)
  set_tests_properties(test_mxfp4_order PROPERTIES RUN_SERIAL TRUE TIMEOUT 90 SKIP_RETURN_CODE 77)
endif()
onecat_add_test_if_exists(test_mla_history "tests/test_mla_history")
onecat_add_test_if_exists(test_mla_layout "tests/test_mla_layout")

# Four physical GPUs must be explicitly reserved. Never run in default CTest.
add_executable(test_mla_tp4 EXCLUDE_FROM_ALL tests/test_mla_tp4.cu)
target_include_directories(test_mla_tp4 PRIVATE "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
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
if(ONECAT_INDEX_EMIT)
  onecat_add_test_if_exists(test_mla_indexer_causal "tests/test_mla_indexer_causal")
  set_tests_properties(test_mla_indexer_causal PROPERTIES RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)
endif()
if(ONECAT_EXL3_ELECT_ONCE)
  if(NOT ONECAT_EXL3_FLOW_ZIP)
    message(FATAL_ERROR "Election sharing requires ONECAT_EXL3_FLOW_ZIP")
  endif()
  add_test(NAME test_exl3_elect_once COMMAND test_exl3_flow --require-elect-once)
endif()
if(ONECAT_EXL3_SHARED_A)
  add_test(NAME test_exl3_shared_a COMMAND test_exl3 --require-shared-a)
endif()
onecat_add_test_if_exists(test_engram_gate_tp4 "tests/test_engram_gate_tp4")
if(ONECAT_TEST_MLA_COMPACT_TP4)
  add_test(NAME test_engram_gate_mesh COMMAND test_engram_gate_tp4 --tp4)
  onecat_add_test_if_exists(test_tp4_broadcast_turns "tests/test_tp4_broadcast_turns")
  set_tests_properties(test_engram_gate_mesh test_tp4_broadcast_turns PROPERTIES
                       RUN_SERIAL TRUE TIMEOUT 120 SKIP_RETURN_CODE 77)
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
  target_include_directories(bench_exl3 PRIVATE "${ONECAT_CORE_DIR}/include" "${ONECAT_CORE_DIR}")
  target_link_libraries(bench_exl3 PRIVATE 1cat_sm70 CUDA::cudart)
  set_target_properties(bench_exl3 PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_target12_fp8.cu")
  add_executable(bench_target12_fp8 EXCLUDE_FROM_ALL tests/bench_target12_fp8.cu)
  target_include_directories(bench_target12_fp8 PRIVATE "${ONECAT_CORE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}" "${ONECAT_CORE_DIR}")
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
  DOC "Path to compiled 1CatRT 2.1.0 pure-Rust onecat binary"
)
if(NOT ONECAT_BIN)
  set(ONECAT_BIN "onecat" CACHE FILEPATH "Path to compiled 1CatRT 2.1.0 pure-Rust onecat binary" FORCE)
endif()

add_custom_target(v2_audit
  COMMAND bash "${ONECAT_REPO_ROOT}/tools/v2/check_v2_hygiene.sh"
          --all "${ONECAT_REPO_ROOT}" "${CMAKE_BINARY_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:1cat_sm70>:$ENV{LD_LIBRARY_PATH}"
          "${ONECAT_BIN}" audit-ptx "$<TARGET_FILE:1cat_sm70>" --arch sm70 --strict
  DEPENDS 1cat_sm70
  WORKING_DIRECTORY "${ONECAT_REPO_ROOT}"
  COMMENT "Running 1Cat v2 source/ELF hygiene gate & SM70 PTX/SASS zero-spill audit"
  VERBATIM
)
