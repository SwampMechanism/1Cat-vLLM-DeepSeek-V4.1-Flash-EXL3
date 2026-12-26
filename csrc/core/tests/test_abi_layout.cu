// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Automated C<->Rust ABI Layout Table Self-Verification Test.
// Validates onecat_abi_layout_table() covers every Onecat*Desc struct cleanly
// with valid sizes, strictly monotonic in-bounds field offsets, and zero
// duplicate struct or field entries.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/comm.h"
#include "onecat/compiled_runner.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <type_traits>

int main() {
  static_assert(ONECAT_ABI_VERSION == 20401u, "expected combined 1CatRT ABI 20401");
  static_assert(sizeof(OnecatMoeSkinnyW2Desc) == 160);
  static_assert(sizeof(OnecatMoeSkinnyNvfp4W2Desc) == 176);
  using WeightBroadcast = OnecatStatus (*)(OnecatComm, void*, size_t, OnecatStream);
  static_assert(std::is_same_v<WeightBroadcast, decltype(&onecat_comm_broadcast_weights)>);
  using Exl3Route = OnecatStatus (*)(const OnecatMoeRouterSqrtSpDesc*,
                                     const OnecatMoeExl3ForwardDesc*, OnecatStream,
                                     OnecatStream, OnecatEvent, OnecatEvent);
  static_assert(std::is_same_v<Exl3Route, decltype(&onecat_moe_exl3_route_fp32)>);
  static_assert(std::is_same_v<decltype(&onecat_attn_mla_index_owner_check),
                               decltype(&onecat_attn_mla_index_score_owner_fp32)>);
  static_assert(sizeof(OnecatMlaHistory) == 48);
  static_assert(offsetof(OnecatMlaHistory, peers) == 0);
  static_assert(offsetof(OnecatMlaHistory, shards) == 32);
  static_assert(offsetof(OnecatMlaHistory, rank) == 36);
  static_assert(offsetof(OnecatMlaHistory, packed) == 40);
  static_assert(offsetof(OnecatMlaHistory, blocks) == 44);
  static_assert(sizeof(OnecatMlaWindow) == 16);
  static_assert(offsetof(OnecatMlaWindow, state_slots) == 0);
  static_assert(offsetof(OnecatMlaWindow, stride) == 8);
  static_assert(offsetof(OnecatMlaWindow, slots) == 12);
  static_assert(sizeof(OnecatPagedLatentWriteDesc) == 112);
  static_assert(offsetof(OnecatPagedLatentWriteDesc, history) == 64);
  static_assert(sizeof(OnecatMlaIndexPartialDesc) == 128);
  static_assert(offsetof(OnecatMlaIndexPartialDesc, history) == 80);
  static_assert(sizeof(OnecatMlaAttnDesc) == 208);
  static_assert(offsetof(OnecatMlaAttnDesc, history) == 144);
  static_assert(offsetof(OnecatMlaAttnDesc, window) == 192);
  static_assert(sizeof(OnecatMlaPrepDesc) == 112);
  static_assert(offsetof(OnecatMlaPrepDesc, window) == 96);
  static_assert(sizeof(OnecatMoeRouterSqrtSpDesc) == 80);
  static_assert(offsetof(OnecatMoeRouterSqrtSpDesc, ws_scores_fp32) == 32);
  static_assert(sizeof(OnecatMoeExl3ForwardDesc) == 128);
  static_assert(offsetof(OnecatMoeExl3ForwardDesc, shared_done_event) == 56);
  static_assert(offsetof(OnecatMoeExl3ForwardDesc, codes_bytes) == 88);
  static_assert(offsetof(OnecatMoeExl3ForwardDesc, tuning) == 124);
  if (onecat_abi_version() != ONECAT_ABI_VERSION) {
    std::fprintf(stderr,
                 "[FAIL] onecat_abi_version() returned %u, expected %u\n",
                 onecat_abi_version(), ONECAT_ABI_VERSION);
    return 1;
  }

  OnecatBackendInfo info{};
  if (onecat_query_backend_info(&info) != ONECAT_OK || info.abi_version != ONECAT_ABI_VERSION) {
    std::fprintf(stderr, "[FAIL] backend identity does not match ABI 20401\n");
    return 1;
  }
  // This shared CTest also links against backends without the Atlas kernels.
  // The layout and prototype checks above apply to every target. Keep strong
  // link references to the actual operators in all Volta builds.
#if !defined(__CUDA_ARCH_LIST__) || __CUDA_ARCH_LIST__ == 700
  // Unlike test_exl3_flow this runs with ZIP both disabled and enabled.
  // No buffers, streams, events or CUDA context are needed for these cases.
  OnecatMoeRouterSqrtSpDesc router{};
  OnecatMoeExl3ForwardDesc moe{};
  auto route = [](const OnecatMoeRouterSqrtSpDesc* r, const OnecatMoeExl3ForwardDesc* d) {
    return onecat_moe_exl3_route_fp32(r, d, nullptr, nullptr, nullptr, nullptr);
  };
  if (route(nullptr, nullptr) != ONECAT_ERR_INVALID_ARG ||
      route(nullptr, &moe) != ONECAT_ERR_INVALID_ARG ||
      route(&router, nullptr) != ONECAT_ERR_INVALID_ARG || route(&router, &moe) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] EXL3 route null descriptor or empty batch contract\n");
    return 1;
  }
  constexpr int invalid_counts[][2] = {{0, 1}, {1, 0}, {-1, -1}, {5, 6}};
  for (const auto& [rm, dm] : invalid_counts) {
    router.num_tokens = rm;
    moe.num_tokens = dm;
    if (route(&router, &moe) != ONECAT_ERR_INVALID_ARG) {
      std::fprintf(stderr, "[FAIL] EXL3 route expected INVALID_ARG for %d/%d tokens\n", rm, dm);
      return 1;
    }
  }
  onecat_clear_error();

  // Exercise the exported check without a CUDA context, including non-fast builds.
  const auto expected = onecat_attn_mla_index_owner_available() ? ONECAT_ERR_INVALID_ARG
                                                               : ONECAT_ERR_UNSUPPORTED;
  if (onecat_attn_mla_index_owner_check(nullptr, nullptr, nullptr, 0, nullptr) != expected) {
    std::fprintf(stderr, "[FAIL] unexpected MLA owner preflight status for null arguments\n");
    return 1;
  }

#else
  if (info.min_sm == 70u) {
    std::fprintf(stderr, "[FAIL] Atlas checks require the matching CUDA target\n");
    return 1;
  }
#endif

  size_t count = 0;
  const OnecatAbiLayoutEntry* table = onecat_abi_layout_table(&count);
  if (table == nullptr || count == 0) {
    std::fprintf(stderr,
                 "[FAIL] onecat_abi_layout_table returned empty/null\n");
    return 1;
  }
  if (onecat_abi_layout_table(nullptr) != table) {
    std::fprintf(stderr,
                 "[FAIL] onecat_abi_layout_table(nullptr) pointer mismatch\n");
    return 1;
  }

  std::set<std::string> seen_structs;
  std::set<std::string> seen_fields;
  std::string cur_struct;
  size_t cur_size = 0;
  size_t prev_offset = 0;
  bool have_prev_field = false;
  size_t num_structs = 0;
  size_t num_fields = 0;

  for (size_t i = 0; i < count; ++i) {
    const OnecatAbiLayoutEntry& e = table[i];
    if (e.struct_name == nullptr || e.struct_name[0] == '\0') {
      std::fprintf(stderr, "[FAIL] entry %zu has empty struct_name\n", i);
      return 1;
    }
    if (e.field_name == nullptr) {
      if (num_structs > 0 && seen_fields.empty()) {
        std::fprintf(stderr, "[FAIL] struct %s has zero fields\n",
                     cur_struct.c_str());
        return 1;
      }
      cur_struct = e.struct_name;
      cur_size = e.size_or_offset;
      if (cur_size == 0) {
        std::fprintf(stderr, "[FAIL] struct %s has size 0\n",
                     cur_struct.c_str());
        return 1;
      }
      if (!seen_structs.insert(cur_struct).second) {
        std::fprintf(stderr, "[FAIL] duplicate struct entry: %s\n",
                     cur_struct.c_str());
        return 1;
      }
      seen_fields.clear();
      have_prev_field = false;
      prev_offset = 0;
      ++num_structs;
    } else {
      if (cur_struct != e.struct_name) {
        std::fprintf(stderr,
                     "[FAIL] entry %zu field %s belongs to %s, expected %s\n",
                     i, e.field_name, e.struct_name, cur_struct.c_str());
        return 1;
      }
      if (!seen_fields.insert(e.field_name).second) {
        std::fprintf(stderr, "[FAIL] duplicate field %s::%s\n",
                     cur_struct.c_str(), e.field_name);
        return 1;
      }
      if (e.size_or_offset >= cur_size) {
        std::fprintf(
            stderr, "[FAIL] field %s::%s offset %zu >= struct size %zu\n",
            cur_struct.c_str(), e.field_name, e.size_or_offset, cur_size);
        return 1;
      }
      if (have_prev_field && e.size_or_offset <= prev_offset) {
        std::fprintf(
            stderr, "[FAIL] non-monotonic offset for %s::%s (%zu <= %zu)\n",
            cur_struct.c_str(), e.field_name, e.size_or_offset, prev_offset);
        return 1;
      }
      prev_offset = e.size_or_offset;
      have_prev_field = true;
      ++num_fields;
    }
  }

  if (num_structs == 0 || seen_fields.empty()) {
    std::fprintf(stderr, "[FAIL] final struct %s has zero fields\n",
                 cur_struct.c_str());
    return 1;
  }

  if (num_structs != 163u || num_fields != 2423u) {
    std::fprintf(stderr, "[FAIL] expected 163 guarded ABI structs and 2423 fields, got %zu/%zu\n",
                 num_structs, num_fields);
    return 1;
  }
  const char* kRequiredStructs[] = {
      "OnecatDeviceInfo",
      "OnecatBackendInfo",
      "OnecatSmPartitionInfo",
      "OnecatVramPoolStats",
      "OnecatAbiLayoutEntry",
      "OnecatMoeSkinnyW2Desc",
      "OnecatMoeRouterSqrtSpDesc",
      "OnecatMoeExl3ForwardDesc",
      "OnecatQkNormMropeKvDesc",
      "OnecatMlaHistory",
      "OnecatMlaWindow",
      "OnecatPagedLatentWriteDesc",
      "OnecatMlaIndexPartialDesc",
      "OnecatMlaAttnDesc",
      "OnecatMlaPrepDesc",
      "OnecatDecodeRingAdvanceDesc",
      "OnecatGemmBf16Desc",
      "OnecatMoeNvfp4GroupedDesc",
      "OnecatMoeDenseDesc",
      "OnecatRelPagedAttnDesc",
      "OnecatAttnResStackDesc",
      "OnecatSpecSelectorDesc",
      "OnecatLoopControllerDesc",
      "OnecatMoeNvfp4SoftcapDesc",
      "OnecatSpecRnnMarkovDesc",
      "OnecatDenseLinearExDesc",
      "OnecatLoraBgmvDesc",
      "OnecatDcpSlotMapDesc",
      "OnecatDcpPagedLseDesc",
      "OnecatDcpLseCombineDesc",
      "OnecatMlaRingPrepDesc",
      "OnecatMlaRingCommitDesc",
      "OnecatPagedLatentInt8WriteDesc",
      "OnecatMlaIndexInt8Desc",
      "OnecatMlaTopkLocalDesc",
      "OnecatMlaTopkMergeDesc",
      "OnecatMlaDcpInt8AttnDesc",
      "OnecatMlaDcpCombineDesc",
      "OnecatKvBlockTransferDesc",
      "OnecatMoeMxfp4LatentDesc",
      "OnecatDcpTokenSparseMqaDesc",
      "OnecatGdpStepDesc",
      "OnecatWideResDesc",
      "OnecatMoeSigmoidTopkDesc",
      "OnecatLayerNormDesc",
      "OnecatDsaIndexerPrepDesc",
      "OnecatDcpMqaKvWriteDesc",
      "OnecatCommWideResDesc",
      "OnecatCommSandwichNormDesc",
      "OnecatCommSegmentRmsDesc",
      "OnecatCommMoeRouteSumRmsNormDesc",
      "OnecatTieredKvPackDesc",
      "OnecatTieredKvLayerDesc",
      "OnecatTieredKvWriteDesc",
      "OnecatTieredKvResolveDesc",
      "OnecatMgvNormDesc",
      "OnecatTemporalGnSiluDesc",
      "OnecatPad3dIm2colDesc",
      "OnecatAudioConv1dDesc",
      "OnecatAudioConvTranspose1dDesc",
  };
  for (const char* req : kRequiredStructs) {
    if (seen_structs.find(req) == seen_structs.end()) {
      std::fprintf(stderr, "[FAIL] required ABI struct missing: %s\n", req);
      return 1;
    }
  }

  // Direct compile-time sanity check against representative descriptors across
  // all headers (C ABI <-> C++20 compilation parity).
  static_assert(sizeof(OnecatAbiLayoutEntry) >= 3 * sizeof(size_t),
                "unexpected OnecatAbiLayoutEntry layout");
  static_assert(sizeof(OnecatDeviceInfo) > 0, "empty OnecatDeviceInfo");
  static_assert(sizeof(OnecatSmPartitionInfo) > 0,
                "empty OnecatSmPartitionInfo");
  static_assert(sizeof(OnecatVramPoolStats) > 0, "empty OnecatVramPoolStats");
  static_assert(offsetof(OnecatMoeSkinnyW2Desc, num_experts) >
                    offsetof(OnecatMoeSkinnyW2Desc, top_k),
                "OnecatMoeSkinnyW2Desc::num_experts must follow top_k");
  static_assert(sizeof(OnecatCommRmsNormDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatCommSegmentRmsDesc) == 72,
                "OnecatCommSegmentRmsDesc size");
  static_assert(sizeof(OnecatCommSandwichNormDesc) == 64,
                "OnecatCommSandwichNormDesc size");
  static_assert(sizeof(OnecatCommWideResDesc) == 112, "OnecatCommWideResDesc size");
  static_assert(sizeof(OnecatCommMoeRouteSumRmsNormDesc) == 64,
                "OnecatCommMoeRouteSumRmsNormDesc size");
  static_assert(sizeof(OnecatPagedAttnDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatGemmNvfp4Desc) > 0, "empty desc");
  static_assert(sizeof(OnecatMoeFusedDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatMoeMxfp4LatentDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatDcpTokenSparseMqaDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatGdpStepDesc) == 208, "OnecatGdpStepDesc size");
  static_assert(sizeof(OnecatWideResDesc) == 120, "OnecatWideResDesc size");
  static_assert(sizeof(OnecatMoeSigmoidTopkDesc) == 80, "OnecatMoeSigmoidTopkDesc size");
  static_assert(sizeof(OnecatLayerNormDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatDsaIndexerPrepDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatDcpMqaKvWriteDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatTieredKvPackDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatTieredKvLayerDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatTieredKvWriteDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatTieredKvResolveDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatRmsNormDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatSpecMarkovDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatGdnStepDesc) > 0, "empty desc");
  static_assert(offsetof(OnecatGdnVerify3In1Desc, o_f32_scratch) >
                    offsetof(OnecatGdnVerify3In1Desc, out_k16),
                "OnecatGdnVerify3In1Desc::o_f32_scratch must follow out_k16");
  static_assert(sizeof(OnecatVisionSdpaDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatMgvNormDesc) == 64);
  static_assert(offsetof(OnecatMgvNormDesc, write_x) == 61);
  static_assert(sizeof(OnecatTemporalGnSiluDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatPad3dIm2colDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatAudioConv1dDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatAudioConvTranspose1dDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatCompiledCreateDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatCompiledInfo) > 0, "empty desc");
  static_assert(sizeof(OnecatDpSeqDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatDpBatchDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatCompiledStepDesc) > 0, "empty desc");
  static_assert(sizeof(OnecatDpSeqOutput) > 0, "empty desc");
  static_assert(sizeof(OnecatCompiledStepResult) > 0, "empty desc");
  static_assert(sizeof(OnecatKvTransferOp) > 0, "empty desc");

  std::printf(
      "[PASS] test_abi_layout: verified %zu ABI structs "
      "(%zu fields, %zu total table entries, abi_ver=%u)\n",
      num_structs, num_fields, count, onecat_abi_version());
  return 0;
}
