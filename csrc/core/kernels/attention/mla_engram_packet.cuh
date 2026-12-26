// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
#pragma once

#include "mla_common.cuh"

namespace {

// TP4 wire row: 1280 FP16 V, one FP32 gate, three zero words (INT32 AllGather).
struct EngramPacket {
  uint4 v[160];
  float4 gate;
};
static_assert(sizeof(EngramPacket) == 2576);

__device__ __forceinline__ float4 engram_add4(float4 h, float gate, uint2 v) {
  const auto* vh = reinterpret_cast<const __half2*>(&v);
  const float2 a = __half22float2(vh[0]), b = __half22float2(vh[1]);
  return make_float4(fmaf(gate, a.x, h.x), fmaf(gate, a.y, h.y),
                     fmaf(gate, b.x, h.z), fmaf(gate, b.y, h.w));
}

__global__ __launch_bounds__(256, 4) void v41_engram_apply(OnecatNgramGateDesc p) {
  const int t = blockIdx.x, s = blockIdx.y;
  const auto* rows = static_cast<const EngramPacket*>(p.value) + t;
  const float gate = rows[s * p.num_tokens].gate.x;
  auto* h = reinterpret_cast<float4*>(p.hidden_inout_fp32) + (4 * t + s) * 1280;
  for (int i = threadIdx.x; i < 1280; i += 256) {
    const auto* v = reinterpret_cast<const uint2*>(rows[(i / 320) * p.num_tokens].v);
    h[i] = engram_add4(h[i], gate, __ldg(v + i % 320));
  }
}

}  // namespace
