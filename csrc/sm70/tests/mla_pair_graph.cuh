// SPDX-License-Identifier: Apache-2.0
// Inspect the actual two-kernel chain, not a feature flag or a preload vote.
// Included after the owning CTest's CU and CHECK macros.
#pragma once

struct MlaLaunch {
  unsigned x, y, threads, shared;
};

template <class F>
void check_mla_pair(cudaStream_t stream, F launch, MlaLaunch first, MlaLaunch second,
                    bool replay = false) {
  cudaGraph_t graph{};
  CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  launch();
  CU(cudaStreamEndCapture(stream, &graph));
  size_t n = 0;
  CU(cudaGraphGetNodes(graph, nullptr, &n));
  CHECK(n == 2);
  cudaGraphNode_t nodes[2]{};
  CU(cudaGraphGetRootNodes(graph, nodes, &n));
  CHECK(n == 1);
  CU(cudaGraphNodeGetDependentNodes(nodes[0], nodes + 1, &n));
  CHECK(n == 1);
  for (int i = 0; i < 2; ++i) {
    cudaKernelNodeParams p{};
    CU(cudaGraphKernelNodeGetParams(nodes[i], &p));
    const auto expected = i ? second : first;
    CHECK(p.gridDim.x == expected.x && p.gridDim.y == expected.y && p.gridDim.z == 1);
    CHECK(p.blockDim.x == expected.threads && p.blockDim.y == 1 && p.blockDim.z == 1);
    CHECK(p.sharedMemBytes == expected.shared);
  }
  if (replay) {
    cudaGraphExec_t exec{};
    CU(cudaGraphInstantiate(&exec, graph, 0));
    CU(cudaGraphLaunch(exec, stream));
    CU(cudaStreamSynchronize(stream));
    CU(cudaGraphExecDestroy(exec));
  }
  CU(cudaGraphDestroy(graph));
}
