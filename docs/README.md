# DeepSeek V4.1 Flash EXL3 · 8× V100

Start with the [fork overview](../README.md#what-changed-from-onecat) or the [detailed changes from OneCat V2](../CHANGELOG.md#deepseek-v41-flash-exl3-on-volta). This branch uses `onecat` and `lib1cat_sm70.so` from the **same** build (ABI 20313). It is not interchangeable with upstream binaries.

1. [Build the engine and Engram adapter](deepseek-v41-1214-sm70.md#rebuild-the-measured-profile)
2. [Download, verify and pack `.1cw`](1214-inputs.md) · [`prepare.sh`](../prepare.sh)
3. [8× V100 launch parameters](1214-inputs.md#reference-launch) · [PP2 × TP4 launcher](../tools/v2/v100-exl3.sh) · [Optional still images](1214-vision.md)
4. [Inside the Volta kernels](1214-kernels.md) · [Implementation notes](deepseek-v41-1214-sm70.md)
5. [Live agents vs scripted Harness](1214-results.md#coding-session) · [Build 10 + Vision B benchmarks](1214-results.md) · [Counters and request generator](1214-data/)
6. [Implementation history](1214-history.md) · [Test scope by build](1214-history.md#test-coverage-by-build)

## Inherited OneCat V2 documentation

These documents describe the upstream baseline, not the 1214 run. In particular, do not apply its PP4 startup recipe to this PP2 profile.

- **[SM70 (Tesla V100) Deployment Guide](sm70_deployment_guide.md)** — General deployment, Docker, multi-node PP4×TP4 and 1Cat Studio.
- **[Release Notes (2.3.0)](../RELEASE.md)** — What's new in 2.3.0, migration from V1 (`v1.6.1`), upgrade, and rollback procedures.
- **[Security Policy](../SECURITY.md)** — Private vulnerability reporting, V2 threat model, and API/media hardening.

### Contributors & Kernel/Model Engineers
- **[Contributing Overview](../CONTRIBUTING.md)** & **[Developer Guide](contributing/README.md)** — Local build/test/audit workflow, CI gates, DCO sign-off, and AI contribution rules.
- **[1Cat V2 Architecture Constitution](contributing/1cat-v2-architecture.md)** — 6-layer acyclic stack, C ABI rules, LOC caps, zero-`unsafe`/zero-panic invariants, and operator/model contracts.
- **[V2 Codebase Guide & Roadmap (中文)](design/v2-codebase-guide-and-roadmap.md)** — Full workspace navigation, reusable `blocks/*` catalog, 8 kernel capability families, and onboarding checklists.
- **[Runtime Acceptance Contract](contributing/1cat-development.md)** — Root-cause-driven experimentation, bounded numerical tolerances, and Track A/B evidence rules.
- **[Agent Instructions](../AGENTS.md)** & **[Editing Agent Instructions](contributing/editing-agent-instructions.md)** — Rules for AI-assisted contributions and keeping agent docs lean.
