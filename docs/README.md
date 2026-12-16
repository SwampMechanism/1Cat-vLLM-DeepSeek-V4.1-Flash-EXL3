# DeepSeek V4.1 Flash EXL3 · 8× V100

Start with the [fork overview](../README.md). This branch uses `onecat` and `lib1cat_sm70.so` from the **same** build (ABI 20313). It is not interchangeable with upstream binaries.

1. [Architecture, feature flags and build](deepseek-v41-1214-sm70.md)
2. [Weights, Engram, packing and two-stage launch](1214-inputs.md)
3. [Optional still images and matched text checks](1214-vision.md)
4. [Benchmarks and test scope](1214-results.md) · [Saved counters and recalculation](1214-data/)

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
