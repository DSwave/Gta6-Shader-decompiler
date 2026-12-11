# ShaderLab Architecture, Coverage Matrices & Research Reference

See [Execution and validation](EXECUTION_AND_VALIDATION.md) for the current hardware, compilation, replay, and capability evidence.

## 1. Module Architecture (Phases 1–10)

| Module | Phase | Responsibility & Boundaries |
|---|---|---|
| `src/container/` | Core | Parses `DXBC`, `XDAT`, `xbop`, zlib `XBCH`, `FSSM`, `ILDN` PDB paths, `VSH1` host cache wrappers, and raw `.rdna2` streams |
| `src/isa/` | Core | Reachable GFX10/RDNA2 decoder (`decode`), SP3 formatter, and explicit capability table (`coverage.rs`) |
| `src/xbox/`, `src/raytracing/` | Core | Console-specific `XDAT`/spilled-root/Wave64 diagnostics and hardware BVH traversal structure analyzer |
| `src/analysis/` | Core | RPO, dominators/post-dominators, natural loops, structural `semantic_hash`, hazard diagnostics |
| `src/ir/`, `src/decompiler/` | Core | Typed SSA IR with `Phi`, `ValueMeta`, `RAW`/`WAR`/`WAW` mem deps, `OptMode::ExactPreserve` / `ReadableSimplify`, 3-mode HLSL (`Exact`/`Readable`/`Recompilable`) + irreducible switch fallback |
| `src/interp/` | Phase 1 | CPU software RDNA2 interpreter (`SGPR`, 64-lane `VGPR`, `EXEC`/`VCC`/`SCC`/`M0`, `LDS`, `VirtualGpuMemory`, `buffer_*`/`global_*` atomics, explicit `UnsupportedInstruction` errors) |
| `src/debugger/` | Phase 2 | Reversible step/back/run debugger with address & conditional breakpoints, register/memory watchpoints, live register diffing, and synchronized Disasm/IR/HLSL mapping |
| `src/symbolic/` | Phase 3 | Bounded path explorer, infeasible branch pruning, unreachable block & constant-output detection, plus built-in QF_BV32 canonicalizer / witness solver + optional `z3.exe` CLI |
| `src/diff/` | Phase 4 | Multi-layer comparison: byte hunks, register-normalized SP3 LCS alignment, CFG delta, resource diff, normalized IR equivalence, overall similarity % |
| `src/asm/` | Phase 5 | Two-pass SP3 assembler (`SOPP`/`SOPK`/`SOP1`/`SOPC`/`SOP2`/`VOP1`/`VOP2`/`VOPC`/`VOP3`) reusing `isa::opcodes`, label/branch resolution, literals, mandatory `isa::decode` round-trip check |
| `src/perf/` | Phase 6 | Static architectural occupancy, register/LDS bottlenecks, pipeline stall heuristics, coalescing risk & Wave64->Wave32 translation penalties (explicitly NOT timed GPU hardware counters) |
| `src/replay/` | Phase 7 | Imports capture JSON, schedules deterministic workgroups with shared LDS, and reports typed output comparisons and execution status |
| `src/db/` | Phase 8 | Embedded `rusqlite` SQLite database (`shaders`, `annotations`, `relationships`), incremental semantic-hash indexing, duplicate clusters, similarity query, cross-build diff, JSON v1 export |
| `src/plugin/` | Phase 9 | Trait-based container/ISA/IR-pass/decompiler/validator/exporter extension registry + standalone non-RDNA2 `ToyStackGPU` example plugin (`src/plugin/example_arch.rs`) |
| `src/gui.rs`, `src/gui_panels.rs` | Phase 10 | Dockable multi-panel `egui` workbench with persistent JSON layout (`layout.json`), keyboard shortcuts (`F5`/`F9`/`F10`/`Ctrl+1..9`), background async scanning & cancellation |

---

## 2. Explicit Scope, Validation & Honest Limitations

1. **Software Simulation vs Live Hardware**:
   - `interp`, `debugger`, and `replay` execute deterministic CPU software simulation over decoded RDNA2 instructions. Unimplemented instructions (such as `Mimg` image access and BVH ray traversal `image_bvh*_intersect_ray`, scratch, GDS, swizzled or formatted buffer access, buffer `lds`/`tfe` modes, or unmapped opcodes) fail explicitly with `InterpError::UnsupportedInstruction`. `VOP3P` packed math, `DPP`, `SDWA` and VOP3 `op_sel` are executed.
2. **Formal Symbolic & SMT Scope**:
   - `symbolic::check_equivalence` proves equivalence strictly for modeled 32-bit integer/bitvector/boolean expressions (`QF_BV32`).
   - Expressions involving unmodeled IEEE FP rounding, transcendentals, or opaque memory intrinsics explicitly return `EquivalenceOutcome::OutsideSupportedScope`.
   - When `z3.exe` is absent on `PATH`/`Z3_PATH`, non-canonicalizable queries run a 520-vector corner+PRNG witness search and return `Unknown` rather than falsely claiming proof.
3. **Assembler & Container Re-packing**:
   - `asm::assemble` supports `SOPP`, `SOPK`, `SOP1`, `SOPC`, `SOP2`, `VOP1`, `VOP2`, `VOPC`, and standard 2/3-dword `VOP3` formats and refuses unsupported opcodes (`AsmError::UnsupportedOpcode`).
   - `asm::export_patched_dxbc` explicitly refuses arbitrary DXBC/XBCH re-signing (`AsmError::ContainerRepackUnsupported`); raw `.rdna2` export is verified via round-trip `isa::decode`.
4. **Toolchain Detection**:
   - `dxc.exe` (Windows SDK `10.0.26100.0`) compiles valid `Recompilable` HLSL to SM 6.5 DXIL in automated tests.
   - `spirv-val.exe` and `z3.exe` are integrated when installed and explicitly report unavailable / fallback status otherwise.
