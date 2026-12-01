# GTA VI Shader Decompiler & ShaderLab (`gtavi-shader-decompiler`)

Interactive **AMD RDNA2 / Xbox Series (GFX10)** shader reverse-engineering workbench, **software GPU instruction interpreter & reversible debugger**, **typed SSA IR & symbolic/SMT analyzer**, **3-mode HLSL decompiler**, **DXC SM 6.5 verification harness**, **RDNA2 SP3 assembler**, **architecture-aware static perf estimator**, **runtime capture replay harness**, **SQLite research database**, **extensible plugin API**, and **`eframe` / `egui` dockable ShaderLab GUI**.

Designed for offline reverse-engineering of `game_scarlett_master.exe`, `XboxBvhBuilder.dll`, Xbox `DXBC`/`XDAT`/`XBCH`/`FSSM` containers, and `VSH1` shader caches — **without distributing any proprietary binaries or assets**.

---

## Architecture (Phases 1–10)

```
  [.dxbc / PE-embedded (.dll/.exe) / VSH1 Cache / Xbox Native Blobs / AMDGPU ELF / Raw .rdna2 / Plugin Containers]
                                       │
                                       ▼
     1. Container, Xbox ABI & Ray-Tracing Analyzers (src/container/, src/xbox/, src/raytracing/)
     2. Reachable GFX10 / RDNA2 Decoder & Capability Matrix (src/isa/, src/isa/coverage.rs)
     3. Control-Flow, Semantic Hashing & Multi-Layer Shader Diff Engine (src/analysis/, src/diff/)
     4. Typed SSA IR, Dual-Mode Optimizer & Symbolic / SMT Equivalence Engine (src/ir/, src/symbolic/)
     5. Three-Mode HLSL Decompiler (`Exact` | `Readable` | `Recompilable`) + DXC/SPIR-V Backends (src/decompiler/, src/backend/)
     6. Software RDNA2 Interpreter, Reversible Debugger & Dispatch Capture Replay (src/interp/, src/debugger/, src/replay/)
     7. Supported RDNA2 SP3 Assembler & Safe Binary/IR Editing (src/asm/)
     8. Static Architecture Occupancy, Stall & Coalescing Profiler (src/perf/)
     9. Persistent Embedded SQLite Research Database + Parallel Batch Cache (src/db/, src/audit.rs)
    10. Architecture-Independent Plugin Registry + Persistent Dockable ShaderLab Workbench (src/plugin/, src/gui.rs, src/gui_panels.rs)
```

For capability and solver scope, see [Architecture](docs/ARCHITECTURE_AND_MATRICES.md). For DXIL/SPIR-V export, replay options, GPU fixtures, and measurements, see [Execution and validation](docs/EXECUTION_AND_VALIDATION.md).

---

## Build & Verification

```powershell
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo build --release
```

---

## Debugging from a shader offset

Right-click an instruction in the **Disasm|IR|HLSL** or **Debugger** tab and choose
**Start debugging here**. You can also enter a hexadecimal or decimal byte offset in
the Debugger. Entering a known secondary entry can expose instructions that are
unreachable from the shader's default entry. **Restart** keeps the selected offset.
**Reset to entry** returns to offset zero.

A new session starts with the configured initial registers and memory. When starting
partway through a shader, set any inputs required by the instructions you skipped.

## Additional shader inputs

- Open standalone Xbox `FSPX`, `XBCH`, and `FSSM` blobs directly.
- Open little-endian AMDGPU ELF objects with GFX10.1 or GFX10.3 processor flags and
  sized function symbols in executable sections. Functions with unresolved relocations
  are skipped. Use `inspect --list` to see the available functions.
- ELF and raw machine code currently use compute-stage, Wave32 defaults for analysis
  and replay. Raw and Xbox streams use the Xbox opcode naming convention. ELF uses
  its processor flags to select the opcode names.

Opcode recognition, software execution, and recompilable HLSL have separate coverage.
See [Execution and validation](docs/EXECUTION_AND_VALIDATION.md) for backend limits.

## CLI Usage

```powershell
# Launch dockable ShaderLab GUI workbench (hotkeys: F5 Run, F10 Step, Shift+F10 Back, F9 Breakpoint, Ctrl+1..9 Tabs)
.\target\release\gtavi-shader-decompiler.exe gui
.\target\release\gtavi-shader-decompiler.exe gui "C:\path\to\XboxBvhBuilder.dll"

# Container inspection, SP3 disassembly, SSA IR, 3-mode HLSL, CFG, and JSON Schema v1.0.0 export
.\target\release\gtavi-shader-decompiler.exe inspect "C:\path\to\XboxBvhBuilder.dll" --list
.\target\release\gtavi-shader-decompiler.exe inspect "C:\path\to\XboxBvhBuilder.dll" --index 26 --verify-dxc
.\target\release\gtavi-shader-decompiler.exe decompile "C:\path\to\XboxBvhBuilder.dll" --index 26 --mode readable
.\target\release\gtavi-shader-decompiler.exe decompile "C:\path\to\XboxBvhBuilder.dll" --index 26 --mode recompilable --verify-dxc
.\target\release\gtavi-shader-decompiler.exe export-json "C:\path\to\XboxBvhBuilder.dll" --index 0 --out shader.json

# RDNA2 software simulation, symbolic exploration, diffing, assembly, perf & capture replay
.\target\release\gtavi-shader-decompiler.exe sim shader.rdna2 --max-steps 5000 --start-offset 0x20
.\target\release\gtavi-shader-decompiler.exe symbolic "C:\path\to\XboxBvhBuilder.dll" --index 0 --max-paths 16
.\target\release\gtavi-shader-decompiler.exe diff "C:\path\to\XboxBvhBuilder.dll" --index-a 32 "C:\path\to\XboxBvhBuilder.dll" --index-b 31
.\target\release\gtavi-shader-decompiler.exe assemble kernel.sp3 --out kernel.rdna2
.\target\release\gtavi-shader-decompiler.exe perf "C:\path\to\XboxBvhBuilder.dll" --index 32 --profile ada
.\target\release\gtavi-shader-decompiler.exe replay kernel.rdna2 capture.json

# Binary artifacts and a controlled hardware compute fixture
.\target\release\gtavi-shader-decompiler.exe coverage
.\target\release\gtavi-shader-decompiler.exe compile kernel.rdna2 --target dxil --output kernel.dxil
.\target\release\gtavi-shader-decompiler.exe compile kernel.rdna2 --target spirv --output kernel.spv
.\target\release\gtavi-shader-decompiler.exe hardware-smoke --backend d3d12
.\target\release\gtavi-shader-decompiler.exe hardware-smoke --backend vulkan

# Parallel batch audit, SQLite research DB indexing, cross-build diff & plugins
.\target\release\gtavi-shader-decompiler.exe audit "C:\path\to\XboxBvhBuilder.dll" --md bvh.md --json bvh.json
.\target\release\gtavi-shader-decompiler.exe db-index "C:\path\to\XboxBvhBuilder.dll" --build-tag xbox-bvh
.\target\release\gtavi-shader-decompiler.exe audit-diff baseline.json target.json
.\target\release\gtavi-shader-decompiler.exe plugins
```

---

## Observed Benchmarks & Test Results

- **Current execution checks and timings** are documented in [Execution and validation](docs/EXECUTION_AND_VALIDATION.md). The following game-corpus numbers are historical.
- **Real Target `XboxBvhBuilder.dll` (`52` Compute Shaders, `49,572` instructions)**:
  - `100.00%` decoded instruction coverage (`0` unknown opcodes) in **33.0 ms** batch scan (`96.7 ms` cold CLI).
  - Cross-build SQLite DB indexing (`db-index`): **89.5 ms** cold -> **62.0 ms** incremental warm re-index.
  - Normalized diff between `PrefixSum1024` and `PrefixSum2048`: `98.15%` normalized instruction similarity, `semantic_exact_match = true`, `overall_similarity_pct = 97.89%`.
- **Host `VSH1` Shader Cache (`500` DXIL files)**: **71.3 ms** cold vs **35.4 ms** warm (`200` cached hits).

---

## License

GPL-3.0-or-later (see [LICENSE](LICENSE)). Opcode tables derived from Mesa's `aco_opcodes.py` (`mesa-22.3.0`, GFX10) under MIT attribution in `src/isa/opcodes.rs`.
