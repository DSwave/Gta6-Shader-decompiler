# GTA VI Shader Decompiler & ShaderLab (`gtavi-shader-decompiler`)

Production-grade **AMD RDNA2 / Xbox Series (GFX10)** shader reverse-engineering toolkit, **typed SSA IR engine**, **3-mode HLSL decompiler**, **DXC SM 6.5 verification harness**, **Xbox/Ray-Tracing static analyzer**, **parallel batch auditor**, and asynchronous **`eframe` / `egui` ShaderLab workbench**.

Designed for analyzing `game_scarlett_master.exe`, `XboxBvhBuilder.dll`, Xbox `DXBC`/`XDAT`/`XBCH`/`FSSM` containers, and `VSH1` shader caches — **without distributing any copyrighted game binaries or proprietary shaders**.

---

## Highlights & Internal Architecture

```
  [.dxbc / PE-embedded (.dll/.exe) / VSH1 Cache / Raw .rdna2]
                             │
                             ▼
     1. Container & Console Metadata (src/container/, src/xbox/)
        ├─ DXBC FourCC parts (DXIL, ACCC, ILDN PDB names, HASH, RTS0, ISG1, OSG1, PSG1)
        ├─ Xbox XDAT index + xbop options + zlib XBCH + FSSM GPU records
        └─ Root parameters, UsedResource bindings, Wave32/64, VGPR/SGPR/LDS, spilled s0/s1 ABI
                             │
                             ▼
     2. Reachable RDNA2 / GFX10 Decoder & Capability Matrix (src/isa/)
        ├─ SOP1/2/C/K/P, SMEM, VOP1/2/3/3P/C, VINTRP, DS, MUBUF, MTBUF, MIMG (BVH), FLAT/GLOBAL, EXP
        └─ Unknown opcodes explicitly flagged (<unknown:enc:op>) — never silently fabricated
                             │
                             ▼
     3. CFG, Ray-Tracing & Static Hazard Analysis (src/analysis/, src/raytracing/)
        ├─ Basic blocks, RPO, Cooper–Harvey–Kennedy Dominators/Post-Dominators, Natural Loops
        ├─ Graphviz (.dot) & Mermaid exporters + FNV-1a structural semantic hash clustering
        └─ Dedicated RT BVH analyzer + Wave64->Wave32 hazards + spilled ABI diagnostics
                             │
                             ▼
     4. Typed SSA IR & Dual-Mode Optimizer (src/ir/)
        ├─ RPO SSA conversion with Phi insertion & backedge backpatching
        ├─ Metadata: IrType, BitWidth, Uniformity, FpPrecision, def/use counts, RAW/WAR/WAW mem deps
        └─ OptMode::ExactPreserve vs OptMode::ReadableSimplify (local CSE + saturate/fma/lerp)
                             │
                             ▼
     5. Three-Mode HLSL Decompiler, Validator & Backends (src/decompiler/, src/backend/, src/validation/)
        ├─ Modes: Exact | Readable | Recompilable (w/ explicit DXC blockers & irreducible CFG fallback)
        ├─ Backends: HLSL + real Windows SDK dxc.exe (SM 6.5) + optional spirv-val
        ├─ Reference lane SSA interpreter (eval_ir_lane) supporting Wave32/Wave64 EXEC masks & loops
        └─ Versioned JSON export (schema 1.0.0) & library crate API (gtavi_shader_decompiler)
```

For full encoding matrices, Xbox ABI details, verification rules, and roadmap see [docs/ARCHITECTURE_AND_MATRICES.md](docs/ARCHITECTURE_AND_MATRICES.md).

---

## Build & Test

```powershell
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo build --release
```

---

## CLI Usage

```powershell
# Launch interactive async ShaderLab desktop workbench
.\target\release\gtavi-shader-decompiler.exe gui
.\target\release\gtavi-shader-decompiler.exe gui "C:\path\to\XboxBvhBuilder.dll"

# List embedded GPU programs
.\target\release\gtavi-shader-decompiler.exe inspect "C:\path\to\XboxBvhBuilder.dll" --list

# Inspect metadata, Xbox ABI, RT eligibility, verification & diagnostics (+ real dxc check)
.\target\release\gtavi-shader-decompiler.exe inspect "C:\path\to\XboxBvhBuilder.dll" --index 26 --verify-dxc

# Annotated SP3 disassembly and typed SSA IR (--exact or simplified)
.\target\release\gtavi-shader-decompiler.exe disasm "C:\path\to\XboxBvhBuilder.dll" --index 26
.\target\release\gtavi-shader-decompiler.exe ir "C:\path\to\XboxBvhBuilder.dll" --index 26 --exact

# Decompile in Exact, Readable, or Recompilable mode
.\target\release\gtavi-shader-decompiler.exe decompile "C:\path\to\XboxBvhBuilder.dll" --index 26 --mode readable
.\target\release\gtavi-shader-decompiler.exe decompile "C:\path\to\XboxBvhBuilder.dll" --index 26 --mode recompilable --verify-dxc

# Export full analysis + SSA IR + HLSL package as Schema 1.0.0 JSON
.\target\release\gtavi-shader-decompiler.exe export-json "C:\path\to\XboxBvhBuilder.dll" --index 0 --out shader.json

# Parallel batch audit (with persistent disk cache under %LOCALAPPDATA%\gtavi-shaderlab\audit-cache-v1)
.\target\release\gtavi-shader-decompiler.exe audit "C:\path\to\XboxBvhBuilder.dll" --md audit.md --json audit.json
.\target\release\gtavi-shader-decompiler.exe audit "%LOCALAPPDATA%\victory\cache\shaders" --limit 500 --no-cache --json vsh.json

# Compare two audit builds (added/removed/changed semantic hashes, delta hazards)
.\target\release\gtavi-shader-decompiler.exe audit-diff baseline.json target.json
```

---

## Real Observed Benchmarks & Verification Output

Measured on release builds with Windows SDK `dxc.exe` (`10.0.26100.0`):

- **`XboxBvhBuilder.dll` batch audit (`--no-cache`)**: `52` embedded RDNA2 Compute Shaders (`49,572` instructions decoded, `100.00%` opcode coverage, `0` unknown opcodes, `52` spilled root tables, `10` Wave64 hazards, `1` duplicate semantic hash cluster matching `PrefixSum1024`/`PrefixSum2048` at `77817f4d`) scanned in **33.0 ms** scan core (**96.7 ms** total CLI process time).
- **Host `VSH1` DXIL shader cache (500 files)**: **71.3 ms** internal scan cold (`0` cache hits) -> **35.4 ms** internal scan warm (`200` cache hits reused from disk cache).
- **Synthetic `saturate(a * b + c)` & irreducible CFG decompilation**: Verified equivalent between `OptMode::ExactPreserve` and `OptMode::ReadableSimplify` across finite, `-0.0`, `Inf`, and `NaN` cases via `eval_ir_lane`, and compiled to valid DXIL SM 6.5 (`cs_6_5`) via Windows SDK `dxc.exe`.

### Excerpt: Reconstructed `GetBVHCompactedSize` (`Readable` Mode)

```hlsl
// Shader:       GetBVHCompactedSize
// Target Stage: Compute Shader | Wave32 | VGPRs=5 SGPRs=5 LDS=0B
// ABI [verified]: Root table spilled via 40-bit pointer (s0, s1 & 0xff)
t10 = global_load_dword(t4, 4); // v0
t12 = 1 + t10; // v0
t13 = t12 << 6; // v1
if (s14 != 1) {
    if (s14 != 2) {
        if (!(s14 != 3)) {
            t27 = t12 << 2; // v1
            buffer_store_dword(s6, t12, 0u, t27);
            buffer_store_dword(t14, t12, 0u, t12);
        }
        return;
    } else {
        // ... query mode 2
    }
} else {
    buffer_store_dwordx2(t9, t12, 0u, t13);
    return;
}
```

---

## Library Usage (`gtavi_shader_decompiler`)

```rust
use std::path::Path;
use gtavi_shader_decompiler::{load_file, DecompiledShader, build_export_package};

let shaders = load_file(Path::new("shader.dxbc"))?;
let decompiled = DecompiledShader::from_loaded_with_options(shaders.into_iter().next().unwrap(), false)?;
let export_json = serde_json::to_string_pretty(&build_export_package(&decompiled))?;
```

---

## License

GPL-3.0-or-later (see [LICENSE](LICENSE)). Opcode name tables derived from Mesa's `aco_opcodes.py` (`mesa-22.3.0`, GFX10) under MIT license attribution in `src/isa/opcodes.rs`.
