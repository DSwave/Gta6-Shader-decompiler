# GTA VI Shader Decompiler & ShaderLab (`gtavi-shader-decompiler`)

Reverse-engineering toolkit, **RDNA2 / Xbox Series (GFX10)** disassembler, CFG/dominator/loop structurizer, typed SSA IR lifter, high-level **HLSL decompiler**, multi-threaded **batch shader auditor**, and native **`eframe` / `egui` ShaderLab workbench** for GTA VI (`game_scarlett_master.exe` / `XboxBvhBuilder.dll` / Xbox DXBC & shader caches).

---

## Architecture

```
  [.dxbc / .dll (XboxBvhBuilder) / VSH1 Cache / Raw .rdna2]
                             │
                             ▼
     1. Container & Metadata Parser (src/container/)
        ├─ DXBC FourCC parts (DXIL, ACCC, ILDN PDB names, HASH, RTS0, ISG1, OSG1, PSG1)
        ├─ Xbox XDAT index + zlib XBCH + FSSM native GPU program headers
        └─ Root parameters, UsedResource bindings, Wave32/64, VGPR/SGPR/LDS, spilled s0/s1 detection
                             │
                             ▼
     2. Reachable RDNA2 / GFX10 Decoder & SP3 Disassembler (src/isa/)
        └─ SOP1/2/C/K/P, SMEM, VOP1/2/3/3P/C, VINTRP, DS, MUBUF, MTBUF, MIMG (BVH), FLAT/GLOBAL, EXP
                             │
                             ▼
     3. Control Flow Graph & Static Analyzer (src/analysis/)
        ├─ Basic blocks, RPO, Cooper–Harvey–Kennedy Dominators & Post-Dominators, Natural Loops
        ├─ Graphviz (.dot) & Mermaid flowchart exporters
        └─ Console hazards: BVH traversal, Wave64->Wave32 hazards, spilled fences, spin loops, VGPR pressure
                             │
                             ▼
     4. Architecture-Independent ShaderLab SSA IR + Idiom Optimizer (src/ir/)
        ├─ Typed SSA lifting + spilled 40-bit user-data resolution
        └─ Algebraic simplification: saturate(), a*b+c FMA, lerp(), copy prop, expression inlining
                             │
                             ▼
     5. Structured HLSL Decompiler (src/decompiler/) + Parallel Auditor (src/audit.rs) + ShaderLab GUI (src/gui.rs)
```

---

## Build

```powershell
cargo build --release
```

---

## Usage

### Launch Desktop GUI (`ShaderLab`)

```powershell
# Launch with built-in demo or preload a DLL / shader / cache directory
.\target\release\gtavi-shader-decompiler.exe gui
.\target\release\gtavi-shader-decompiler.exe gui "C:\path\to\XboxBvhBuilder.dll"
.\target\release\gtavi-shader-decompiler.exe gui "%LOCALAPPDATA%\victory\cache\shaders"
```

### CLI Inspection, Disassembly, IR & HLSL Decompilation

```powershell
# List all embedded shaders in a PE binary (e.g. 52 shaders in XboxBvhBuilder.dll)
.\target\release\gtavi-shader-decompiler.exe inspect "C:\path\to\XboxBvhBuilder.dll" --list

# Inspect metadata, register pressure, instruction distribution & diagnostics
.\target\release\gtavi-shader-decompiler.exe inspect "C:\path\to\XboxBvhBuilder.dll" --index 11

# Disassemble in annotated RDNA2 SP3 syntax
.\target\release\gtavi-shader-decompiler.exe disasm "C:\path\to\XboxBvhBuilder.dll" --index 11

# Lift to ShaderLab typed SSA IR
.\target\release\gtavi-shader-decompiler.exe ir "C:\path\to\XboxBvhBuilder.dll" --index 11

# Decompile to structured HLSL
.\target\release\gtavi-shader-decompiler.exe decompile "C:\path\to\XboxBvhBuilder.dll" --index 11 -o shader.hlsl

# Export Control Flow Graph (.dot or Mermaid)
.\target\release\gtavi-shader-decompiler.exe cfg "C:\path\to\XboxBvhBuilder.dll" --index 11 --mermaid
```

### Parallel Batch Audit (All CPU Cores)

```powershell
# Audit all 52 compute shaders in XboxBvhBuilder.dll
.\target\release\gtavi-shader-decompiler.exe audit "C:\path\to\XboxBvhBuilder.dll" --json bvh_audit.json --md bvh_audit.md

# Audit an entire shader cache directory, filtering for ray-tracing BVH shaders
.\target\release\gtavi-shader-decompiler.exe audit "%LOCALAPPDATA%\victory\cache\shaders" --raytracing --top 50 --json rt_audit.json
```

---

## License

GPL-3.0-or-later
