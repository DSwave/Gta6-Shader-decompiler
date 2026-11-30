# ShaderLab Architecture, Coverage Matrices & Research Reference

## 1. Pipeline Architecture

```
  [DXBC / PE-embedded DXBC / VSH1 Cache / Raw .rdna2]
                        │
                        ▼
  1. Container & Console Metadata (`src/container/`, `src/xbox/`)
     ├─ DXBC FourCC parts (`DXIL`, `ACCC`, `ILDN`, `HASH`, `RTS0`, `ISG1`, `OSG1`, `PSG1`)
     ├─ Xbox `XDAT` entries (`0x07` BitcodeStub, `0x0a` xbop, `0x0d` XBCH zlib, `0x0e` aux, `0x10`/`0x12` hashes)
     └─ `FSSM` native GPU records (`HwStage`, Wave32/64, VGPR/SGPR/LDS, `UsedResource`, spilled `s0/(s1 & 0xff)`)
                        │
                        ▼
  2. Reachable GFX10 / RDNA2 Decoder & Semantics (`src/isa/`)
     ├─ `decode` follows control flow from offset 0 (`src/isa/mod.rs`)
     ├─ `fields` & `opcodes` (Mesa ACO GFX10 table, `src/isa/opcodes.rs`)
     └─ `coverage::describe_instruction` maps every opcode across HLSL / DXIL / SPIR-V & flags unknowns explicitly
                        │
                        ▼
  3. CFG, Dominators, Loops & Static Hazards (`src/analysis/`)
     ├─ RPO, Cooper–Harvey–Kennedy Dominators & Post-Dominators, Natural Loops (`src/analysis/cfg.rs`)
     ├─ Ray-tracing BVH structural analyzer (`src/raytracing/mod.rs`)
     └─ Structural FNV-1a `semantic_hash` for build clustering & duplicate detection (`src/analysis/mod.rs`)
                        │
                        ▼
  4. Typed SSA IR & Dual-Mode Optimizer (`src/ir/`)
     ├─ RPO Phi insertion + backedge backpatching (`src/ir/lift.rs`)
     ├─ Per-value metadata: `IrType`, `BitWidth`, `Uniformity`, `FpPrecision`, `use_count` (`src/ir/mod.rs`)
     ├─ Intra-block RAW/WAR/WAW `MemoryDependency` tracking
     ├─ Unknown opcodes preserved explicitly as `IrExpr::UnsupportedOp` + `[UNSUPPORTED]` marker
     └─ `OptMode::ExactPreserve` vs `OptMode::ReadableSimplify` (local CSE + `saturate`/`fma`/`lerp` idioms) (`src/ir/opt.rs`)
                        │
                        ▼
  5. Three-Mode HLSL Decompiler (`src/decompiler/mod.rs`)
     ├─ `Exact`: preserves IEEE semantics & intermediate temporaries
     ├─ `Readable`: simplified expressions + verified vs inferred provenance comments
     ├─ `Recompilable`: emits valid D3D12 HLSL + `unsupported_for_dxc` blockers
     └─ Irreducible CFG fallback (`while (true) { switch (_cfg_pc) { ... } }`) with braced `case` scopes
                        │
                        ▼
  6. Backends, Verification & Exports (`src/backend/`, `src/validation/`, `src/export.rs`)
     ├─ Real `dxc.exe` SM 6.5 verification (`cs_6_5` / `ps_6_5` / `vs_6_5` / `ms_6_5`)
     ├─ `spirv-val.exe` integration (reports `ToolUnavailable` if Vulkan SDK validator is absent)
     ├─ Reference SSA IR lane interpreter (`eval_ir_lane`) supporting Wave32/Wave64 `EXEC`, loops, Phis
     └─ Versioned JSON Schema `1.0.0` (`ShaderExportPackage`)
```

---

## 2. RDNA2 / GFX10 Instruction Coverage Matrix

Based on `src/isa/coverage.rs` (`describe_instruction`), `src/isa/opcodes.rs` (Mesa ACO GFX10 table), and verified decoding across **49,572** instructions inside `XboxBvhBuilder.dll` (**100.00%** decoded, **0** unknown opcodes):

| Encoding | Category / Examples | HLSL Support | DXIL Lowering | SPIR-V Lowering | Notes |
|---|---|---|---|---|---|
| `Vop1`, `Vop2`, `Vop3`, `Vop3p` | Float/Int/Bitwise/Compare/FMA ALU | `NativelySupported` | `NativelySupported` | `NativelySupported` | `Exact` vs `Readable` preserves `NaN`, `-0.0`, `fma`, `saturate` |
| `Vop1`/`Vop2`/`Vop3` Transcendental | `v_rcp`, `v_rsq`, `v_sqrt`, `v_sin`, `v_cos`, `v_exp`, `v_log` | `NativelySupported` | `NativelySupported` | `NativelySupported` | Marked `FpPrecision::ApproxTranscendental` |
| `Vop1`/`Vop2`/`Vop3` Wave | `v_permlane*`, `v_readlane_b32`, `v_readfirstlane_b32`, `v_mbcnt*` | `SemanticLowering` | `SemanticLowering` | `SemanticLowering` | Sensitive to Wave64 (console) vs Wave32 (NVIDIA PC) |
| `Vopc` | Vector comparisons writing `VCC` / SGPR wave mask | `NativelySupported` | `NativelySupported` | `NativelySupported` | Wave-size mask bit-width semantics tracked |
| `Sop1`, `Sop2`, `Sopc`, `Sopk` | Scalar ALU, flag comparisons, `s_getpc_b64`, `s_setpc_b64` | `NativelySupported` | `NativelySupported` | `NativelySupported` | Uniformity tracked (`Uniformity::Uniform` when scalar-driven) |
| `Sopp` | `s_branch`, `s_cbranch_*`, `s_barrier`, `s_waitcnt*`, `s_endpgm`, `s_ttracedata_imm` | `NativelySupported` / `SemanticLowering` | `NativelySupported` / `SemanticLowering` | `NativelySupported` / `SemanticLowering` | Waitcnt/sleep/nop modeled as synchronization/metadata |
| `Smem` | `s_load_dword*`, `s_buffer_load_dword*` | `SemanticLowering` | `SemanticLowering` | `SemanticLowering` | Lowered to root/constant loads when root layout matches |
| `Ds` | `ds_read*`, `ds_write*`, `ds_swizzle_b32`, `ds_bpermute_b32` | `NativelySupported` / `SemanticLowering` | `NativelySupported` / `SemanticLowering` | `NativelySupported` / `SemanticLowering` | Cross-lane LDS swizzles require Wave32/64 lowering |
| `Mubuf`, `Mtbuf`, `Mimg` (Std) | Buffer & typed texture load/store/sample | `NativelySupported` / `SemanticLowering` | `NativelySupported` / `SemanticLowering` | `NativelySupported` / `SemanticLowering` | Raw descriptor vs FSSM `UsedResource` distinction preserved |
| `Mimg` (`*bvh*`) | `image_bvh_intersect_ray`, `image_bvh64_intersect_ray` | `PartiallySupported` | `SemanticLowering` | `SemanticLowering` | Inspected by `src/raytracing/mod.rs` (short-stack BVH analyzer) |
| `Flat`, `Global`, `Scratch` | Raw 64-bit GPU VA memory & hardware atomics (`global_atomic_*`) | `SemanticLowering` / `SoftwareEmulation` | `SemanticLowering` / `SoftwareEmulation` | `SemanticLowering` / `SoftwareEmulation` | Emits `MemorySpace::GlobalVirtualAddress` dependency tracking |
| `Vintrp`, `Exp` | Attribute interpolation & stage exports (`mrt`, `pos`, `param`, `null`) | `NativelySupported` | `NativelySupported` | `NativelySupported` | Stage signature / export masks reconstructed from FSSM + PSO |
| Unmapped opcodes | `<unknown:<Encoding>:<opcode>>` | `Unsupported` | `Unsupported` | `Unsupported` | **Never fabricated**: blocks DXC compilation explicitly |

---

## 3. Five Independent Verification States

Reported identically in CLI (`inspect`), GUI (`Backends & Validation` tab), and JSON v`1.0.0` (`VerificationStatus`):

| Stage Field | Type | Exact Meaning |
|---|---|---|
| `decoded` | `bool` | All reachable bytes decoded cleanly from offset `0` without falling off end or mid-instruction branch conflict |
| `lifted` | `bool` | Every decoded instruction lifted to ShaderLab SSA IR (`analysis.unknown_opcodes.is_empty()`) |
| `decompiled` | `bool` | Structured HLSL was emitted (`!hlsl_readable.code.is_empty()`) |
| `compiled_dxil` | `Option<bool>` | `Some(true)` only when real `dxc.exe` exits `0`; `Some(false)` when blocked by unsupported ops or DXC error; `None` if not executed / tool missing |
| `semantically_validated` | `Option<bool>` | Reserved for IR/execution equivalence runs via `eval_ir_lane` (`None` on static inspection alone — never conflated with decompile success) |

---

## 4. Xbox Console Research Findings (`src/xbox/` & `src/raytracing/`)

1. **Separated Console Layer (`src/xbox/mod.rs`)**:
   - Container parsing populates `LoadedShader.xbox_facts` (`is_vsh1_wrapper`, `has_xdat`, `has_xbop`, `xdat_entries`) directly during `load_bytes`, keeping console container specifics outside core GFX10/IR passes.
2. **Spilled Compute ABI**:
   - In `XboxBvhBuilder.dll` (52 compute shaders), all 52 use spilled root parameter tables (`s0 / (s1 & 0xff)` 40-bit pointer with `SGPR=5`), requiring PC host `SLOT_MEMORY` VA translation if translated naively.
3. **Wave64 -> Wave32 Lane Hazards**:
   - 10 programs in `XboxBvhBuilder.dll` target `Wave64` (`RadixAlloc`, `LeafRehydration`, `Box16/32Rehydration`, `PrefixSum256..4096`, `RadixCount`) alongside cross-lane instructions (`v_readlane_b32`, `v_permlanex16_b32`, `v_readfirstlane_b32`, `ds_swizzle_b32`, `ds_bpermute_b32`).

---

## 5. Known Limitations & Prioritized Roadmap

### Known Honest Limitations
- Raw `global_load_*`, `buffer_load_*`, and custom Xbox descriptor-table buffer instructions emit explicit symbolic intrinsics and populate `unsupported_for_dxc` in `Recompilable` mode rather than fabricating unsafe D3D12 resource bindings.
- `spirv-val.exe` is not bundled; when absent on `PATH`/`VULKAN_SDK`, SPIR-V compilation/validation returns `CompileOutcome::ToolUnavailable`.
- Static IR complexity score is an instruction-count + CF/atomic heuristic, not hardware GPU cycle timing.
- DXIL LLVM bitcode input containers (PC shader cache `VSH1`) are disassembled at container/metadata level rather than decompiled from DXIL bitcode into HLSL (ShaderLab decompiles native GFX10/RDNA2 machine code).

### Roadmap
1. Automatic lifting of simple `buffer_load_dword*` / `buffer_store_dword*` on known FSSM `uav_*`/`srv_*` root registers directly to HLSL `.Load()` / `.Store()` for full DXC recompilation of compute kernels.
2. DXIL bitcode disassembler/lifter front-end (`DxilBitcode` -> ShaderLab SSA IR) to enable direct PC vs Xbox diffing inside `Compare` view.
3. Hardware GPU emulator/WARP execution harness for runtime output buffer differential validation against `eval_ir_lane`.
