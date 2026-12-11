# ShaderLab execution and compilation update

## What changed

- Replay runs complete workgroups with per-wave registers and program counters, one LDS allocation per active workgroup, and shared virtual device memory. The scheduler uses deterministic 32-instruction quanta and releases workgroup barriers after surviving waves arrive. A wave cap stops at a workgroup boundary and reports partial execution. A capture without reference data is inconclusive.
- Replay reports exact byte offsets, addresses, element formats, and expected and actual bits. It defaults to byte equality and supports signed and unsigned 8/16/32/64-bit elements and FP16/32/64. Absolute tolerance, relative tolerance, ULP tolerance, NaN handling, and signed zero can be selected per buffer.
- Interpreter changes include correct single and paired LDS dword address offsets, conditional return of the old value for buffer atomics, and explicit diagnostics for unsupported buffer modes, GDS, LDS returns, packed modifiers, and hardware messages.
- The interpreter follows the RDNA2 ISA for VALU typed operands (f16/f64 inline constants, DPP16/DPP8 lane permutes, SDWA selects, VOP3 `op_sel`, VOP3P packed math, legacy multiplies, every compare predicate), SALU SCC and saveexec rules, DS `read2`/`write2`/swizzle/permute, and buffer descriptor stride and out-of-range rules (swizzled descriptors are refused). Each has a one-instruction test in `src/interp/tests.rs`.
- The IR lifter reads every register in the domain its instruction uses: a value defined with another type is reinterpreted (`asfloat`/`asuint`/`asint`), never numerically converted. Phi values are assigned on each predecessor edge. Instructions it cannot express exactly (DPP lane permutes, VOP3 `op_sel`) are kept as explicit unsupported operations. `lift_matches_interpreter` evaluates the lifted IR against the interpreter, bit for bit, on random and edge-case inputs.
- DXC produces persistent DXIL and SPIR-V, with an optional content-addressed cache. Reports include SHA-256, actual compiler version and arguments, timing, diagnostics, and validation status. The compiler service enforces an overall timeout, supports cancellation, and preserves the shader stage.
- D3D12 and Vulkan execute a fixed, bounded compute fixture on physical adapters and read back 64 words. ShaderLab compares the hardware output against a CPU formula and a separately assembled RDNA2 program. The hardware command accepts only the project-owned fixture.
- The opcode matrix enumerates decoder entries and records evidence separately for operands, interpreter, symbolic execution, assembler, and translation backends. Unknown capabilities remain explicit. Ray analysis reports observed LDS and scratch accesses separately from proven traversal-stack behavior.
- The workbench exports DXIL and SPIR-V in a cancellable background job. Existing HLSL and JSON export still use the same commands.

## Usage

Use a standalone DXC build with SPIR-V code generation for Vulkan and SPIR-V export. The Windows SDK DXC on the test machine supports DXIL only. ShaderLab finds the tools on PATH, or reads DXC_PATH and SPIRV_VAL_PATH. DXIL reports DXC acceptance. SPIR-V reports independent SPIRV-Tools verification when spirv-val runs successfully. Set --require-external-spirv-validation to require it.

    cargo run --release -- coverage
    cargo run --release -- compile kernel.rdna2 --target dxil --output kernel.dxil
    cargo run --release -- compile kernel.rdna2 --target spirv --output kernel.spv --require-external-spirv-validation
    cargo run --release -- compile kernel.rdna2 --target dxil --output kernel.dxil --cache-directory shader-cache
    cargo run --release -- replay kernel.rdna2 capture.json --options replay-options.json
    cargo run --release -- hardware-smoke --backend d3d12
    cargo run --release -- hardware-smoke --backend vulkan

Compile reports JSON. Successful artifacts are written atomically. Use --shader-model-minor, --entry, --optimization, --debug, and --timeout-ms to control code generation. The optional compilation cache is a user-managed directory.

Replay options are a separate JSON file, so existing captures still load. The default register layout uses unpacked local x/y/z in v0/v1/v2. Supply the guest register assignment when the shader ABI differs. An example with a global X binding and different output formats:

    {
      "register_layout": {
        "group_id_sgprs": [8, 9, 10],
        "global_id_vgprs": [3, null, null],
        "wave_id_sgpr": 11,
        "lane_id_vgpr": 4
      },
      "comparison": {"format": "u32"},
      "buffer_comparisons": {
        "colour": {"format": "fp16", "max_ulps": 2, "nan": "any_nan"}
      },
      "max_waves": 64,
      "max_steps_per_wave": 20000,
      "max_total_steps": 1280000,
      "timeout_ms": 10000
    }

Replay exits with 0 for validated completion, 2 for output mismatches, and 3 for incomplete or inconclusive replay statuses. Input and CLI errors exit with 1. Capture input bytes, mapped memory, comparison size, and the number of retained mismatches have finite limits. The register layout uses ordinary scalar and vector registers. Packed work-item IDs and pipeline-specific setup need a distinct ABI description.

For external tools, use the library entry points replay::replay_capture_with_options, backend::compile_shader, ShaderArtifact::save, and isa::coverage::opcode_matrix. Replay options and JSON statuses are serde-serializable. ShaderArtifact::binary contains the raw artifact and the JSON report omits the binary payload. GPU fixture execution currently lives in the CLI.

## Source audit and remaining work

| Area | Finding and next work |
| --- | --- |
| Containers and decoder | Existing bounded container checks and round-trip tests are in place. The decoder recognizes 1,554 matrix entries including VOP3 aliases. Decoder recognition and semantic support are measured separately. Additional structured corpora should cover malformed operands, resource descriptors, and capture inputs. |
| ISA, interpreter, replay | Seven matrix entries link to scoped CPU regression fixtures. Synchronous memory, serial workgroups, and deterministic wave scheduling do not establish physical visibility or atomic ordering guarantees. DPP/SDWA and packed math are checked per instruction against the ISA, not against hardware captures; texture/image simulation and non-default floating-point modes (other `s_round_mode`/`s_denorm_mode` settings are refused) require independent fixtures. |
| SSA, HLSL, compiler | The existing SSA/CFG reconstruction and HLSL paths remain. DXC now exports executable binaries. Direct IR-to-SPIR-V, structured reflection, and DXIL/SPIR-V lifting into common IR are pending. |
| Debugger and symbolic verification | Debugger history still keeps state snapshots. SMT checks remain bounded to supported 32-bit bitvectors and Boolean expressions. Delta-journal history, floating-point SMT, and cross-backend trace localization are pending. |
| Ray tracing | BVH opcodes, natural loops, and memory accesses are observable. Proving pointer provenance, ray intervals, hit selection, and acceleration-structure compatibility is prerequisite to native ray-query generation. No native translation is enabled. |
| Assembler, IR optimization, benchmarks | The existing assembler retains decode round-trip checks. Optimizer and static performance estimates remain available. General-purpose instrumentation, shader reduction, JIT, and validated optimization passes are pending. |
| Database, plugins, CLI, GUI | Existing indexing, audit caches, and the plugin registry continue to work. Compile/replay/coverage are headless. Additional GUI views and external capture interoperability need end-to-end testing against real captures. |

## Hardware evidence

Windows 10 19045, NVIDIA GeForce RTX 4070 SUPER, driver 621.40, Intel Core i5-14600KF, Rust 1.98.1, and Microsoft standalone DXC 1.9.2609.5. Both backends dispatched two groups of 32 and matched 64/64 uints against both references.

| Backend | Artifact validation | Single-run GPU timestamp interval |
| --- | --- | ---: |
| D3D12 | DXC accepted DXIL and D3D12 created and ran the compute PSO | 3.072 us |
| Vulkan | spirv-val accepted the module for Vulkan 1.1 and the driver ran it | 2.304 us |

These timings are a fixture sanity check. They include backend timestamp placement and do not establish comparative throughput or speed on game shaders. The hardware path has a five-second fence wait budget, fixture-only bindings, and bounded allocations. General capture-to-hardware submission, texture/sampler binding, real game-shader GPU execution, and production GPU performance remain unverified.

## Replay benchmark

Run with the same Rust toolchain and release profile:

    cargo test --locked --release --test replay_benchmark -- --ignored --nocapture

The harness runs 64 Wave32 workgroups of one wave each, a two-instruction no-op/return, and compares one active output against an independent value. One warm-up is excluded and seven samples are reported. Workloads vary input mapping size to isolate copy overhead. The harness times replay only. Process memory is sampled separately.

Comparison against baseline a0bca45 on the hardware above. The baseline and revised release test binaries ran sequentially in separate processes.

| Mapping | Baseline median | Revised median |
| --- | ---: | ---: |
| 4 KiB | 1,022 us | 114 us |
| 16 MiB | 370,623 us | 2,996 us |

Windows PeakWorkingSet64 sampled while each benchmark process ran reported 67.7 MiB for the baseline and 35.7 MiB for the revision across both workloads. The baseline copied the 16 MiB mapping per wave. The revision transfers one shared mapping between waves and reuses their register storage. These measurements isolate replay overhead and do not estimate game or GPU performance.
