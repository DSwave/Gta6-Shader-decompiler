use std::collections::BTreeMap;
use std::path::Path;

use gtavi_shader_decompiler::asm::{AsmError, assemble, export_patched_dxbc};
use gtavi_shader_decompiler::container::metadata::DxbcMetadata;
use gtavi_shader_decompiler::container::native::HwStage;
use gtavi_shader_decompiler::container::{LoadedShader, ShaderBackend, XboxContainerFacts};
use gtavi_shader_decompiler::db::ResearchDatabase;
use gtavi_shader_decompiler::debugger::{ShaderDebugger, StopReason};
use gtavi_shader_decompiler::diff::{diff_shaders, normalize_sp3_instruction};
use gtavi_shader_decompiler::interp::{
    InterpConfig, InterpError, Interpreter, VirtualGpuMemory, WaveWidth,
};
use gtavi_shader_decompiler::ir::MemorySpace;
use gtavi_shader_decompiler::isa::decode;
use gtavi_shader_decompiler::perf::{GpuArchProfile, STATIC_PERF_NOTICE, analyze_performance};
use gtavi_shader_decompiler::pipeline::DecompiledShader;
use gtavi_shader_decompiler::plugin::PluginRegistry;
use gtavi_shader_decompiler::replay::{
    BufferCapture, ExpectedBuffer, ShaderCaptureBundle, ToleranceConfig, replay_capture,
};
use gtavi_shader_decompiler::symbolic::{
    EquivalenceOutcome, SymExpr, SymbolicConfig, check_equivalence, explore_symbolic,
};

fn build_synthetic_decompiled(
    id: &str,
    asm_src: &str,
    wave64: bool,
    vgprs: u16,
) -> DecompiledShader {
    let asm = assemble(asm_src).expect("valid assembly fixture");
    let loaded = LoadedShader {
        id: id.into(),
        display_name: id.into(),
        source_path: Path::new("fixture.rdna2").to_path_buf(),
        container_offset: 0,
        program_index: 0,
        backend: ShaderBackend::NativeRdna2,
        target: Default::default(),
        metadata: DxbcMetadata::default(),
        stage: HwStage::Cs,
        wave64,
        vgprs,
        sgprs: 16,
        lds_bytes: 4096,
        cs_threads: Some([64, 1, 1]),
        user_sgprs: Some(4),
        is_spilled_user_data: wave64,
        xbox_facts: XboxContainerFacts::default(),
        native: None,
        raw_code: asm.bytes,
    };
    DecompiledShader::from_loaded(loaded).expect("decompile fixture")
}

#[test]
fn phase1_and_phase5_assemble_decode_and_execute_saturate_fma() {
    let asm_src = "
entry:
    v_mul_f32 v2, v0, v1
    v_add_f32 v3, v2, v4
    v_max_f32 v5, v3, 0.0
    v_min_f32 v6, v5, 1.0
    s_endpgm
";
    let compiled = assemble(asm_src).expect("assemble saturate chain");
    assert_eq!(compiled.round_trip_inst_count, 5);
    let insts = decode(&compiled.bytes).expect("round-trip decode");
    assert_eq!(insts.len(), 5);

    let mut cfg = InterpConfig {
        wave_width: WaveWidth::Wave32,
        initial_exec: Some(0b11), // lanes 0 and 1 active; lane 2 masked off!
        ..Default::default()
    };
    // lane 0: saturate(2.0 * 0.25 + 0.75) = 1.0 (clamped)
    cfg.initial_vgprs.insert((0, 0), 2.0f32.to_bits());
    cfg.initial_vgprs.insert((1, 0), 0.25f32.to_bits());
    cfg.initial_vgprs.insert((4, 0), 0.75f32.to_bits());
    // lane 1: saturate(-2.0 * 0.5 + 0.25) = 0.0 (clamped)
    cfg.initial_vgprs.insert((0, 1), (-2.0f32).to_bits());
    cfg.initial_vgprs.insert((1, 1), 0.5f32.to_bits());
    cfg.initial_vgprs.insert((4, 1), 0.25f32.to_bits());
    // lane 2 inactive: untouched sentinel 0xDEAD_BEEF
    cfg.initial_vgprs.insert((6, 2), 0xDEAD_BEEF);

    let mut interp = Interpreter::new(insts, &cfg);
    let summary = interp.run().expect("run interp");
    assert!(summary.halted);
    assert_eq!(summary.steps, 5);
    assert_eq!(f32::from_bits(interp.state.read_vgpr(6, 0).unwrap()), 1.0);
    assert_eq!(f32::from_bits(interp.state.read_vgpr(6, 1).unwrap()), 0.0);
    assert_eq!(interp.state.read_vgpr(6, 2).unwrap(), 0xDEAD_BEEF);
}

#[test]
fn phase1_errors_on_unsupported_op_step_limit_and_invalid_vmem() {
    // Unknown SOP2 opcode 0x00c + s_endpgm
    let unk_words = [0x8600_0000u32, 0xBF81_0000u32];
    let bytes: Vec<u8> = unk_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let insts = decode(&bytes).unwrap();
    let mut interp = Interpreter::new(insts, &InterpConfig::default());
    assert!(matches!(
        interp.run(),
        Err(InterpError::UnsupportedInstruction { .. })
    ));

    // Step limit exceeded on finite loop (s_branch loop)
    let asm_loop = assemble("loop:\n s_branch loop\n").unwrap();
    let loop_insts = decode(&asm_loop.bytes).unwrap();
    let cfg = InterpConfig {
        max_steps: 12,
        ..Default::default()
    };
    let mut loop_interp = Interpreter::new(loop_insts, &cfg);
    assert!(matches!(
        loop_interp.run(),
        Err(InterpError::StepLimitExceeded { max_steps: 12 })
    ));

    // Virtual memory bounds & read-only enforcement
    let mut vmem = VirtualGpuMemory::default();
    vmem.map_zeroed(0x2000, 16, false, "ro_srv");
    assert!(matches!(
        vmem.write_u32(MemorySpace::BufferSrvUav, 0x2000, 42),
        Err(InterpError::InvalidMemoryAccess { .. })
    ));
    assert!(matches!(
        vmem.read_u32(MemorySpace::BufferSrvUav, 0x9999),
        Err(InterpError::InvalidMemoryAccess { .. })
    ));
}

#[test]
fn phase2_debugger_breakpoints_watchpoints_and_reversible_stepping() {
    let asm = assemble(
        "
        s_mov_b32 s2, 10
        s_add_u32 s2, s2, 5
        v_mov_b32 v3, s2
        s_endpgm
    ",
    )
    .unwrap();
    let dec = build_synthetic_decompiled(
        "dbg-test",
        "s_mov_b32 s2, 10\ns_add_u32 s2, s2, 5\nv_mov_b32 v3, s2\ns_endpgm",
        false,
        8,
    );
    let mut dbg = ShaderDebugger::new(dec.instructions.clone(), InterpConfig::default());

    assert!(dbg.toggle_address_breakpoint(dec.instructions[2].offset));
    dbg.add_register_watchpoint("v3", Some(0));

    let stop1 = dbg.run_until_break();
    assert!(matches!(stop1, StopReason::BreakpointHit(_)));
    assert_eq!(dbg.interp.state.read_sgpr(2), 15);

    // Step forward executes v_mov_b32 v3, s2 -> fires watchpoint!
    let stop2 = dbg.step_forward();
    assert!(matches!(stop2, StopReason::WatchpointHit(_)));
    assert_eq!(dbg.interp.state.read_vgpr(3, 0).unwrap(), 15);

    // Reversible step back restores previous register state cleanly!
    assert!(dbg.step_back());
    assert_eq!(dbg.interp.state.read_vgpr(3, 0).unwrap(), 0);
    assert!(!dbg.toggle_address_breakpoint(dec.instructions[2].offset)); // remove BP
    assert_eq!(asm.round_trip_inst_count, 4);
}

#[test]
fn phase3_symbolic_exploration_and_smt_equivalence() {
    // Compare two programs at symbolic / algebraic level
    let dec = build_synthetic_decompiled(
        "sym-test",
        "v_mov_b32 v5, 7\ns_cmp_eq_u32 1, 2\ns_cbranch_scc1 dead_blk\nv_add_nc_u32 v6, v5, v0\ns_endpgm\ndead_blk:\nv_mov_b32 v6, 99\ns_endpgm",
        false,
        16,
    );
    let report = explore_symbolic(&dec.ir_readable, &dec.cfg, &SymbolicConfig::default());
    assert!(!report.paths.is_empty());
    assert!(
        !report.unreachable_blocks.is_empty(),
        "provably false branch s_cmp_eq_u32(1,2) must flag dead_blk unreachable"
    );

    // Symbolic constant equivalence
    let a = SymExpr::Binary(
        "BitXor".into(),
        Box::new(SymExpr::Symbol("tid.x".into())),
        Box::new(SymExpr::Symbol("tid.x".into())),
    );
    let b = SymExpr::ConstU32(0);
    assert!(matches!(
        check_equivalence(&a, &b),
        EquivalenceOutcome::Equivalent { .. }
    ));

    // Counterexample generation for non-equivalent bitvector expressions
    let left = SymExpr::Binary(
        "Add".into(),
        Box::new(SymExpr::Symbol("x".into())),
        Box::new(SymExpr::ConstU32(1)),
    );
    let right = SymExpr::Binary(
        "Add".into(),
        Box::new(SymExpr::Symbol("x".into())),
        Box::new(SymExpr::ConstU32(2)),
    );
    assert!(matches!(
        check_equivalence(&left, &right),
        EquivalenceOutcome::NotEquivalent { .. }
    ));

    // Honest scope guard on opaque/FP operations
    assert!(matches!(
        check_equivalence(&SymExpr::Opaque("global_load_dword".into()), &b),
        EquivalenceOutcome::OutsideSupportedScope { .. }
    ));
}

#[test]
fn phase4_shader_diff_normalizes_registers_and_scores_similarity() {
    let a = build_synthetic_decompiled(
        "diff-a",
        "v_mul_f32 v2, v0, v1\nv_add_f32 v3, v2, v4\ns_endpgm",
        false,
        8,
    );
    let b = build_synthetic_decompiled(
        "diff-b",
        "v_mul_f32 v10, v0, v1\nv_add_f32 v11, v10, v4\ns_endpgm",
        false,
        8,
    );
    assert_eq!(
        normalize_sp3_instruction("v_mul_f32 v10, v0, v1"),
        "v_mul_f32 vN, vN, vN"
    );

    let rep = diff_shaders(&a, &b);
    assert!((rep.normalized_inst_similarity - 100.0).abs() < 1e-6);
    assert!(rep.overall_similarity_pct > 95.0);
}

#[test]
fn phase5_rejects_unsupported_opcodes_and_unverified_dxbc_repack() {
    assert!(matches!(
        assemble("v_totally_fake_opcode v0, v1"),
        Err(AsmError::UnsupportedOpcode { .. })
    ));
    assert!(matches!(
        export_patched_dxbc(&[], &[]),
        Err(AsmError::ContainerRepackUnsupported(_))
    ));
}

#[test]
fn phase6_perf_estimator_flags_wave64_translation_overhead() {
    let dec = build_synthetic_decompiled(
        "perf-w64",
        "v_add_f32 v2, v0, v1\ns_barrier\ns_endpgm",
        true,
        64,
    );
    let xbox_rep = analyze_performance(&dec, &GpuArchProfile::xbox_series_x_rdna2());
    let ada_rep = analyze_performance(&dec, &GpuArchProfile::nvidia_ada_translation());
    assert_eq!(xbox_rep.notice, STATIC_PERF_NOTICE);
    assert!(
        xbox_rep
            .translation_overhead_notes
            .iter()
            .any(|n| n.contains("Spilled"))
    );
    assert!(
        ada_rep
            .translation_overhead_notes
            .iter()
            .any(|n| n.contains("Wave64"))
    );
}

#[test]
fn phase7_replay_capture_validates_outputs_with_tolerance() {
    // Simple kernel computing v2 = v0 * 2 + 1 and comparing pass + fail capture expectations
    let asm = assemble(
        "
        s_nop 0
        s_endpgm
    ",
    )
    .unwrap();
    let insts = decode(&asm.bytes).unwrap();
    let cap_pass = ShaderCaptureBundle {
        schema_version: "1.0.0".into(),
        event_name: "TestDispatch".into(),
        dispatch_groups: [1, 1, 1],
        threads_per_group: [4, 1, 1],
        wave_width: WaveWidth::Wave32,
        initial_sgprs: BTreeMap::new(),
        input_buffers: vec![BufferCapture {
            name: "uav0".into(),
            base_va: 0x4000,
            sgpr_pair: Some(2),
            writable: true,
            words_u32: vec![1.0f32.to_bits(), 2.0f32.to_bits()],
        }],
        expected_outputs: vec![ExpectedBuffer {
            name: "uav0".into(),
            base_va: 0x4000,
            words_u32: vec![1.00001f32.to_bits(), 2.0f32.to_bits()],
        }],
        metadata_notes: vec![],
    };
    let tolerance = ToleranceConfig {
        compare_as_float: true,
        ..ToleranceConfig::default()
    };
    let pass_rep = replay_capture(&insts, &cap_pass, tolerance);
    assert!(
        pass_rep.passed,
        "expected pass within 1e-4 tolerance: {pass_rep:?}"
    );

    let mut cap_fail = cap_pass.clone();
    cap_fail.expected_outputs[0].words_u32[0] = 99.0f32.to_bits();
    let fail_rep = replay_capture(&insts, &cap_fail, tolerance);
    assert!(!fail_rep.passed);
    assert_eq!(fail_rep.mismatches.len(), 1);
}

#[test]
fn phase8_sqlite_research_db_indexing_duplicates_diff_and_annotations() {
    let db = ResearchDatabase::open_in_memory().expect("open sqlite in memory");
    let s1 =
        build_synthetic_decompiled("PrefixSum1024", "v_add_f32 v2, v0, v1\ns_endpgm", false, 16);
    let s2 =
        build_synthetic_decompiled("PrefixSum2048", "v_add_f32 v2, v0, v1\ns_endpgm", false, 16);
    let s2_changed =
        build_synthetic_decompiled("PrefixSum2048", "v_mul_f32 v2, v0, v1\ns_endpgm", false, 16);

    assert!(db.upsert_decompiled("build-1", &s1).unwrap());
    assert!(
        !db.upsert_decompiled("build-1", &s1).unwrap(),
        "second upsert with identical semantic hash must be skipped"
    );
    assert!(db.upsert_decompiled("build-1", &s2).unwrap());

    let dups = db.find_duplicate_clusters().unwrap();
    assert_eq!(dups.len(), 1);
    assert_eq!(dups[0].count, 2);

    assert!(db.upsert_decompiled("build-2", &s1).unwrap());
    assert!(db.upsert_decompiled("build-2", &s2_changed).unwrap());
    let xdiff = db.cross_build_diff("build-1", "build-2").unwrap();
    assert_eq!(xdiff.unchanged_count, 1);
    assert_eq!(xdiff.changed_semantic_hash.len(), 1);

    db.add_annotation(&s1.loaded.id, "checked", "Verified prefix sum kernel")
        .unwrap();
    assert_eq!(db.list_annotations(&s1.loaded.id).unwrap().len(), 1);
    db.link_shaders(&s1.loaded.id, &s2.loaded.id, "duplicate_family", 100.0)
        .unwrap();
    assert_eq!(db.list_relationships(&s1.loaded.id).unwrap().len(), 1);

    let bundle = db.export_bundle().unwrap();
    assert_eq!(bundle.total_shaders, 4);
}

#[test]
fn phase9_non_rdna2_plugin_system_executes_independently() {
    let reg = PluginRegistry::with_builtin_examples();
    assert!(reg.list_plugins().len() >= 7);

    // Construct synthetic "TOYG" non-DXBC bytecode stream: push 0.5, push 2.0, mul, clamp01, ret
    let mut container = b"TOYG".to_vec();
    let mut payload = vec![0x01u8];
    payload.extend_from_slice(&0.5f32.to_le_bytes());
    payload.push(0x01);
    payload.extend_from_slice(&2.0f32.to_le_bytes());
    payload.extend_from_slice(&[0x03, 0x04, 0xFF]);
    container.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    container.extend_from_slice(&payload);

    let parser = &reg.container_parsers[0];
    assert!(parser.can_parse(&container));
    let secs = parser.extract_code_sections(&container).unwrap();
    let decoder = &reg.isa_decoders[0];
    assert_eq!(decoder.arch_name(), "ToyStackGPU-v1");
    let insts = decoder.decode_stream(&secs[0].1).unwrap();
    assert_eq!(insts.len(), 5);
    assert_eq!(insts[3].mnemonic, "clamp_0_1");

    // Exercise backend + validator + CSV exporter on a compiled IR
    let dec = build_synthetic_decompiled("plugin-ir", "v_add_f32 v2, v0, v1\ns_endpgm", false, 8);
    let glsl = reg.decompiler_backends[0]
        .emit_source(&dec.ir_readable, &dec.analysis)
        .unwrap();
    assert_eq!(
        reg.validators[0].validate(&glsl).unwrap(),
        "BalancedBracesOK"
    );
    let csv = reg.exporters[0]
        .export(&dec.ir_readable, &dec.analysis)
        .unwrap();
    assert!(csv.contains("semantic_hash,total_insts"));
}

#[test]
fn container_compatibility_rejects_rpf_and_mz_archives_explicitly() {
    use gtavi_shader_decompiler::load_bytes;
    let rpf = b"9FPR\x40\x86\x00\x00\x20\x86\x00\x00\xa0\x00\x00\x00";
    let err_rpf = load_bytes(rpf, Path::new("shaders.rpf"))
        .unwrap_err()
        .to_string();
    assert!(
        err_rpf.contains("RAGE archive"),
        "unexpected RPF error: {err_rpf}"
    );

    let mz = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00";
    let err_mz = load_bytes(mz, Path::new("scarlett.exe"))
        .unwrap_err()
        .to_string();
    assert!(
        err_mz.contains("PE binary"),
        "unexpected MZ error: {err_mz}"
    );
}
