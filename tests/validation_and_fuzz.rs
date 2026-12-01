use std::collections::HashMap;
use std::path::Path;

use gtavi_shader_decompiler::backend::{
    CompileOutcome, compile_recompilable_hlsl_to_dxil, find_dxc_exe,
};
use gtavi_shader_decompiler::container::metadata::DxbcMetadata;
use gtavi_shader_decompiler::container::native::HwStage;
use gtavi_shader_decompiler::container::{
    LoadedShader, ShaderBackend, XboxContainerFacts, load_bytes,
};
use gtavi_shader_decompiler::ir::IrStmt;
use gtavi_shader_decompiler::validation::{SimValue, eval_ir_lane};
use gtavi_shader_decompiler::{
    DecompiledShader, SCHEMA_VERSION, ShaderExportPackage, build_export_package,
};

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn synthetic_loaded(id: &str, words: &[u32], wave64: bool) -> LoadedShader {
    LoadedShader {
        id: id.to_owned(),
        display_name: id.to_owned(),
        source_path: Path::new("synthetic.rdna2").to_path_buf(),
        container_offset: 0,
        program_index: 0,
        backend: ShaderBackend::NativeRdna2,
        target: Default::default(),
        metadata: DxbcMetadata::default(),
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        sgprs: 16,
        lds_bytes: 0,
        cs_threads: Some([64, 1, 1]),
        user_sgprs: Some(2),
        is_spilled_user_data: false,
        xbox_facts: XboxContainerFacts::default(),
        native: None,
        raw_code: words_to_bytes(words),
    }
}

#[test]
fn decompiles_saturate_fma_sequence_and_diff_tests_ir() {
    // v_mul_f32 v2, v0, v1
    // v_add_f32 v3, v2, v4
    // v_max_f32 v5, v3, 0.0 (inline const 128)
    // v_min_f32 v6, v5, 1.0 (inline const 242)
    // s_endpgm
    let words = [
        (0x08u32 << 25) | (2 << 17) | (1 << 9) | 256,
        (0x03u32 << 25) | (3 << 17) | (4 << 9) | (256 + 2),
        (0x10u32 << 25) | (5 << 17) | (3 << 9) | 128,
        (0x0fu32 << 25) | (6 << 17) | (5 << 9) | 242,
        0xBF81_0000,
    ];
    let loaded = synthetic_loaded("sat-fma", &words, false);
    let dec = DecompiledShader::from_loaded_with_options(loaded, true).expect("decompile");

    assert!(dec.verification.decoded);
    assert!(dec.verification.lifted);
    assert!(dec.verification.decompiled);
    assert!(
        dec.hlsl_readable.code.contains("saturate("),
        "expected saturate() idiom in Readable HLSL:\n{}",
        dec.hlsl_readable.code
    );
    assert!(dec.hlsl_recompilable.unsupported_for_dxc.is_empty());

    if find_dxc_exe().is_some() {
        assert_eq!(
            dec.verification.compiled_dxil,
            Some(true),
            "DXC failed to compile Recompilable HLSL: {}\n{}",
            dec.verification.compiled_note,
            dec.hlsl_recompilable.code
        );
    }

    // Differential semantic check between ir_exact and ir_readable across normal + edge IEEE values.
    let cases = [
        (0.5f32, 0.5f32, 0.2f32),
        (-2.0f32, 1.5f32, 0.1f32),
        (3.0f32, 2.0f32, 1.0f32),
        (-0.0f32, 1.0f32, 0.0f32),
        (f32::INFINITY, 1.0f32, 0.0f32),
        (f32::NAN, 1.0f32, 0.5f32),
    ];
    for (a, b, c) in cases {
        let mut inputs = HashMap::new();
        inputs.insert("tid.x".into(), SimValue::F32(a));
        inputs.insert("tid.y".into(), SimValue::F32(b));
        inputs.insert("v4".into(), SimValue::F32(c));
        let res_exact = eval_ir_lane(&dec.ir_exact, &dec.cfg, inputs.clone(), 32, 0, 1, 64)
            .expect("eval exact");
        let res_read =
            eval_ir_lane(&dec.ir_readable, &dec.cfg, inputs, 32, 0, 1, 64).expect("eval readable");
        let last_exact = dec.ir_exact.values.keys().max().copied().unwrap();
        let last_read = dec.ir_readable.values.keys().max().copied().unwrap();
        let ve = res_exact.ssa[&last_exact].as_f32();
        let vr = res_read.ssa[&last_read].as_f32();
        assert_eq!(
            ve.to_bits(),
            vr.to_bits(),
            "IR exact vs readable mismatch for ({a}, {b}, {c}): {ve} vs {vr}"
        );
    }
}

#[test]
fn wave32_vs_wave64_exec_mask_differential() {
    let words = [(0x08u32 << 25) | (2 << 17) | (1 << 9) | 256, 0xBF81_0000];
    let dec64 = DecompiledShader::from_loaded(synthetic_loaded("w64", &words, true)).unwrap();
    let mut inputs = HashMap::new();
    inputs.insert("tid.x".into(), SimValue::F32(3.0));
    inputs.insert("tid.y".into(), SimValue::F32(4.0));

    let mask_lane45 = 1u64 << 45;
    let st64 = eval_ir_lane(
        &dec64.ir_exact,
        &dec64.cfg,
        inputs.clone(),
        64,
        45,
        mask_lane45,
        32,
    )
    .unwrap();
    assert!(!st64.ssa.is_empty(), "lane 45 must execute in Wave64");
    assert_eq!(st64.ssa.values().next().unwrap().as_f32(), 12.0);

    let st32 = eval_ir_lane(&dec64.ir_exact, &dec64.cfg, inputs, 32, 45, mask_lane45, 32).unwrap();
    assert!(
        st32.ssa.is_empty(),
        "lane 45 must NOT execute when simulated under Wave32 lane width"
    );
}

#[test]
fn ssa_loop_phi_insertion_and_bounded_eval() {
    // 0x00: v_mov_b32 v3, 0.0     (VOP1: 0x3f<<25 | vdst=3<<17 | op=1<<9 | src0=128)
    // 0x04: v_add_f32 v3, v3, 1.0 (VOP2: 0x03<<25 | vdst=3<<17 | src1=3<<9 | src0=242)
    // 0x08: s_cbranch_scc0 -2     (0xBF84_FFFE -> branches back to 0x04)
    // 0x0c: s_endpgm
    let words = [
        (0x3fu32 << 25) | (3 << 17) | (0x01 << 9) | 128,
        (0x03u32 << 25) | (3 << 17) | (3 << 9) | 242,
        0xBF84_FFFE,
        0xBF81_0000,
    ];
    let dec = DecompiledShader::from_loaded(synthetic_loaded("loop-phi", &words, false)).unwrap();
    assert!(!dec.cfg.loops.is_empty(), "expected natural loop detected");

    let phi_count = dec
        .ir_exact
        .blocks
        .iter()
        .flat_map(|b| &b.stmts)
        .filter(|s| matches!(s, IrStmt::Phi { .. }))
        .count();
    assert!(
        phi_count > 0,
        "expected Phi node in loop header SSA IR:\n{}",
        dec.ir_text
    );

    // Ensure interpreter terminates cleanly when exit taken OR hits max_steps cleanly on infinite loop
    let mut exit_inputs = HashMap::new();
    exit_inputs.insert("scc".into(), SimValue::Bool(true));
    let sim_exit = eval_ir_lane(&dec.ir_exact, &dec.cfg, exit_inputs, 32, 0, 1, 8).unwrap();
    assert_eq!(sim_exit.steps, 3);

    let mut loop_inputs = HashMap::new();
    loop_inputs.insert("scc".into(), SimValue::Bool(false));
    let sim_bounded = eval_ir_lane(&dec.ir_exact, &dec.cfg, loop_inputs, 32, 0, 1, 8);
    assert!(sim_bounded.unwrap_err().contains("max_steps"));
}

#[test]
fn unknown_opcode_preserved_explicitly_never_fabricated() {
    // SOP2 encoding (`10` in bits 31..30) with unmapped opcode 0x00c (bits 29..23):
    // 0x8000_0000 | (0x0c << 23) = 0x8600_0000
    let words = [0x8600_0000, 0xBF81_0000];
    let dec = DecompiledShader::from_loaded_with_options(
        synthetic_loaded("unk-sop2", &words, false),
        true,
    )
    .unwrap();

    assert!(
        !dec.analysis.unknown_opcodes.is_empty(),
        "unknown opcode must be flagged in ShaderAnalysis"
    );
    assert_eq!(dec.analysis.unknown_opcodes[0].encoding, "Sop2");
    assert_eq!(dec.analysis.unknown_opcodes[0].opcode, 0x0c);
    assert!(
        !dec.verification.lifted,
        "verification.lifted must be false when unknown opcodes are present"
    );
    assert!(
        !dec.hlsl_recompilable.unsupported_for_dxc.is_empty(),
        "Recompilable HLSL must report unsupported ops explicitly"
    );
    assert!(matches!(
        compile_recompilable_hlsl_to_dxil(&dec.hlsl_recompilable, HwStage::Cs, false),
        CompileOutcome::BlockedUnsupportedOps { .. }
    ));
}

#[test]
fn irreducible_cfg_fallback_emits_valid_dxc_hlsl() {
    // Construct an irreducible 2-entry loop in GFX10:
    // 0x00: s_cbranch_scc0 +1  (branch to 0x08 [entry 2], fallthrough to 0x04 [entry 1])
    // 0x04: v_add_f32 v2, v0, 1.0
    // 0x08: s_cbranch_scc0 -2  (branch to 0x04 -> forms cycle between 0x04 and 0x08!)
    // 0x0c: s_endpgm
    let words = [
        0xBF84_0001,
        ((0x03u32 << 25) | (2 << 17)) | 242,
        0xBF84_FFFE,
        0xBF81_0000,
    ];
    let dec = DecompiledShader::from_loaded_with_options(
        synthetic_loaded("irreducible", &words, false),
        true,
    )
    .unwrap();
    assert!(
        dec.hlsl_readable.used_irreducible_fallback,
        "expected irreducible 2-entry CFG fallback:\n{}",
        dec.hlsl_readable.code
    );
    assert!(dec.hlsl_readable.code.contains("while (true)"));
    if find_dxc_exe().is_some() && dec.hlsl_recompilable.unsupported_for_dxc.is_empty() {
        assert_eq!(
            dec.verification.compiled_dxil,
            Some(true),
            "irreducible fallback should compile with DXC: {}\n{}",
            dec.verification.compiled_note,
            dec.hlsl_recompilable.code
        );
    }
}

#[test]
fn malformed_and_fuzz_containers_never_panic_or_oom() {
    let malformed_samples: Vec<Vec<u8>> = vec![
        vec![],
        vec![1, 2, 3],
        b"DXBC".to_vec(),
        b"DXBC\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\xff\xff\xff\x7f\x01\x00\x00\x00".to_vec(),
        b"VSH1\x01\x00\x00\x00\xff\xff\xff\x7fBAD!".to_vec(),
        words_to_bytes(&[0xBF82_FFFF]), // infinite self-loop s_branch -1
    ];

    for (i, sample) in malformed_samples.iter().enumerate() {
        let res = load_bytes(sample, Path::new("fuzz.bin"));
        if let Ok(list) = res {
            for loaded in list {
                let _ = DecompiledShader::from_loaded(loaded);
            }
        } else {
            let _ = i;
        }
    }

    // 128 deterministic pseudo-random fuzz buffers
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    for case in 0..128usize {
        let len = (case * 17) % 196;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            buf.push((seed >> 56) as u8);
        }
        if let Ok(list) = load_bytes(&buf, Path::new("fuzz_rng.bin")) {
            for loaded in list {
                let _ = DecompiledShader::from_loaded(loaded);
            }
        }
    }
}

#[test]
fn export_json_schema_v1_round_trip() {
    let words = [(0x08u32 << 25) | (2 << 17) | (1 << 9) | 256, 0xBF81_0000];
    let dec = DecompiledShader::from_loaded(synthetic_loaded("json-rt", &words, false)).unwrap();
    let pkg = build_export_package(&dec);
    assert_eq!(pkg.schema_version, SCHEMA_VERSION);
    let json = serde_json::to_string(&pkg).expect("serialize");
    let decoded: ShaderExportPackage = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(decoded.shader_id, "json-rt");
    assert_eq!(decoded.instructions.len(), pkg.instructions.len());
}
