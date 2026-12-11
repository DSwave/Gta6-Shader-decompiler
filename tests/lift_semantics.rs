//! The lifter keeps each opcode's exact meaning, or marks what it cannot express.

use std::path::Path;

use gtavi_shader_decompiler::DecompiledShader;
use gtavi_shader_decompiler::container::metadata::DxbcMetadata;
use gtavi_shader_decompiler::container::native::HwStage;
use gtavi_shader_decompiler::container::{LoadedShader, ShaderBackend, XboxContainerFacts};

const ENDPGM: u32 = 0xBF81_0000;

fn decompile(words: &[u32]) -> DecompiledShader {
    let mut code = words.to_vec();
    code.push(ENDPGM);
    let loaded = LoadedShader {
        id: "lift".into(),
        display_name: "lift".into(),
        source_path: Path::new("synthetic.rdna2").to_path_buf(),
        container_offset: 0,
        program_index: 0,
        backend: ShaderBackend::NativeRdna2,
        target: Default::default(),
        metadata: DxbcMetadata::default(),
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        sgprs: 16,
        lds_bytes: 0,
        cs_threads: Some([32, 1, 1]),
        user_sgprs: Some(2),
        is_spilled_user_data: false,
        xbox_facts: XboxContainerFacts::default(),
        native: None,
        raw_code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    DecompiledShader::from_loaded(loaded).expect("decompile")
}

fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

fn vop3(op: u32, vdst: u32, src: [u32; 3]) -> [u32; 2] {
    [
        0xD400_0000 | op << 16 | vdst,
        src[0] | src[1] << 9 | src[2] << 18,
    ]
}

#[test]
fn sine_takes_revolutions() {
    // v_sin_f32 v1, v0
    let dec = decompile(&[vop1(0x35, 1, 256)]);
    let ir = &dec.ir_text;
    assert!(ir.contains("sin(") && ir.contains("6.28318"), "{ir}");
}

#[test]
fn lane_permutes_and_half_selects_are_not_lifted_as_plain_ops() {
    // v_mov_b32_dpp v2, v0 quad_perm:[1,0,3,2]
    let dec = decompile(&[0x7E04_02FA, 0xFF00_B100]);
    assert!(
        dec.hlsl_recompilable
            .unsupported_for_dxc
            .iter()
            .any(|m| m.contains("DPP")),
        "{:?}\n{}",
        dec.hlsl_recompilable.unsupported_for_dxc,
        dec.hlsl_readable.code
    );
    // v_add_f16 v1, v0, v0 op_sel:[1,0,0]: the high half of v0.
    let add = vop3(0x103, 1, [256, 256, 0]);
    let dec = decompile(&[add[0] | 1 << 11, add[1]]);
    assert!(
        dec.hlsl_recompilable
            .unsupported_for_dxc
            .iter()
            .any(|m| m.contains("op_sel")),
        "{}",
        dec.hlsl_readable.code
    );
}

#[test]
fn three_operand_and_high_half_opcodes_keep_their_meaning() {
    // v_mul_hi_u32 v3, v0, v1 ; v_lshl_add_u32 v4, v0, 2, v1
    let hi = vop3(0x16a, 3, [256, 257, 0]);
    let la = vop3(0x346, 4, [256, 130, 257]);
    let dec = decompile(&[hi[0], hi[1], la[0], la[1]]);
    let ir = &dec.ir_text;
    assert!(ir.contains("v_mul_hi_u32("), "{ir}");
    assert!(ir.contains("((tid.x << 2) + tid.y)"), "{ir}");
}

#[test]
fn carries_feed_the_next_add() {
    // v_add_co_u32 v4, vcc_lo, v0, v2 ; v_add_co_ci_u32 v5, vcc_lo, v1, v3, vcc_lo
    let add = vop3(0x30f, 4, [256, 258, 0]);
    let dec = decompile(&[
        add[0] | 106 << 8,
        add[1],
        0x28 << 25 | 5 << 17 | 3 << 9 | 257,
    ]);
    let ir = &dec.ir_text;
    assert!(ir.contains("? 1u : 0u"), "carry-in is used:\n{ir}");
    assert!(ir.contains(" < "), "carry-out is the unsigned wrap:\n{ir}");
}

#[test]
fn scalar_logic_sets_scc_for_the_branch() {
    // s_cmp_eq_u32 s3, 0 ; s_and_b32 s0, s1, s2 ; s_cbranch_scc1 +1 ; v_mov_b32 v0, 1.0
    let dec = decompile(&[
        0xBF06_8003,
        0x8000_0000 | 0x0e << 23 | 2 << 8 | 1,
        0xBF85_0001,
        vop1(1, 0, 242),
    ]);
    let hlsl = &dec.hlsl_readable.code;
    assert!(
        hlsl.contains("!= 0u"),
        "the branch tests s_and_b32's result:\n{hlsl}"
    );
}

#[test]
fn ordered_not_equal_is_false_for_nan() {
    // v_cmp_lg_f32 vcc_lo, v0, v1 ; v_cndmask_b32 v2, 0, v0, vcc_lo
    let dec = decompile(&[
        0x7C00_0000 | 0x05 << 17 | 1 << 9 | 256,
        1 << 25 | 2 << 17 | 128,
    ]);
    let ir = &dec.ir_text;
    assert!(ir.contains(" < ") && ir.contains(" > "), "{ir}");
}

#[test]
fn loop_carried_values_are_assigned_on_each_edge() {
    // v_mov_b32 v1, 0
    // loop: v_add_nc_u32 v1, 1, v1 ; v_cmp_gt_u32 vcc_lo, 10, v1 ; s_cbranch_vccnz loop
    let dec = decompile(&[
        vop1(1, 1, 128),
        0x25 << 25 | 1 << 17 | 1 << 9 | 129,
        0x7C00_0000 | 0xC4 << 17 | 1 << 9 | 138,
        0xBF87_FFFD,
    ]);
    let hlsl = &dec.hlsl_recompilable.code;
    let phis: Vec<&str> = hlsl.lines().filter(|l| l.contains("// phi")).collect();
    // Into the loop from the entry block, and again along the back edge.
    assert!(phis.len() >= 2, "{hlsl}");
    let header = hlsl.find("while (true)").expect("a loop");
    assert!(hlsl[..header].contains("// phi"), "{hlsl}");
    assert!(hlsl[header..].contains("// phi"), "{hlsl}");
}

#[test]
fn registers_are_reinterpreted_not_converted() {
    // v_add_nc_u32 v2, v0, v1 ; v_mul_f32 v3, v2, v2
    let dec = decompile(&[
        0x25 << 25 | 2 << 17 | 1 << 9 | 256,
        0x08 << 25 | 3 << 17 | 2 << 9 | 258,
    ]);
    let hlsl = &dec.hlsl_readable.code;
    assert!(hlsl.contains("asfloat("), "{hlsl}");
    // v_cmp_gt_u32 vcc_lo, v0, v1 ; v_cndmask_b32 v2, v0, v1, vcc_lo: a uint select.
    let dec = decompile(&[
        0x7C00_0000 | 0xC4 << 17 | 1 << 9 | 256,
        1 << 25 | 2 << 17 | 1 << 9 | 256,
    ]);
    let ir = &dec.ir_text;
    assert!(ir.contains(": uint /* v2"), "{ir}");
    // v_ashrrev_i32 v2, 4, v0: an arithmetic shift of the signed value.
    let dec = decompile(&[0x18 << 25 | 2 << 17 | 132]);
    assert!(dec.ir_text.contains("asint(tid.x)"), "{}", dec.ir_text);
    // An integer inline constant in a float operand is its bit pattern.
    let dec = decompile(&[0x03 << 25 | 2 << 17 | 129]);
    assert!(dec.ir_text.contains("1e-45"), "{}", dec.ir_text);
}
