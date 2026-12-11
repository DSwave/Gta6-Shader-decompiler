//! Interpreter semantics, one instruction at a time, against the RDNA2 ISA.

use super::*;
use crate::isa::{decode, opcodes};

const ENDPGM: u32 = 0xBF81_0000;

fn code(table: &[(u16, &str)], name: &str) -> u32 {
    u32::from(
        table
            .iter()
            .find(|e| e.1 == name)
            .unwrap_or_else(|| panic!("no opcode {name}"))
            .0,
    )
}

/// A VGPR source code.
fn v(n: u32) -> u32 {
    256 + n
}

fn vop1(name: &str, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | code(opcodes::VOP1, name) << 9 | src0
}

fn vop2(name: &str, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    code(opcodes::VOP2, name) << 25 | vdst << 17 | vsrc1 << 9 | src0
}

fn vopc(name: &str, src0: u32, vsrc1: u32) -> u32 {
    0x7C00_0000 | code(opcodes::VOPC, name) << 17 | vsrc1 << 9 | src0
}

/// VOP3 (VOP3-only opcodes, or VOP1/VOP2/VOPC ones promoted), with the
/// abs/opsel bits of word 0 and the neg bits of word 1.
fn vop3(name: &str, vdst: u32, src: [u32; 3], abs_opsel: u32, neg: u32) -> [u32; 2] {
    let op = opcodes::VOP3
        .iter()
        .chain(opcodes::VOPC)
        .find(|e| e.1 == name)
        .map(|e| u32::from(e.0))
        .or_else(|| {
            opcodes::VOP2
                .iter()
                .find(|e| e.1 == name)
                .map(|e| 0x100 + u32::from(e.0))
        })
        .or_else(|| {
            opcodes::VOP1
                .iter()
                .find(|e| e.1 == name)
                .map(|e| 0x180 + u32::from(e.0))
        })
        .unwrap_or_else(|| panic!("no VOP3 opcode {name}"));
    [
        0xD400_0000 | op << 16 | abs_opsel << 8 | vdst,
        src[0] | src[1] << 9 | src[2] << 18 | neg << 29,
    ]
}

fn vop3p(name: &str, vdst: u32, src: [u32; 3], opsel: u32, opsel_hi: u32) -> [u32; 2] {
    [
        0xCC00_0000
            | code(opcodes::VOP3P, name) << 16
            | (opsel_hi >> 2 & 1) << 14
            | opsel << 11
            | vdst,
        src[0] | src[1] << 9 | src[2] << 18 | (opsel_hi & 3) << 27,
    ]
}

/// Runs `words` (then s_endpgm) with VGPR `(reg, lane)` and SGPR values.
fn run_with(words: &[u32], cfg: InterpConfig) -> Interpreter {
    let mut all = words.to_vec();
    all.push(ENDPGM);
    let bytes: Vec<u8> = all.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut interp = Interpreter::new(decode(&bytes).unwrap(), &cfg);
    interp.run().unwrap();
    interp
}

fn run(words: &[u32], vgprs: &[((u8, u8), u32)], exec: u64) -> Interpreter {
    run_with(
        words,
        InterpConfig {
            initial_exec: Some(exec),
            initial_vgprs: vgprs.iter().copied().collect(),
            ..Default::default()
        },
    )
}

fn vgpr(i: &Interpreter, reg: u8, lane: u32) -> u32 {
    i.state.read_vgpr(reg, lane).unwrap()
}

fn f(x: f32) -> u32 {
    x.to_bits()
}

#[test]
fn mad_is_not_fused_and_flushes_denormals() {
    // (1 + 2^-12)^2 - (1 + 2^-11): fused 2^-24; the rounded product gives 0.
    let a = f(1.0 + 2f32.powi(-12));
    let c = f(-(1.0 + 2f32.powi(-11)));
    let regs = [((0, 0), a), ((1, 0), a), ((2, 0), c)];
    let mad = vop3("v_mad_f32", 3, [v(0), v(1), v(2)], 0, 0);
    let fma = vop3("v_fma_f32", 4, [v(0), v(1), v(2)], 0, 0);
    let i = run(&[mad[0], mad[1], fma[0], fma[1]], &regs, 1);
    assert_eq!(vgpr(&i, 3, 0), 0);
    assert_eq!(vgpr(&i, 4, 0), f(2f32.powi(-24)));

    // A denormal product: v_mad_f32 flushes it, v_fma_f32 keeps it.
    let tiny = f(2f32.powi(-130));
    let regs = [((0, 0), tiny), ((1, 0), f(1.0)), ((2, 0), 0)];
    let i = run(&[mad[0], mad[1], fma[0], fma[1]], &regs, 1);
    assert_eq!(vgpr(&i, 3, 0), 0);
    assert_eq!(vgpr(&i, 4, 0), tiny);

    // v_mac_f32 accumulates into its destination the same way.
    let regs = [((0, 0), a), ((1, 0), a), ((3, 0), c)];
    let i = run(&[vop2("v_mac_f32", 3, v(0), 1)], &regs, 1);
    assert_eq!(vgpr(&i, 3, 0), 0);
}

#[test]
fn legacy_multiply_zero_times_anything_is_zero() {
    let regs = [
        ((0, 0), 0),
        ((1, 0), f(f32::INFINITY)),
        ((0, 1), f(-0.0)),
        ((1, 1), f(f32::NAN)),
    ];
    let i = run(
        &[
            vop2("v_mul_legacy_f32", 2, v(0), 1),
            vop2("v_mul_f32", 3, v(0), 1),
        ],
        &regs,
        0b11,
    );
    assert_eq!(vgpr(&i, 2, 0), 0);
    assert_eq!(vgpr(&i, 2, 1), 0, "+0, not -0");
    assert!(f32::from_bits(vgpr(&i, 3, 0)).is_nan());
    // The GPU's default NaN is positive.
    assert_eq!(vgpr(&i, 3, 0), 0x7FC0_0000);
}

#[test]
fn float_compares_follow_ordered_and_unordered_rules() {
    let nan = f(f32::NAN);
    let regs = [
        ((0, 0), nan),
        ((1, 0), f(1.0)),
        ((0, 1), f(2.0)),
        ((1, 1), f(1.0)),
    ];
    // Lane 0 compares NaN with 1; lane 1 compares 2 with 1.
    let cases = [
        ("v_cmp_lg_f32", 0b10),
        ("v_cmp_neq_f32", 0b11),
        ("v_cmp_nge_f32", 0b01),
        ("v_cmp_u_f32", 0b01),
        ("v_cmp_o_f32", 0b10),
        ("v_cmp_tru_f32", 0b11),
        ("v_cmp_f_f32", 0b00),
    ];
    for (name, mask) in cases {
        let i = run(&[vopc(name, v(0), 1)], &regs, 0b11);
        assert_eq!(i.state.vcc, mask, "{name}");
    }
    // v_cmp_class_f32: bit 1 quiet NaN, bit 8 positive normal.
    let regs = [((0, 0), nan), ((0, 1), f(2.0)), ((0, 2), f(-0.0))];
    let class = vop3("v_cmp_class_f32", 106, [v(0), 128 + 0x22, 0], 0, 0);
    let i = run(&class, &regs, 0b111);
    assert_eq!(i.state.vcc, 0b101, "0x22: quiet NaN (bit 1) and -0 (bit 5)");
    let class = vop3("v_cmp_class_f32", 106, [v(0), 255, 0], 0, 0);
    let i = run(&[class[0], class[1], 0x120], &regs, 0b111);
    assert_eq!(i.state.vcc, 0b110, "0x120: -0 (bit 5) and +normal (bit 8)");
}

#[test]
fn cmpx_writes_exec_and_wave32_masks_one_sgpr() {
    let regs = [
        ((0, 0), f(0.0)),
        ((0, 1), f(5.0)),
        ((1, 0), f(1.0)),
        ((1, 1), f(1.0)),
    ];
    let i = run(&[vopc("v_cmpx_lt_f32", v(0), 1)], &regs, 0b11);
    assert_eq!(i.state.exec, 0b01);

    // A wave32 VOP3 compare into s4 writes s4 only.
    let cmp = vop3("v_cmp_gt_f32", 4, [v(0), v(1), 0], 0, 0);
    let mut cfg = InterpConfig {
        initial_exec: Some(0b11),
        initial_vgprs: regs.iter().copied().collect(),
        ..Default::default()
    };
    cfg.initial_sgprs.insert(5, 0x1234_5678);
    let i = run_with(&cmp, cfg);
    assert_eq!(i.state.read_sgpr(4), 0b10);
    assert_eq!(i.state.read_sgpr(5), 0x1234_5678);
}

#[test]
fn fract_min_max_and_conversions() {
    let regs = [
        ((0, 0), f(-0.25)),
        ((0, 1), f(-1e-10)),
        ((1, 0), f(0.0)),
        ((2, 0), f(-0.0)),
    ];
    let i = run(&[vop1("v_fract_f32", 3, v(0))], &regs, 0b11);
    assert_eq!(f32::from_bits(vgpr(&i, 3, 0)), 0.75);
    assert_eq!(vgpr(&i, 3, 1), 0x3F7F_FFFF, "kept below 1.0");

    let i = run(
        &[vop2("v_min_f32", 3, v(1), 2), vop2("v_max_f32", 4, v(2), 1)],
        &regs,
        1,
    );
    assert_eq!(vgpr(&i, 3, 0), f(-0.0));
    assert_eq!(vgpr(&i, 4, 0), f(0.0));

    // v_cvt_f16_f32 writes the low half and keeps the high one (GFX10).
    let regs = [((0, 0), f(1.5)), ((3, 0), 0xABCD_0000)];
    let i = run(&[vop1("v_cvt_f16_f32", 3, v(0))], &regs, 1);
    assert_eq!(vgpr(&i, 3, 0), 0xABCD_3E00);
    // ...and op_sel[3] writes the high half.
    let hi = vop3("v_cvt_f16_f32", 3, [v(0), 0, 0], 0b1000 << 3, 0);
    let i = run(&hi, &regs, 1);
    assert_eq!(vgpr(&i, 3, 0), 0x3E00_0000);

    // v_cvt_pkrtz_f16_f32 rounds toward zero: 1 + 2^-11 + 2^-12 gives 1.0.
    let x = f(1.0 + 2f32.powi(-11) + 2f32.powi(-12));
    let i = run(
        &[vop2("v_cvt_pkrtz_f16_f32", 2, v(0), 0)],
        &[((0, 0), x)],
        1,
    );
    assert_eq!(vgpr(&i, 2, 0), 0x3C00_3C00);
}

#[test]
fn f16_ops_take_f16_inline_constants() {
    // v_add_f16 v1, 1.0, v0: 1.0 is 0x3C00 here, not f32 1.0.
    let i = run(
        &[vop2("v_add_f16", 1, 242, 0)],
        &[((0, 0), 0x3C00), ((1, 0), 0xFFFF_0000)],
        1,
    );
    assert_eq!(vgpr(&i, 1, 0), 0xFFFF_4000);
}

#[test]
fn dpp_row_shift_bound_ctrl_and_dpp8() {
    let regs: Vec<((u8, u8), u32)> = (0..32u8)
        .map(|l| ((0, l), 100 + u32::from(l)))
        .chain([((1, 0), 7)])
        .collect();
    // v_mov_b32_dpp v1, v0 row_shr:1 row_mask:0xf bank_mask:0xf
    let shr = |bound_ctrl: u32| [0x7E02_02FA, 0xFF01_1100 | bound_ctrl << 19];
    let i = run(&shr(0), &regs, u64::from(u32::MAX));
    assert_eq!(vgpr(&i, 1, 0), 7, "no source: lane not written");
    assert_eq!(vgpr(&i, 1, 1), 100);
    assert_eq!(
        vgpr(&i, 1, 16),
        0,
        "rows of 16: lane 16 has no source either"
    );
    assert_eq!(vgpr(&i, 1, 17), 116);
    let i = run(&shr(1), &regs, u64::from(u32::MAX));
    assert_eq!(vgpr(&i, 1, 0), 0, "bound_ctrl writes 0");
    // An inactive source lane is invalid too.
    let i = run(&shr(0), &regs, u64::from(u32::MAX) & !1);
    assert_eq!(
        vgpr(&i, 1, 1),
        0,
        "lane 1 reads inactive lane 0: not written"
    );

    // v_add_f32_dpp v1, v0, v0 quad_perm:[1,0,3,2] (src0 swapped, src1 own).
    let regs: Vec<((u8, u8), u32)> = (0..4u8).map(|l| ((0, l), f(f32::from(l)))).collect();
    let quad = 0b10_11_00_01;
    let i = run(
        &[vop2("v_add_f32", 1, 0xFA, 0), 0xFF00_0000 | quad << 8],
        &regs,
        0xF,
    );
    let got: Vec<f32> = (0..4).map(|l| f32::from_bits(vgpr(&i, 1, l))).collect();
    assert_eq!(got, [1.0, 1.0, 5.0, 5.0]);

    // v_mov_b32 v1, v0 dpp8:[7,6,5,4,3,2,1,0]
    let sel: u32 = (0..8).map(|l| (7 - l) << (3 * l)).sum();
    let regs: Vec<((u8, u8), u32)> = (0..8u8).map(|l| ((0, l), u32::from(l))).collect();
    let i = run(&[0x7E02_02E9, sel << 8], &regs, 0xFF);
    assert_eq!(
        (0..8).map(|l| vgpr(&i, 1, l)).collect::<Vec<_>>(),
        [7, 6, 5, 4, 3, 2, 1, 0]
    );
}

#[test]
fn sdwa_selects_and_writes_fields() {
    // v_mov_b32_sdwa v1, v2 src0_sel:WORD_1
    let regs = [((2, 0), 0xABCD_1234), ((1, 0), 0x5555_5555)];
    let i = run(&[0x7E02_02F9, 0x0005_0602], &regs, 1);
    assert_eq!(vgpr(&i, 1, 0), 0xABCD);
    // dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0
    let i = run(&[0x7E02_02F9, 0x0000_1102], &regs, 1);
    assert_eq!(vgpr(&i, 1, 0), 0x5555_3455);
    // src0_sel:BYTE_3 with sext: 0xAB sign-extends.
    let i = run(&[0x7E02_02F9, 0x000B_0602], &regs, 1);
    assert_eq!(vgpr(&i, 1, 0), 0xFFFF_FFAB);
}

#[test]
fn carries_lane_ids_and_bit_ops() {
    // 64-bit add: v_add_co_u32 v4, vcc_lo, v0, v2 ; v_add_co_ci_u32 v5, vcc_lo, v1, v3, vcc_lo
    let add = vop3("v_add_co_u32", 4, [v(0), v(2), 0], 106, 0);
    let regs = [((0, 0), u32::MAX), ((1, 0), 1), ((2, 0), 1), ((3, 0), 2)];
    let i = run(
        &[add[0], add[1], vop2("v_add_co_ci_u32", 5, v(1), 3)],
        &regs,
        1,
    );
    assert_eq!((vgpr(&i, 4, 0), vgpr(&i, 5, 0)), (0, 4));
    assert_eq!(i.state.vcc, 0, "no carry out of the high half");

    // Lane ID in wave64: v_mbcnt_hi(-1, v_mbcnt_lo(-1, 0)).
    let lo = vop3("v_mbcnt_lo_u32_b32", 1, [193, 128, 0], 0, 0);
    let hi = vop3("v_mbcnt_hi_u32_b32", 1, [193, v(1), 0], 0, 0);
    let i = run_with(
        &[lo[0], lo[1], hi[0], hi[1]],
        InterpConfig {
            wave_width: WaveWidth::Wave64,
            ..Default::default()
        },
    );
    assert!((0..64).all(|l| vgpr(&i, 1, l) == l));

    let perm = vop3("v_perm_b32", 3, [v(0), v(1), v(2)], 0, 0);
    let align = vop3("v_alignbit_b32", 4, [v(0), v(1), 128 + 8], 0, 0);
    // Selectors: byte 4 (S0 byte 0), byte 7 (S0 byte 3), sign of byte 1, 0xFF.
    let regs = [
        ((0, 0), 0x0102_0304),
        ((1, 0), 0x0506_8007),
        ((2, 0), 0x0D08_0704),
    ];
    let i = run(&[perm[0], perm[1], align[0], align[1]], &regs, 1);
    assert_eq!(vgpr(&i, 3, 0), 0xFFFF_0104);
    assert_eq!(vgpr(&i, 4, 0), 0x0405_0680);
}

#[test]
fn packed_f16_and_readlane_wave32() {
    // v_pk_add_f16 v2, v0, v1: (1, 2) + (0.5, 0.5).
    let pk = vop3p("v_pk_add_f16", 2, [v(0), v(1), 0], 0, 0b11);
    let regs = [((0, 0), 0x4000_3C00), ((1, 0), 0x3800_3800)];
    let i = run(&pk, &regs, 1);
    assert_eq!(vgpr(&i, 2, 0), 0x4100_3E00);

    // v_readlane_b32 s0, v0, 33 reads lane 1 in wave32.
    let rl = vop3("v_readlane_b32", 0, [v(0), 255, 0], 0, 0);
    let i = run(&[rl[0], rl[1], 33], &[((0, 1), 42)], u64::from(u32::MAX));
    assert_eq!(i.state.read_sgpr(0), 42);
}

#[test]
fn f16_conversion_rounding() {
    use super::valu::{f16_to_f32, f32_to_f16};
    for h in 0..=u16::MAX {
        let x = f16_to_f32(h);
        if !x.is_nan() {
            assert_eq!(f32_to_f16(x, false), h, "{h:#06x}");
        }
    }
    assert_eq!(f32_to_f16(65520.0, false), 0x7C00);
    assert_eq!(f32_to_f16(65520.0, true), 0x7BFF);
    assert_eq!(
        f32_to_f16(2f32.powi(-25), false),
        0,
        "half the smallest denormal: ties to even"
    );
    assert_eq!(f32_to_f16(2f32.powi(-25) * 1.5, false), 1);
}

fn sop1(name: &str, sdst: u32, src0: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | code(opcodes::SOP1, name) << 8 | src0
}

fn sop2(name: &str, sdst: u32, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | code(opcodes::SOP2, name) << 23 | sdst << 16 | src1 << 8 | src0
}

fn ds(name: &str, vdst: u32, addr: u32, data0: u32, data1: u32, offset: u32) -> [u32; 2] {
    [
        0xD800_0000 | code(opcodes::DS, name) << 18 | offset,
        vdst << 24 | data1 << 16 | data0 << 8 | addr,
    ]
}

/// GLOBAL with `saddr` (0x7D for none).
fn global(name: &str, vdst: u32, addr: u32, data: u32, saddr: u32, offset: u32) -> [u32; 2] {
    [
        0xDC00_8000 | code(opcodes::GLOBAL, name) << 18 | (offset & 0xFFF),
        vdst << 24 | saddr << 16 | data << 8 | addr,
    ]
}

fn mubuf(name: &str, vdata: u32, vaddr: u32, srsrc: u32, soffset: u32, flags: u32) -> [u32; 2] {
    [
        0xE000_0000 | code(opcodes::MUBUF, name) << 18 | flags,
        soffset << 24 | (srsrc / 4) << 16 | vdata << 8 | vaddr,
    ]
}

#[test]
fn saveexec_b32_writes_one_sgpr_and_64bit_ops_take_f64_constants() {
    // s_and_saveexec_b32 s4, s6 in wave32: s4 = old exec, s5 untouched.
    let mut cfg = InterpConfig {
        initial_exec: Some(0b1111),
        ..Default::default()
    };
    cfg.initial_sgprs.extend([(5, 0xDEAD), (6, 0b0110)]);
    let i = run_with(
        &[
            sop1("s_and_saveexec_b32", 4, 6),
            // s_mov_b64 s[8:9], 1.0 and s_or_b64 s[10:11], -1, 0: f64 and sign-extended.
            sop1("s_mov_b64", 8, 242),
            sop2("s_or_b64", 10, 193, 128),
            sop2("s_lshl2_add_u32", 12, 255, 129),
            0x4000_0000,
        ],
        cfg,
    );
    assert_eq!(i.state.read_sgpr(4), 0b1111);
    assert_eq!(i.state.read_sgpr(5), 0xDEAD);
    assert_eq!(i.state.exec, 0b0110);
    assert_eq!(i.state.read_sgpr_u64(8), 0x3FF0_0000_0000_0000);
    assert_eq!(i.state.read_sgpr_u64(10), u64::MAX);
    assert_eq!(i.state.read_sgpr(12), 1, "(2^30 << 2) + 1 wraps");
    assert!(i.state.scc, "carry out");

    // Unknown inline constant codes (here 235, src_shared_base) are refused.
    let bytes: Vec<u8> = [sop1("s_mov_b32", 0, 235), ENDPGM]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let mut interp = Interpreter::new(decode(&bytes).unwrap(), &InterpConfig::default());
    assert!(matches!(
        interp.run(),
        Err(InterpError::UnsupportedInstruction { .. })
    ));
}

#[test]
fn lds_pairs_bytes_and_cross_lane_reads() {
    let regs: Vec<((u8, u8), u32)> = (0..32u8)
        .flat_map(|l| {
            [
                ((0, l), 4 * u32::from(l)),
                ((1, l), 0x100 + u32::from(l)),
                ((2, l), 0xAABB_CC80),
            ]
        })
        .chain([((5, 0), 0x40)])
        .collect();
    let w2 = ds("ds_write2_b32", 0, 5, 1, 2, 3 << 8 | 1);
    let r2 = ds("ds_read2_b32", 6, 5, 0, 0, 3 << 8 | 1);
    let rb = ds("ds_read_i8", 8, 5, 0, 0, 12);
    let swz = ds("ds_swizzle_b32", 9, 1, 0, 0, 0x8000 | 0b00_01_10_11);
    // bpermute: lane l reads lane (l + 33) & 31 in wave32.
    let perm_addr = ds("ds_bpermute_b32", 10, 11, 1, 0, 4 * 33);
    let i = run(
        &[
            w2[0],
            w2[1],
            r2[0],
            r2[1],
            rb[0],
            rb[1],
            swz[0],
            swz[1],
            perm_addr[0],
            perm_addr[1],
        ],
        &regs
            .iter()
            .copied()
            .chain((0..32u8).map(|l| ((11, l), 4 * u32::from(l))))
            .collect::<Vec<_>>(),
        1 | 1 << 2 | 1 << 3,
    );
    assert_eq!((vgpr(&i, 6, 0), vgpr(&i, 7, 0)), (0x100, 0xAABB_CC80));
    // Byte 12 past 0x40 is the low byte of v2 written at 0x40 + 3 * 4.
    assert_eq!(vgpr(&i, 8, 0), 0xFFFF_FF80);
    // Quad [3,2,1,0]: lane 0 reads lane 3, lane 3 reads lane 0; lane 2 reads
    // lane 1, which is inactive: 0.
    assert_eq!(
        (vgpr(&i, 9, 0), vgpr(&i, 9, 2), vgpr(&i, 9, 3)),
        (0x103, 0, 0x100)
    );
    assert_eq!(vgpr(&i, 10, 0), 0, "lane 1 is inactive");
    assert_eq!(vgpr(&i, 10, 2), 0x103);
}

#[test]
fn global_loads_without_saddr_use_the_64bit_vgpr_address() {
    let mut cfg = InterpConfig {
        initial_exec: Some(1),
        initial_vgprs: [((0, 0), 0x1_0010), ((1, 0), 0), ((2, 0), 0x8180_7F01)].into(),
        ..Default::default()
    };
    cfg.vmem.map_zeroed(0x1_0000, 64, true, "buf");
    let st = global("global_store_dword", 0, 0, 2, 0x7D, 0);
    let ld = global("global_load_sbyte", 3, 0, 0, 0x7D, 3);
    let hi = global("global_load_short_d16_hi", 2, 0, 0, 0x7D, 0);
    let add = global("global_atomic_add", 0, 0, 2, 0x7D, 4);
    // glc: return the old value into v4.
    let add_rtn = [add[0] | 1 << 16, add[1] | 4 << 24];
    let i = run_with(
        &[
            st[0], st[1], ld[0], ld[1], hi[0], hi[1], add_rtn[0], add_rtn[1], add[0], add[1],
        ],
        cfg,
    );
    assert_eq!(vgpr(&i, 3, 0), 0xFFFF_FF81);
    assert_eq!(vgpr(&i, 2, 0), 0x7F01_7F01);
    assert_eq!(vgpr(&i, 4, 0), 0);
    assert_eq!(
        i.state
            .vmem
            .read_u32(MemorySpace::GlobalVirtualAddress, 0x1_0014)
            .unwrap(),
        0xFE02_FE02
    );
    assert_eq!(i.state.mem_log[1].bytes, 1);
}

#[test]
fn buffer_index_stride_and_range_checks() {
    // Descriptor in s[4:7]: base 0x2_0000, stride 8, 2 records, structured (OOB_SELECT 1).
    let mut cfg = InterpConfig {
        initial_exec: Some(0b111),
        initial_vgprs: (0..3u8)
            .flat_map(|l| [((0, l), u32::from(l)), ((1, l), 4)])
            .collect(),
        ..Default::default()
    };
    cfg.initial_sgprs
        .extend([(4, 0x2_0000), (5, 8 << 16), (6, 2), (7, 1 << 28)]);
    let mut words = vec![0u8; 32];
    words[8..12].copy_from_slice(&0x1234u32.to_le_bytes());
    words[16..20].copy_from_slice(&0x5678u32.to_le_bytes());
    words[24..28].copy_from_slice(&0x9999u32.to_le_bytes());
    cfg.vmem.map_region(0x2_0000, words, true, "buf");
    // buffer_load_dword v2, v[0:1], s[4:7], 0 idxen offen offset:4
    let ld = mubuf("buffer_load_dword", 2, 0, 4, 128, 1 << 13 | 1 << 12 | 4);
    let i = run_with(&ld, cfg);
    // Lane 0: 0*8 + 4 + 4 = 8; lane 1: 8 + 8 = 16; lane 2: index 2 is out of range.
    assert_eq!(vgpr(&i, 2, 0), 0x1234);
    assert_eq!(vgpr(&i, 2, 1), 0x5678);
    assert_eq!(vgpr(&i, 2, 2), 0, "mapped, but index 2 >= 2 records");

    let mut cfg = InterpConfig {
        initial_exec: Some(0b11),
        initial_vgprs: [((0, 0), 12), ((0, 1), 28)].into(),
        ..Default::default()
    };
    // Raw (OOB_SELECT 3), 32 bytes.
    cfg.initial_sgprs
        .extend([(4, 0x2_0000), (5, 0), (6, 32), (7, 3 << 28)]);
    let mut words = vec![0u8; 64];
    words[12..16].copy_from_slice(&0x1234u32.to_le_bytes());
    words[28..32].copy_from_slice(&0x5678u32.to_le_bytes());
    words[32..36].copy_from_slice(&0x9999u32.to_le_bytes());
    cfg.vmem.map_region(0x2_0000, words, true, "buf");
    let ld = mubuf("buffer_load_dwordx2", 2, 0, 4, 128, 1 << 12);
    let i = run_with(&ld, cfg);
    assert_eq!((vgpr(&i, 2, 0), vgpr(&i, 3, 0)), (0x1234, 0));
    assert_eq!(
        (vgpr(&i, 2, 1), vgpr(&i, 3, 1)),
        (0x5678, 0),
        "the second dword is past 32 bytes"
    );
}

/// The lifted IR, evaluated per lane, against the interpreter on the same
/// instructions and bit patterns: catches lifts that change a value's bits.
mod lift_matches_interpreter {
    use std::collections::HashMap;
    use std::path::Path;

    use super::*;
    use crate::DecompiledShader;
    use crate::container::metadata::DxbcMetadata;
    use crate::container::native::HwStage;
    use crate::container::{LoadedShader, ShaderBackend, XboxContainerFacts};
    use crate::validation::{SimValue, eval_ir_lane};

    fn lift(words: &[u32]) -> DecompiledShader {
        let mut all = words.to_vec();
        all.push(ENDPGM);
        DecompiledShader::from_loaded(LoadedShader {
            id: "diff".into(),
            display_name: "diff".into(),
            source_path: Path::new("diff.rdna2").to_path_buf(),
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
            raw_code: all.iter().flat_map(|w| w.to_le_bytes()).collect(),
        })
        .unwrap()
    }

    /// v3 after `words` with v0..v2 = `x`, by the interpreter and by the IR,
    /// and the interpreter's v4.
    fn both(words: &[u32], dec: &DecompiledShader, x: [u32; 3]) -> (u32, u32, Option<u32>) {
        let regs: Vec<_> = (0..3).map(|r| ((r as u8, 0u8), x[r])).collect();
        let i = run(words, &regs, 1);
        let (hw, v4) = (vgpr(&i, 3, 0), vgpr(&i, 4, 0));
        let inputs: HashMap<String, SimValue> = ["tid.x", "tid.y", "tid.z"]
            .iter()
            .zip(x)
            .map(|(n, v)| ((*n).to_owned(), SimValue::U32(v)))
            .collect();
        let st = eval_ir_lane(&dec.ir_exact, &dec.cfg, inputs, 32, 0, 1, 64).unwrap();
        let last = dec
            .ir_exact
            .values
            .iter()
            .filter(|(_, m)| m.reg_hint == "v3")
            .map(|(id, _)| *id)
            .max();
        (
            hw,
            v4,
            last.and_then(|id| st.ssa.get(&id)).map(|v| v.as_u32()),
        )
    }

    fn samples() -> Vec<[u32; 3]> {
        let special = [
            0u32,
            1,
            0x7FFF_FFFF,
            0x8000_0000,
            0xFFFF_FFFF,
            0x0000_00FF,
            0x0001_0000,
            f(1.0),
            f(-1.5),
            f(0.25),
            f(3.75),
            f(-1e9),
            f(4e9),
            f(-0.0),
            f(f32::INFINITY),
        ];
        let mut out = Vec::new();
        let mut s = 0x9E37_79B9u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        for &a in &special {
            for &b in &special {
                out.push([a, b, special[(a ^ b) as usize % special.len()]]);
            }
        }
        for _ in 0..200 {
            // Random bits, and random normal floats.
            out.push([next(), next(), next()]);
            let fl = |r: u32| (r & 0x807F_FFFF) | ((0x3C00_0000 + (r % 0x0800_0000)) & 0x7F80_0000);
            out.push([fl(next()), fl(next()), fl(next())]);
        }
        out
    }

    fn is_nan(x: u32) -> bool {
        f32::from_bits(x).is_nan()
    }

    fn check(label: &str, words: &[u32], float_result: bool) {
        let dec = lift(words);
        for x in samples() {
            let (hw, v4, ir) = both(words, &dec, x);
            let ir = ir.unwrap_or_else(|| panic!("{label}: v3 not lifted"));
            // A NaN's payload is not defined in HLSL: skip a NaN in between.
            if words.len() > 1 && is_nan(v4) {
                continue;
            }
            if float_result && is_nan(hw) && is_nan(ir) {
                continue;
            }
            assert_eq!(
                hw, ir,
                "{label} with {x:08x?}: interpreter {hw:#x}, IR {ir:#x}"
            );
        }
    }

    #[test]
    fn three_source_ops() {
        let ops = [
            ("v_add3_u32", false),
            ("v_lshl_add_u32", false),
            ("v_add_lshl_u32", false),
            ("v_and_or_b32", false),
            ("v_or3_b32", false),
            ("v_xor3_b32", false),
            ("v_xad_u32", false),
            ("v_lshl_or_b32", false),
            ("v_mad_u32_u24", false),
            ("v_fma_f32", true),
        ];
        for (name, fl) in ops {
            let w = vop3(name, 3, [v(0), v(1), v(2)], 0, 0);
            check(name, &w, fl);
        }
    }

    #[test]
    fn two_source_ops() {
        let ops = [
            ("v_add_nc_u32", false),
            ("v_sub_nc_u32", false),
            ("v_subrev_nc_u32", false),
            ("v_mul_lo_u32", false),
            ("v_mul_u32_u24", false),
            ("v_min_u32", false),
            ("v_max_u32", false),
            ("v_min_i32", false),
            ("v_max_i32", false),
            ("v_and_b32", false),
            ("v_or_b32", false),
            ("v_xor_b32", false),
            ("v_lshlrev_b32", false),
            ("v_lshrrev_b32", false),
            ("v_ashrrev_i32", false),
            ("v_add_f32", true),
            ("v_sub_f32", true),
            ("v_subrev_f32", true),
            ("v_mul_f32", true),
            ("v_min_f32", true),
            ("v_max_f32", true),
        ];
        for (name, fl) in ops {
            let w = vop3(name, 3, [v(0), v(1), 0], 0, 0);
            check(name, &w, fl);
        }
    }

    #[test]
    fn one_source_ops() {
        let ops = [
            ("v_mov_b32", false),
            ("v_not_b32", false),
            ("v_cvt_f32_u32", true),
            ("v_cvt_f32_i32", true),
            ("v_cvt_f32_ubyte1", true),
            ("v_cvt_f32_ubyte3", true),
            ("v_floor_f32", true),
            ("v_ceil_f32", true),
            ("v_trunc_f32", true),
            ("v_fract_f32", true),
            ("v_cvt_u32_f32", false),
            ("v_cvt_i32_f32", false),
        ];
        for (name, fl) in ops {
            check(name, &[vop1(name, 3, v(0))], fl);
        }
    }

    #[test]
    fn values_keep_their_bits_across_types() {
        // An integer result used as a float, and a float used as an integer.
        let add = vop3("v_add_nc_u32", 4, [v(0), v(1), 0], 0, 0);
        let fadd = vop2("v_add_f32", 3, v(4), 2);
        check("u32 -> f32", &[add[0], add[1], fadd], true);
        let mul = vop2("v_mul_f32", 4, v(0), 1);
        let and = vop2("v_and_b32", 3, v(4), 2);
        check("f32 -> b32", &[mul, and], false);
        let sh = vop2("v_ashrrev_i32", 3, v(1), 4);
        check("f32 -> i32", &[mul, sh], false);
        // An integer inline constant in a float operand is a bit pattern.
        check("f32 + int const", &[vop2("v_add_f32", 3, 129, 0)], true);
    }

    #[test]
    fn selects_and_compares() {
        for cmp in [
            "v_cmp_lt_u32",
            "v_cmp_lt_i32",
            "v_cmp_gt_i32",
            "v_cmp_lg_f32",
            "v_cmp_nge_f32",
            "v_cmp_o_f32",
            "v_cmp_neq_f32",
            "v_cmp_ge_u32",
        ] {
            let words = [vopc(cmp, v(0), 1), vop2("v_cndmask_b32", 3, v(2), 0)];
            check(cmp, &words, false);
        }
    }

    #[test]
    fn sdwa_selects_extend_bits() {
        // Second word: SRC0 v0, DST_SEL, DST_UNUSED pad, SRC0_SEL/SEXT, SRC1_SEL/SEXT.
        let sdwa = |dst_sel: u32, s0: u32, s0x: u32, s1: u32, s1x: u32| {
            dst_sel << 8 | s0 << 16 | s0x << 19 | s1 << 24 | s1x << 27
        };
        let cases = [
            (
                "v_cvt_f32_i32 word1 sext",
                vop1("v_cvt_f32_i32", 3, 249),
                sdwa(6, 5, 1, 6, 0),
                true,
            ),
            (
                "v_cvt_f32_u32 byte1",
                vop1("v_cvt_f32_u32", 3, 249),
                sdwa(6, 1, 0, 6, 0),
                true,
            ),
            (
                "v_cvt_f32_ubyte0 byte2",
                vop1("v_cvt_f32_ubyte0", 3, 249),
                sdwa(6, 2, 0, 6, 0),
                true,
            ),
            (
                "v_cvt_f32_f16 word1",
                vop1("v_cvt_f32_f16", 3, 249),
                sdwa(6, 5, 0, 6, 0),
                true,
            ),
            (
                "v_cvt_f16_f32 to word1",
                vop1("v_cvt_f16_f32", 3, 249),
                sdwa(5, 6, 0, 6, 0),
                false,
            ),
            (
                "v_mul_f32 word1",
                vop2("v_mul_f32", 3, 249, 1),
                sdwa(6, 5, 0, 6, 0),
                true,
            ),
            (
                "v_add_nc_u32 bytes",
                vop2("v_add_nc_u32", 3, 249, 1),
                sdwa(4, 1, 0, 4, 1),
                false,
            ),
            (
                "v_and_b32 byte3 sext",
                vop2("v_and_b32", 3, 249, 1),
                sdwa(6, 3, 1, 0, 0),
                false,
            ),
        ];
        for (label, w0, w1, fl) in cases {
            let dec = lift(&[w0, w1]);
            assert!(
                dec.hlsl_recompilable.unsupported_for_dxc.is_empty(),
                "{label}: {:?}",
                dec.hlsl_recompilable.unsupported_for_dxc
            );
            check(label, &[w0, w1], fl);
        }
    }
}
