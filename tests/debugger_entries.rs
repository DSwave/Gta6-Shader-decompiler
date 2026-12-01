use gtavi_shader_decompiler::analysis::cfg::{ControlFlowGraph, EdgeKind};
use gtavi_shader_decompiler::{
    asm::assemble,
    debugger::{ShaderDebugger, StopReason},
    interp::{InterpConfig, Interpreter},
    isa::{self, GfxTarget},
};

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[test]
fn debugger_starts_with_configured_state_and_preserves_entry_on_restart() {
    let code = assemble("s_mov_b32 s0, 7\ns_add_u32 s0, s0, 1\ns_endpgm")
        .unwrap()
        .bytes;
    let instructions = isa::decode(&code).unwrap();
    let mut debugger = ShaderDebugger::new(instructions, InterpConfig::default());
    debugger.restart_at(4).unwrap();
    debugger.toggle_address_breakpoint(4);
    assert!(matches!(
        debugger.run_until_break(),
        StopReason::BreakpointHit(_)
    ));
    assert_eq!(debugger.interp.state.steps, 0);
    assert!(matches!(debugger.run_until_break(), StopReason::Halted));
    assert_eq!(debugger.interp.state.read_sgpr(0), 1);
    assert!(debugger.step_back());
    assert_eq!(debugger.interp.state.pc_offset, 8);
    debugger.restart(None);
    assert_eq!(debugger.start_offset(), 4);
    assert_eq!(debugger.interp.state.pc_offset, 4);
    assert_eq!(debugger.interp.state.read_sgpr(0), 0);
    assert!(debugger.restart_at(5).is_err());
    assert_eq!(debugger.interp.state.pc_offset, 4);
    debugger.restart_at(0).unwrap();
    assert_eq!(debugger.interp.state.pc_offset, 0);
}

#[test]
fn debugger_adds_separate_entry_and_rejects_literal_words() {
    let code = bytes(&[
        0xbe80_03ff,
        0x1234_5678,
        0xbf81_0000,
        0xbf80_0000,
        0xbf81_0000,
    ]);
    let mut debugger = ShaderDebugger::new(isa::decode(&code).unwrap(), InterpConfig::default());
    assert!(
        debugger
            .restart_from_code(&code, 4, GfxTarget::default())
            .is_err()
    );
    assert_eq!(debugger.start_offset(), 0);
    debugger
        .restart_from_code(&code, 12, GfxTarget::default())
        .unwrap();
    assert_eq!(debugger.interp.state.pc_offset, 12);
    assert!(matches!(debugger.run_until_break(), StopReason::Halted));
    assert_eq!(debugger.interp.state.steps, 2);
}

#[test]
fn cfg_and_execution_distinguish_direct_call_and_continuation() {
    let code = bytes(&[0xbb02_0001, 0xbf81_0000, 0xbe80_2002]);
    let instructions = isa::decode(&code).unwrap();
    assert_eq!(instructions[0].name(), Some("s_call_b64"));
    let cfg = ControlFlowGraph::build(&instructions);
    assert!(
        cfg.blocks[0]
            .succs
            .iter()
            .any(|edge| edge.kind == EdgeKind::Call && cfg.blocks[edge.to].start_offset == 8)
    );
    assert!(cfg.blocks[0].succs.iter().any(|edge| edge.kind == EdgeKind::Fallthrough && cfg.blocks[edge.to].start_offset == 4));
    let mut machine = Interpreter::new(instructions, &InterpConfig::default());
    assert_eq!(machine.run().unwrap().steps, 3);
    assert_eq!(machine.state.read_sgpr_u64(2), 4);
}

#[test]
fn rdna2_interpolation_and_gradient_operands_match_llvm_examples() {
    let examples = [
        (
            vec![0xd602_0005, 0x0200_0400],
            "v_interp_mov_f32 v5, p0, attr0.x",
        ),
        (
            vec![0xd600_0005, 0x0202_0401],
            "v_interp_p1_f32 v5, v2, attr1.x",
        ),
        (
            vec![0xf1a0_0f09, 0x0040_0000],
            "image_sample_cd_g16 v[0:3], v[0:3], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D",
        ),
    ];
    for (words, expected) in examples {
        assert_eq!(
            isa::decode_instruction(&bytes(&words), 0)
                .unwrap()
                .text(false),
            expected
        );
    }
    let code = bytes(&[0x0c00_0501]);
    assert_eq!(
        isa::decode_instruction_for(&code, 0, GfxTarget::Gfx103x)
            .unwrap()
            .name(),
        Some("v_fmac_legacy_f32")
    );
    assert_eq!(
        isa::decode_instruction_for(&code, 0, GfxTarget::Gfx101x)
            .unwrap()
            .name(),
        Some("v_mac_legacy_f32")
    );
}
