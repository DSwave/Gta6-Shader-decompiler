use gtavi_shader_decompiler::asm::assemble;
use gtavi_shader_decompiler::interp::WaveWidth;
use gtavi_shader_decompiler::isa::{Instruction, decode};
use gtavi_shader_decompiler::replay::*;

fn capture(words: Vec<u32>, expected: Vec<u32>) -> ShaderCaptureBundle {
    ShaderCaptureBundle {
        schema_version: "1.0.0".into(),
        event_name: "test".into(),
        dispatch_groups: [1, 1, 1],
        threads_per_group: [1, 1, 1],
        wave_width: WaveWidth::Wave32,
        initial_sgprs: Default::default(),
        input_buffers: vec![BufferCapture {
            name: "output".into(),
            base_va: 0x1000,
            sgpr_pair: Some(2),
            writable: true,
            words_u32: words,
        }],
        expected_outputs: vec![ExpectedBuffer {
            name: "output".into(),
            base_va: 0x1000,
            words_u32: expected,
        }],
        metadata_notes: vec![],
    }
}

fn words(code: &str) -> Vec<u8> {
    let mut bytes = assemble(&format!("{code}\ns_endpgm")).unwrap().bytes;
    bytes.truncate(bytes.len() - 4);
    bytes
}

fn raw(code: &mut Vec<u8>, words: &[u32]) {
    code.extend(words.iter().flat_map(|w| w.to_le_bytes()));
}

fn halt() -> Vec<Instruction> {
    decode(&words("s_endpgm")).unwrap()
}

#[test]
fn cap_stops_at_group_boundary_and_never_validates() {
    let mut capture = capture(vec![0], vec![0]);
    capture.threads_per_group = [11, 3, 1];
    capture.dispatch_groups = [2, 2, 2];
    let report = replay_capture_with_options(
        &halt(),
        &capture,
        &ReplayOptions {
            max_waves: 3,
            ..Default::default()
        },
    );
    assert_eq!(report.status, ReplayStatus::PartiallyExecuted);
    assert!(!report.passed);
    assert_eq!(
        (
            report.waves_executed,
            report.lanes_executed,
            report.total_waves
        ),
        (2, 33, 16)
    );
    let report = replay_capture_with_options(&halt(), &capture, &ReplayOptions::default());
    assert_eq!(report.status, ReplayStatus::CompletedValidated);
    assert_eq!((report.waves_executed, report.lanes_executed), (16, 264));
    capture.wave_width = WaveWidth::Wave64;
    let report = replay_capture_with_options(&halt(), &capture, &ReplayOptions::default());
    assert_eq!((report.waves_executed, report.lanes_executed), (8, 264));
}

#[test]
fn shared_lds_and_atomic_updates_are_visible_after_barrier() {
    let mut code = words("v_mov_b32 v8, 1\nv_mov_b32 v9, 0\nv_lshlrev_b32 v10, 2, v0");
    // ds_add_u32 v9, v8; s_barrier; ds_read_b32 v11, v9.
    raw(
        &mut code,
        &[
            0xd800_0000,
            0x0000_0809,
            0xbf8a_0000,
            0xd8d8_0000,
            0x0b00_0009,
        ],
    );
    // global_store_dword v10, v11, s[2:3]
    raw(&mut code, &[0xdc70_8000, 0x0002_0b0a, 0xbf81_0000]);
    let insts = decode(&code).unwrap();
    let mut capture = capture(vec![0; 33], vec![33; 33]);
    capture.threads_per_group = [33, 1, 1];
    capture.dispatch_groups = [1, 1, 2];
    let report = replay_capture_with_options(&insts, &capture, &ReplayOptions::default());
    assert!(report.passed, "{report:?}");
    assert_eq!(report.lanes_executed, 66);

    let barrier = insts
        .iter()
        .find(|i| i.name() == Some("s_barrier"))
        .unwrap()
        .offset;
    code[barrier..barrier + 4].copy_from_slice(&0xbf80_0000u32.to_le_bytes());
    let report =
        replay_capture_with_options(&decode(&code).unwrap(), &capture, &ReplayOptions::default());
    assert_eq!(report.status, ReplayStatus::CompletedWithMismatches);
}

#[test]
fn multidimensional_ids_reach_shader_registers() {
    let mut code = words(
        "v_lshlrev_b32 v10, 2, v3\nv_lshlrev_b32 v11, 3, v4\nv_lshlrev_b32 v12, 4, v5
         \nv_add_nc_u32 v10, v10, v11\nv_add_nc_u32 v10, v10, v12
         \nv_lshlrev_b32 v11, 1, v1\nv_add_nc_u32 v11, v0, v11
         \nv_add_nc_u32 v11, s6, v11\nv_add_nc_u32 v11, s8, v11",
    );
    raw(&mut code, &[0xdc70_8000, 0x0002_0b0a, 0xbf81_0000]);
    let mut capture = capture(vec![u32::MAX; 8], vec![0, 1, 2, 3, 2, 3, 4, 5]);
    capture.threads_per_group = [2, 2, 1];
    capture.dispatch_groups = [1, 1, 2];
    let mut options = ReplayOptions::default();
    options.register_layout.global_id_vgprs = [Some(3), Some(4), Some(5)];
    options.register_layout.group_id_sgprs = [None, None, Some(6)];
    options.register_layout.wave_id_sgpr = Some(7);
    options.register_layout.lane_id_vgpr = Some(9);
    capture.initial_sgprs.insert(8, 0);
    // Each second group value gains one from s6, independent of global z in v5.
    capture.expected_outputs[0].words_u32[4..].copy_from_slice(&[1, 2, 3, 4]);
    let report = replay_capture_with_options(&decode(&code).unwrap(), &capture, &options);
    assert!(report.passed, "{report:?}");
}

#[test]
fn typed_comparison_distinguishes_integer_and_float_bits() {
    let mut capture = capture(vec![1], vec![2]);
    let exact = replay_capture(&halt(), &capture, ToleranceConfig::default());
    assert_eq!(exact.status, ReplayStatus::CompletedWithMismatches);
    assert_eq!(exact.mismatches[0].address, 0x1000);
    assert_eq!(exact.mismatches[0].actual_bits, Some(1));

    capture.input_buffers[0].words_u32 = vec![0x8000_3c01, 0x7e02_7e01];
    capture.expected_outputs[0].words_u32 = vec![0x0000_3c00, 0x7e03_7e01];
    let mut options = ReplayOptions::default();
    options.buffer_comparisons.insert(
        "output".into(),
        ComparisonPolicy {
            format: BufferFormat::Fp16,
            max_ulps: 1,
            nan: NanPolicy::AnyNan,
            distinguish_signed_zero: true,
            ..Default::default()
        },
    );
    let report = replay_capture_with_options(&halt(), &capture, &options);
    assert_eq!(report.mismatches.len(), 1);
    let mismatch = &report.mismatches[0];
    assert_eq!(
        (mismatch.format, mismatch.byte_offset, mismatch.actual_bits),
        (BufferFormat::Fp16, 2, Some(0x8000))
    );
    options
        .buffer_comparisons
        .get_mut("output")
        .unwrap()
        .distinguish_signed_zero = false;
    assert!(replay_capture_with_options(&halt(), &capture, &options).passed);
}

#[test]
fn limits_and_missing_reference_have_distinct_status() {
    let mut capture = capture(vec![0], vec![0]);
    let mut options = ReplayOptions {
        max_total_steps: 0,
        ..Default::default()
    };
    assert_eq!(
        replay_capture_with_options(&halt(), &capture, &options).status,
        ReplayStatus::ResourceLimitExceeded
    );
    options.max_total_steps = 1;
    options.timeout_ms = 0;
    assert_eq!(
        replay_capture_with_options(&halt(), &capture, &options).status,
        ReplayStatus::TimedOut
    );
    options.timeout_ms = 10_000;
    capture.expected_outputs.clear();
    assert_eq!(
        replay_capture_with_options(&halt(), &capture, &options).status,
        ReplayStatus::ValidationInconclusive
    );
    capture.input_buffers[0].sgpr_pair = Some(255);
    assert_eq!(
        replay_capture_with_options(&halt(), &capture, &options).status,
        ReplayStatus::ExecutionFailed
    );
}
#[test]
fn unsupported_variants_do_not_report_success() {
    let capture = capture(vec![0], vec![0]);
    let mut code = Vec::new();
    // ds_add_u32 v9, v8 with GDS addressing (bit 17).
    raw(&mut code, &[0xd802_0000, 0x0000_0809, 0xbf81_0000]);
    let report =
        replay_capture_with_options(&decode(&code).unwrap(), &capture, &ReplayOptions::default());
    assert_eq!(report.status, ReplayStatus::Unsupported);
    assert!(report.unsupported_error.unwrap().contains("GDS addressing"));

    // A DPP control GFX10 does not have (0x130, wave_shl on GFX9) must not fall
    // through to ordinary VALU semantics.
    code.clear();
    raw(&mut code, &[0x7e02_02fa, 0xff01_3002, 0xbf81_0000]);
    let report =
        replay_capture_with_options(&decode(&code).unwrap(), &capture, &ReplayOptions::default());
    assert_eq!(report.status, ReplayStatus::Unsupported);
    assert!(report.unsupported_error.unwrap().contains("DPP control"));
}

#[test]
fn coverage_does_not_infer_execution_support_from_opcode_recognition() {
    use gtavi_shader_decompiler::isa::coverage::{BackendSupportLevel, Capability, opcode_matrix};
    let rows = opcode_matrix();
    let bvh = rows
        .iter()
        .find(|row| row.mnemonic == "image_bvh64_intersect_ray")
        .unwrap();
    assert_eq!(bvh.binary_decode, Capability::Supported);
    assert_eq!(bvh.interpreter, Capability::Unsupported);
    assert_eq!(bvh.dxil_support, BackendSupportLevel::Unsupported);
    let ordinary_image = rows
        .iter()
        .find(|row| row.mnemonic == "image_load")
        .unwrap();
    assert_eq!(ordinary_image.spirv_support, BackendSupportLevel::Unknown);
    assert_eq!(ordinary_image.hardware_validation, Capability::Unknown);
}
