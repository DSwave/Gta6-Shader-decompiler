use gtavi_shader_decompiler::asm::assemble;
use gtavi_shader_decompiler::interp::WaveWidth;
use gtavi_shader_decompiler::isa::decode;
use gtavi_shader_decompiler::replay::*;
use std::hint::black_box;
use std::time::Instant;

#[test]
#[ignore = "manual release benchmark"]
fn replay_throughput() {
    let instructions = decode(&assemble("s_nop 0\ns_endpgm").unwrap().bytes).unwrap();
    let mut capture = ShaderCaptureBundle {
        schema_version: "1.0.0".into(),
        event_name: "replay-throughput".into(),
        dispatch_groups: [64, 1, 1],
        threads_per_group: [32, 1, 1],
        wave_width: WaveWidth::Wave32,
        initial_sgprs: Default::default(),
        input_buffers: vec![BufferCapture {
            name: "buffer".into(),
            base_va: 0x1000,
            sgpr_pair: Some(2),
            writable: true,
            words_u32: vec![],
        }],
        expected_outputs: vec![ExpectedBuffer {
            name: "buffer".into(),
            base_va: 0x1000,
            words_u32: vec![7],
        }],
        metadata_notes: vec![],
    };
    let tolerance = ToleranceConfig {
        compare_as_float: false,
        ..Default::default()
    };
    for bytes in [4 * 1024, 16 * 1024 * 1024] {
        capture.input_buffers[0].words_u32 = vec![7; bytes / 4];
        let run = || {
            let start = Instant::now();
            let report = replay_capture(black_box(&instructions), black_box(&capture), tolerance);
            let elapsed = start.elapsed().as_micros();
            assert!(report.passed);
            assert_eq!(report.waves_executed, 64);
            elapsed
        };
        run();
        let mut sample = std::array::from_fn::<_, 7, _>(|_| run());
        sample.sort_unstable();
        println!(
            "mapped_bytes={bytes}, median_us={}, samples_us={sample:?}",
            sample[3]
        );
    }
}
