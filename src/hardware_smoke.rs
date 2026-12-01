use serde::Serialize;

use gtavi_shader_decompiler::backend::{
    ArtifactValidation, BinaryTarget, CompileOptions, ShaderArtifact, compile_shader,
};
use gtavi_shader_decompiler::container::native::HwStage;
use gtavi_shader_decompiler::decompiler::DecompiledHlsl;

#[cfg(windows)]
#[path = "d3d12_smoke.rs"]
pub(crate) mod d3d12;
#[path = "vulkan_smoke.rs"]
pub(crate) mod vulkan;

const WORDS: usize = 64;
const BYTES: u64 = (WORDS * size_of::<u32>()) as u64;
const FIXTURE: &str = "
    RWStructuredBuffer<uint> data : register(u0);
    [numthreads(32, 1, 1)]
    void CSMain(uint3 id : SV_DispatchThreadID) {
        data[id.x] = (data[id.x] ^ 0x13579bdfu) + id.x;
    }
";

#[derive(Serialize)]
pub(crate) struct HardwareReport {
    pub backend: &'static str,
    pub adapter_index: usize,
    pub adapter: String,
    pub artifact_sha256: String,
    pub artifact_validation: ArtifactValidation,
    pub compiler_version: String,
    pub dispatch_groups: [u32; 3],
    pub workgroup_size: [u32; 3],
    pub cpu_submit_wait_us: u128,
    pub gpu_timestamp_ns: Option<f64>,
    pub compared_words: usize,
    pub interpreter_status: gtavi_shader_decompiler::replay::ReplayStatus,
    mismatches: Vec<Mismatch>,
}

#[derive(Serialize)]
struct Mismatch {
    index: usize,
    expected: u32,
    actual: u32,
}

impl HardwareReport {
    pub fn passed(&self) -> bool {
        self.mismatches.is_empty()
            && self.interpreter_status
                == gtavi_shader_decompiler::replay::ReplayStatus::CompletedValidated
    }
}

fn compile_fixture(target: BinaryTarget) -> Result<ShaderArtifact, String> {
    let source = DecompiledHlsl {
        code: FIXTURE.into(),
        spans: Vec::new(),
        unsupported_for_dxc: Vec::new(),
        used_irreducible_fallback: false,
    };
    compile_shader(
        &source,
        HwStage::Cs,
        &CompileOptions {
            target,
            ..CompileOptions::default()
        },
        None,
    )
    .map_err(|error| error.to_string())
}

fn fixture_inputs() -> [u32; WORDS] {
    std::array::from_fn(|i| (i as u32).wrapping_mul(0x9e37_79b9))
}

fn compare(actual: [u32; WORDS]) -> Vec<Mismatch> {
    fixture_inputs()
        .into_iter()
        .zip(actual)
        .enumerate()
        .filter_map(|(index, (input, actual))| {
            let expected = (input ^ 0x1357_9bdf).wrapping_add(index as u32);
            (expected != actual).then_some(Mismatch {
                index,
                expected,
                actual,
            })
        })
        .collect()
}

fn compare_interpreter(
    actual: [u32; WORDS],
) -> Result<gtavi_shader_decompiler::replay::ReplayStatus, String> {
    use gtavi_shader_decompiler::asm::assemble;
    use gtavi_shader_decompiler::interp::WaveWidth;
    use gtavi_shader_decompiler::isa::decode;
    use gtavi_shader_decompiler::replay::*;

    // Separately authored RDNA2 implementation of the fixture. The input and UAV
    // are the same mapping, and v3 receives the global X invocation ID.
    let mut code = assemble("v_lshlrev_b32 v10, 2, v3\ns_endpgm")
        .map_err(|e| e.to_string())?
        .bytes;
    code.truncate(code.len() - 4);
    // global_load_dword v11, v10, s[2:3]
    for word in [0xdc30_8000u32, 0x0b02_000a] {
        code.extend(word.to_le_bytes());
    }
    let body = assemble(
        "s_waitcnt 0\nv_xor_b32 v11, 0x13579bdf, v11\nv_add_nc_u32 v11, v3, v11\ns_endpgm",
    )
    .map_err(|e| e.to_string())?
    .bytes;
    code.extend_from_slice(&body[..body.len() - 4]);
    // global_store_dword v10, v11, s[2:3]; s_endpgm
    for word in [0xdc70_8000u32, 0x0002_0b0a, 0xbf81_0000] {
        code.extend(word.to_le_bytes());
    }
    let instructions = decode(&code).map_err(|e| e.to_string())?;
    let capture = ShaderCaptureBundle {
        schema_version: "1.0.0".into(),
        event_name: "hardware-smoke".into(),
        dispatch_groups: [2, 1, 1],
        threads_per_group: [32, 1, 1],
        wave_width: WaveWidth::Wave32,
        initial_sgprs: Default::default(),
        input_buffers: vec![BufferCapture {
            name: "data".into(),
            base_va: 0x1000,
            sgpr_pair: Some(2),
            writable: true,
            words_u32: fixture_inputs().to_vec(),
        }],
        expected_outputs: vec![ExpectedBuffer {
            name: "data".into(),
            base_va: 0x1000,
            words_u32: actual.to_vec(),
        }],
        metadata_notes: Vec::new(),
    };
    let options = ReplayOptions {
        register_layout: InvocationRegisters {
            global_id_vgprs: [Some(3), None, None],
            ..Default::default()
        },
        comparison: ComparisonPolicy {
            format: BufferFormat::U32,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = replay_capture_with_options(&instructions, &capture, &options);
    if !result.passed {
        eprintln!(
            "{}",
            serde_json::to_string(&result).map_err(|error| error.to_string())?
        );
    }
    Ok(result.status)
}
