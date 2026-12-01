use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use crate::interp::{
    InterpConfig, InterpError, Interpreter, MachineState, VirtualGpuMemory, WaveWidth,
};
use crate::isa::Instruction;

mod compare;
pub use compare::{BufferFormat, ComparisonPolicy, NanPolicy};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BufferCapture {
    pub name: String,
    pub base_va: u64,
    pub sgpr_pair: Option<u8>,
    pub writable: bool,
    pub words_u32: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedBuffer {
    pub name: String,
    pub base_va: u64,
    pub words_u32: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderCaptureBundle {
    pub schema_version: String,
    pub event_name: String,
    pub dispatch_groups: [u32; 3],
    pub threads_per_group: [u32; 3],
    pub wave_width: WaveWidth,
    pub initial_sgprs: BTreeMap<u8, u32>,
    pub input_buffers: Vec<BufferCapture>,
    pub expected_outputs: Vec<ExpectedBuffer>,
    pub metadata_notes: Vec<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ToleranceConfig {
    pub abs_tol: f32,
    pub rel_tol: f32,
    pub compare_as_float: bool,
    pub max_waves_to_replay: usize,
}

impl Default for ToleranceConfig {
    fn default() -> Self {
        Self {
            abs_tol: 1e-4,
            rel_tol: 1e-4,
            compare_as_float: false,
            max_waves_to_replay: 64,
        }
    }
}

/// Register assignments supplied by the capture producer. Coordinates are unpacked, x first.
/// Defaults to local x/y/z in v0/v1/v2. Supply the actual shader ABI when it differs.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct InvocationRegisters {
    pub group_id_sgprs: [Option<u8>; 3],
    pub local_id_vgprs: [Option<u8>; 3],
    pub global_id_vgprs: [Option<u8>; 3],
    pub wave_id_sgpr: Option<u8>,
    pub lane_id_vgpr: Option<u8>,
}

impl Default for InvocationRegisters {
    fn default() -> Self {
        Self {
            group_id_sgprs: [None; 3],
            local_id_vgprs: [Some(0), Some(1), Some(2)],
            global_id_vgprs: [None; 3],
            wave_id_sgpr: None,
            lane_id_vgpr: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ReplayOptions {
    pub register_layout: InvocationRegisters,
    pub comparison: ComparisonPolicy,
    pub buffer_comparisons: BTreeMap<String, ComparisonPolicy>,
    pub max_waves: usize,
    pub max_steps_per_wave: usize,
    pub max_total_steps: usize,
    pub timeout_ms: u64,
}

impl Default for ReplayOptions {
    fn default() -> Self {
        Self {
            register_layout: InvocationRegisters::default(),
            comparison: ComparisonPolicy::default(),
            buffer_comparisons: BTreeMap::new(),
            max_waves: 64,
            max_steps_per_wave: 20_000,
            max_total_steps: 1_280_000,
            timeout_ms: 10_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReplayStatus {
    CompletedValidated,
    CompletedWithMismatches,
    PartiallyExecuted,
    Unsupported,
    TimedOut,
    ResourceLimitExceeded,
    ExecutionFailed,
    ValidationInconclusive,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayMismatch {
    pub buffer_name: String,
    pub word_index: usize,
    pub expected_u32: u32,
    pub actual_u32: u32,
    pub abs_float_diff: f64,
    pub format: BufferFormat,
    pub element_index: usize,
    pub byte_offset: usize,
    pub address: u64,
    pub expected_bits: u64,
    pub actual_bits: Option<u64>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayReport {
    pub event_name: String,
    pub mode_notice: String,
    pub status: ReplayStatus,
    pub waves_executed: usize,
    pub lanes_executed: usize,
    pub total_waves: usize,
    pub truncated_by_cap: bool,
    pub passed: bool,
    pub unsupported_error: Option<String>,
    pub diagnostic: Option<String>,
    pub mismatches: Vec<ReplayMismatch>,
    pub exports_recorded: usize,
}

pub fn replay_capture(
    instructions: &[Instruction],
    capture: &ShaderCaptureBundle,
    tol: ToleranceConfig,
) -> ReplayReport {
    let comparison = if tol.compare_as_float {
        ComparisonPolicy {
            format: BufferFormat::Fp32,
            abs_tol: f64::from(tol.abs_tol),
            rel_tol: f64::from(tol.rel_tol),
            ..ComparisonPolicy::default()
        }
    } else {
        ComparisonPolicy::default()
    };
    replay_capture_with_options(
        instructions,
        capture,
        &ReplayOptions {
            comparison,
            max_waves: tol.max_waves_to_replay,
            ..ReplayOptions::default()
        },
    )
}

pub fn replay_capture_with_options(
    instructions: &[Instruction],
    capture: &ShaderCaptureBundle,
    options: &ReplayOptions,
) -> ReplayReport {
    let mut report = ReplayReport {
        event_name: capture.event_name.clone(),
        mode_notice: "Deterministic CPU simulation with synchronous memory operations. Hardware scheduling and memory ordering are unverified.".into(),
        status: ReplayStatus::ValidationInconclusive,
        waves_executed: 0,
        lanes_executed: 0,
        total_waves: 0,
        truncated_by_cap: false,
        passed: false,
        unsupported_error: None,
        diagnostic: None,
        mismatches: Vec::new(),
        exports_recorded: 0,
    };
    if let Err((status, diagnostic)) = execute(instructions, capture, options, &mut report) {
        report.status = status;
        if status == ReplayStatus::Unsupported {
            report.unsupported_error = Some(diagnostic.clone());
        }
        report.diagnostic = Some(diagnostic);
    }
    report.passed = report.status == ReplayStatus::CompletedValidated;
    report
}

type ReplayError = (ReplayStatus, String);

fn execute(
    instructions: &[Instruction],
    capture: &ShaderCaptureBundle,
    options: &ReplayOptions,
    report: &mut ReplayReport,
) -> Result<(), ReplayError> {
    use ReplayStatus::*;
    let started = Instant::now();
    if instructions.is_empty() {
        return Err((
            ExecutionFailed,
            "capture contains no decoded instructions".into(),
        ));
    }
    let groups = dimensions(capture.dispatch_groups)?;
    let threads = dimensions(capture.threads_per_group)?;
    if threads > 1024 {
        return Err((
            ResourceLimitExceeded,
            "workgroup exceeds 1024 invocations".into(),
        ));
    }
    for (count, width) in capture
        .dispatch_groups
        .into_iter()
        .zip(capture.threads_per_group)
    {
        if u64::from(count) * u64::from(width) > u64::from(u32::MAX) + 1 {
            return Err((
                ResourceLimitExceeded,
                "global invocation ID exceeds u32".into(),
            ));
        }
    }

    let lane_count = capture.wave_width.lane_count() as usize;
    let waves_per_group = threads.div_ceil(lane_count);
    report.total_waves = groups
        .checked_mul(waves_per_group)
        .ok_or((ResourceLimitExceeded, "wave count overflow".into()))?;
    let groups_to_run = groups.min(options.max_waves / waves_per_group);
    report.truncated_by_cap = groups_to_run < groups;

    let mut cfg = InterpConfig {
        wave_width: capture.wave_width,
        lds_bytes: 0,
        max_steps: options.max_steps_per_wave,
        initial_sgprs: capture.initial_sgprs.clone(),
        ..InterpConfig::default()
    };
    let mut vmem = load_buffers(capture, &mut cfg, &options.register_layout)?;
    compare::validate_outputs(capture, options)?;
    let mut interp = Interpreter::new(instructions.to_vec(), &cfg);
    let mut steps = 0usize;
    let mut waves: Vec<_> = (0..waves_per_group)
        .map(|_| MachineState::from_config(&cfg))
        .collect();
    let mut lds = if instructions
        .iter()
        .any(|inst| inst.encoding == crate::isa::Encoding::Ds)
    {
        vec![0; 65536]
    } else {
        Vec::new()
    };
    let mut barriers = vec![None; waves_per_group];

    for group_index in 0..groups_to_run {
        let group = coordinates(group_index, capture.dispatch_groups);
        for (index, wave) in waves.iter_mut().enumerate() {
            reset_wave(
                wave,
                &interp.state,
                capture,
                &options.register_layout,
                group,
                index,
                threads,
            );
        }
        lds.fill(0);
        barriers.fill(None);
        while waves.iter().any(|wave| !wave.halted) {
            for (wave_index, (wave, barrier)) in waves.iter_mut().zip(&mut barriers).enumerate() {
                if wave.halted || barrier.is_some() {
                    continue;
                }
                std::mem::swap(&mut interp.state, wave);
                std::mem::swap(&mut interp.state.lds, &mut lds);
                std::mem::swap(&mut interp.state.vmem, &mut vmem);
                let result = run_quantum(&mut interp, options, started, &mut steps);
                std::mem::swap(&mut interp.state.vmem, &mut vmem);
                std::mem::swap(&mut interp.state.lds, &mut lds);
                std::mem::swap(&mut interp.state, wave);
                *barrier = result?;
                if wave.halted {
                    report.waves_executed += 1;
                    report.lanes_executed += (threads - wave_index * lane_count).min(lane_count);
                    report.exports_recorded += wave.exports.len();
                }
            }

            if waves
                .iter()
                .zip(&barriers)
                .all(|(wave, barrier)| wave.halted || barrier.is_some())
            {
                let mut sites = barriers.iter().flatten();
                if let Some(first) = sites.next()
                    && sites.any(|site| site != first)
                {
                    return Err((
                        ValidationInconclusive,
                        format!(
                            "group {group:?} reached different barrier sites in the same round"
                        ),
                    ));
                }
                barriers.fill(None);
            }
        }
    }
    if report.truncated_by_cap {
        return Err((
            PartiallyExecuted,
            "wave cap stopped replay at a workgroup boundary".into(),
        ));
    }
    compare::compare_outputs(&vmem, capture, options, started, report)?;
    Ok(())
}

fn dimensions(dims: [u32; 3]) -> Result<usize, ReplayError> {
    if dims.contains(&0) {
        return Err((
            ReplayStatus::ExecutionFailed,
            "dispatch dimensions must be nonzero".into(),
        ));
    }
    dims.into_iter()
        .try_fold(1usize, |n, d| n.checked_mul(d as usize))
        .ok_or((
            ReplayStatus::ResourceLimitExceeded,
            "dispatch dimensions overflow".into(),
        ))
}

fn coordinates(mut index: usize, dims: [u32; 3]) -> [u32; 3] {
    dims.map(|size| {
        let coord = (index % size as usize) as u32;
        index /= size as usize;
        coord
    })
}

fn load_buffers(
    capture: &ShaderCaptureBundle,
    cfg: &mut InterpConfig,
    layout: &InvocationRegisters,
) -> Result<VirtualGpuMemory, ReplayError> {
    let mut memory = VirtualGpuMemory::default();
    let mut total_bytes = 0usize;
    let bad_sgpr = || {
        (
            ReplayStatus::ExecutionFailed,
            "invalid or overlapping SGPR binding".into(),
        )
    };
    let mut dynamic_sgprs = [false; 106];
    for reg in layout
        .group_id_sgprs
        .into_iter()
        .chain([layout.wave_id_sgpr])
        .flatten()
    {
        let slot = dynamic_sgprs
            .get_mut(usize::from(reg))
            .ok_or_else(bad_sgpr)?;
        if *slot || cfg.initial_sgprs.contains_key(&reg) {
            return Err(bad_sgpr());
        }
        *slot = true;
    }
    let mut dynamic_vgprs = [false; 256];
    for reg in layout
        .local_id_vgprs
        .into_iter()
        .chain(layout.global_id_vgprs)
        .chain([layout.lane_id_vgpr])
        .flatten()
    {
        if std::mem::replace(&mut dynamic_vgprs[usize::from(reg)], true) {
            return Err((
                ReplayStatus::ExecutionFailed,
                "overlapping invocation VGPR binding".into(),
            ));
        }
    }
    let mut buffer_sgprs = [false; 106];
    for buf in &capture.input_buffers {
        if let Some(reg) = buf.sgpr_pair {
            if reg >= 105
                || dynamic_sgprs[usize::from(reg)]
                || dynamic_sgprs[usize::from(reg + 1)]
                || buffer_sgprs[usize::from(reg)]
                || buffer_sgprs[usize::from(reg + 1)]
            {
                return Err(bad_sgpr());
            }
            buffer_sgprs[usize::from(reg)] = true;
            buffer_sgprs[usize::from(reg + 1)] = true;
            cfg.initial_sgprs.insert(reg, buf.base_va as u32);
            cfg.initial_sgprs
                .insert(reg + 1, (buf.base_va >> 32) as u32);
        }

        let bytes = buf
            .words_u32
            .len()
            .checked_mul(4)
            .and_then(|bytes| {
                total_bytes = total_bytes.checked_add(bytes)?;
                (total_bytes <= 256 * 1024 * 1024).then_some(bytes)
            })
            .ok_or((
                ReplayStatus::ResourceLimitExceeded,
                "capture exceeds the 256 MiB mapped memory limit".into(),
            ))?;
        if bytes == 0 {
            continue;
        }
        let end = buf.base_va.checked_add(bytes as u64).ok_or((
            ReplayStatus::ExecutionFailed,
            format!("buffer '{}' address overflows", buf.name),
        ))?;
        let prior = memory.regions.range(..end).next_back();
        if prior.is_some_and(|(base, region)| base + region.data.len() as u64 > buf.base_va) {
            return Err((
                ReplayStatus::Unsupported,
                format!("buffer '{}' overlaps an existing mapping", buf.name),
            ));
        }
        let data = buf.words_u32.iter().flat_map(|w| w.to_le_bytes()).collect();
        memory.map_region(buf.base_va, data, buf.writable, &buf.name);
    }
    Ok(memory)
}

fn reset_wave(
    state: &mut MachineState,
    initial: &MachineState,
    capture: &ShaderCaptureBundle,
    layout: &InvocationRegisters,
    group: [u32; 3],
    wave: usize,
    threads: usize,
) {
    state.sgpr.copy_from_slice(&initial.sgpr);
    for reg in &mut state.vgpr {
        reg.fill(0);
    }
    state.vcc = 0;
    state.scc = false;
    state.m0 = 0;
    state.pc_idx = 0;
    state.pc_offset = initial.pc_offset;
    state.halted = false;
    state.steps = 0;
    state.exports.clear();
    state.branch_history.clear();
    state.mem_log.clear();
    let lanes = capture.wave_width.lane_count() as usize;
    let start = wave * lanes;
    let active = (threads - start).min(lanes);
    state.exec = u64::MAX >> (64 - active);
    for (reg, id) in layout
        .group_id_sgprs
        .into_iter()
        .zip(group)
        .chain([(layout.wave_id_sgpr, wave as u32)])
    {
        if let Some(reg) = reg {
            state.sgpr[usize::from(reg)] = id;
        }
    }
    for lane in 0..active {
        let local = coordinates(start + lane, capture.threads_per_group);
        for axis in 0..3 {
            if let Some(reg) = layout.local_id_vgprs[axis] {
                state.vgpr[usize::from(reg)][lane] = local[axis];
            }
            if let Some(reg) = layout.global_id_vgprs[axis] {
                state.vgpr[usize::from(reg)][lane] =
                    group[axis] * capture.threads_per_group[axis] + local[axis];
            }
        }
        if let Some(reg) = layout.lane_id_vgpr {
            state.vgpr[usize::from(reg)][lane] = lane as u32;
        }
    }
}

fn run_quantum(
    interp: &mut Interpreter,
    options: &ReplayOptions,
    started: Instant,
    steps: &mut usize,
) -> Result<Option<usize>, ReplayError> {
    for _ in 0..32 {
        if interp.state.halted {
            break;
        }
        if *steps >= options.max_total_steps {
            return Err((
                ReplayStatus::ResourceLimitExceeded,
                "total instruction budget reached".into(),
            ));
        }
        if started.elapsed() >= Duration::from_millis(options.timeout_ms) {
            return Err((ReplayStatus::TimedOut, "replay time budget reached".into()));
        }
        let barrier = interp
            .current_instruction()
            .filter(|inst| inst.name() == Some("s_barrier"))
            .map(|inst| inst.offset);
        interp.step().map_err(|error| {
            let status = match error {
                InterpError::UnsupportedInstruction { .. } => ReplayStatus::Unsupported,
                InterpError::StepLimitExceeded { .. } => ReplayStatus::ResourceLimitExceeded,
                _ => ReplayStatus::ExecutionFailed,
            };
            (status, error.to_string())
        })?;
        *steps += 1;
        // The replay report has no traces. Drop the contents while retaining allocation.
        interp.state.mem_log.clear();
        interp.state.branch_history.clear();
        if barrier.is_some() {
            return Ok(barrier);
        }
    }
    Ok(None)
}
