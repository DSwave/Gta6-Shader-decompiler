//! Phase 7 — Runtime capture import & software replay harness.
//!
//! Imports structured dispatch captures (root/SGPR state, SRV/UAV/CBV buffer images,
//! expected outputs, dispatch dimensions) and replays threads through [`crate::interp`]
//! with configurable floating-point tolerances and explicit unsupported-op reporting.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::interp::{InterpConfig, Interpreter, WaveWidth};
use crate::ir::MemorySpace;
use crate::isa::Instruction;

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
            compare_as_float: true,
            max_waves_to_replay: 64,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayMismatch {
    pub buffer_name: String,
    pub word_index: usize,
    pub expected_u32: u32,
    pub actual_u32: u32,
    pub abs_float_diff: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayReport {
    pub event_name: String,
    pub mode_notice: String,
    pub waves_executed: usize,
    pub lanes_executed: usize,
    pub truncated_by_cap: bool,
    pub passed: bool,
    pub unsupported_error: Option<String>,
    pub mismatches: Vec<ReplayMismatch>,
    pub exports_recorded: usize,
}

pub fn replay_capture(
    instructions: &[Instruction],
    capture: &ShaderCaptureBundle,
    tol: ToleranceConfig,
) -> ReplayReport {
    let mut vmem = crate::interp::VirtualGpuMemory::default();
    let mut sgprs = capture.initial_sgprs.clone();
    for buf in &capture.input_buffers {
        let mut bytes = Vec::with_capacity(buf.words_u32.len() * 4);
        for w in &buf.words_u32 {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        vmem.map_region(buf.base_va, bytes, buf.writable, &buf.name);
        if let Some(s) = buf.sgpr_pair {
            sgprs.insert(s, buf.base_va as u32);
            sgprs.insert(s + 1, (buf.base_va >> 32) as u32);
        }
    }

    let wg_threads = (capture.threads_per_group[0].max(1)
        * capture.threads_per_group[1].max(1)
        * capture.threads_per_group[2].max(1)) as usize;
    let lane_sz = capture.wave_width.lane_count() as usize;
    let total_groups = (capture.dispatch_groups[0].max(1)
        * capture.dispatch_groups[1].max(1)
        * capture.dispatch_groups[2].max(1)) as usize;
    let total_waves = total_groups * wg_threads.div_ceil(lane_sz);
    let capped_waves = total_waves.min(tol.max_waves_to_replay.max(1));

    let mut waves_executed = 0usize;
    let mut lanes_executed = 0usize;
    let mut exports_recorded = 0usize;

    for w_idx in 0..capped_waves {
        let mut initial_vgprs = BTreeMap::new();
        let active_lanes = if w_idx + 1 == capped_waves && !wg_threads.is_multiple_of(lane_sz) {
            wg_threads % lane_sz
        } else {
            lane_sz
        };
        let mut exec_mask = 0u64;
        for l in 0..active_lanes {
            let tid_x = (w_idx * lane_sz + l) as u32;
            initial_vgprs.insert((0, l as u8), tid_x);
            exec_mask |= 1u64 << l;
        }
        let cfg = InterpConfig {
            wave_width: capture.wave_width,
            vgpr_count: 128,
            lds_bytes: 65536,
            max_steps: 20_000,
            initial_exec: Some(exec_mask),
            initial_sgprs: sgprs.clone(),
            initial_vgprs,
            vmem: vmem.clone(),
        };
        let mut interp = Interpreter::new(instructions.to_vec(), &cfg);
        match interp.run() {
            Ok(summary) => {
                waves_executed += 1;
                lanes_executed += active_lanes;
                exports_recorded += summary.exports;
                vmem = interp.state.vmem;
            }
            Err(e) => {
                return ReplayReport {
                    event_name: capture.event_name.clone(),
                    mode_notice: "CPU Software Replay via RDNA2 Interpreter (NOT live GPU)".into(),
                    waves_executed,
                    lanes_executed,
                    truncated_by_cap: total_waves > capped_waves,
                    passed: false,
                    unsupported_error: Some(e.to_string()),
                    mismatches: Vec::new(),
                    exports_recorded,
                };
            }
        }
    }

    let mut mismatches = Vec::new();
    for exp in &capture.expected_outputs {
        for (wi, &exp_word) in exp.words_u32.iter().enumerate() {
            let addr = exp.base_va + (wi as u64) * 4;
            let actual = match vmem.read_u32(MemorySpace::BufferSrvUav, addr) {
                Ok(v) => v,
                Err(_) => {
                    mismatches.push(ReplayMismatch {
                        buffer_name: exp.name.clone(),
                        word_index: wi,
                        expected_u32: exp_word,
                        actual_u32: 0,
                        abs_float_diff: f32::INFINITY,
                    });
                    continue;
                }
            };
            if actual != exp_word {
                if tol.compare_as_float {
                    let ef = f32::from_bits(exp_word);
                    let af = f32::from_bits(actual);
                    let diff = (ef - af).abs();
                    let ok = diff <= tol.abs_tol + tol.rel_tol * ef.abs().max(af.abs());
                    if !ok {
                        mismatches.push(ReplayMismatch {
                            buffer_name: exp.name.clone(),
                            word_index: wi,
                            expected_u32: exp_word,
                            actual_u32: actual,
                            abs_float_diff: diff,
                        });
                    }
                } else {
                    mismatches.push(ReplayMismatch {
                        buffer_name: exp.name.clone(),
                        word_index: wi,
                        expected_u32: exp_word,
                        actual_u32: actual,
                        abs_float_diff: 0.0,
                    });
                }
            }
        }
    }

    ReplayReport {
        event_name: capture.event_name.clone(),
        mode_notice: "CPU Software Replay via RDNA2 Interpreter (NOT live GPU)".into(),
        waves_executed,
        lanes_executed,
        truncated_by_cap: total_waves > capped_waves,
        passed: mismatches.is_empty(),
        unsupported_error: None,
        mismatches,
        exports_recorded,
    }
}
