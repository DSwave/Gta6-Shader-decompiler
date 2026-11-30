//! Phase 2 — Interactive reversible shader debugger on top of [`crate::interp`].
//!
//! NOTE: Drives CPU software simulation ([`crate::interp::Interpreter`]), NOT live GPU hardware.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use crate::interp::{InterpConfig, InterpError, Interpreter, MachineState, StepOutcome};
use crate::ir::MemorySpace;
use crate::isa::Instruction;
use crate::pipeline::DecompiledShader;

pub const SIMULATION_NOTICE: &str =
    "Software RDNA2 Simulation Debugger (NOT hardware GPU execution)";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum WatchOp {
    Eq,
    Ne,
    Lt,
    Gt,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Breakpoint {
    Address {
        offset: usize,
        enabled: bool,
    },
    RegCondition {
        id: usize,
        reg: String,
        lane: u8,
        op: WatchOp,
        value: u32,
        enabled: bool,
    },
    ExecZero {
        enabled: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Watchpoint {
    Register {
        id: usize,
        reg: String,
        lane: Option<u8>,
        enabled: bool,
    },
    MemoryRange {
        id: usize,
        space: MemorySpace,
        start: u64,
        end: u64,
        enabled: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DebugSnapshot {
    pub step: usize,
    pub executed_offset: Option<usize>,
    pub state: MachineState,
}

#[derive(Debug, Clone)]
pub enum StopReason {
    Stepped,
    Paused,
    Halted,
    BreakpointHit(String),
    WatchpointHit(String),
    Error(InterpError),
}

#[derive(Debug, Clone, Default)]
pub struct DebugSyncView {
    pub current_offset: Option<usize>,
    pub disasm_line: Option<usize>,
    pub ir_block: Option<usize>,
    pub hlsl_line: Option<usize>,
}

pub struct ShaderDebugger {
    pub config: InterpConfig,
    pub interp: Interpreter,
    pub breakpoints: Vec<Breakpoint>,
    pub watchpoints: Vec<Watchpoint>,
    pub history: Vec<DebugSnapshot>,
    pub history_cursor: usize,
    pub max_history: usize,
    pub paused: bool,
    pub last_stop: StopReason,
    next_id: usize,
}

impl ShaderDebugger {
    pub fn new(instructions: Vec<Instruction>, config: InterpConfig) -> Self {
        let interp = Interpreter::new(instructions, &config);
        let init = DebugSnapshot {
            step: 0,
            executed_offset: None,
            state: interp.state.clone(),
        };
        Self {
            config,
            interp,
            breakpoints: Vec::new(),
            watchpoints: Vec::new(),
            history: vec![init],
            history_cursor: 0,
            max_history: 2048,
            paused: true,
            last_stop: StopReason::Paused,
            next_id: 1,
        }
    }

    pub fn toggle_address_breakpoint(&mut self, offset: usize) -> bool {
        if let Some(pos) = self
            .breakpoints
            .iter()
            .position(|b| matches!(b, Breakpoint::Address { offset: o, .. } if *o == offset))
        {
            self.breakpoints.remove(pos);
            false
        } else {
            self.breakpoints.push(Breakpoint::Address {
                offset,
                enabled: true,
            });
            true
        }
    }

    pub fn has_breakpoint_at(&self, offset: usize) -> bool {
        self.breakpoints
            .iter()
            .any(|b| matches!(b, Breakpoint::Address { offset: o, enabled: true } if *o == offset))
    }

    pub fn add_reg_breakpoint(
        &mut self,
        reg: impl Into<String>,
        lane: u8,
        op: WatchOp,
        value: u32,
    ) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.breakpoints.push(Breakpoint::RegCondition {
            id,
            reg: reg.into(),
            lane,
            op,
            value,
            enabled: true,
        });
        id
    }

    pub fn add_register_watchpoint(&mut self, reg: impl Into<String>, lane: Option<u8>) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.watchpoints.push(Watchpoint::Register {
            id,
            reg: reg.into(),
            lane,
            enabled: true,
        });
        id
    }

    pub fn add_memory_watchpoint(&mut self, space: MemorySpace, start: u64, end: u64) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        self.watchpoints.push(Watchpoint::MemoryRange {
            id,
            space,
            start,
            end,
            enabled: true,
        });
        id
    }

    pub fn restart(&mut self, new_config: Option<InterpConfig>) {
        if let Some(cfg) = new_config {
            self.config = cfg;
        }
        let insts = self.interp.instructions.clone();
        self.interp = Interpreter::new(insts, &self.config);
        self.history.clear();
        self.history.push(DebugSnapshot {
            step: 0,
            executed_offset: None,
            state: self.interp.state.clone(),
        });
        self.history_cursor = 0;
        self.paused = true;
        self.last_stop = StopReason::Paused;
    }

    pub fn pause(&mut self) {
        self.paused = true;
        self.last_stop = StopReason::Paused;
    }

    pub fn step_forward(&mut self) -> StopReason {
        // If we are rewound in history, replay forward cleanly from recorded snapshots first
        if self.history_cursor + 1 < self.history.len() {
            self.history_cursor += 1;
            self.interp.state = self.history[self.history_cursor].state.clone();
            self.last_stop = if self.interp.state.halted {
                StopReason::Halted
            } else {
                StopReason::Stepped
            };
            return self.last_stop.clone();
        }

        let prev_state = self.interp.state.clone();
        let prev_mem_len = prev_state.mem_log.len();

        let reason = match self.interp.step() {
            Ok(StepOutcome::Halted) => StopReason::Halted,
            Ok(StepOutcome::Stepped {
                executed_offset,
                next_offset,
            }) => {
                if self.history.len() >= self.max_history {
                    self.history.remove(0);
                }
                self.history.push(DebugSnapshot {
                    step: self.interp.state.steps,
                    executed_offset: Some(executed_offset),
                    state: self.interp.state.clone(),
                });
                self.history_cursor = self.history.len() - 1;

                if let Some(w_msg) = self.check_watchpoints(&prev_state, prev_mem_len) {
                    StopReason::WatchpointHit(w_msg)
                } else if let Some(b_msg) = next_offset.and_then(|o| self.check_breakpoints(o)) {
                    StopReason::BreakpointHit(b_msg)
                } else if self.interp.state.halted {
                    StopReason::Halted
                } else {
                    StopReason::Stepped
                }
            }
            Err(e) => StopReason::Error(e),
        };
        self.last_stop = reason.clone();
        reason
    }

    pub fn step_back(&mut self) -> bool {
        if self.history_cursor == 0 {
            return false;
        }
        self.history_cursor -= 1;
        self.interp.state = self.history[self.history_cursor].state.clone();
        self.last_stop = StopReason::Paused;
        true
    }

    pub fn run_until_break(&mut self) -> StopReason {
        self.paused = false;
        let max_batch = self.config.max_steps.max(1);
        for _ in 0..max_batch {
            if self.paused {
                return StopReason::Paused;
            }
            let r = self.step_forward();
            match r {
                StopReason::Stepped => continue,
                other => {
                    self.paused = true;
                    return other;
                }
            }
        }
        self.paused = true;
        StopReason::Paused
    }

    pub fn modified_registers_since_prev(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        if self.history_cursor == 0 || self.history_cursor >= self.history.len() {
            return out;
        }
        let prev = &self.history[self.history_cursor - 1].state;
        let cur = &self.interp.state;
        for i in 0..106 {
            if prev.sgpr.get(i) != cur.sgpr.get(i) {
                out.insert(format!("s{i}"));
            }
        }
        if prev.exec != cur.exec {
            out.insert("exec".into());
        }
        if prev.vcc != cur.vcc {
            out.insert("vcc".into());
        }
        if prev.scc != cur.scc {
            out.insert("scc".into());
        }
        for (vi, lane_vec) in cur.vgpr.iter().enumerate() {
            if prev.vgpr.get(vi) != Some(lane_vec) {
                out.insert(format!("v{vi}"));
            }
        }
        out
    }

    pub fn sync_locations(&self, dec: &DecompiledShader) -> DebugSyncView {
        if self.interp.state.halted {
            return DebugSyncView::default();
        }
        let off = self.interp.state.pc_offset;
        let disasm_line = dec
            .disasm_line_offsets
            .iter()
            .find(|&&(o, _)| o == off)
            .map(|&(_, line)| line);
        let ir_block = dec
            .cfg
            .blocks
            .iter()
            .find(|b| off >= b.start_offset && off <= b.end_offset)
            .map(|b| b.id);
        let hlsl_line = dec
            .hlsl_readable
            .spans
            .iter()
            .find(|s| s.guest_offset == Some(off))
            .map(|s| s.hlsl_line);
        DebugSyncView {
            current_offset: Some(off),
            disasm_line,
            ir_block,
            hlsl_line,
        }
    }

    fn check_breakpoints(&self, next_offset: usize) -> Option<String> {
        for bp in &self.breakpoints {
            match bp {
                Breakpoint::Address {
                    offset,
                    enabled: true,
                } if *offset == next_offset => {
                    return Some(format!("Address breakpoint @ {offset:#06x}"));
                }
                Breakpoint::ExecZero { enabled: true } if self.interp.state.exec == 0 => {
                    return Some(format!("EXEC == 0 @ {next_offset:#06x}"));
                }
                Breakpoint::RegCondition {
                    reg,
                    lane,
                    op,
                    value,
                    enabled: true,
                    ..
                } => {
                    if let Some(cur) = read_named_reg(&self.interp.state, reg, u32::from(*lane)) {
                        let matched = match op {
                            WatchOp::Eq => cur == *value,
                            WatchOp::Ne => cur != *value,
                            WatchOp::Lt => cur < *value,
                            WatchOp::Gt => cur > *value,
                        };
                        if matched {
                            return Some(format!(
                                "Conditional BP: {reg}[{}] ({cur:#x}) @ {next_offset:#06x}",
                                lane
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn check_watchpoints(&self, prev: &MachineState, prev_mem_len: usize) -> Option<String> {
        for wp in &self.watchpoints {
            match wp {
                Watchpoint::Register {
                    reg,
                    lane,
                    enabled: true,
                    ..
                } => {
                    let l = u32::from(lane.unwrap_or(0));
                    let a = read_named_reg(prev, reg, l);
                    let b = read_named_reg(&self.interp.state, reg, l);
                    if a != b {
                        return Some(format!("Reg watch {reg}[{l}]: {a:?} -> {b:?}"));
                    }
                }
                Watchpoint::MemoryRange {
                    space,
                    start,
                    end,
                    enabled: true,
                    ..
                } => {
                    for ev in &self.interp.state.mem_log[prev_mem_len..] {
                        if ev.is_write && ev.space == *space && ev.addr >= *start && ev.addr <= *end
                        {
                            return Some(format!(
                                "Mem watch [{space:?}] write @ {:#x} (step {})",
                                ev.addr, ev.step
                            ));
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }

    pub fn editable_config_summary(&self) -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        m.insert("wave_width".into(), format!("{:?}", self.config.wave_width));
        m.insert("max_steps".into(), self.config.max_steps.to_string());
        m.insert("lds_bytes".into(), self.config.lds_bytes.to_string());
        m
    }
}

pub fn read_named_reg(state: &MachineState, name: &str, lane: u32) -> Option<u32> {
    let lower = name.trim().to_ascii_lowercase();
    if lower == "exec" || lower == "exec_lo" {
        return Some(state.exec as u32);
    }
    if lower == "vcc" || lower == "vcc_lo" {
        return Some(state.vcc as u32);
    }
    if lower == "scc" {
        return Some(u32::from(state.scc));
    }
    if lower == "m0" {
        return Some(state.m0);
    }
    if let Some(rest) = lower.strip_prefix('s')
        && let Ok(idx) = rest.parse::<u8>()
    {
        return Some(state.read_sgpr(idx));
    }
    if let Some(rest) = lower.strip_prefix('v')
        && let Ok(idx) = rest.parse::<u8>()
    {
        return state.read_vgpr(idx, lane).ok();
    }
    None
}
