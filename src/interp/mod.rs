//! Phase 1 — Modular RDNA2 / GFX10 GPU instruction software interpreter.
//!
//! IMPORTANT: This is a deterministic CPU software simulation of RDNA2 machine-code
//! semantics (`SGPR`, per-lane `VGPR`, `EXEC`, `VCC`, `SCC`, `LDS`, virtual GPU memory,
//! and atomic RMW). It is NOT hardware GPU execution. Unsupported instructions and
//! invalid memory accesses fail explicitly with [`InterpError`] rather than fabricating results.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

use crate::ir::MemorySpace;
use crate::isa::Instruction;
use crate::isa::fields::{Fields, NULL, Operand};

mod mem;
#[cfg(test)]
mod tests;
mod valu;

pub use valu::{f16_to_f32, f32_to_f16};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WaveWidth {
    Wave32,
    Wave64,
}

impl WaveWidth {
    pub fn lane_count(self) -> u32 {
        match self {
            WaveWidth::Wave32 => 32,
            WaveWidth::Wave64 => 64,
        }
    }

    pub fn full_mask(self) -> u64 {
        match self {
            WaveWidth::Wave32 => 0x0000_0000_FFFF_FFFF,
            WaveWidth::Wave64 => u64::MAX,
        }
    }
}

#[derive(Debug, Clone, Error, Serialize, Deserialize, PartialEq, Eq)]
pub enum InterpError {
    #[error("unsupported instruction at {offset:#06x}: {mnemonic}")]
    UnsupportedInstruction { offset: usize, mnemonic: String },
    #[error("instruction step limit reached ({max_steps} steps)")]
    StepLimitExceeded { max_steps: usize },
    #[error("invalid {space:?} memory {op} at {addr:#x} (size={bytes}): {reason}")]
    InvalidMemoryAccess {
        space: MemorySpace,
        op: String,
        addr: u64,
        bytes: usize,
        reason: String,
    },
    #[error("invalid branch target {target:#06x} from {from_offset:#06x}")]
    InvalidBranchTarget { from_offset: usize, target: usize },
    #[error("register index out of range: {0}")]
    RegisterOutOfRange(String),
}

fn offset_register(code: u8, offset: u8) -> Result<u8, InterpError> {
    code.checked_add(offset).ok_or_else(|| {
        InterpError::RegisterOutOfRange((u16::from(code) + u16::from(offset)).to_string())
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRegion {
    pub base: u64,
    pub data: Vec<u8>,
    pub writable: bool,
    pub label: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VirtualGpuMemory {
    pub regions: BTreeMap<u64, MemoryRegion>,
}

impl VirtualGpuMemory {
    pub fn map_region(
        &mut self,
        base: u64,
        data: Vec<u8>,
        writable: bool,
        label: impl Into<String>,
    ) {
        self.regions.insert(
            base,
            MemoryRegion {
                base,
                data,
                writable,
                label: label.into(),
            },
        );
    }

    pub fn map_zeroed(&mut self, base: u64, size: usize, writable: bool, label: impl Into<String>) {
        self.map_region(base, vec![0u8; size], writable, label);
    }

    fn find_region(&self, addr: u64, bytes: usize) -> Option<&MemoryRegion> {
        let (&base, reg) = self.regions.range(..=addr).next_back()?;
        let off = addr.checked_sub(base)? as usize;
        if off.checked_add(bytes)? <= reg.data.len() {
            Some(reg)
        } else {
            None
        }
    }

    fn find_region_mut(&mut self, addr: u64, bytes: usize) -> Option<&mut MemoryRegion> {
        let (&base, reg) = self.regions.range_mut(..=addr).next_back()?;
        let off = addr.checked_sub(base)? as usize;
        if off.checked_add(bytes)? <= reg.data.len() {
            Some(reg)
        } else {
            None
        }
    }

    /// `bytes` (1 to 8) little-endian bytes at `addr`.
    pub fn read_bytes(
        &self,
        space: MemorySpace,
        addr: u64,
        bytes: usize,
    ) -> Result<u64, InterpError> {
        let reg =
            self.find_region(addr, bytes)
                .ok_or_else(|| InterpError::InvalidMemoryAccess {
                    space,
                    op: "read".into(),
                    addr,
                    bytes,
                    reason: "unmapped or out-of-bounds virtual address".into(),
                })?;
        let off = (addr - reg.base) as usize;
        Ok(reg.data[off..off + bytes]
            .iter()
            .rev()
            .fold(0u64, |a, &b| a << 8 | u64::from(b)))
    }

    /// Writes the low `bytes` (1 to 8) bytes of `val` at `addr`.
    pub fn write_bytes(
        &mut self,
        space: MemorySpace,
        addr: u64,
        bytes: usize,
        val: u64,
    ) -> Result<(), InterpError> {
        let reg =
            self.find_region_mut(addr, bytes)
                .ok_or_else(|| InterpError::InvalidMemoryAccess {
                    space,
                    op: "write".into(),
                    addr,
                    bytes,
                    reason: "unmapped or out-of-bounds virtual address".into(),
                })?;
        if !reg.writable {
            return Err(InterpError::InvalidMemoryAccess {
                space,
                op: "write".into(),
                addr,
                bytes,
                reason: format!("region '{}' is read-only", reg.label),
            });
        }
        let off = (addr - reg.base) as usize;
        for (i, b) in reg.data[off..off + bytes].iter_mut().enumerate() {
            *b = (val >> (8 * i)) as u8;
        }
        Ok(())
    }

    pub fn read_u32(&self, space: MemorySpace, addr: u64) -> Result<u32, InterpError> {
        let reg = self
            .find_region(addr, 4)
            .ok_or_else(|| InterpError::InvalidMemoryAccess {
                space,
                op: "read".into(),
                addr,
                bytes: 4,
                reason: "unmapped or out-of-bounds virtual address".into(),
            })?;
        let off = (addr - reg.base) as usize;
        Ok(u32::from_le_bytes(
            reg.data[off..off + 4].try_into().unwrap(),
        ))
    }

    pub fn write_u32(
        &mut self,
        space: MemorySpace,
        addr: u64,
        val: u32,
    ) -> Result<(), InterpError> {
        let reg =
            self.find_region_mut(addr, 4)
                .ok_or_else(|| InterpError::InvalidMemoryAccess {
                    space,
                    op: "write".into(),
                    addr,
                    bytes: 4,
                    reason: "unmapped or out-of-bounds virtual address".into(),
                })?;
        if !reg.writable {
            return Err(InterpError::InvalidMemoryAccess {
                space,
                op: "write".into(),
                addr,
                bytes: 4,
                reason: format!("region '{}' is read-only", reg.label),
            });
        }
        let off = (addr - reg.base) as usize;
        reg.data[off..off + 4].copy_from_slice(&val.to_le_bytes());
        Ok(())
    }

    pub fn dump_words(&self, base: u64, count: usize) -> Vec<u32> {
        (0..count)
            .filter_map(|i| {
                self.read_u32(MemorySpace::GlobalVirtualAddress, base + (i as u64) * 4)
                    .ok()
            })
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchRecord {
    pub step: usize,
    pub offset: usize,
    pub mnemonic: String,
    pub taken: bool,
    pub target_offset: usize,
    pub exec_mask: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryAccessEvent {
    pub step: usize,
    pub offset: usize,
    pub space: MemorySpace,
    pub addr: u64,
    pub bytes: usize,
    pub is_write: bool,
    pub active_lanes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportRecord {
    pub step: usize,
    pub target: u8,
    pub lane: u8,
    pub rgba: [f32; 4],
    pub done: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InterpConfig {
    pub wave_width: WaveWidth,
    pub vgpr_count: usize,
    pub lds_bytes: usize,
    pub max_steps: usize,
    pub initial_exec: Option<u64>,
    pub initial_sgprs: BTreeMap<u8, u32>,
    pub initial_vgprs: BTreeMap<(u8, u8), u32>,
    pub vmem: VirtualGpuMemory,
}

impl Default for InterpConfig {
    fn default() -> Self {
        Self {
            wave_width: WaveWidth::Wave32,
            vgpr_count: 256,
            lds_bytes: 65536,
            max_steps: 10_000,
            initial_exec: None,
            initial_sgprs: BTreeMap::new(),
            initial_vgprs: BTreeMap::new(),
            vmem: VirtualGpuMemory::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineState {
    pub wave_width: WaveWidth,
    pub sgpr: Vec<u32>,
    pub vgpr: Vec<Vec<u32>>,
    pub exec: u64,
    pub vcc: u64,
    pub scc: bool,
    pub m0: u32,
    pub pc_idx: usize,
    pub pc_offset: usize,
    pub halted: bool,
    pub lds: Vec<u8>,
    pub vmem: VirtualGpuMemory,
    pub exports: Vec<ExportRecord>,
    pub branch_history: Vec<BranchRecord>,
    pub mem_log: Vec<MemoryAccessEvent>,
    pub steps: usize,
}

impl MachineState {
    pub fn from_config(cfg: &InterpConfig) -> Self {
        let num_vgprs = cfg.vgpr_count.clamp(16, 256);
        let lanes = cfg.wave_width.lane_count() as usize;
        let mut sgpr = vec![0u32; 128];
        for (&r, &val) in &cfg.initial_sgprs {
            if usize::from(r) < sgpr.len() {
                sgpr[usize::from(r)] = val;
            }
        }
        let mut vgpr = vec![vec![0u32; lanes]; num_vgprs];
        for (&(r, lane), &val) in &cfg.initial_vgprs {
            if usize::from(r) < vgpr.len() && usize::from(lane) < lanes {
                vgpr[usize::from(r)][usize::from(lane)] = val;
            }
        }
        let exec = cfg
            .initial_exec
            .unwrap_or_else(|| cfg.wave_width.full_mask())
            & cfg.wave_width.full_mask();
        Self {
            wave_width: cfg.wave_width,
            sgpr,
            vgpr,
            exec,
            vcc: 0,
            scc: false,
            m0: 0,
            pc_idx: 0,
            pc_offset: 0,
            halted: false,
            lds: vec![0u8; cfg.lds_bytes.min(65536)],
            vmem: cfg.vmem.clone(),
            exports: Vec::new(),
            branch_history: Vec::new(),
            mem_log: Vec::new(),
            steps: 0,
        }
    }

    pub fn lane_active(&self, lane: u32) -> bool {
        lane < self.wave_width.lane_count() && ((self.exec >> lane) & 1) != 0
    }

    pub fn read_vgpr(&self, reg: u8, lane: u32) -> Result<u32, InterpError> {
        self.vgpr
            .get(usize::from(reg))
            .and_then(|v| v.get(lane as usize))
            .copied()
            .ok_or_else(|| InterpError::RegisterOutOfRange(format!("v{reg}[lane {lane}]")))
    }

    pub fn write_vgpr(&mut self, reg: u8, lane: u32, val: u32) -> Result<(), InterpError> {
        let cell = self
            .vgpr
            .get_mut(usize::from(reg))
            .and_then(|v| v.get_mut(lane as usize))
            .ok_or_else(|| InterpError::RegisterOutOfRange(format!("v{reg}[lane {lane}]")))?;
        *cell = val;
        Ok(())
    }

    pub fn read_sgpr(&self, code: u8) -> u32 {
        match code {
            0..=105 => self.sgpr.get(usize::from(code)).copied().unwrap_or(0),
            106 => self.vcc as u32,
            107 => (self.vcc >> 32) as u32,
            124 => self.m0,
            126 => self.exec as u32,
            127 => (self.exec >> 32) as u32,
            _ => 0,
        }
    }

    pub fn write_sgpr(&mut self, code: u8, val: u32) {
        let mask = self.wave_width.full_mask();
        match code {
            0..=105 => {
                if let Some(slot) = self.sgpr.get_mut(usize::from(code)) {
                    *slot = val;
                }
            }
            106 => self.vcc = ((self.vcc & !0xFFFF_FFFF) | u64::from(val)) & mask,
            107 if self.wave_width == WaveWidth::Wave64 => {
                self.vcc = (self.vcc & 0xFFFF_FFFF) | (u64::from(val) << 32);
            }
            124 => self.m0 = val,
            126 => self.exec = ((self.exec & !0xFFFF_FFFF) | u64::from(val)) & mask,
            127 if self.wave_width == WaveWidth::Wave64 => {
                self.exec = (self.exec & 0xFFFF_FFFF) | (u64::from(val) << 32);
            }
            _ => {}
        }
    }

    pub fn read_sgpr_u64(&self, code: u8) -> u64 {
        let lo = u64::from(self.read_sgpr(code));
        let hi = u64::from(self.read_sgpr(code.saturating_add(1)));
        lo | (hi << 32)
    }

    pub fn write_sgpr_u64(&mut self, code: u8, val: u64) {
        let val = match code {
            106 | 126 => val & self.wave_width.full_mask(),
            _ => val,
        };
        self.write_sgpr(code, val as u32);
        if !(code == 106 || code == 126) || self.wave_width == WaveWidth::Wave64 {
            self.write_sgpr(code.saturating_add(1), (val >> 32) as u32);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    Stepped {
        executed_offset: usize,
        next_offset: Option<usize>,
    },
    Halted,
}

#[derive(Debug, Clone)]
pub struct RunSummary {
    pub steps: usize,
    pub halted: bool,
    pub final_exec: u64,
    pub final_vcc: u64,
    pub final_scc: bool,
    pub exports: usize,
    pub memory_accesses: usize,
}

pub struct Interpreter {
    pub instructions: Vec<Instruction>,
    pub off_to_idx: HashMap<usize, usize>,
    pub state: MachineState,
    pub max_steps: usize,
}

impl Interpreter {
    pub fn new(instructions: Vec<Instruction>, cfg: &InterpConfig) -> Self {
        let mut off_to_idx = HashMap::with_capacity(instructions.len());
        for (i, inst) in instructions.iter().enumerate() {
            off_to_idx.insert(inst.offset, i);
        }
        let mut state = MachineState::from_config(cfg);
        state.pc_offset = instructions.first().map_or(0, |i| i.offset);
        if instructions.is_empty() {
            state.halted = true;
        }
        Self {
            instructions,
            off_to_idx,
            state,
            max_steps: cfg.max_steps,
        }
    }

    pub fn current_instruction(&self) -> Option<&Instruction> {
        if self.state.halted {
            return None;
        }
        self.instructions.get(self.state.pc_idx)
    }

    pub fn run(&mut self) -> Result<RunSummary, InterpError> {
        while !self.state.halted {
            self.step()?;
        }
        Ok(RunSummary {
            steps: self.state.steps,
            halted: self.state.halted,
            final_exec: self.state.exec,
            final_vcc: self.state.vcc,
            final_scc: self.state.scc,
            exports: self.state.exports.len(),
            memory_accesses: self.state.mem_log.len(),
        })
    }

    pub fn step(&mut self) -> Result<StepOutcome, InterpError> {
        if self.state.halted {
            return Ok(StepOutcome::Halted);
        }
        if self.state.steps >= self.max_steps {
            return Err(InterpError::StepLimitExceeded {
                max_steps: self.max_steps,
            });
        }
        let inst =
            self.instructions
                .get(self.state.pc_idx)
                .ok_or(InterpError::InvalidBranchTarget {
                    from_offset: self.state.pc_offset,
                    target: self.state.pc_offset,
                })?;

        let executed_offset = inst.offset;
        let words_len = inst.words.len();
        let next_linear_offset = executed_offset + words_len * 4;
        let name = inst
            .name()
            .ok_or_else(|| InterpError::UnsupportedInstruction {
                offset: inst.offset,
                mnemonic: format!("<unknown:{:?}:{:#x}>", inst.encoding, inst.opcode),
            })?;

        self.state.steps += 1;
        let fields = inst.fields(self.state.wave_width == WaveWidth::Wave64);
        let packed = inst.encoding == crate::isa::Encoding::Vop3p;
        let mut jump_target: Option<usize> = None;

        match &fields {
            Fields::Sopp { imm } => match name {
                "s_endpgm" | "s_endpgm_ordered_ps_done" => {
                    self.state.halted = true;
                }
                // Scheduling, cache and trace hints: nothing this model sees.
                "s_nop" | "s_waitcnt" | "s_waitcnt_vscnt" | "s_waitcnt_vmcnt"
                | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" | "s_waitcnt_depctr" | "s_barrier"
                | "s_clause" | "s_setprio" | "s_sleep" | "s_icache_inv" | "s_inst_prefetch"
                | "s_ttracedata" | "s_ttracedata_imm" | "s_code_end" | "s_wait_idle" => {}
                // The model rounds to nearest even and keeps denormals: a mode
                // change is a no-op only when it selects exactly that.
                "s_round_mode" if *imm == 0 => {}
                "s_denorm_mode" if *imm & 0xF == 0xF => {}
                "s_branch" => {
                    let target = disp_target(executed_offset, words_len, *imm);
                    self.state.branch_history.push(BranchRecord {
                        step: self.state.steps,
                        offset: executed_offset,
                        mnemonic: name.to_owned(),
                        taken: true,
                        target_offset: target,
                        exec_mask: self.state.exec,
                    });
                    jump_target = Some(target);
                }
                "s_cbranch_scc0" | "s_cbranch_scc1" | "s_cbranch_vccz" | "s_cbranch_vccnz"
                | "s_cbranch_execz" | "s_cbranch_execnz" => {
                    let cond = match name {
                        "s_cbranch_scc0" => !self.state.scc,
                        "s_cbranch_scc1" => self.state.scc,
                        "s_cbranch_vccz" => self.state.vcc == 0,
                        "s_cbranch_vccnz" => self.state.vcc != 0,
                        "s_cbranch_execz" => self.state.exec == 0,
                        "s_cbranch_execnz" => self.state.exec != 0,
                        _ => false,
                    };
                    let target = disp_target(executed_offset, words_len, *imm);
                    self.state.branch_history.push(BranchRecord {
                        step: self.state.steps,
                        offset: executed_offset,
                        mnemonic: name.to_owned(),
                        taken: cond,
                        target_offset: if cond { target } else { next_linear_offset },
                        exec_mask: self.state.exec,
                    });
                    if cond {
                        jump_target = Some(target);
                    }
                }
                _ => {
                    return Err(InterpError::UnsupportedInstruction {
                        offset: executed_offset,
                        mnemonic: name.to_owned(),
                    });
                }
            },
            Fields::Sop { dst, src, imm } => {
                jump_target = self.exec_sop(name, executed_offset, words_len, *dst, src, *imm)?;
            }
            Fields::Valu(v) => {
                self.exec_valu(name, executed_offset, v, packed)?;
            }
            Fields::Smem {
                data,
                base,
                offset,
                soffset,
                ..
            } => {
                self.exec_smem(name, executed_offset, *data, *base, *offset, *soffset)?;
            }
            Fields::Ds {
                dst,
                addr,
                data,
                offset0,
                offset1,
                gds,
            } => {
                if *gds {
                    return Err(InterpError::UnsupportedInstruction {
                        offset: executed_offset,
                        mnemonic: format!("{name} with GDS addressing"),
                    });
                }
                self.exec_ds(name, executed_offset, *dst, *addr, data, *offset0, *offset1)?;
            }
            Fields::Flat {
                dst,
                addr,
                data,
                saddr,
                offset,
                lds,
                ..
            } => {
                if *lds {
                    return Err(InterpError::UnsupportedInstruction {
                        offset: executed_offset,
                        mnemonic: format!("{name} with LDS return"),
                    });
                }
                self.exec_flat(name, executed_offset, *dst, *addr, *data, *saddr, *offset)?;
            }
            Fields::Buffer {
                data,
                addr,
                rsrc,
                soffset,
                offset,
                offen,
                idxen,
                format,
                lds,
                tfe,
                cache,
            } => {
                if *tfe || *lds || format.is_some() {
                    return Err(InterpError::UnsupportedInstruction {
                        offset: executed_offset,
                        mnemonic: format!("{name} with tfe, LDS return, or a typed format"),
                    });
                }
                self.exec_buffer(
                    name,
                    executed_offset,
                    *data,
                    *addr,
                    *rsrc,
                    *soffset,
                    *offset,
                    *offen,
                    *idxen,
                    cache.glc,
                )?;
            }
            Fields::Exp {
                target,
                src,
                done,
                compr,
                ..
            } => {
                let lanes = self.state.wave_width.lane_count();
                for lane in 0..lanes {
                    if !self.state.lane_active(lane) {
                        continue;
                    }
                    let mut rgba = [0.0f32; 4];
                    for (ci, slot) in src.iter().enumerate() {
                        if let Some(op) = slot {
                            let x = self.eval_operand_lane(op, lane)?;
                            // Compressed exports carry two f16 channels per VGPR.
                            rgba[ci] = if *compr {
                                valu::f16_to_f32((x >> (16 * (ci & 1))) as u16)
                            } else {
                                f32::from_bits(x)
                            };
                        }
                    }
                    self.state.exports.push(ExportRecord {
                        step: self.state.steps,
                        target: *target,
                        lane: lane as u8,
                        rgba,
                        done: *done,
                    });
                }
            }
            _ => {
                return Err(InterpError::UnsupportedInstruction {
                    offset: executed_offset,
                    mnemonic: name.to_owned(),
                });
            }
        }

        if self.state.halted {
            return Ok(StepOutcome::Stepped {
                executed_offset,
                next_offset: None,
            });
        }

        let target_offset = jump_target.unwrap_or(next_linear_offset);
        let next_idx =
            *self
                .off_to_idx
                .get(&target_offset)
                .ok_or(InterpError::InvalidBranchTarget {
                    from_offset: executed_offset,
                    target: target_offset,
                })?;
        self.state.pc_idx = next_idx;
        self.state.pc_offset = target_offset;

        Ok(StepOutcome::Stepped {
            executed_offset,
            next_offset: Some(target_offset),
        })
    }

    /// An inline constant, or an error for the codes this model has no value
    /// for (apertures, `lds_direct`, reserved codes).
    fn inline_const(&self, c: u8) -> Result<u32, InterpError> {
        inline_const_u32(c, self.state.scc, self.state.vcc, self.state.exec).ok_or_else(|| {
            InterpError::UnsupportedInstruction {
                offset: self.state.pc_offset,
                mnemonic: format!("source operand code {c}"),
            }
        })
    }

    fn eval_scalar_operand_u32(&self, op: &Operand) -> Result<u32, InterpError> {
        Ok(match *op {
            Operand::Scalar { code, .. } => self.state.read_sgpr(code),
            Operand::Const(c) => self.inline_const(c)?,
            Operand::Literal(l) => l,
            _ => {
                return Err(InterpError::UnsupportedInstruction {
                    offset: self.state.pc_offset,
                    mnemonic: format!("scalar read of {op:?}"),
                });
            }
        })
    }

    /// A 64-bit scalar source: inline integers sign-extend, inline floats are
    /// f64 bits, a literal is zero-extended.
    fn eval_scalar_operand_u64(&self, op: &Operand) -> Result<u64, InterpError> {
        Ok(match *op {
            Operand::Scalar { code, .. } => self.state.read_sgpr_u64(code),
            Operand::Const(c @ 240..=248) => valu::inline_f64(c),
            Operand::Const(c) => self.inline_const(c)? as i32 as i64 as u64,
            Operand::Literal(l) => u64::from(l),
            _ => {
                return Err(InterpError::UnsupportedInstruction {
                    offset: self.state.pc_offset,
                    mnemonic: format!("scalar read of {op:?}"),
                });
            }
        })
    }

    fn eval_operand_lane(&self, op: &Operand, lane: u32) -> Result<u32, InterpError> {
        Ok(match *op {
            Operand::Vector { reg, .. } => self.state.read_vgpr(reg, lane)?,
            Operand::Scalar { code, .. } => self.state.read_sgpr(code),
            Operand::Const(c) => self.inline_const(c)?,
            Operand::Literal(l) => l,
            Operand::Attr { .. } => {
                return Err(InterpError::UnsupportedInstruction {
                    offset: self.state.pc_offset,
                    mnemonic: "attribute source".into(),
                });
            }
        })
    }

    fn write_scalar_dst(&mut self, dst: Option<Operand>, val: u32) {
        if let Some(Operand::Scalar { code, .. }) = dst
            && code != NULL
        {
            self.state.write_sgpr(code, val);
        }
    }

    fn write_scalar_dst_u64(&mut self, dst: Option<Operand>, val: u64) {
        if let Some(Operand::Scalar { code, .. }) = dst
            && code != NULL
        {
            self.state.write_sgpr_u64(code, val);
        }
    }

    fn exec_sop(
        &mut self,
        name: &str,
        offset: usize,
        words_len: usize,
        dst: Option<Operand>,
        src: &[Operand],
        imm: Option<u16>,
    ) -> Result<Option<usize>, InterpError> {
        // Sources are read in the width the opcode gives them (64-bit ones
        // take f64 inline constants), so a 64-bit read never runs past s105.
        let read = |i: usize, w: bool| -> Result<(u32, u64), InterpError> {
            match src.get(i) {
                None => Ok((0, 0)),
                Some(o) if w => {
                    let x = self.eval_scalar_operand_u64(o)?;
                    Ok((x as u32, x))
                }
                Some(o) => {
                    let x = self.eval_scalar_operand_u32(o)?;
                    Ok((x, u64::from(x)))
                }
            }
        };
        let (s0, s0_64) = read(0, sop_src_is_64(name, 0))?;
        let (s1, s1_64) = read(1, sop_src_is_64(name, 1))?;
        let simm16 = imm.unwrap_or(0) as i16 as i32;

        match name {
            "s_mov_b32" => self.write_scalar_dst(dst, s0),
            "s_mov_b64" => self.write_scalar_dst_u64(dst, s0_64),
            "s_cmov_b32" => {
                if self.state.scc {
                    self.write_scalar_dst(dst, s0);
                }
            }
            "s_cmov_b64" => {
                if self.state.scc {
                    self.write_scalar_dst_u64(dst, s0_64);
                }
            }
            "s_not_b32" => {
                let r = !s0;
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_not_b64" => {
                let r = !s0_64;
                self.write_scalar_dst_u64(dst, r);
                self.state.scc = r != 0;
            }
            "s_abs_i32" => {
                let r = (s0 as i32).wrapping_abs() as u32;
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_brev_b32" => self.write_scalar_dst(dst, s0.reverse_bits()),
            "s_ff1_i32_b32" => {
                let r = if s0 == 0 {
                    u32::MAX
                } else {
                    s0.trailing_zeros()
                };
                self.write_scalar_dst(dst, r);
            }
            n if n.contains("_saveexec_b") || n.contains("_wrexec_b") => {
                // D = EXEC (saveexec) or the new EXEC (wrexec); EXEC = op(S0, EXEC).
                // The _b32 forms work on exec_lo.
                let b32 = n.ends_with("_b32");
                let low = if b32 { 0xFFFF_FFFF } else { u64::MAX };
                let (s, e) = (s0_64 & low, self.state.exec & low);
                let op = n.split('_').nth(1).unwrap_or_default();
                let r = match op {
                    "and" => s & e,
                    "or" => s | e,
                    "xor" => s ^ e,
                    "andn2" => s & !e,
                    "orn2" => s | !e,
                    "nand" => !(s & e),
                    "nor" => !(s | e),
                    "xnor" => !(s ^ e),
                    "andn1" => !s & e,
                    "orn1" => !s | e,
                    _ => {
                        return Err(InterpError::UnsupportedInstruction {
                            offset,
                            mnemonic: name.to_owned(),
                        });
                    }
                } & low;
                let saved = if n.contains("_wrexec_") { r } else { e };
                self.state.exec = (self.state.exec & !low | r) & self.state.wave_width.full_mask();
                if b32 {
                    self.write_scalar_dst(dst, saved as u32);
                } else {
                    self.write_scalar_dst_u64(dst, saved);
                }
                self.state.scc = self.state.exec & low != 0;
            }
            "s_getpc_b64" => {
                let next_pc = (offset + words_len * 4) as u64;
                self.write_scalar_dst_u64(dst, next_pc);
            }
            "s_setpc_b64" => return Ok(Some(s0_64 as usize)),
            "s_swappc_b64" => {
                self.write_scalar_dst_u64(dst, (offset + words_len * 4) as u64);
                return Ok(Some(s0_64 as usize));
            }
            "s_call_b64" => {
                self.write_scalar_dst_u64(dst, (offset + words_len * 4) as u64);
                return Ok(Some(disp_target(
                    offset,
                    words_len,
                    imm.unwrap_or_default(),
                )));
            }
            // SOP2
            "s_add_u32" => {
                let (r, c) = s0.overflowing_add(s1);
                self.write_scalar_dst(dst, r);
                self.state.scc = c;
            }
            "s_sub_u32" => {
                let (r, c) = s0.overflowing_sub(s1);
                self.write_scalar_dst(dst, r);
                self.state.scc = c;
            }
            "s_add_i32" => {
                let (r, ov) = (s0 as i32).overflowing_add(s1 as i32);
                self.write_scalar_dst(dst, r as u32);
                self.state.scc = ov;
            }
            "s_sub_i32" => {
                let (r, ov) = (s0 as i32).overflowing_sub(s1 as i32);
                self.write_scalar_dst(dst, r as u32);
                self.state.scc = ov;
            }
            "s_addc_u32" => {
                let carry = u32::from(self.state.scc);
                let sum = u64::from(s0) + u64::from(s1) + u64::from(carry);
                self.write_scalar_dst(dst, sum as u32);
                self.state.scc = (sum >> 32) != 0;
            }
            "s_subb_u32" => {
                let borrow = u64::from(self.state.scc);
                let diff = (s0 as u64).wrapping_sub(s1 as u64).wrapping_sub(borrow);
                self.write_scalar_dst(dst, diff as u32);
                self.state.scc = u64::from(s0) < (u64::from(s1) + borrow);
            }
            "s_mul_i32" => self.write_scalar_dst(dst, (s0 as i32).wrapping_mul(s1 as i32) as u32),
            "s_min_i32" => {
                let r = (s0 as i32).min(s1 as i32);
                self.write_scalar_dst(dst, r as u32);
                self.state.scc = (s0 as i32) < (s1 as i32);
            }
            "s_min_u32" => {
                let r = s0.min(s1);
                self.write_scalar_dst(dst, r);
                self.state.scc = s0 < s1;
            }
            "s_max_i32" => {
                let r = (s0 as i32).max(s1 as i32);
                self.write_scalar_dst(dst, r as u32);
                self.state.scc = (s0 as i32) > (s1 as i32);
            }
            "s_max_u32" => {
                let r = s0.max(s1);
                self.write_scalar_dst(dst, r);
                self.state.scc = s0 > s1;
            }
            "s_cselect_b32" => self.write_scalar_dst(dst, if self.state.scc { s0 } else { s1 }),
            "s_cselect_b64" => {
                self.write_scalar_dst_u64(dst, if self.state.scc { s0_64 } else { s1_64 })
            }
            "s_and_b32" => {
                let r = s0 & s1;
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_and_b64" => {
                let r = s0_64 & s1_64;
                self.write_scalar_dst_u64(dst, r);
                self.state.scc = r != 0;
            }
            "s_or_b32" => {
                let r = s0 | s1;
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_or_b64" => {
                let r = s0_64 | s1_64;
                self.write_scalar_dst_u64(dst, r);
                self.state.scc = r != 0;
            }
            "s_xor_b32" => {
                let r = s0 ^ s1;
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_xor_b64" => {
                let r = s0_64 ^ s1_64;
                self.write_scalar_dst_u64(dst, r);
                self.state.scc = r != 0;
            }
            "s_andn2_b32" => {
                let r = s0 & !s1;
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_andn2_b64" => {
                let r = s0_64 & !s1_64;
                self.write_scalar_dst_u64(dst, r);
                self.state.scc = r != 0;
            }
            "s_lshl_b32" => {
                let r = s0.wrapping_shl(s1 & 31);
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_lshl_b64" => {
                let r = s0_64.wrapping_shl((s1_64 & 63) as u32);
                self.write_scalar_dst_u64(dst, r);
                self.state.scc = r != 0;
            }
            "s_lshr_b32" => {
                let r = s0.wrapping_shr(s1 & 31);
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_lshr_b64" => {
                let r = s0_64.wrapping_shr((s1_64 & 63) as u32);
                self.write_scalar_dst_u64(dst, r);
                self.state.scc = r != 0;
            }
            "s_ashr_i32" => {
                let r = ((s0 as i32).wrapping_shr(s1 & 31)) as u32;
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_bfe_u32" => {
                let shift = s1 & 31;
                let width = (s1 >> 16) & 0x7f;
                let mask = if width >= 32 {
                    u32::MAX
                } else {
                    (1u32 << width) - 1
                };
                let r = (s0.wrapping_shr(shift)) & mask;
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }
            "s_bfm_b32" => {
                let width = s0 & 31;
                let offset = s1 & 31;
                let mask = ((1u64 << width) - 1) << offset;
                self.write_scalar_dst(dst, mask as u32);
            }
            // SOPK
            "s_movk_i32" => self.write_scalar_dst(dst, simm16 as u32),
            "s_cmovk_i32" => {
                if self.state.scc {
                    self.write_scalar_dst(dst, simm16 as u32);
                }
            }
            "s_addk_i32" => {
                let d_val = dst
                    .map(|d| self.eval_scalar_operand_u32(&d))
                    .transpose()?
                    .unwrap_or(0);
                let (r, ov) = (d_val as i32).overflowing_add(simm16);
                self.write_scalar_dst(dst, r as u32);
                self.state.scc = ov;
            }
            "s_mulk_i32" => {
                let d_val = dst
                    .map(|d| self.eval_scalar_operand_u32(&d))
                    .transpose()?
                    .unwrap_or(0);
                self.write_scalar_dst(dst, (d_val as i32).wrapping_mul(simm16) as u32);
            }
            "s_cmpk_eq_i32" | "s_cmpk_lg_i32" | "s_cmpk_gt_i32" | "s_cmpk_ge_i32"
            | "s_cmpk_lt_i32" | "s_cmpk_le_i32" | "s_cmpk_eq_u32" | "s_cmpk_lg_u32"
            | "s_cmpk_gt_u32" | "s_cmpk_ge_u32" | "s_cmpk_lt_u32" | "s_cmpk_le_u32" => {
                let lhs = dst
                    .map(|d| self.eval_scalar_operand_u32(&d))
                    .transpose()?
                    .unwrap_or(0);
                let rhs = if name.ends_with("_u32") {
                    u32::from(imm.unwrap_or(0))
                } else {
                    simm16 as u32
                };
                self.state.scc = eval_cmp_op(name, lhs, rhs);
            }
            // SOPC
            "s_cmp_eq_i32" | "s_cmp_lg_i32" | "s_cmp_gt_i32" | "s_cmp_ge_i32" | "s_cmp_lt_i32"
            | "s_cmp_le_i32" | "s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_gt_u32"
            | "s_cmp_ge_u32" | "s_cmp_lt_u32" | "s_cmp_le_u32" => {
                self.state.scc = eval_cmp_op(name, s0, s1);
            }
            "s_bitcmp0_b32" => self.state.scc = (s0 & (1u32 << (s1 & 31))) == 0,
            "s_bitcmp1_b32" => self.state.scc = (s0 & (1u32 << (s1 & 31))) != 0,
            _ => return self.exec_sop_more(name, offset, dst, src, imm, (s0, s0_64), (s1, s1_64)),
        }
        Ok(None)
    }

    /// The SALU opcodes beyond the common ones: bit counts and scans, bit
    /// fields, 64-bit logic, packing, `s_movrel*`, and the SOPK no-ops.
    #[allow(clippy::too_many_arguments)]
    fn exec_sop_more(
        &mut self,
        name: &str,
        offset: usize,
        dst: Option<Operand>,
        src: &[Operand],
        imm: Option<u16>,
        (s0, s0_64): (u32, u64),
        (s1, s1_64): (u32, u64),
    ) -> Result<Option<usize>, InterpError> {
        let _ = imm;
        let unsupported = || InterpError::UnsupportedInstruction {
            offset,
            mnemonic: name.to_owned(),
        };
        // Writes a 32/64-bit result and sets SCC = result != 0.
        macro_rules! set32 {
            ($r:expr) => {{
                let r: u32 = $r;
                self.write_scalar_dst(dst, r);
                self.state.scc = r != 0;
            }};
        }
        macro_rules! set64 {
            ($r:expr) => {{
                let r: u64 = $r;
                self.write_scalar_dst_u64(dst, r);
                self.state.scc = r != 0;
            }};
        }
        let bfe = |x: u64, bits: u32, signed: bool| -> u64 {
            let (off, width) = (s1 & (bits - 1), (s1 >> 16 & 0x7F).min(bits));
            if width == 0 {
                return 0;
            }
            let field = x >> off & (u64::MAX >> (64 - width));
            if signed && field >> (width - 1) & 1 != 0 {
                field | u64::MAX << width
            } else {
                field
            }
        };
        let first = |x: u64, bits: u32| -> u32 {
            if x == 0 {
                u32::MAX
            } else {
                x.trailing_zeros().min(bits)
            }
        };
        // Leading zeros of a `bits`-wide value; -1 when it is 0.
        let flbit = |x: u64, bits: u32| -> u32 {
            if x == 0 {
                u32::MAX
            } else {
                x.leading_zeros() - (64 - bits)
            }
        };
        // Leading bits equal to the sign; -1 when all bits are.
        let flbit_signed = |x: u64, bits: u32| -> u32 {
            let sign = x >> (bits - 1) & 1 != 0;
            let x = if sign {
                !x & (u64::MAX >> (64 - bits))
            } else {
                x
            };
            flbit(x, bits)
        };
        let wqm = |x: u64| {
            (0..16).fold(0u64, |a, i| {
                if x >> (4 * i) & 0xF != 0 {
                    a | 0xF << (4 * i)
                } else {
                    a
                }
            })
        };
        let quadmask = |x: u64| {
            (0..16).fold(0u64, |a, i| {
                if x >> (4 * i) & 0xF != 0 {
                    a | 1 << i
                } else {
                    a
                }
            })
        };
        let dst_val = |s: &Self| dst.map(|d| s.eval_scalar_operand_u64(&d)).transpose();
        match name {
            // SOPK no-ops for this model.
            "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt"
            | "s_version" => {}
            "s_mov_fed_b32" => self.write_scalar_dst(dst, s0),
            "s_brev_b64" => self.write_scalar_dst_u64(dst, s0_64.reverse_bits()),
            "s_bcnt0_i32_b32" => set32!(s0.count_zeros()),
            "s_bcnt0_i32_b64" => set32!(s0_64.count_zeros()),
            "s_bcnt1_i32_b32" => set32!(s0.count_ones()),
            "s_bcnt1_i32_b64" => set32!(s0_64.count_ones()),
            "s_ff0_i32_b32" => self.write_scalar_dst(dst, first(u64::from(!s0), 32)),
            "s_ff0_i32_b64" => self.write_scalar_dst(dst, first(!s0_64, 64)),
            "s_ff1_i32_b64" => self.write_scalar_dst(dst, first(s0_64, 64)),
            "s_flbit_i32_b32" => self.write_scalar_dst(dst, flbit(u64::from(s0), 32)),
            "s_flbit_i32_b64" => self.write_scalar_dst(dst, flbit(s0_64, 64)),
            "s_flbit_i32" => self.write_scalar_dst(dst, flbit_signed(u64::from(s0), 32)),
            "s_flbit_i32_i64" => self.write_scalar_dst(dst, flbit_signed(s0_64, 64)),
            "s_sext_i32_i8" => self.write_scalar_dst(dst, s0 as i8 as i32 as u32),
            "s_sext_i32_i16" => self.write_scalar_dst(dst, s0 as i16 as i32 as u32),
            "s_bitset0_b32" | "s_bitset1_b32" => {
                let d = dst_val(self)?.unwrap_or(0) as u32;
                let b = 1u32 << (s0 & 31);
                self.write_scalar_dst(
                    dst,
                    if name == "s_bitset1_b32" {
                        d | b
                    } else {
                        d & !b
                    },
                );
            }
            "s_bitset0_b64" | "s_bitset1_b64" => {
                let d = dst_val(self)?.unwrap_or(0);
                let b = 1u64 << (s0 & 63);
                self.write_scalar_dst_u64(
                    dst,
                    if name == "s_bitset1_b64" {
                        d | b
                    } else {
                        d & !b
                    },
                );
            }
            "s_wqm_b32" => set32!(wqm(u64::from(s0)) as u32),
            "s_wqm_b64" => set64!(wqm(s0_64)),
            "s_quadmask_b32" => set32!(quadmask(u64::from(s0)) as u32),
            "s_quadmask_b64" => set64!(quadmask(s0_64)),
            "s_bitreplicate_b64_b32" => self.write_scalar_dst_u64(
                dst,
                (0..32).fold(0u64, |a, i| {
                    if s0 >> i & 1 != 0 {
                        a | 3 << (2 * i)
                    } else {
                        a
                    }
                }),
            ),
            "s_movrels_b32" | "s_movrels_b64" | "s_movreld_b32" | "s_movreld_b64" => {
                let wide = name.ends_with("_b64");
                let moved = |code: u8| -> Result<u8, InterpError> {
                    let c = u32::from(code) + self.state.m0;
                    if c + u32::from(wide) > 105 {
                        return Err(InterpError::RegisterOutOfRange(format!("s{c}")));
                    }
                    Ok(c as u8)
                };
                let (from, to) = match (src.first(), dst) {
                    (
                        Some(Operand::Scalar { code: s, .. }),
                        Some(Operand::Scalar { code: d, .. }),
                    ) => (*s, d),
                    _ if name.starts_with("s_movreld") => {
                        let Some(Operand::Scalar { code: d, .. }) = dst else {
                            return Err(unsupported());
                        };
                        let to = moved(d)?;
                        if wide {
                            self.state.write_sgpr_u64(to, s0_64);
                        } else {
                            self.state.write_sgpr(to, s0);
                        }
                        return Ok(None);
                    }
                    _ => return Err(unsupported()),
                };
                let (from, to) = if name.starts_with("s_movrels") {
                    (moved(from)?, to)
                } else {
                    (from, moved(to)?)
                };
                if wide {
                    let x = self.state.read_sgpr_u64(from);
                    self.state.write_sgpr_u64(to, x);
                } else {
                    let x = self.state.read_sgpr(from);
                    self.state.write_sgpr(to, x);
                }
            }
            // SOP2.
            "s_orn2_b32" => set32!(s0 | !s1),
            "s_orn2_b64" => set64!(s0_64 | !s1_64),
            "s_nand_b32" => set32!(!(s0 & s1)),
            "s_nand_b64" => set64!(!(s0_64 & s1_64)),
            "s_nor_b32" => set32!(!(s0 | s1)),
            "s_nor_b64" => set64!(!(s0_64 | s1_64)),
            "s_xnor_b32" => set32!(!(s0 ^ s1)),
            "s_xnor_b64" => set64!(!(s0_64 ^ s1_64)),
            "s_ashr_i64" => set64!(((s0_64 as i64) >> (s1 & 63)) as u64),
            "s_bfe_i32" => set32!(bfe(u64::from(s0), 32, true) as u32),
            "s_bfe_u64" => set64!(bfe(s0_64, 64, false)),
            "s_bfe_i64" => set64!(bfe(s0_64, 64, true)),
            "s_bfm_b64" => {
                let width = s0 & 63;
                self.write_scalar_dst_u64(dst, ((1u64 << width) - 1) << (s1 & 63));
            }
            "s_absdiff_i32" => set32!((s0 as i32).wrapping_sub(s1 as i32).unsigned_abs()),
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let n = u32::from(name.as_bytes()[6] - b'0');
                let r = (u64::from(s0) << n) + u64::from(s1);
                self.write_scalar_dst(dst, r as u32);
                self.state.scc = r >> 32 != 0;
            }
            "s_mul_hi_u32" => {
                self.write_scalar_dst(dst, ((u64::from(s0) * u64::from(s1)) >> 32) as u32)
            }
            "s_mul_hi_i32" => self.write_scalar_dst(
                dst,
                ((i64::from(s0 as i32) * i64::from(s1 as i32)) >> 32) as u32,
            ),
            "s_pack_ll_b32_b16" => self.write_scalar_dst(dst, s0 & 0xFFFF | s1 << 16),
            "s_pack_lh_b32_b16" => self.write_scalar_dst(dst, s0 & 0xFFFF | s1 & 0xFFFF_0000),
            "s_pack_hh_b32_b16" => self.write_scalar_dst(dst, s0 >> 16 | s1 & 0xFFFF_0000),
            // SOPC.
            "s_cmp_eq_u64" => self.state.scc = s0_64 == s1_64,
            "s_cmp_lg_u64" => self.state.scc = s0_64 != s1_64,
            "s_bitcmp0_b64" => self.state.scc = s0_64 >> (s1 & 63) & 1 == 0,
            "s_bitcmp1_b64" => self.state.scc = s0_64 >> (s1 & 63) & 1 != 0,
            _ => {
                return Err(InterpError::UnsupportedInstruction {
                    offset,
                    mnemonic: name.to_owned(),
                });
            }
        }
        Ok(None)
    }
}

/// Whether SALU source `i` of `name` is 64 bits wide.
fn sop_src_is_64(name: &str, i: usize) -> bool {
    let ty = name.rsplit('_').next().unwrap_or_default();
    match name {
        "s_bitset0_b64"
        | "s_bitset1_b64"
        | "s_bitreplicate_b64_b32"
        | "s_bfm_b64"
        | "s_getpc_b64"
        | "s_call_b64" => false,
        _ if i == 0 => ty.ends_with("64"),
        // Shift amounts, bit-field controls and bit indices are 32 bits.
        _ => {
            ty.ends_with("64")
                && !["s_lshl_", "s_lshr_", "s_ashr_", "s_bfe_", "s_bitcmp"]
                    .iter()
                    .any(|p| name.starts_with(p))
        }
    }
}

fn disp_target(offset: usize, words_len: usize, imm: u16) -> usize {
    let base = (offset + words_len * 4) as isize;
    let disp = (imm as i16 as isize) * 4;
    (base + disp).max(0) as usize
}

fn inline_const_u32(c: u8, scc: bool, vcc: u64, exec: u64) -> Option<u32> {
    Some(match c {
        128..=192 => u32::from(c - 128),
        193..=208 => (-(i32::from(c - 192))) as u32,
        240 => 0.5f32.to_bits(),
        241 => (-0.5f32).to_bits(),
        242 => 1.0f32.to_bits(),
        243 => (-1.0f32).to_bits(),
        244 => 2.0f32.to_bits(),
        245 => (-2.0f32).to_bits(),
        246 => 4.0f32.to_bits(),
        247 => (-4.0f32).to_bits(),
        248 => 0x3E22_F983, // 1 / (2 * pi)
        251 => u32::from(vcc == 0),
        252 => u32::from(exec == 0),
        253 => u32::from(scc),
        _ => return None,
    })
}

fn eval_cmp_op(name: &str, a: u32, b: u32) -> bool {
    let signed = name.contains("_i32");
    if name.contains("_eq_") {
        a == b
    } else if name.contains("_lg_") || name.contains("_ne_") {
        a != b
    } else if name.contains("_gt_") {
        if signed {
            (a as i32) > (b as i32)
        } else {
            a > b
        }
    } else if name.contains("_ge_") {
        if signed {
            (a as i32) >= (b as i32)
        } else {
            a >= b
        }
    } else if name.contains("_lt_") {
        if signed {
            (a as i32) < (b as i32)
        } else {
            a < b
        }
    } else if name.contains("_le_") {
        if signed {
            (a as i32) <= (b as i32)
        } else {
            a <= b
        }
    } else {
        false
    }
}
