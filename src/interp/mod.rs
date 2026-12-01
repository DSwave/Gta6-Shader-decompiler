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
use crate::isa::fields::{Fields, NULL, Operand, Valu};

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
        let mut jump_target: Option<usize> = None;

        match &fields {
            Fields::Sopp { imm } => match name {
                "s_endpgm" => {
                    self.state.halted = true;
                }
                "s_nop" | "s_waitcnt" | "s_waitcnt_vscnt" | "s_waitcnt_vmcnt"
                | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" | "s_waitcnt_depctr" | "s_barrier"
                | "s_clause" => {}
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
                self.exec_valu(name, executed_offset, v)?;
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
                if *idxen || *tfe || *lds || format.is_some() {
                    return Err(InterpError::UnsupportedInstruction {
                        offset: executed_offset,
                        mnemonic: format!(
                            "{name} with unsupported buffer addressing, return, or format"
                        ),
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
                    cache.glc,
                )?;
            }
            Fields::Exp {
                target, src, done, ..
            } => {
                let lanes = self.state.wave_width.lane_count();
                for lane in 0..lanes {
                    if !self.state.lane_active(lane) {
                        continue;
                    }
                    let mut rgba = [0.0f32; 4];
                    for (ci, slot) in src.iter().enumerate() {
                        if let Some(op) = slot {
                            rgba[ci] = f32::from_bits(self.eval_operand_lane(op, lane)?);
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

    fn eval_scalar_operand_u32(&self, op: &Operand) -> u32 {
        match *op {
            Operand::Scalar { code, .. } => self.state.read_sgpr(code),
            Operand::Const(c) => {
                inline_const_u32(c, self.state.scc, self.state.vcc, self.state.exec)
            }
            Operand::Literal(l) => l,
            _ => 0,
        }
    }

    fn eval_scalar_operand_u64(&self, op: &Operand) -> u64 {
        match *op {
            Operand::Scalar { code, .. } => self.state.read_sgpr_u64(code),
            Operand::Const(c) => {
                let v = inline_const_u32(c, self.state.scc, self.state.vcc, self.state.exec);
                if (193..=208).contains(&c) {
                    (v as i32 as i64) as u64
                } else {
                    u64::from(v)
                }
            }
            Operand::Literal(l) => u64::from(l),
            _ => 0,
        }
    }

    fn eval_operand_lane(&self, op: &Operand, lane: u32) -> Result<u32, InterpError> {
        Ok(match *op {
            Operand::Vector { reg, .. } => self.state.read_vgpr(reg, lane)?,
            Operand::Scalar { code, .. } => self.state.read_sgpr(code),
            Operand::Const(c) => {
                inline_const_u32(c, self.state.scc, self.state.vcc, self.state.exec)
            }
            Operand::Literal(l) => l,
            Operand::Attr { .. } => 0,
        })
    }

    fn eval_valu_src_f32(&self, v: &Valu, idx: usize, lane: u32) -> Result<f32, InterpError> {
        let bits = self.eval_operand_lane(&v.src[idx], lane)?;
        let mut f = f32::from_bits(bits);
        if (v.abs & (1 << idx)) != 0 {
            f = f.abs();
        }
        if (v.neg & (1 << idx)) != 0 {
            f = -f;
        }
        Ok(f)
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
        let s0 = src
            .first()
            .map(|o| self.eval_scalar_operand_u32(o))
            .unwrap_or(0);
        let s1 = src
            .get(1)
            .map(|o| self.eval_scalar_operand_u32(o))
            .unwrap_or(0);
        let s0_64 = src
            .first()
            .map(|o| self.eval_scalar_operand_u64(o))
            .unwrap_or(0);
        let s1_64 = src
            .get(1)
            .map(|o| self.eval_scalar_operand_u64(o))
            .unwrap_or(0);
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
            "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
                let prev = self.state.exec;
                self.write_scalar_dst_u64(dst, prev);
                self.state.exec = (prev & s0_64) & self.state.wave_width.full_mask();
                self.state.scc = self.state.exec != 0;
            }
            "s_or_saveexec_b32" | "s_or_saveexec_b64" => {
                let prev = self.state.exec;
                self.write_scalar_dst_u64(dst, prev);
                self.state.exec = (prev | s0_64) & self.state.wave_width.full_mask();
                self.state.scc = self.state.exec != 0;
            }
            "s_xor_saveexec_b32" | "s_xor_saveexec_b64" => {
                let prev = self.state.exec;
                self.write_scalar_dst_u64(dst, prev);
                self.state.exec = (prev ^ s0_64) & self.state.wave_width.full_mask();
                self.state.scc = self.state.exec != 0;
            }
            "s_andn2_saveexec_b32" | "s_andn2_saveexec_b64" => {
                let prev = self.state.exec;
                self.write_scalar_dst_u64(dst, prev);
                self.state.exec = (s0_64 & !prev) & self.state.wave_width.full_mask();
                self.state.scc = self.state.exec != 0;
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
                let d_val = dst.map(|d| self.eval_scalar_operand_u32(&d)).unwrap_or(0);
                let (r, ov) = (d_val as i32).overflowing_add(simm16);
                self.write_scalar_dst(dst, r as u32);
                self.state.scc = ov;
            }
            "s_mulk_i32" => {
                let d_val = dst.map(|d| self.eval_scalar_operand_u32(&d)).unwrap_or(0);
                self.write_scalar_dst(dst, (d_val as i32).wrapping_mul(simm16) as u32);
            }
            "s_cmpk_eq_i32" | "s_cmpk_lg_i32" | "s_cmpk_gt_i32" | "s_cmpk_ge_i32"
            | "s_cmpk_lt_i32" | "s_cmpk_le_i32" | "s_cmpk_eq_u32" | "s_cmpk_lg_u32"
            | "s_cmpk_gt_u32" | "s_cmpk_ge_u32" | "s_cmpk_lt_u32" | "s_cmpk_le_u32" => {
                let lhs = dst.map(|d| self.eval_scalar_operand_u32(&d)).unwrap_or(0);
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
            _ => {
                return Err(InterpError::UnsupportedInstruction {
                    offset,
                    mnemonic: name.to_owned(),
                });
            }
        }
        Ok(None)
    }

    fn exec_valu(&mut self, name: &str, offset: usize, v: &Valu) -> Result<(), InterpError> {
        let lanes = self.state.wave_width.lane_count();

        if v.sdwa.is_some() || v.dpp.is_some() || v.opsel != 0 || v.opsel_hi != 0 || v.neg_hi != 0 {
            return Err(InterpError::UnsupportedInstruction {
                offset,
                mnemonic: format!("{name} with SDWA, DPP, or packed modifiers"),
            });
        }

        // Cross-lane instructions first
        match name {
            "v_readfirstlane_b32" => {
                let first = (0..lanes).find(|&l| self.state.lane_active(l)).unwrap_or(0);
                let val = self.eval_operand_lane(&v.src[0], first)?;
                self.write_scalar_dst(v.dst, val);
                return Ok(());
            }
            "v_readlane_b32" => {
                let sel = self.eval_scalar_operand_u32(&v.src[1]) & 63;
                let val = self.eval_operand_lane(&v.src[0], sel)?;
                self.write_scalar_dst(v.dst, val);
                return Ok(());
            }
            "v_writelane_b32" => {
                let val = self.eval_scalar_operand_u32(&v.src[0]);
                let sel = self.eval_scalar_operand_u32(&v.src[1]) & 63;
                if let Some(Operand::Vector { reg, .. }) = v.dst {
                    self.state.write_vgpr(reg, sel, val)?;
                }
                return Ok(());
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                let xor16 = name.contains('x');
                let ctrl = (self.eval_scalar_operand_u32(&v.src[1]) as u64)
                    | (u64::from(self.eval_scalar_operand_u32(&v.src[2])) << 32);
                let mut orig = vec![0u32; lanes as usize];
                for l in 0..lanes {
                    orig[l as usize] = self.eval_operand_lane(&v.src[0], l)?;
                }
                for l in 0..lanes {
                    if !self.state.lane_active(l) {
                        continue;
                    }
                    let row_base = (l & !15) ^ if xor16 { 16 } else { 0 };
                    let nibble = (ctrl >> ((l & 15) * 4)) & 0xf;
                    let src_lane = (row_base + nibble as u32).min(lanes - 1);
                    if let Some(Operand::Vector { reg, .. }) = v.dst {
                        self.state.write_vgpr(reg, l, orig[src_lane as usize])?;
                    }
                }
                return Ok(());
            }
            _ => {}
        }

        // Vector compare instructions write lane bitmasks into VCC or destination SGPR pair
        if name.starts_with("v_cmp") {
            let mut mask = 0u64;
            for lane in 0..lanes {
                if !self.state.lane_active(lane) {
                    continue;
                }
                let ok = if name.ends_with("_f32") {
                    let a = self.eval_valu_src_f32(v, 0, lane)?;
                    let b = self.eval_valu_src_f32(v, 1, lane)?;
                    eval_fcmp_op(name, a, b)
                } else {
                    let a = self.eval_operand_lane(&v.src[0], lane)?;
                    let b = self.eval_operand_lane(&v.src[1], lane)?;
                    eval_cmp_op(name, a, b)
                };
                if ok {
                    mask |= 1u64 << lane;
                }
            }
            match v.dst {
                Some(Operand::Scalar { code, .. }) => self.state.write_sgpr_u64(code, mask),
                None => self.state.vcc = mask & self.state.wave_width.full_mask(),
                _ => {}
            }
            return Ok(());
        }

        let Some(Operand::Vector { reg: dst_reg, .. }) = v.dst else {
            return Err(InterpError::UnsupportedInstruction {
                offset,
                mnemonic: name.to_owned(),
            });
        };

        for lane in 0..lanes {
            if !self.state.lane_active(lane) {
                continue;
            }
            let out_bits: u32 = match name {
                "v_mov_b32" => {
                    if (v.abs | v.neg) != 0 {
                        self.eval_valu_src_f32(v, 0, lane)?.to_bits()
                    } else {
                        self.eval_operand_lane(&v.src[0], lane)?
                    }
                }
                "v_add_f32" => apply_fmod(
                    self.eval_valu_src_f32(v, 0, lane)? + self.eval_valu_src_f32(v, 1, lane)?,
                    v,
                ),
                "v_sub_f32" => apply_fmod(
                    self.eval_valu_src_f32(v, 0, lane)? - self.eval_valu_src_f32(v, 1, lane)?,
                    v,
                ),
                "v_subrev_f32" => apply_fmod(
                    self.eval_valu_src_f32(v, 1, lane)? - self.eval_valu_src_f32(v, 0, lane)?,
                    v,
                ),
                "v_mul_f32" | "v_mul_legacy_f32" => apply_fmod(
                    self.eval_valu_src_f32(v, 0, lane)? * self.eval_valu_src_f32(v, 1, lane)?,
                    v,
                ),
                "v_fma_f32" | "v_mad_f32" | "v_fma_legacy_f32" => apply_fmod(
                    self.eval_valu_src_f32(v, 0, lane)?.mul_add(
                        self.eval_valu_src_f32(v, 1, lane)?,
                        self.eval_valu_src_f32(v, 2, lane)?,
                    ),
                    v,
                ),
                "v_fmac_f32" | "v_mac_f32" => {
                    let prev = f32::from_bits(self.state.read_vgpr(dst_reg, lane)?);
                    apply_fmod(
                        self.eval_valu_src_f32(v, 0, lane)?
                            .mul_add(self.eval_valu_src_f32(v, 1, lane)?, prev),
                        v,
                    )
                }
                "v_min_f32" => {
                    let a = self.eval_valu_src_f32(v, 0, lane)?;
                    let b = self.eval_valu_src_f32(v, 1, lane)?;
                    apply_fmod(
                        if a.is_nan() {
                            b
                        } else if b.is_nan() {
                            a
                        } else {
                            a.min(b)
                        },
                        v,
                    )
                }
                "v_max_f32" => {
                    let a = self.eval_valu_src_f32(v, 0, lane)?;
                    let b = self.eval_valu_src_f32(v, 1, lane)?;
                    apply_fmod(
                        if a.is_nan() {
                            b
                        } else if b.is_nan() {
                            a
                        } else {
                            a.max(b)
                        },
                        v,
                    )
                }
                "v_rcp_f32" | "v_rcp_iflag_f32" => {
                    apply_fmod(1.0 / self.eval_valu_src_f32(v, 0, lane)?, v)
                }
                "v_rsq_f32" => apply_fmod(1.0 / self.eval_valu_src_f32(v, 0, lane)?.sqrt(), v),
                "v_sqrt_f32" => apply_fmod(self.eval_valu_src_f32(v, 0, lane)?.sqrt(), v),
                "v_floor_f32" => apply_fmod(self.eval_valu_src_f32(v, 0, lane)?.floor(), v),
                "v_ceil_f32" => apply_fmod(self.eval_valu_src_f32(v, 0, lane)?.ceil(), v),
                "v_trunc_f32" => apply_fmod(self.eval_valu_src_f32(v, 0, lane)?.trunc(), v),
                "v_fract_f32" => apply_fmod(self.eval_valu_src_f32(v, 0, lane)?.fract(), v),
                "v_sin_f32" => apply_fmod(
                    (self.eval_valu_src_f32(v, 0, lane)? * std::f32::consts::TAU).sin(),
                    v,
                ),
                "v_cos_f32" => apply_fmod(
                    (self.eval_valu_src_f32(v, 0, lane)? * std::f32::consts::TAU).cos(),
                    v,
                ),
                "v_exp_f32" => apply_fmod(self.eval_valu_src_f32(v, 0, lane)?.exp2(), v),
                "v_log_f32" => apply_fmod(self.eval_valu_src_f32(v, 0, lane)?.log2(), v),
                "v_cvt_i32_f32" => (self.eval_valu_src_f32(v, 0, lane)? as i32) as u32,
                "v_cvt_u32_f32" => self.eval_valu_src_f32(v, 0, lane)? as u32,
                "v_cvt_f32_i32" => {
                    apply_fmod((self.eval_operand_lane(&v.src[0], lane)? as i32) as f32, v)
                }
                "v_cvt_f32_u32" => apply_fmod(self.eval_operand_lane(&v.src[0], lane)? as f32, v),
                "v_add_nc_u32" | "v_add_u32" => self
                    .eval_operand_lane(&v.src[0], lane)?
                    .wrapping_add(self.eval_operand_lane(&v.src[1], lane)?),
                "v_sub_nc_u32" | "v_sub_u32" => self
                    .eval_operand_lane(&v.src[0], lane)?
                    .wrapping_sub(self.eval_operand_lane(&v.src[1], lane)?),
                "v_subrev_nc_u32" | "v_subrev_u32" => self
                    .eval_operand_lane(&v.src[1], lane)?
                    .wrapping_sub(self.eval_operand_lane(&v.src[0], lane)?),
                "v_mul_lo_u32" | "v_mul_lo_i32" => self
                    .eval_operand_lane(&v.src[0], lane)?
                    .wrapping_mul(self.eval_operand_lane(&v.src[1], lane)?),
                "v_mul_i32_i24" => {
                    let a = sign_ext_24(self.eval_operand_lane(&v.src[0], lane)?);
                    let b = sign_ext_24(self.eval_operand_lane(&v.src[1], lane)?);
                    a.wrapping_mul(b) as u32
                }
                "v_mul_u32_u24" => {
                    let a = self.eval_operand_lane(&v.src[0], lane)? & 0x00FF_FFFF;
                    let b = self.eval_operand_lane(&v.src[1], lane)? & 0x00FF_FFFF;
                    a.wrapping_mul(b)
                }
                "v_and_b32" => {
                    self.eval_operand_lane(&v.src[0], lane)?
                        & self.eval_operand_lane(&v.src[1], lane)?
                }
                "v_or_b32" => {
                    self.eval_operand_lane(&v.src[0], lane)?
                        | self.eval_operand_lane(&v.src[1], lane)?
                }
                "v_xor_b32" => {
                    self.eval_operand_lane(&v.src[0], lane)?
                        ^ self.eval_operand_lane(&v.src[1], lane)?
                }
                "v_not_b32" => !self.eval_operand_lane(&v.src[0], lane)?,
                "v_lshlrev_b32" => self
                    .eval_operand_lane(&v.src[1], lane)?
                    .wrapping_shl(self.eval_operand_lane(&v.src[0], lane)? & 31),
                "v_lshrrev_b32" => self
                    .eval_operand_lane(&v.src[1], lane)?
                    .wrapping_shr(self.eval_operand_lane(&v.src[0], lane)? & 31),
                "v_ashrrev_i32" => {
                    ((self.eval_operand_lane(&v.src[1], lane)? as i32)
                        .wrapping_shr(self.eval_operand_lane(&v.src[0], lane)? & 31))
                        as u32
                }
                "v_min_u32" => self
                    .eval_operand_lane(&v.src[0], lane)?
                    .min(self.eval_operand_lane(&v.src[1], lane)?),
                "v_max_u32" => self
                    .eval_operand_lane(&v.src[0], lane)?
                    .max(self.eval_operand_lane(&v.src[1], lane)?),
                "v_min_i32" => {
                    ((self.eval_operand_lane(&v.src[0], lane)? as i32)
                        .min(self.eval_operand_lane(&v.src[1], lane)? as i32))
                        as u32
                }
                "v_max_i32" => {
                    ((self.eval_operand_lane(&v.src[0], lane)? as i32)
                        .max(self.eval_operand_lane(&v.src[1], lane)? as i32))
                        as u32
                }
                "v_bfe_u32" => {
                    let s0 = self.eval_operand_lane(&v.src[0], lane)?;
                    let s1 = self.eval_operand_lane(&v.src[1], lane)? & 31;
                    let w = self.eval_operand_lane(&v.src[2], lane)? & 31;
                    let mask = if w == 0 { 0 } else { u32::MAX >> (32 - w) };
                    (s0.wrapping_shr(s1)) & mask
                }
                "v_bfi_b32" => {
                    let s0 = self.eval_operand_lane(&v.src[0], lane)?;
                    let s1 = self.eval_operand_lane(&v.src[1], lane)?;
                    let s2 = self.eval_operand_lane(&v.src[2], lane)?;
                    (s0 & s1) | (!s0 & s2)
                }
                "v_cndmask_b32" => {
                    let cond = if let Some(Operand::Scalar { code, .. }) = v.src.get(2) {
                        (self.state.read_sgpr_u64(*code) >> lane) & 1 != 0
                    } else {
                        ((self.state.vcc >> lane) & 1) != 0
                    };
                    if cond {
                        self.eval_operand_lane(&v.src[1], lane)?
                    } else {
                        self.eval_operand_lane(&v.src[0], lane)?
                    }
                }
                _ => {
                    return Err(InterpError::UnsupportedInstruction {
                        offset,
                        mnemonic: name.to_owned(),
                    });
                }
            };
            self.state.write_vgpr(dst_reg, lane, out_bits)?;
        }
        Ok(())
    }

    fn exec_smem(
        &mut self,
        name: &str,
        offset_pc: usize,
        data: Option<Operand>,
        base: Operand,
        imm_offset: i32,
        soffset: Operand,
    ) -> Result<(), InterpError> {
        let base_addr = self.eval_scalar_operand_u64(&base) & 0x0000_FFFF_FFFF_FFFF;
        let dyn_off = self.eval_scalar_operand_u32(&soffset) as i32 as i64;
        let addr = (base_addr as i64 + i64::from(imm_offset) + dyn_off) as u64;
        let dwords = match name {
            "s_load_dword" | "s_buffer_load_dword" => 1,
            "s_load_dwordx2" | "s_buffer_load_dwordx2" => 2,
            "s_load_dwordx4" | "s_buffer_load_dwordx4" => 4,
            "s_load_dwordx8" | "s_buffer_load_dwordx8" => 8,
            _ => {
                return Err(InterpError::UnsupportedInstruction {
                    offset: offset_pc,
                    mnemonic: name.to_owned(),
                });
            }
        };
        let Some(Operand::Scalar { code, .. }) = data else {
            return Ok(());
        };
        for w in 0..dwords {
            let val = self.state.vmem.read_u32(
                MemorySpace::ConstantBuffer,
                addr.wrapping_add((w as u64) * 4),
            )?;
            self.state.write_sgpr(offset_register(code, w as u8)?, val);
        }
        self.state.mem_log.push(MemoryAccessEvent {
            step: self.state.steps,
            offset: offset_pc,
            space: MemorySpace::ConstantBuffer,
            addr,
            bytes: dwords * 4,
            is_write: false,
            active_lanes: self.state.exec,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_ds(
        &mut self,
        name: &str,
        offset_pc: usize,
        dst: Option<Operand>,
        addr: Option<Operand>,
        data: &[Operand],
        offset0: u8,
        offset1: u8,
    ) -> Result<(), InterpError> {
        let lanes = self.state.wave_width.lane_count();
        if name == "ds_swizzle_b32" || name == "ds_bpermute_b32" {
            let mut src_vals = vec![0u32; lanes as usize];
            if let Some(d0) = data.first() {
                for l in 0..lanes {
                    src_vals[l as usize] = self.eval_operand_lane(d0, l)?;
                }
            }
            for l in 0..lanes {
                if !self.state.lane_active(l) {
                    continue;
                }
                let val = if name == "ds_bpermute_b32" {
                    let idx_bytes = addr
                        .map(|a| self.eval_operand_lane(&a, l))
                        .transpose()?
                        .unwrap_or(0);
                    let target_lane = ((idx_bytes >> 2) & 63).min(lanes - 1);
                    src_vals[target_lane as usize]
                } else {
                    let xor_mask = u32::from(offset0) & 31;
                    let target_lane = (l ^ xor_mask).min(lanes - 1);
                    src_vals[target_lane as usize]
                };
                if let Some(Operand::Vector { reg, .. }) = dst {
                    self.state.write_vgpr(reg, l, val)?;
                }
            }
            return Ok(());
        }

        let Some(addr_op) = addr else {
            return Err(InterpError::UnsupportedInstruction {
                offset: offset_pc,
                mnemonic: name.to_owned(),
            });
        };
        for l in 0..lanes {
            if !self.state.lane_active(l) {
                continue;
            }
            let address = self.eval_operand_lane(&addr_op, l)? as usize;
            let immediate = if name == "ds_read2_b32" {
                usize::from(offset0) * 4
            } else {
                usize::from(u16::from_le_bytes([offset0, offset1]))
            };
            let base = address + immediate;
            match name {
                "ds_write_b32" => {
                    let v = self.eval_operand_lane(&data[0], l)?;
                    lds_write_u32(&mut self.state.lds, base, v)?;
                }
                "ds_write_b64" => {
                    if let Some(Operand::Vector { reg, .. }) = data.first() {
                        let lo = self.state.read_vgpr(*reg, l)?;
                        let hi = self.state.read_vgpr(offset_register(*reg, 1)?, l)?;
                        lds_write_u32(&mut self.state.lds, base, lo)?;
                        lds_write_u32(&mut self.state.lds, base + 4, hi)?;
                    }
                }
                "ds_read_b32" | "ds_read2_b32" => {
                    let lo = lds_read_u32(&self.state.lds, base)?;
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        self.state.write_vgpr(reg, l, lo)?;
                        if name == "ds_read2_b32" {
                            let hi =
                                lds_read_u32(&self.state.lds, address + usize::from(offset1) * 4)?;
                            self.state.write_vgpr(offset_register(reg, 1)?, l, hi)?;
                        }
                    }
                }
                "ds_read_b64" => {
                    let lo = lds_read_u32(&self.state.lds, base)?;
                    let hi = lds_read_u32(&self.state.lds, base + 4)?;
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        self.state.write_vgpr(reg, l, lo)?;
                        self.state.write_vgpr(offset_register(reg, 1)?, l, hi)?;
                    }
                }
                "ds_add_u32" | "ds_add_rtn_u32" => {
                    let inc = self.eval_operand_lane(&data[0], l)?;
                    let old = lds_read_u32(&self.state.lds, base)?;
                    lds_write_u32(&mut self.state.lds, base, old.wrapping_add(inc))?;
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        self.state.write_vgpr(reg, l, old)?;
                    }
                }
                _ => {
                    return Err(InterpError::UnsupportedInstruction {
                        offset: offset_pc,
                        mnemonic: name.to_owned(),
                    });
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_flat(
        &mut self,
        name: &str,
        offset_pc: usize,
        dst: Option<Operand>,
        addr: Option<Operand>,
        data: Option<Operand>,
        saddr: Option<Operand>,
        offset: i16,
    ) -> Result<(), InterpError> {
        let Some(addr_op) = addr else {
            return Err(InterpError::UnsupportedInstruction {
                offset: offset_pc,
                mnemonic: name.to_owned(),
            });
        };
        let lanes = self.state.wave_width.lane_count();
        for l in 0..lanes {
            if !self.state.lane_active(l) {
                continue;
            }
            let va_base = if let Some(Operand::Scalar { code, .. }) = saddr {
                let sbase = self.state.read_sgpr_u64(code);
                let voff = self.eval_operand_lane(&addr_op, l)? as u64;
                sbase
                    .wrapping_add(voff)
                    .wrapping_add_signed(i64::from(offset))
            } else if let Operand::Vector { reg, .. } = addr_op {
                let lo = u64::from(self.state.read_vgpr(reg, l)?);
                let hi = u64::from(self.state.read_vgpr(offset_register(reg, 1)?, l)?);
                (lo | (hi << 32)).wrapping_add_signed(i64::from(offset))
            } else {
                0
            };

            match name {
                "global_load_dword" | "flat_load_dword" => {
                    let val = self
                        .state
                        .vmem
                        .read_u32(MemorySpace::GlobalVirtualAddress, va_base)?;
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        self.state.write_vgpr(reg, l, val)?;
                    }
                }
                "global_load_dwordx2" | "flat_load_dwordx2" => {
                    let lo = self
                        .state
                        .vmem
                        .read_u32(MemorySpace::GlobalVirtualAddress, va_base)?;
                    let hi = self
                        .state
                        .vmem
                        .read_u32(MemorySpace::GlobalVirtualAddress, va_base.wrapping_add(4))?;
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        self.state.write_vgpr(reg, l, lo)?;
                        self.state.write_vgpr(offset_register(reg, 1)?, l, hi)?;
                    }
                }
                "global_load_dwordx4" | "flat_load_dwordx4" => {
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        for w in 0..4u8 {
                            let val = self.state.vmem.read_u32(
                                MemorySpace::GlobalVirtualAddress,
                                va_base.wrapping_add(u64::from(w) * 4),
                            )?;
                            self.state.write_vgpr(offset_register(reg, w)?, l, val)?;
                        }
                    }
                }
                "global_store_dword" | "flat_store_dword" => {
                    let val = data
                        .map(|d| self.eval_operand_lane(&d, l))
                        .transpose()?
                        .unwrap_or(0);
                    self.state
                        .vmem
                        .write_u32(MemorySpace::GlobalVirtualAddress, va_base, val)?;
                }
                "global_atomic_add" | "global_atomic_sub" | "global_atomic_umin"
                | "global_atomic_umax" | "global_atomic_fmin" | "global_atomic_fmax"
                | "global_atomic_and" | "global_atomic_or" | "global_atomic_xor" => {
                    let rhs = data
                        .map(|d| self.eval_operand_lane(&d, l))
                        .transpose()?
                        .unwrap_or(0);
                    let old = self
                        .state
                        .vmem
                        .read_u32(MemorySpace::GlobalVirtualAddress, va_base)?;
                    let new = exec_atomic_u32(name, old, rhs);
                    self.state
                        .vmem
                        .write_u32(MemorySpace::GlobalVirtualAddress, va_base, new)?;
                    if let Some(Operand::Vector { reg, .. }) = dst {
                        self.state.write_vgpr(reg, l, old)?;
                    }
                }
                _ => {
                    return Err(InterpError::UnsupportedInstruction {
                        offset: offset_pc,
                        mnemonic: name.to_owned(),
                    });
                }
            }
            self.state.mem_log.push(MemoryAccessEvent {
                step: self.state.steps,
                offset: offset_pc,
                space: MemorySpace::GlobalVirtualAddress,
                addr: va_base,
                bytes: 4,
                is_write: name.contains("store") || name.contains("atomic"),
                active_lanes: self.state.exec,
            });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_buffer(
        &mut self,
        name: &str,
        offset_pc: usize,
        data: Option<Operand>,
        addr: Operand,
        rsrc: Operand,
        soffset: Operand,
        imm_offset: u16,
        offen: bool,
        return_atomic_value: bool,
    ) -> Result<(), InterpError> {
        let base_va = if let Operand::Scalar { code, .. } = rsrc {
            let w0 = u64::from(self.state.read_sgpr(code));
            let w1 = u64::from(self.state.read_sgpr(offset_register(code, 1)?) & 0xFFFF);
            w0 | (w1 << 32)
        } else {
            return Err(InterpError::UnsupportedInstruction {
                offset: offset_pc,
                mnemonic: name.to_owned(),
            });
        };
        let s_off = u64::from(self.eval_scalar_operand_u32(&soffset));
        let lanes = self.state.wave_width.lane_count();
        for l in 0..lanes {
            if !self.state.lane_active(l) {
                continue;
            }
            let v_off = if offen {
                u64::from(self.eval_operand_lane(&addr, l)?)
            } else {
                0
            };
            let full_va = base_va + s_off + v_off + u64::from(imm_offset);
            match name {
                "buffer_load_dword" => {
                    let val = self
                        .state
                        .vmem
                        .read_u32(MemorySpace::BufferSrvUav, full_va)?;
                    if let Some(Operand::Vector { reg, .. }) = data {
                        self.state.write_vgpr(reg, l, val)?;
                    }
                }
                "buffer_load_dwordx4" => {
                    if let Some(Operand::Vector { reg, .. }) = data {
                        for w in 0..4u8 {
                            let val = self
                                .state
                                .vmem
                                .read_u32(MemorySpace::BufferSrvUav, full_va + u64::from(w) * 4)?;
                            self.state.write_vgpr(offset_register(reg, w)?, l, val)?;
                        }
                    }
                }
                "buffer_store_dword" => {
                    if let Some(Operand::Vector { reg, .. }) = data {
                        let val = self.state.read_vgpr(reg, l)?;
                        self.state
                            .vmem
                            .write_u32(MemorySpace::BufferSrvUav, full_va, val)?;
                    }
                }
                "buffer_store_dwordx2" | "buffer_store_dwordx4" => {
                    let words = if name.ends_with("x2") { 2u8 } else { 4u8 };
                    if let Some(Operand::Vector { reg, .. }) = data {
                        for w in 0..words {
                            let val = self.state.read_vgpr(offset_register(reg, w)?, l)?;
                            self.state.vmem.write_u32(
                                MemorySpace::BufferSrvUav,
                                full_va + u64::from(w) * 4,
                                val,
                            )?;
                        }
                    }
                }
                "buffer_atomic_add" | "buffer_atomic_or" | "buffer_atomic_and" => {
                    if let Some(Operand::Vector { reg, .. }) = data {
                        let rhs = self.state.read_vgpr(reg, l)?;
                        let old = self
                            .state
                            .vmem
                            .read_u32(MemorySpace::BufferSrvUav, full_va)?;
                        let new = exec_atomic_u32(name, old, rhs);
                        self.state
                            .vmem
                            .write_u32(MemorySpace::BufferSrvUav, full_va, new)?;
                        if return_atomic_value {
                            self.state.write_vgpr(reg, l, old)?;
                        }
                    }
                }
                _ => {
                    return Err(InterpError::UnsupportedInstruction {
                        offset: offset_pc,
                        mnemonic: name.to_owned(),
                    });
                }
            }
            self.state.mem_log.push(MemoryAccessEvent {
                step: self.state.steps,
                offset: offset_pc,
                space: MemorySpace::BufferSrvUav,
                addr: full_va,
                bytes: 4,
                is_write: name.contains("store") || name.contains("atomic"),
                active_lanes: self.state.exec,
            });
        }
        Ok(())
    }
}

fn disp_target(offset: usize, words_len: usize, imm: u16) -> usize {
    let base = (offset + words_len * 4) as isize;
    let disp = (imm as i16 as isize) * 4;
    (base + disp).max(0) as usize
}

fn inline_const_u32(c: u8, scc: bool, vcc: u64, exec: u64) -> u32 {
    match c {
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
        _ => 0,
    }
}

fn apply_fmod(mut f: f32, v: &Valu) -> u32 {
    match v.omod {
        1 => f *= 2.0,
        2 => f *= 4.0,
        3 => f *= 0.5,
        _ => {}
    }
    if v.clamp {
        f = if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) };
    }
    f.to_bits()
}

fn sign_ext_24(v: u32) -> i32 {
    let x = v & 0x00FF_FFFF;
    if (x & 0x0080_0000) != 0 {
        (x | 0xFF00_0000) as i32
    } else {
        x as i32
    }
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

fn eval_fcmp_op(name: &str, a: f32, b: f32) -> bool {
    if name.contains("_eq_") {
        a == b
    } else if name.contains("_neq_") || name.contains("_lg_") {
        a != b
    } else if name.contains("_gt_") {
        a > b
    } else if name.contains("_ge_") {
        a >= b
    } else if name.contains("_lt_") {
        a < b
    } else if name.contains("_le_") {
        a <= b
    } else if name.contains("_o_") {
        !a.is_nan() && !b.is_nan()
    } else if name.contains("_u_") {
        a.is_nan() || b.is_nan()
    } else {
        false
    }
}

fn lds_read_u32(lds: &[u8], addr: usize) -> Result<u32, InterpError> {
    if addr + 4 > lds.len() {
        return Err(InterpError::InvalidMemoryAccess {
            space: MemorySpace::GroupSharedLds,
            op: "read".into(),
            addr: addr as u64,
            bytes: 4,
            reason: format!("LDS read out of bounds (size={})", lds.len()),
        });
    }
    Ok(u32::from_le_bytes(lds[addr..addr + 4].try_into().unwrap()))
}

fn lds_write_u32(lds: &mut [u8], addr: usize, val: u32) -> Result<(), InterpError> {
    if addr + 4 > lds.len() {
        return Err(InterpError::InvalidMemoryAccess {
            space: MemorySpace::GroupSharedLds,
            op: "write".into(),
            addr: addr as u64,
            bytes: 4,
            reason: format!("LDS write out of bounds (size={})", lds.len()),
        });
    }
    lds[addr..addr + 4].copy_from_slice(&val.to_le_bytes());
    Ok(())
}

fn exec_atomic_u32(name: &str, old: u32, rhs: u32) -> u32 {
    if name.ends_with("_add") {
        old.wrapping_add(rhs)
    } else if name.ends_with("_sub") {
        old.wrapping_sub(rhs)
    } else if name.ends_with("_umin") {
        old.min(rhs)
    } else if name.ends_with("_umax") {
        old.max(rhs)
    } else if name.ends_with("_fmin") {
        f32::from_bits(old).min(f32::from_bits(rhs)).to_bits()
    } else if name.ends_with("_fmax") {
        f32::from_bits(old).max(f32::from_bits(rhs)).to_bits()
    } else if name.ends_with("_and") {
        old & rhs
    } else if name.ends_with("_or") {
        old | rhs
    } else if name.ends_with("_xor") {
        old ^ rhs
    } else {
        old
    }
}
