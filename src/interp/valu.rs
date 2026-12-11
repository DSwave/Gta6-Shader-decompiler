//! VALU semantics: VOP1, VOP2, VOPC, VOP3 and VOP3P, with DPP, SDWA and `op_sel`.
//!
//! Each source is read per lane as the type its opcode gives it (16, 32 or 64
//! bits), inline constants in that type, after DPP lane selection (src0), SDWA
//! byte/word selection and the VOP3 `op_sel`/VOP3P half selection; `abs`/`neg`
//! then apply to float types. Every lane is computed before any is written, as
//! the hardware reads all sources first. 16-bit results keep the other half of
//! the destination (GFX10 behaviour) unless SDWA says otherwise.
//!
//! Not modelled: the MODE register (denormals are kept, round to nearest
//! even), except where an opcode always flushes (`v_mad_f32`, `v_mac_f32`,
//! the legacy multiplies). The transcendental opcodes use the CPU's correctly
//! rounded functions where the hardware is accurate to 1 ULP.

use super::{InterpError, Interpreter, MachineState, offset_register};
use crate::isa::fields::{Dpp, NULL, Operand, Valu};
use std::cmp::Ordering::{Equal, Greater, Less};

/// SGPR code of EXEC.
const EXEC: u8 = 126;

/// What a lane writes.
enum Out {
    /// Nothing: the lane is masked by DPP, or the op only writes a lane mask.
    Skip,
    B16(u16),
    B32(u32),
    B64(u64),
}

/// What src0 reads under DPP.
#[derive(Clone, Copy)]
enum Src0 {
    /// Its own lane.
    Own,
    /// Another lane's value (or 0 for an invalid lane with `bound_ctrl`).
    Value(u32),
    /// The lane is not written.
    Skip,
}

/// The sources of one lane.
struct Lane<'a> {
    st: &'a MachineState,
    v: &'a Valu,
    lane: u32,
    src0: Src0,
    /// VOP3P: computing the low (`false`) or high (`true`) half.
    half: Option<bool>,
    name: &'a str,
    offset: usize,
}

fn bit(mask: u8, i: usize) -> bool {
    mask >> i & 1 != 0
}

impl Lane<'_> {
    fn unsupported(&self, what: &str) -> InterpError {
        InterpError::UnsupportedInstruction {
            offset: self.offset,
            mnemonic: format!("{} {what}", self.name),
        }
    }

    fn operand(&self, i: usize) -> Result<Operand, InterpError> {
        self.v
            .src
            .get(i)
            .copied()
            .ok_or_else(|| self.unsupported(&format!("without source {i}")))
    }

    /// An inline constant in a `bits`-wide operand; `None` for codes that are not.
    fn constant(&self, c: u8, bits: u32) -> Result<u64, InterpError> {
        let int = |x: i64| x as u64 & mask(bits);
        Ok(match c {
            128..=192 => u64::from(c - 128),
            193..=208 => int(192 - i64::from(c)),
            240..=248 => {
                let i = usize::from(c - 240);
                match bits {
                    16 => u64::from(
                        [
                            0x3800u16, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400,
                            0x3118,
                        ][i],
                    ),
                    64 => inline_f64(c),
                    _ => u64::from(
                        [
                            0x3F00_0000u32,
                            0xBF00_0000,
                            0x3F80_0000,
                            0xBF80_0000,
                            0x4000_0000,
                            0xC000_0000,
                            0x4080_0000,
                            0xC080_0000,
                            0x3E22_F983,
                        ][i],
                    ),
                }
            }
            251 => u64::from(self.st.vcc == 0),
            252 => u64::from(self.st.exec == 0),
            253 => u64::from(self.st.scc),
            _ => return Err(self.unsupported(&format!("with source code {c}"))),
        })
    }

    /// Source `i` as `bits` raw bits, after DPP, SDWA and half selection.
    fn raw(&self, i: usize, bits: u32) -> Result<u64, InterpError> {
        self.raw_typed(i, bits, false)
    }

    /// As [`Self::raw`]; a 64-bit `float` literal is the high dword of an f64.
    fn raw_typed(&self, i: usize, bits: u32, float: bool) -> Result<u64, InterpError> {
        let op = self.operand(i)?;
        let constant = matches!(op, Operand::Const(_));
        let mut x = match op {
            Operand::Const(c) => self.constant(c, bits)?,
            Operand::Literal(l) => match bits {
                // A 64-bit float literal is the high dword.
                64 if float => u64::from(l) << 32,
                64 if l >> 31 != 0 => {
                    return Err(self.unsupported("with a negative 64-bit integer literal"));
                }
                _ => u64::from(l),
            },
            Operand::Vector { reg, .. } => {
                let own = || -> Result<u64, InterpError> {
                    let lo = u64::from(self.st.read_vgpr(reg, self.lane)?);
                    Ok(if bits == 64 {
                        lo | u64::from(self.st.read_vgpr(offset_register(reg, 1)?, self.lane)?)
                            << 32
                    } else {
                        lo
                    })
                };
                match (i, self.src0) {
                    (0, Src0::Value(x)) if bits <= 32 => u64::from(x),
                    (0, Src0::Value(_)) => return Err(self.unsupported("with 64-bit DPP")),
                    _ => own()?,
                }
            }
            Operand::Scalar { code, .. } => {
                if bits == 64 {
                    self.st.read_sgpr_u64(code)
                } else {
                    u64::from(self.st.read_sgpr(code))
                }
            }
            Operand::Attr { .. } => return Err(self.unsupported("with an attribute source")),
        };
        if let Some(sdwa) = self.v.sdwa
            && i < 2
            && bits <= 32
        {
            x = u64::from(sdwa_select(x as u32, sdwa.src_sel[i], bit(sdwa.sext, i)));
        }
        if bits == 16 {
            let hi = match self.half {
                Some(false) => bit(self.v.opsel, i),
                Some(true) => bit(self.v.opsel_hi, i),
                None => bit(self.v.opsel, i),
            };
            // A 16-bit inline constant fills both halves.
            if hi && !constant {
                x >>= 16;
            }
            x &= 0xFFFF;
        }
        Ok(x)
    }

    /// Whether source `i` is negated / made absolute.
    fn mods(&self, i: usize) -> (bool, bool) {
        match self.half {
            Some(true) => (false, bit(self.v.neg_hi, i)),
            Some(false) => (false, bit(self.v.neg, i)),
            None => (bit(self.v.abs, i), bit(self.v.neg, i)),
        }
    }

    fn int(&self, i: usize, bits: u32) -> Result<u64, InterpError> {
        if self.half.is_none() && (bit(self.v.abs, i) || bit(self.v.neg, i)) {
            return Err(self.unsupported("with float modifiers on an integer source"));
        }
        self.raw(i, bits)
    }

    fn u32(&self, i: usize) -> Result<u32, InterpError> {
        Ok(self.int(i, 32)? as u32)
    }

    fn i32(&self, i: usize) -> Result<i32, InterpError> {
        Ok(self.u32(i)? as i32)
    }

    fn u16(&self, i: usize) -> Result<u16, InterpError> {
        Ok(self.int(i, 16)? as u16)
    }

    fn i16(&self, i: usize) -> Result<i16, InterpError> {
        Ok(self.u16(i)? as i16)
    }

    fn u64(&self, i: usize) -> Result<u64, InterpError> {
        self.int(i, 64)
    }

    /// 32 bits with `abs`/`neg` on the sign bit (`v_mov_b32`, `v_cndmask_b32`).
    fn b32(&self, i: usize) -> Result<u32, InterpError> {
        let mut x = self.raw(i, 32)? as u32;
        let (abs, neg) = self.mods(i);
        if abs {
            x &= 0x7FFF_FFFF;
        }
        if neg {
            x ^= 0x8000_0000;
        }
        Ok(x)
    }

    fn f32(&self, i: usize) -> Result<f32, InterpError> {
        Ok(f32::from_bits(self.b32(i)?))
    }

    /// An f16 source, as the f32 of the same value.
    fn f16(&self, i: usize) -> Result<f32, InterpError> {
        let mut x = self.raw(i, 16)? as u16;
        let (abs, neg) = self.mods(i);
        if abs {
            x &= 0x7FFF;
        }
        if neg {
            x ^= 0x8000;
        }
        Ok(f16_to_f32(x))
    }

    fn f64(&self, i: usize) -> Result<f64, InterpError> {
        let mut x = self.raw_typed(i, 64, true)?;
        let (abs, neg) = self.mods(i);
        if abs {
            x &= !(1 << 63);
        }
        if neg {
            x ^= 1 << 63;
        }
        Ok(f64::from_bits(x))
    }

    /// Bit `lane` of a lane-mask source (carry-in, `v_cndmask_b32`).
    fn mask_bit(&self, i: usize) -> Result<bool, InterpError> {
        let mask = match self.operand(i)? {
            Operand::Scalar { code, dwords: 2 } => self.st.read_sgpr_u64(code),
            Operand::Scalar { code, .. } => u64::from(self.st.read_sgpr(code)),
            Operand::Const(c) => self.constant(c, 64)?,
            Operand::Literal(l) => u64::from(l),
            _ => return Err(self.unsupported("with a VGPR lane mask")),
        };
        Ok(mask >> self.lane & 1 != 0)
    }
}

impl Interpreter {
    pub(super) fn exec_valu(
        &mut self,
        name: &str,
        offset: usize,
        v: &Valu,
        packed: bool,
    ) -> Result<(), InterpError> {
        let unsupported = |what: &str| InterpError::UnsupportedInstruction {
            offset,
            mnemonic: format!("{name}{what}"),
        };
        let lanes = self.state.wave_width.lane_count();
        match name {
            "v_nop" | "v_pipeflush" | "v_clrexcp" => return Ok(()),
            "v_readfirstlane_b32"
            | "v_readlane_b32"
            | "v_writelane_b32"
            | "v_permlane16_b32"
            | "v_permlanex16_b32"
            | "v_movrels_b32"
            | "v_movreld_b32"
            | "v_movrelsd_b32"
            | "v_movrelsd_2_b32"
            | "v_swap_b32" => {
                if v.sdwa.is_some() || v.dpp.is_some() || v.neg != 0 || v.abs != 0 {
                    return Err(unsupported(" with modifiers"));
                }
                return self.exec_lane_move(name, offset, v);
            }
            _ => {}
        }
        if v.opsel != 0 && !packed && !is_16bit(name) && !name.starts_with("v_permlane") {
            return Err(unsupported(" with op_sel on a 32-bit opcode"));
        }
        let compare = name.starts_with("v_cmp");
        let mut outs = Vec::with_capacity(lanes as usize);
        let mut mask = 0u64;
        for lane in 0..lanes {
            if !self.state.lane_active(lane) {
                continue;
            }
            let src0 = dpp_src0(&self.state, v, lane, lanes).map_err(|e| unsupported(&e))?;
            if let Src0::Skip = src0 {
                continue;
            }
            let l = Lane {
                st: &self.state,
                v,
                lane,
                src0,
                half: None,
                name,
                offset,
            };
            let (out, flag) = if compare {
                (Out::Skip, Some(compare_lane(&l)?))
            } else if packed {
                (packed_lane(&l)?, None)
            } else {
                lane_op(&l)?
            };
            if flag == Some(true) {
                mask |= 1 << lane;
            }
            outs.push((lane, out));
        }
        // Writes, after every lane has read its sources.
        if let Some(Operand::Vector { reg, .. }) = v.dst {
            for (lane, out) in outs {
                let value = match out {
                    Out::Skip => continue,
                    Out::B64(x) => {
                        self.state.write_vgpr(reg, lane, x as u32)?;
                        self.state
                            .write_vgpr(offset_register(reg, 1)?, lane, (x >> 32) as u32)?;
                        continue;
                    }
                    Out::B32(x) => match v.sdwa {
                        Some(s) => {
                            sdwa_write(self.state.read_vgpr(reg, lane)?, x, s.dst_sel, s.dst_unused)
                        }
                        None => x,
                    },
                    Out::B16(x) => {
                        let old = self.state.read_vgpr(reg, lane)?;
                        match v.sdwa {
                            Some(s) => sdwa_write(old, u32::from(x), s.dst_sel, s.dst_unused),
                            // GFX10 keeps the other half of the destination.
                            None if bit(v.opsel, 3) => old & 0xFFFF | u32::from(x) << 16,
                            None => old & 0xFFFF_0000 | u32::from(x),
                        }
                    }
                };
                self.state.write_vgpr(reg, lane, value)?;
            }
        }
        // Lane masks: compare results, carry/borrow out. Inactive lanes give 0.
        let mask_dst = if compare { v.dst } else { v.carry };
        if compare && name.starts_with("v_cmpx") {
            self.state.exec = mask & self.state.wave_width.full_mask();
        }
        match mask_dst {
            Some(Operand::Scalar { code, dwords })
                if code != NULL && !(code == EXEC && name.starts_with("v_cmpx")) =>
            {
                if dwords == 1 {
                    self.state.write_sgpr(code, mask as u32);
                } else {
                    self.state.write_sgpr_u64(code, mask);
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Lane and register moves: `v_readlane`, `v_permlane16`, `v_movrel*`...
    fn exec_lane_move(&mut self, name: &str, offset: usize, v: &Valu) -> Result<(), InterpError> {
        let lanes = self.state.wave_width.lane_count();
        let unsupported = |what: &str| InterpError::UnsupportedInstruction {
            offset,
            mnemonic: format!("{name}{what}"),
        };
        let vreg = |op: Option<&Operand>| match op {
            Some(Operand::Vector { reg, .. }) => Ok(*reg),
            _ => Err(unsupported(" without a VGPR operand")),
        };
        let lane_select = |x: u32| x & (lanes - 1);
        match name {
            "v_readfirstlane_b32" => {
                let first = (0..lanes).find(|&l| self.state.lane_active(l)).unwrap_or(0);
                let val = self.eval_operand_lane(&v.src[0], first)?;
                self.write_scalar_dst(v.dst, val);
            }
            "v_readlane_b32" => {
                let sel = lane_select(self.eval_scalar_operand_u32(&v.src[1])?);
                let val = self.eval_operand_lane(&v.src[0], sel)?;
                self.write_scalar_dst(v.dst, val);
            }
            "v_writelane_b32" => {
                let val = self.eval_scalar_operand_u32(&v.src[0])?;
                let sel = lane_select(self.eval_scalar_operand_u32(&v.src[1])?);
                self.state.write_vgpr(vreg(v.dst.as_ref())?, sel, val)?;
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                // op_sel[0] fetch inactive (fi), op_sel[1] bound_ctrl.
                let (fi, bound_ctrl) = (bit(v.opsel, 0), bit(v.opsel, 1));
                let dst = vreg(v.dst.as_ref())?;
                let select = u64::from(self.eval_scalar_operand_u32(&v.src[1])?)
                    | u64::from(self.eval_scalar_operand_u32(&v.src[2])?) << 32;
                let src: Vec<u32> = (0..lanes)
                    .map(|l| self.eval_operand_lane(&v.src[0], l))
                    .collect::<Result<_, _>>()?;
                for l in 0..lanes {
                    if !self.state.lane_active(l) {
                        continue;
                    }
                    let row = (l & !15) ^ if name == "v_permlanex16_b32" { 16 } else { 0 };
                    let from = row + (select >> (4 * (l & 15)) & 15) as u32;
                    let val = if fi || self.state.lane_active(from) {
                        src[from as usize]
                    } else if bound_ctrl {
                        0
                    } else {
                        continue;
                    };
                    self.state.write_vgpr(dst, l, val)?;
                }
            }
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" => {
                let m0 = self.state.m0;
                let (src_add, dst_add) = match name {
                    "v_movrels_b32" => (m0, 0),
                    "v_movreld_b32" => (0, m0),
                    "v_movrelsd_b32" => (m0, m0),
                    _ => (m0 & 0x3FF, m0 >> 16 & 0x3FF),
                };
                let reg = |base: u8, add: u32| -> Result<u8, InterpError> {
                    u8::try_from(u32::from(base) + add).map_err(|_| {
                        InterpError::RegisterOutOfRange(format!("v{}", u32::from(base) + add))
                    })
                };
                let dst = reg(vreg(v.dst.as_ref())?, dst_add)?;
                for l in 0..lanes {
                    if !self.state.lane_active(l) {
                        continue;
                    }
                    let val = match v.src[0] {
                        Operand::Vector { reg: r, .. } => {
                            self.state.read_vgpr(reg(r, src_add)?, l)?
                        }
                        // Only movreld takes a non-VGPR source.
                        ref op if name == "v_movreld_b32" => self.eval_operand_lane(op, l)?,
                        _ => return Err(unsupported(" with a non-VGPR source")),
                    };
                    self.state.write_vgpr(dst, l, val)?;
                }
            }
            "v_swap_b32" => {
                let (a, b) = (vreg(v.dst.as_ref())?, vreg(v.src.first())?);
                for l in 0..lanes {
                    if self.state.lane_active(l) {
                        let (x, y) = (self.state.read_vgpr(a, l)?, self.state.read_vgpr(b, l)?);
                        self.state.write_vgpr(a, l, y)?;
                        self.state.write_vgpr(b, l, x)?;
                    }
                }
            }
            _ => unreachable!("not a lane move: {name}"),
        }
        Ok(())
    }
}

/// What src0 reads in `lane` under DPP.
fn dpp_src0(st: &MachineState, v: &Valu, lane: u32, lanes: u32) -> Result<Src0, String> {
    let Some(dpp) = v.dpp else {
        return Ok(Src0::Own);
    };
    let Some(Operand::Vector { reg, .. }) = v.src.first() else {
        return Err(" with DPP on a non-VGPR source".into());
    };
    let read = |from: u32| st.read_vgpr(*reg, from).map_err(|e| e.to_string());
    let valid = |from: u32, fi: bool| from < lanes && (fi || st.lane_active(from));
    match dpp {
        Dpp::Row {
            ctrl,
            row_mask,
            bank_mask,
            bound_ctrl,
            fi,
        } => {
            if !bit(row_mask, (lane >> 4) as usize) || !bit(bank_mask, (lane >> 2 & 3) as usize) {
                return Ok(Src0::Skip);
            }
            let (row, r) = (lane & !15, lane & 15);
            let n = u32::from(ctrl & 15);
            let from = match ctrl {
                0x000..=0x0FF => Some(lane & !3 | u32::from(ctrl) >> (2 * (lane & 3)) & 3),
                0x101..=0x10F => (r + n < 16).then_some(lane + n),
                0x111..=0x11F => (r >= n).then(|| lane - n),
                0x121..=0x12F => Some(row | (r + 16 - n) & 15),
                0x140 => Some(row | (15 - r)),
                0x141 => Some(lane & !7 | (7 - (lane & 7))),
                0x150..=0x15F => Some(row | n),
                0x160..=0x16F => Some(row | (r ^ n)),
                _ => return Err(format!(" with DPP control {ctrl:#x}")),
            };
            match from {
                Some(from) if valid(from, fi) => Ok(Src0::Value(read(from)?)),
                _ if bound_ctrl => Ok(Src0::Value(0)),
                _ => Ok(Src0::Skip),
            }
        }
        Dpp::Lanes { sel, fi } => {
            let from = lane & !7 | sel >> (3 * (lane & 7)) & 7;
            Ok(Src0::Value(if valid(from, fi) { read(from)? } else { 0 }))
        }
    }
}

/// SDWA source selection: a byte or word, zero- or sign-extended.
fn sdwa_select(x: u32, sel: u8, sext: bool) -> u32 {
    let (shift, width) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        _ => return x,
    };
    let field = x >> shift & ((1 << width) - 1);
    if sext && field >> (width - 1) & 1 != 0 {
        field | !((1 << width) - 1)
    } else {
        field
    }
}

/// SDWA destination: the result in the selected field; the rest zeroed,
/// sign-extended or kept.
fn sdwa_write(old: u32, x: u32, sel: u8, unused: u8) -> u32 {
    let (shift, width) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        _ => return x,
    };
    let field_mask = ((1u32 << width) - 1) << shift;
    let field = x << shift & field_mask;
    match unused {
        // Preserve.
        2 => old & !field_mask | field,
        // Sign-extend into the bits above the field.
        1 if x >> (width - 1) & 1 != 0 && shift + width < 32 => field | u32::MAX << (shift + width),
        _ => field,
    }
}

/// The f64 bits of inline float constant `c` (240-248).
pub(super) fn inline_f64(c: u8) -> u64 {
    [
        0x3FE0_0000_0000_0000u64,
        0xBFE0_0000_0000_0000,
        0x3FF0_0000_0000_0000,
        0xBFF0_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xC000_0000_0000_0000,
        0x4010_0000_0000_0000,
        0xC010_0000_0000_0000,
        0x3FC4_5F30_6DC9_C882,
    ][usize::from(c - 240)]
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1 << bits) - 1
    }
}

/// 16-bit opcodes, whose sources `op_sel` picks halves of.
fn is_16bit(name: &str) -> bool {
    name.split('_')
        .skip(2)
        .any(|t| matches!(t, "f16" | "i16" | "u16" | "b16"))
}

/// A compare (`v_cmp_*`, `v_cmpx_*`, `v_cmp_class_*`) in one lane.
fn compare_lane(l: &Lane) -> Result<bool, InterpError> {
    let mut parts = l.name.split('_').skip(1);
    let (Some(_), Some(op), Some(ty)) = (parts.next(), parts.next(), parts.next()) else {
        return Err(l.unsupported("(unknown compare)"));
    };
    if op == "class" {
        let x = match ty {
            "f16" => f64::from(l.f16(0)?),
            "f32" => f64::from(l.f32(0)?),
            _ => l.f64(0)?,
        };
        let quiet = match ty {
            "f16" => l.raw(0, 16)? >> 9 & 1 != 0,
            "f32" => l.raw(0, 32)? >> 22 & 1 != 0,
            _ => l.raw(0, 64)? >> 51 & 1 != 0,
        };
        let tiny = match ty {
            "f16" => x != 0.0 && x.abs() < 6.103_515_625e-5,
            "f32" => x != 0.0 && x.abs() < f64::from(f32::MIN_POSITIVE),
            _ => x.is_subnormal(),
        };
        let class = match () {
            _ if x.is_nan() && !quiet => 0,
            _ if x.is_nan() => 1,
            _ if x.is_infinite() => {
                if x < 0.0 {
                    2
                } else {
                    9
                }
            }
            _ if x == 0.0 => {
                if x.is_sign_negative() {
                    5
                } else {
                    6
                }
            }
            _ if tiny => {
                if x < 0.0 {
                    4
                } else {
                    7
                }
            }
            _ => {
                if x < 0.0 {
                    3
                } else {
                    8
                }
            }
        };
        return Ok(l.u32(1)? >> class & 1 != 0);
    }
    if let Some(float) = match ty {
        "f16" => Some((f64::from(l.f16(0)?), f64::from(l.f16(1)?))),
        "f32" => Some((f64::from(l.f32(0)?), f64::from(l.f32(1)?))),
        "f64" => Some((l.f64(0)?, l.f64(1)?)),
        _ => None,
    } {
        // Unordered (a NaN) fails every ordered test; the n* forms negate them.
        let o = float.0.partial_cmp(&float.1);
        let (lt, eq, gt) = (o == Some(Less), o == Some(Equal), o == Some(Greater));
        return Ok(match op {
            "f" => false,
            "lt" => lt,
            "eq" => eq,
            "le" => lt || eq,
            "gt" => gt,
            "lg" => lt || gt,
            "ge" => gt || eq,
            "o" => o.is_some(),
            "u" => o.is_none(),
            "nge" => !(gt || eq),
            "nlg" => !(lt || gt),
            "ngt" => !gt,
            "nle" => !(lt || eq),
            "neq" => !eq,
            "nlt" => !lt,
            "tru" => true,
            _ => return Err(l.unsupported("(unknown float compare)")),
        });
    }
    let (a, b): (i128, i128) = match ty {
        "i16" => (l.i16(0)?.into(), l.i16(1)?.into()),
        "u16" => (l.u16(0)?.into(), l.u16(1)?.into()),
        "i32" => (l.i32(0)?.into(), l.i32(1)?.into()),
        "u32" => (l.u32(0)?.into(), l.u32(1)?.into()),
        "i64" => ((l.u64(0)? as i64).into(), (l.u64(1)? as i64).into()),
        "u64" => (l.u64(0)?.into(), l.u64(1)?.into()),
        _ => return Err(l.unsupported("(unknown compare type)")),
    };
    Ok(match op {
        "f" => false,
        "lt" => a < b,
        "eq" => a == b,
        "le" => a <= b,
        "gt" => a > b,
        "ne" | "lg" => a != b,
        "ge" => a >= b,
        "t" => true,
        _ => return Err(l.unsupported("(unknown integer compare)")),
    })
}

/// A VOP3P packed opcode in one lane: each half on its own, or a mix/dot.
fn packed_lane(l: &Lane) -> Result<Out, InterpError> {
    let v = l.v;
    match l.name {
        "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => {
            // opsel_hi[i] set: an f16 from the half opsel[i] picks; else an f32.
            // neg_hi is the absolute value.
            let src = |i: usize| -> Result<f32, InterpError> {
                let mut x = if bit(v.opsel_hi, i) {
                    let bits = l.raw(i, 32)? as u32;
                    let raw = match l.operand(i)? {
                        Operand::Const(c) => l.constant(c, 16)? as u16,
                        _ if bit(v.opsel, i) => (bits >> 16) as u16,
                        _ => bits as u16,
                    };
                    f16_to_f32(raw)
                } else {
                    f32::from_bits(l.raw(i, 32)? as u32)
                };
                if bit(v.neg_hi, i) {
                    x = x.abs();
                }
                if bit(v.neg, i) {
                    x = -x;
                }
                Ok(x)
            };
            let r = clamp_f32(canon(src(0)?.mul_add(src(1)?, src(2)?)), v);
            return Ok(match l.name {
                "v_fma_mix_f32" => Out::B32(r.to_bits()),
                "v_fma_mixlo_f16" => Out::B32(
                    l.st.read_vgpr(dst_reg(l)?, l.lane)? & 0xFFFF_0000
                        | u32::from(f32_to_f16(r, false)),
                ),
                _ => Out::B32(
                    l.st.read_vgpr(dst_reg(l)?, l.lane)? & 0xFFFF
                        | u32::from(f32_to_f16(r, false)) << 16,
                ),
            });
        }
        n if n.starts_with("v_dot") => {
            if v.neg != 0 || v.neg_hi != 0 || v.clamp {
                return Err(l.unsupported("with modifiers"));
            }
            let (a, b) = (l.raw(0, 32)? as u32, l.raw(1, 32)? as u32);
            let field = |x: u32, i: u32, w: u32, signed: bool| -> i64 {
                let f = x >> (i * w) & ((1 << w) - 1);
                if signed && f >> (w - 1) & 1 != 0 {
                    i64::from(f) - (1i64 << w)
                } else {
                    i64::from(f)
                }
            };
            let dot = |w: u32, signed: bool| -> i64 {
                (0..32 / w)
                    .map(|i| field(a, i, w, signed) * field(b, i, w, signed))
                    .sum()
            };
            let c = l.raw(2, 32)? as u32;
            return Ok(Out::B32(match n {
                "v_dot2_f32_f16" => {
                    let h = |x: u32, i: u32| f64::from(f16_to_f32((x >> (16 * i)) as u16));
                    let sum = h(a, 0) * h(b, 0) + h(a, 1) * h(b, 1) + f64::from(f32::from_bits(c));
                    canon(sum as f32).to_bits()
                }
                "v_dot2_i32_i16" => (dot(16, true) + i64::from(c as i32)) as u32,
                "v_dot2_u32_u16" => (dot(16, false) + i64::from(c)) as u32,
                "v_dot4_i32_i8" => (dot(8, true) + i64::from(c as i32)) as u32,
                "v_dot4_u32_u8" => (dot(8, false) + i64::from(c)) as u32,
                "v_dot8_i32_i4" => (dot(4, true) + i64::from(c as i32)) as u32,
                "v_dot8_u32_u4" => (dot(4, false) + i64::from(c)) as u32,
                _ => return Err(l.unsupported("")),
            }));
        }
        _ => {}
    }
    let single = match l.name.strip_prefix("v_pk_") {
        Some("add_u16") => "v_add_nc_u16",
        Some("sub_u16") => "v_sub_nc_u16",
        Some("add_i16") => "v_add_nc_i16",
        Some("sub_i16") => "v_sub_nc_i16",
        Some(rest) => match rest {
            "mul_lo_u16" | "lshlrev_b16" | "lshrrev_b16" | "ashrrev_i16" | "max_i16"
            | "min_i16" | "max_u16" | "min_u16" | "mad_u16" | "mad_i16" | "fma_f16" | "add_f16"
            | "mul_f16" | "min_f16" | "max_f16" => {
                return halves(l, &format!("v_{rest}"));
            }
            _ => return Err(l.unsupported("")),
        },
        None => return Err(l.unsupported("")),
    };
    halves(l, single)
}

/// A packed opcode as its 16-bit form on each half.
fn halves(l: &Lane, single: &str) -> Result<Out, InterpError> {
    let mut out = 0u32;
    for hi in [false, true] {
        let half = Lane {
            half: Some(hi),
            name: single,
            ..*l
        };
        let (Out::B16(x), _) = lane_op(&half)? else {
            return Err(l.unsupported("(not a 16-bit result)"));
        };
        out |= u32::from(x) << (16 * u32::from(hi));
    }
    Ok(Out::B32(out))
}

fn dst_reg(l: &Lane) -> Result<u8, InterpError> {
    match l.v.dst {
        Some(Operand::Vector { reg, .. }) => Ok(reg),
        _ => Err(l.unsupported("without a VGPR destination")),
    }
}

/// `omod` then `clamp` on an f32 result.
fn clamp_f32(mut f: f32, v: &Valu) -> f32 {
    match v.omod {
        1 => f *= 2.0,
        2 => f *= 4.0,
        3 => f *= 0.5,
        _ => {}
    }
    if v.clamp {
        f = if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) };
    }
    f
}

fn clamp_f64(mut f: f64, v: &Valu) -> f64 {
    match v.omod {
        1 => f *= 2.0,
        2 => f *= 4.0,
        3 => f *= 0.5,
        _ => {}
    }
    if v.clamp {
        f = if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) };
    }
    f
}

/// The GPU's default NaN is positive (x86 makes 0xFFC00000).
fn canon(f: f32) -> f32 {
    if f.is_nan() && f.to_bits() == 0xFFC0_0000 {
        f32::from_bits(0x7FC0_0000)
    } else {
        f
    }
}

fn canon64(f: f64) -> f64 {
    if f.is_nan() && f.to_bits() == 0xFFF8_0000_0000_0000 {
        f64::from_bits(0x7FF8_0000_0000_0000)
    } else {
        f
    }
}

/// Denormals flushed to a zero of the same sign.
fn ftz(f: f32) -> f32 {
    if f.is_subnormal() {
        0.0f32.copysign(f)
    } else {
        f
    }
}

/// IEEE minNum with -0 < +0.
pub(super) fn min_f(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a < b || a == b && a.is_sign_negative() {
        a
    } else {
        b
    }
}

/// IEEE maxNum with +0 > -0.
pub(super) fn max_f(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        b
    } else if b.is_nan() || a > b || a == b && b.is_sign_negative() {
        a
    } else {
        b
    }
}

/// `v_med3_f*`: min3 when a source is NaN, else the middle value.
fn med3_f(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return min_f(min_f(a, b), c);
    }
    let max3 = max_f(max_f(a, b), c);
    if max3 == a {
        max_f(b, c)
    } else if max3 == b {
        max_f(a, c)
    } else {
        max_f(a, b)
    }
}

/// `x - floor(x)`, at most `below_one`, NaN for NaN and infinities.
fn fract_below(x: f32, below_one: f32) -> f32 {
    let r = x - x.floor();
    if r.is_nan() { r } else { r.min(below_one) }
}

/// The f32 of an IEEE half.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = if h >> 15 != 0 { -1.0f32 } else { 1.0 };
    let exp = h >> 10 & 0x1F;
    let man = u32::from(h & 0x3FF);
    match exp {
        0 => sign * man as f32 * 2f32.powi(-24),
        31 if man == 0 => sign * f32::INFINITY,
        31 => f32::from_bits(u32::from(h >> 15) << 31 | 0x7F80_0000 | man << 13),
        _ => f32::from_bits(u32::from(h >> 15) << 31 | (u32::from(exp) + 112) << 23 | man << 13),
    }
}

/// f32 to f16, rounding to nearest even or toward zero.
pub fn f32_to_f16(f: f32, toward_zero: bool) -> u16 {
    let sign = ((f.to_bits() >> 16) & 0x8000) as u16;
    if f.is_nan() {
        return sign | 0x7E00 | ((f.to_bits() >> 13) & 0x1FF) as u16;
    }
    let a = f64::from(f.abs());
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    if a == 0.0 {
        return sign;
    }
    let round = |x: f64| {
        if toward_zero {
            x.trunc()
        } else {
            x.round_ties_even()
        }
    };
    let e = ((a.to_bits() >> 52) as i32) - 1023;
    let overflow = if toward_zero {
        sign | 0x7BFF
    } else {
        sign | 0x7C00
    };
    if e < -14 {
        // Subnormal: multiples of 2^-24 (1024 becomes the smallest normal).
        return sign | round(a * 2f64.powi(24)) as u16;
    }
    let mut m = round(a / 2f64.powi(e - 10));
    let mut e = e;
    if m >= 2048.0 {
        m /= 2.0;
        e += 1;
    }
    if e > 15 {
        return overflow;
    }
    sign | ((e + 15) as u16) << 10 | (m as u16 - 1024)
}

fn sat_i16(x: i64) -> u16 {
    x.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16 as u16
}

fn sat_u16(x: i64) -> u16 {
    x.clamp(0, 0xFFFF) as u16
}

/// One lane of a VOP1/VOP2/VOP3 opcode (or a 16-bit half of a VOP3P one).
/// The flag is the lane's carry/borrow out.
fn lane_op(l: &Lane) -> Result<(Out, Option<bool>), InterpError> {
    let v = l.v;
    let f32r = |f: f32| Out::B32(clamp_f32(canon(f), v).to_bits());
    let f16r = |f: f32| Out::B16(f32_to_f16(clamp_f32(canon(f), v), false));
    let f64r = |f: f64| Out::B64(clamp_f64(canon64(f), v).to_bits());
    let int_clamp = v.clamp;
    let name = l.name;
    // Float opcodes on f32 / f16 sources, computed in f32.
    let unary_f = |f: fn(f32) -> f32| -> Result<(Out, Option<bool>), InterpError> {
        if name.ends_with("_f16") {
            none(f16r(f(l.f16(0)?)))
        } else {
            none(f32r(f(l.f32(0)?)))
        }
    };
    let src_f = |i: usize| -> Result<f32, InterpError> {
        if name.ends_with("_f16") {
            l.f16(i)
        } else {
            l.f32(i)
        }
    };
    let out_f = |f: f32| {
        if name.ends_with("_f16") {
            f16r(f)
        } else {
            f32r(f)
        }
    };
    match name {
        // Moves and selects.
        "v_mov_b32" => none(Out::B32(l.b32(0)?)),
        "v_cndmask_b32" => {
            let pick = if l.mask_bit(2)? { 1 } else { 0 };
            none(Out::B32(l.b32(pick)?))
        }
        // f32/f16 arithmetic.
        "v_add_f32" | "v_add_f16" => none(out_f(src_f(0)? + src_f(1)?)),
        "v_sub_f32" | "v_sub_f16" => none(out_f(src_f(0)? - src_f(1)?)),
        "v_subrev_f32" | "v_subrev_f16" => none(out_f(src_f(1)? - src_f(0)?)),
        "v_mul_f32" | "v_mul_f16" => none(out_f(src_f(0)? * src_f(1)?)),
        // DX9 rules: 0 * anything (NaN, inf) is +0. Denormals flushed.
        "v_mul_legacy_f32" => {
            let (a, b) = (ftz(l.f32(0)?), ftz(l.f32(1)?));
            none(f32r(if a == 0.0 || b == 0.0 {
                0.0
            } else {
                ftz(a * b)
            }))
        }
        "v_fma_f32" | "v_fma_f16" | "v_fmamk_f32" | "v_fmaak_f32" | "v_fmamk_f16"
        | "v_fmaak_f16" => none(out_f(src_f(0)?.mul_add(src_f(1)?, src_f(2)?))),
        "v_fmac_f32" | "v_fmac_f16" => {
            let acc = if name.ends_with("_f16") {
                f16_to_f32(l.st.read_vgpr(dst_reg(l)?, l.lane)? as u16)
            } else {
                f32::from_bits(l.st.read_vgpr(dst_reg(l)?, l.lane)?)
            };
            none(out_f(src_f(0)?.mul_add(src_f(1)?, acc)))
        }
        // Not fused: the product is rounded; denormals flushed.
        "v_mad_f32" | "v_madmk_f32" | "v_madak_f32" => {
            let (a, b, c) = (ftz(l.f32(0)?), ftz(l.f32(1)?), ftz(l.f32(2)?));
            none(f32r(ftz(ftz(a * b) + c)))
        }
        "v_mac_f32" => {
            let c = ftz(f32::from_bits(l.st.read_vgpr(dst_reg(l)?, l.lane)?));
            none(f32r(ftz(ftz(ftz(l.f32(0)?) * ftz(l.f32(1)?)) + c)))
        }
        "v_mad_f16" => {
            let p = f16_to_f32(f32_to_f16(l.f16(0)? * l.f16(1)?, false));
            none(f16r(p + l.f16(2)?))
        }
        "v_mad_legacy_f32" | "v_mac_legacy_f32" | "v_fma_legacy_f32" | "v_fmac_legacy_f32" => {
            let fused = name.contains("fma");
            let (a, b) = (l.f32(0)?, l.f32(1)?);
            let c = if name.contains("mac") {
                f32::from_bits(l.st.read_vgpr(dst_reg(l)?, l.lane)?)
            } else {
                l.f32(2)?
            };
            let r = if fused {
                if a == 0.0 || b == 0.0 {
                    0.0 + c
                } else {
                    a.mul_add(b, c)
                }
            } else {
                let (a, b, c) = (ftz(a), ftz(b), ftz(c));
                let p = if a == 0.0 || b == 0.0 {
                    0.0
                } else {
                    ftz(a * b)
                };
                ftz(p + c)
            };
            none(f32r(r))
        }
        "v_min_f32" | "v_min_f16" => none(out_f(min_f(src_f(0)?.into(), src_f(1)?.into()) as f32)),
        "v_max_f32" | "v_max_f16" => none(out_f(max_f(src_f(0)?.into(), src_f(1)?.into()) as f32)),
        "v_min3_f32" | "v_min3_f16" => none(out_f(min_f(
            min_f(src_f(0)?.into(), src_f(1)?.into()),
            src_f(2)?.into(),
        ) as f32)),
        "v_max3_f32" | "v_max3_f16" => none(out_f(max_f(
            max_f(src_f(0)?.into(), src_f(1)?.into()),
            src_f(2)?.into(),
        ) as f32)),
        "v_med3_f32" | "v_med3_f16" => {
            none(out_f(
                med3_f(src_f(0)?.into(), src_f(1)?.into(), src_f(2)?.into()) as f32,
            ))
        }
        "v_ldexp_f32" | "v_ldexp_f16" => {
            let e = if name.ends_with("_f16") {
                i64::from(l.i16(1)?)
            } else {
                i64::from(l.i32(1)?)
            };
            let scaled = f64::from(src_f(0)?) * 2f64.powi(e.clamp(-400, 400) as i32);
            none(out_f(scaled as f32))
        }
        "v_rcp_f32" | "v_rcp_iflag_f32" | "v_rcp_f16" => unary_f(|x| 1.0 / x),
        "v_rsq_f32" | "v_rsq_f16" => unary_f(|x| 1.0 / x.sqrt()),
        "v_sqrt_f32" | "v_sqrt_f16" => unary_f(f32::sqrt),
        "v_exp_f32" | "v_exp_f16" => unary_f(f32::exp2),
        "v_log_f32" | "v_log_f16" => unary_f(f32::log2),
        "v_sin_f32" | "v_sin_f16" => unary_f(|x| (x * std::f32::consts::TAU).sin()),
        "v_cos_f32" | "v_cos_f16" => unary_f(|x| (x * std::f32::consts::TAU).cos()),
        "v_floor_f32" | "v_floor_f16" => unary_f(f32::floor),
        "v_ceil_f32" | "v_ceil_f16" => unary_f(f32::ceil),
        "v_trunc_f32" | "v_trunc_f16" => unary_f(f32::trunc),
        "v_rndne_f32" | "v_rndne_f16" => unary_f(f32::round_ties_even),
        // x - floor(x), kept below 1.0; NaN (also for an infinity) stays NaN.
        "v_fract_f32" => unary_f(|x| fract_below(x, f32::from_bits(0x3F7F_FFFF))),
        "v_fract_f16" => unary_f(|x| fract_below(x, f16_to_f32(0x3BFF))),
        "v_frexp_mant_f32" => unary_f(|x| {
            if x.is_nan() || x.is_infinite() || x == 0.0 {
                x
            } else {
                let (m, _) = frexp(f64::from(x));
                m as f32
            }
        }),
        "v_frexp_exp_i32_f32" => {
            let x = l.f32(0)?;
            let e = if x.is_nan() || x.is_infinite() || x == 0.0 {
                0
            } else {
                frexp(f64::from(x)).1
            };
            none(Out::B32(e as u32))
        }
        "v_cubeid_f32" | "v_cubesc_f32" | "v_cubetc_f32" | "v_cubema_f32" => {
            let (x, y, z) = (l.f32(0)?, l.f32(1)?, l.f32(2)?);
            let z_major = z.abs() >= x.abs() && z.abs() >= y.abs();
            let y_major = !z_major && y.abs() >= x.abs();
            let r = match name {
                "v_cubeid_f32" if z_major => {
                    if z < 0.0 {
                        5.0
                    } else {
                        4.0
                    }
                }
                "v_cubeid_f32" if y_major => {
                    if y < 0.0 {
                        3.0
                    } else {
                        2.0
                    }
                }
                "v_cubeid_f32" => {
                    if x < 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                "v_cubesc_f32" if z_major => {
                    if z < 0.0 {
                        -x
                    } else {
                        x
                    }
                }
                "v_cubesc_f32" if y_major => x,
                "v_cubesc_f32" => {
                    if x < 0.0 {
                        z
                    } else {
                        -z
                    }
                }
                "v_cubetc_f32" if y_major => {
                    if y < 0.0 {
                        -z
                    } else {
                        z
                    }
                }
                "v_cubetc_f32" => -y,
                _ if z_major => 2.0 * z,
                _ if y_major => 2.0 * y,
                _ => 2.0 * x,
            };
            none(f32r(r))
        }
        // Conversions.
        "v_cvt_i32_f32" => none(Out::B32(l.f32(0)? as i32 as u32)),
        "v_cvt_u32_f32" => none(Out::B32(l.f32(0)? as u32)),
        "v_cvt_flr_i32_f32" => none(Out::B32(l.f32(0)?.floor() as i32 as u32)),
        "v_cvt_rpi_i32_f32" => none(Out::B32((l.f32(0)? + 0.5).floor() as i32 as u32)),
        "v_cvt_f32_i32" => none(f32r(l.i32(0)? as f32)),
        "v_cvt_f32_u32" => none(f32r(l.u32(0)? as f32)),
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" => {
            let byte = u32::from(name.as_bytes()[name.len() - 1] - b'0');
            none(f32r((l.u32(0)? >> (8 * byte) & 0xFF) as f32))
        }
        "v_cvt_f16_f32" => none(Out::B16(f32_to_f16(clamp_f32(canon(l.f32(0)?), v), false))),
        "v_cvt_f32_f16" => none(f32r(l.f16(0)?)),
        "v_cvt_f16_u16" => none(f16r(f32::from(l.u16(0)?))),
        "v_cvt_f16_i16" => none(f16r(f32::from(l.i16(0)?))),
        "v_cvt_u16_f16" => none(Out::B16(l.f16(0)? as u16)),
        "v_cvt_i16_f16" => none(Out::B16(l.f16(0)? as i16 as u16)),
        "v_cvt_pkrtz_f16_f32" => {
            let (a, b) = (clamp_f32(l.f32(0)?, v), clamp_f32(l.f32(1)?, v));
            none(Out::B32(
                u32::from(f32_to_f16(a, true)) | u32::from(f32_to_f16(b, true)) << 16,
            ))
        }
        "v_cvt_pknorm_i16_f32"
        | "v_cvt_pknorm_u16_f32"
        | "v_cvt_pknorm_i16_f16"
        | "v_cvt_pknorm_u16_f16" => {
            let signed = name.contains("_i16_");
            let norm = |x: f32| -> u16 {
                if signed {
                    (x.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16 as u16
                } else {
                    (x.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16
                }
            };
            none(Out::B32(
                u32::from(norm(src_f(0)?)) | u32::from(norm(src_f(1)?)) << 16,
            ))
        }
        "v_cvt_pk_u16_u32" => none(Out::B32(
            u32::from(sat_u16(l.u32(0)?.into())) | u32::from(sat_u16(l.u32(1)?.into())) << 16,
        )),
        "v_cvt_pk_i16_i32" => none(Out::B32(
            u32::from(sat_i16(l.i32(0)?.into())) | u32::from(sat_i16(l.i32(1)?.into())) << 16,
        )),
        "v_cvt_pk_u8_f32" => {
            let byte = (l.f32(0)?.round_ties_even().clamp(0.0, 255.0)) as u32;
            let shift = 8 * (l.u32(1)? & 3);
            none(Out::B32(l.u32(2)? & !(0xFF << shift) | byte << shift))
        }
        "v_pack_b32_f16" => {
            let half = |i: usize| -> Result<u32, InterpError> {
                Ok(u32::from(f32_to_f16(l.f16(i)?, false)))
            };
            none(Out::B32(half(0)? | half(1)? << 16))
        }
        "v_sat_pk_u8_i16" => {
            let x = l.u32(0)?;
            let sat = |h: u32| (h as u16 as i16).clamp(0, 255) as u32;
            none(Out::B16((sat(x) | sat(x >> 16) << 8) as u16))
        }
        // f64.
        "v_add_f64" => none(f64r(l.f64(0)? + l.f64(1)?)),
        "v_mul_f64" => none(f64r(l.f64(0)? * l.f64(1)?)),
        "v_fma_f64" => none(f64r(l.f64(0)?.mul_add(l.f64(1)?, l.f64(2)?))),
        "v_min_f64" => none(f64r(min_f(l.f64(0)?, l.f64(1)?))),
        "v_max_f64" => none(f64r(max_f(l.f64(0)?, l.f64(1)?))),
        "v_ldexp_f64" => none(f64r(ldexp64(l.f64(0)?, l.i32(1)?))),
        "v_rcp_f64" => none(f64r(1.0 / l.f64(0)?)),
        "v_rsq_f64" => none(f64r(1.0 / l.f64(0)?.sqrt())),
        "v_sqrt_f64" => none(f64r(l.f64(0)?.sqrt())),
        "v_floor_f64" => none(f64r(l.f64(0)?.floor())),
        "v_ceil_f64" => none(f64r(l.f64(0)?.ceil())),
        "v_trunc_f64" => none(f64r(l.f64(0)?.trunc())),
        "v_rndne_f64" => none(f64r(l.f64(0)?.round_ties_even())),
        "v_fract_f64" => {
            let x = l.f64(0)?;
            let r = x - x.floor();
            none(f64r(if r.is_nan() {
                r
            } else {
                r.min(f64::from_bits(0x3FEF_FFFF_FFFF_FFFF))
            }))
        }
        "v_cvt_f64_f32" => none(f64r(f64::from(l.f32(0)?))),
        "v_cvt_f32_f64" => none(f32r(l.f64(0)? as f32)),
        "v_cvt_f64_i32" => none(f64r(f64::from(l.i32(0)?))),
        "v_cvt_f64_u32" => none(f64r(f64::from(l.u32(0)?))),
        "v_cvt_i32_f64" => none(Out::B32(l.f64(0)? as i32 as u32)),
        "v_cvt_u32_f64" => none(Out::B32(l.f64(0)? as u32)),
        // 32-bit integer.
        "v_add_nc_u32" | "v_add_u32" => {
            let (a, b) = (l.u32(0)?, l.u32(1)?);
            none(Out::B32(if int_clamp {
                a.saturating_add(b)
            } else {
                a.wrapping_add(b)
            }))
        }
        "v_sub_nc_u32" | "v_sub_u32" | "v_subrev_nc_u32" | "v_subrev_u32" => {
            let (a, b) = (l.u32(0)?, l.u32(1)?);
            let (a, b) = if name.contains("rev") { (b, a) } else { (a, b) };
            none(Out::B32(if int_clamp {
                a.saturating_sub(b)
            } else {
                a.wrapping_sub(b)
            }))
        }
        "v_add_nc_i32" | "v_sub_nc_i32" => {
            let (a, b) = (l.i32(0)?, l.i32(1)?);
            let r = match (name == "v_add_nc_i32", int_clamp) {
                (true, true) => a.saturating_add(b),
                (true, false) => a.wrapping_add(b),
                (false, true) => a.saturating_sub(b),
                (false, false) => a.wrapping_sub(b),
            };
            none(Out::B32(r as u32))
        }
        "v_add_co_u32" | "v_add_co_ci_u32" => {
            let carry_in = u64::from(name.ends_with("_ci_u32") && l.mask_bit(2)?);
            let sum = u64::from(l.u32(0)?) + u64::from(l.u32(1)?) + carry_in;
            let r = if int_clamp {
                sum.min(u64::from(u32::MAX))
            } else {
                sum
            };
            Ok((Out::B32(r as u32), Some(sum >> 32 != 0)))
        }
        "v_sub_co_u32" | "v_subrev_co_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
            let borrow = u64::from(name.ends_with("_ci_u32") && l.mask_bit(2)?);
            let (a, b) = (u64::from(l.u32(0)?), u64::from(l.u32(1)?));
            let (a, b) = if name.contains("rev") { (b, a) } else { (a, b) };
            let under = a < b + borrow;
            let r = if int_clamp && under {
                0
            } else {
                a.wrapping_sub(b + borrow) as u32
            };
            Ok((Out::B32(r), Some(under)))
        }
        "v_mul_lo_u32" | "v_mul_lo_i32" => none(Out::B32(l.u32(0)?.wrapping_mul(l.u32(1)?))),
        "v_mul_hi_u32" => none(Out::B32(
            ((u64::from(l.u32(0)?) * u64::from(l.u32(1)?)) >> 32) as u32,
        )),
        "v_mul_hi_i32" => none(Out::B32(
            ((i64::from(l.i32(0)?) * i64::from(l.i32(1)?)) >> 32) as u32,
        )),
        "v_mul_u32_u24" | "v_mul_hi_u32_u24" | "v_mad_u32_u24" => {
            let p = u64::from(l.u32(0)? & 0xFF_FFFF) * u64::from(l.u32(1)? & 0xFF_FFFF);
            none(Out::B32(match name {
                "v_mul_hi_u32_u24" => (p >> 32) as u32,
                "v_mad_u32_u24" => (p as u32).wrapping_add(l.u32(2)?),
                _ => p as u32,
            }))
        }
        "v_mul_i32_i24" | "v_mul_hi_i32_i24" | "v_mad_i32_i24" => {
            let s24 = |x: u32| i64::from((x << 8) as i32 >> 8);
            let p = s24(l.u32(0)?) * s24(l.u32(1)?);
            none(Out::B32(match name {
                "v_mul_hi_i32_i24" => (p >> 32) as u32,
                "v_mad_i32_i24" => (p as u32).wrapping_add(l.u32(2)?),
                _ => p as u32,
            }))
        }
        "v_mad_u64_u32" | "v_mad_i64_i32" => {
            let r: i128 = if name == "v_mad_u64_u32" {
                i128::from(l.u32(0)?) * i128::from(l.u32(1)?) + i128::from(l.u64(2)?)
            } else {
                i128::from(l.i32(0)?) * i128::from(l.i32(1)?) + i128::from(l.u64(2)? as i64)
            };
            let carry = if name == "v_mad_u64_u32" {
                r >> 64 != 0
            } else {
                r != i128::from(r as i64)
            };
            Ok((Out::B64(r as u64), Some(carry)))
        }
        "v_and_b32" => none(Out::B32(l.u32(0)? & l.u32(1)?)),
        "v_or_b32" => none(Out::B32(l.u32(0)? | l.u32(1)?)),
        "v_xor_b32" => none(Out::B32(l.u32(0)? ^ l.u32(1)?)),
        "v_xnor_b32" => none(Out::B32(!(l.u32(0)? ^ l.u32(1)?))),
        "v_not_b32" => none(Out::B32(!l.u32(0)?)),
        "v_and_or_b32" => none(Out::B32(l.u32(0)? & l.u32(1)? | l.u32(2)?)),
        "v_or3_b32" => none(Out::B32(l.u32(0)? | l.u32(1)? | l.u32(2)?)),
        "v_xor3_b32" => none(Out::B32(l.u32(0)? ^ l.u32(1)? ^ l.u32(2)?)),
        "v_add3_u32" => none(Out::B32(
            l.u32(0)?.wrapping_add(l.u32(1)?).wrapping_add(l.u32(2)?),
        )),
        "v_xad_u32" => none(Out::B32((l.u32(0)? ^ l.u32(1)?).wrapping_add(l.u32(2)?))),
        "v_lshlrev_b32" => none(Out::B32(l.u32(1)? << (l.u32(0)? & 31))),
        "v_lshrrev_b32" => none(Out::B32(l.u32(1)? >> (l.u32(0)? & 31))),
        "v_ashrrev_i32" => none(Out::B32((l.i32(1)? >> (l.u32(0)? & 31)) as u32)),
        "v_lshlrev_b64" => none(Out::B64(l.u64(1)? << (l.u32(0)? & 63))),
        "v_lshrrev_b64" => none(Out::B64(l.u64(1)? >> (l.u32(0)? & 63))),
        "v_ashrrev_i64" => none(Out::B64(((l.u64(1)? as i64) >> (l.u32(0)? & 63)) as u64)),
        "v_lshl_add_u32" => none(Out::B32(
            (l.u32(0)? << (l.u32(1)? & 31)).wrapping_add(l.u32(2)?),
        )),
        "v_add_lshl_u32" => none(Out::B32(
            l.u32(0)?.wrapping_add(l.u32(1)?) << (l.u32(2)? & 31),
        )),
        "v_lshl_or_b32" => none(Out::B32(l.u32(0)? << (l.u32(1)? & 31) | l.u32(2)?)),
        "v_min_u32" => none(Out::B32(l.u32(0)?.min(l.u32(1)?))),
        "v_max_u32" => none(Out::B32(l.u32(0)?.max(l.u32(1)?))),
        "v_min_i32" => none(Out::B32(l.i32(0)?.min(l.i32(1)?) as u32)),
        "v_max_i32" => none(Out::B32(l.i32(0)?.max(l.i32(1)?) as u32)),
        "v_min3_u32" => none(Out::B32(l.u32(0)?.min(l.u32(1)?).min(l.u32(2)?))),
        "v_max3_u32" => none(Out::B32(l.u32(0)?.max(l.u32(1)?).max(l.u32(2)?))),
        "v_min3_i32" => none(Out::B32(l.i32(0)?.min(l.i32(1)?).min(l.i32(2)?) as u32)),
        "v_max3_i32" => none(Out::B32(l.i32(0)?.max(l.i32(1)?).max(l.i32(2)?) as u32)),
        "v_med3_u32" => {
            let mut s = [l.u32(0)?, l.u32(1)?, l.u32(2)?];
            s.sort_unstable();
            none(Out::B32(s[1]))
        }
        "v_med3_i32" => {
            let mut s = [l.i32(0)?, l.i32(1)?, l.i32(2)?];
            s.sort_unstable();
            none(Out::B32(s[1] as u32))
        }
        "v_bfe_u32" => {
            let (x, off, w) = (l.u32(0)?, l.u32(1)? & 31, l.u32(2)? & 31);
            none(Out::B32(if w == 0 {
                0
            } else {
                x >> off & (u32::MAX >> (32 - w))
            }))
        }
        "v_bfe_i32" => {
            let (x, off, w) = (l.u32(0)?, l.u32(1)? & 31, l.u32(2)? & 31);
            none(Out::B32(if w == 0 {
                0
            } else {
                ((x >> off) << (32 - w)) as i32 >> (32 - w)
            } as u32))
        }
        "v_bfi_b32" => {
            let m = l.u32(0)?;
            none(Out::B32(m & l.u32(1)? | !m & l.u32(2)?))
        }
        "v_bfm_b32" => {
            let width = l.u32(0)? & 31;
            none(Out::B32(((1u32 << width) - 1) << (l.u32(1)? & 31)))
        }
        "v_bfrev_b32" => none(Out::B32(l.u32(0)?.reverse_bits())),
        "v_bcnt_u32_b32" => none(Out::B32(l.u32(0)?.count_ones().wrapping_add(l.u32(1)?))),
        "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
            // Bits of src0 for the lanes below this one (lanes 0-31 / 32-63).
            let below = (1u64 << l.lane) - 1;
            let half = if name.contains("_lo_") {
                below as u32
            } else {
                (below >> 32) as u32
            };
            none(Out::B32(
                (l.u32(0)? & half).count_ones().wrapping_add(l.u32(1)?),
            ))
        }
        "v_ffbh_u32" => {
            let x = l.u32(0)?;
            none(Out::B32(if x == 0 { u32::MAX } else { x.leading_zeros() }))
        }
        "v_ffbl_b32" => {
            let x = l.u32(0)?;
            none(Out::B32(if x == 0 { u32::MAX } else { x.trailing_zeros() }))
        }
        "v_ffbh_i32" => {
            let x = l.i32(0)?;
            none(Out::B32(if x == 0 || x == -1 {
                u32::MAX
            } else if x < 0 {
                (!x).leading_zeros()
            } else {
                x.leading_zeros()
            }))
        }
        "v_alignbit_b32" => {
            let wide = u64::from(l.u32(0)?) << 32 | u64::from(l.u32(1)?);
            none(Out::B32((wide >> (l.u32(2)? & 31)) as u32))
        }
        "v_alignbyte_b32" => {
            let wide = u64::from(l.u32(0)?) << 32 | u64::from(l.u32(1)?);
            none(Out::B32((wide >> (8 * (l.u32(2)? & 3))) as u32))
        }
        "v_perm_b32" => {
            let wide = u64::from(l.u32(0)?) << 32 | u64::from(l.u32(1)?);
            let sel = l.u32(2)?;
            let byte = |s: u32| -> u32 {
                let sign = |b: u32| {
                    if wide >> (8 * b + 7) & 1 != 0 {
                        0xFF
                    } else {
                        0
                    }
                };
                match s {
                    0..=7 => (wide >> (8 * s) & 0xFF) as u32,
                    8 => sign(1),
                    9 => sign(3),
                    10 => sign(5),
                    11 => sign(7),
                    12 => 0,
                    _ => 0xFF,
                }
            };
            none(Out::B32(
                (0..4).map(|i| byte(sel >> (8 * i) & 0xFF) << (8 * i)).sum(),
            ))
        }
        "v_sad_u32" => none(Out::B32(
            l.u32(0)?.abs_diff(l.u32(1)?).wrapping_add(l.u32(2)?),
        )),
        "v_sad_u16" | "v_sad_u8" | "v_sad_hi_u8" => {
            let (a, b, w) = (
                l.u32(0)?,
                l.u32(1)?,
                if name == "v_sad_u16" { 16 } else { 8 },
            );
            let sum: u32 = (0..32 / w)
                .map(|i| (a >> (i * w) & ((1 << w) - 1)).abs_diff(b >> (i * w) & ((1 << w) - 1)))
                .sum();
            let sum = if name == "v_sad_hi_u8" {
                sum << 16
            } else {
                sum
            };
            none(Out::B32(sum.wrapping_add(l.u32(2)?)))
        }
        "v_msad_u8" => {
            let (a, b) = (l.u32(0)?, l.u32(1)?);
            let sum: u32 = (0..4)
                .filter(|i| b >> (8 * i) & 0xFF != 0)
                .map(|i| (a >> (8 * i) & 0xFF).abs_diff(b >> (8 * i) & 0xFF))
                .sum();
            none(Out::B32(sum.wrapping_add(l.u32(2)?)))
        }
        "v_lerp_u8" => {
            let (a, b, c) = (l.u32(0)?, l.u32(1)?, l.u32(2)?);
            let byte =
                |i: u32| ((a >> (8 * i) & 0xFF) + (b >> (8 * i) & 0xFF) + (c >> (8 * i) & 1)) >> 1;
            none(Out::B32((0..4).map(|i| byte(i) << (8 * i)).sum()))
        }
        "v_mad_u32_u16" => none(Out::B32(
            (u32::from(l.u16(0)?) * u32::from(l.u16(1)?)).wrapping_add(l.u32(2)?),
        )),
        "v_mad_i32_i16" => none(Out::B32(
            (i32::from(l.i16(0)?) * i32::from(l.i16(1)?)).wrapping_add(l.i32(2)?) as u32,
        )),
        // 16-bit integer.
        "v_add_nc_u16" | "v_sub_nc_u16" => {
            let (a, b) = (i64::from(l.u16(0)?), i64::from(l.u16(1)?));
            let r = if name.contains("add") { a + b } else { a - b };
            none(Out::B16(if int_clamp { sat_u16(r) } else { r as u16 }))
        }
        "v_add_nc_i16" | "v_sub_nc_i16" => {
            let (a, b) = (i64::from(l.i16(0)?), i64::from(l.i16(1)?));
            let r = if name.contains("add") { a + b } else { a - b };
            none(Out::B16(if int_clamp { sat_i16(r) } else { r as u16 }))
        }
        "v_mul_lo_u16" => none(Out::B16(l.u16(0)?.wrapping_mul(l.u16(1)?))),
        "v_lshlrev_b16" => none(Out::B16(l.u16(1)? << (l.u16(0)? & 15))),
        "v_lshrrev_b16" => none(Out::B16(l.u16(1)? >> (l.u16(0)? & 15))),
        "v_ashrrev_i16" => none(Out::B16((l.i16(1)? >> (l.u16(0)? & 15)) as u16)),
        "v_max_u16" => none(Out::B16(l.u16(0)?.max(l.u16(1)?))),
        "v_min_u16" => none(Out::B16(l.u16(0)?.min(l.u16(1)?))),
        "v_max_i16" => none(Out::B16(l.i16(0)?.max(l.i16(1)?) as u16)),
        "v_min_i16" => none(Out::B16(l.i16(0)?.min(l.i16(1)?) as u16)),
        "v_mad_u16" => {
            let r = i64::from(l.u16(0)?) * i64::from(l.u16(1)?) + i64::from(l.u16(2)?);
            none(Out::B16(if int_clamp { sat_u16(r) } else { r as u16 }))
        }
        "v_mad_i16" => {
            let r = i64::from(l.i16(0)?) * i64::from(l.i16(1)?) + i64::from(l.i16(2)?);
            none(Out::B16(if int_clamp { sat_i16(r) } else { r as u16 }))
        }
        "v_max3_u16" | "v_min3_u16" | "v_med3_u16" => {
            let mut s = [l.u16(0)?, l.u16(1)?, l.u16(2)?];
            s.sort_unstable();
            none(Out::B16(
                s[if name.contains("max") {
                    2
                } else if name.contains("min") {
                    0
                } else {
                    1
                }],
            ))
        }
        "v_max3_i16" | "v_min3_i16" | "v_med3_i16" => {
            let mut s = [l.i16(0)?, l.i16(1)?, l.i16(2)?];
            s.sort_unstable();
            none(Out::B16(
                s[if name.contains("max") {
                    2
                } else if name.contains("min") {
                    0
                } else {
                    1
                }] as u16,
            ))
        }
        _ => Err(InterpError::UnsupportedInstruction {
            offset: l.offset,
            mnemonic: name.to_owned(),
        }),
    }
}

fn none(o: Out) -> Result<(Out, Option<bool>), InterpError> {
    Ok((o, None))
}

/// x * 2^n with one rounding (bar a subnormal intermediate).
fn ldexp64(mut x: f64, n: i32) -> f64 {
    let mut n = n.clamp(-2200, 2200);
    while n > 1000 {
        x *= 2f64.powi(1000);
        n -= 1000;
    }
    while n < -1000 {
        x *= 2f64.powi(-1000);
        n += 1000;
    }
    x * 2f64.powi(n)
}

/// Mantissa in [0.5, 1) and exponent of a finite nonzero value.
fn frexp(x: f64) -> (f64, i32) {
    let (x, bias) = if x.is_subnormal() {
        (x * 2f64.powi(64), 64)
    } else {
        (x, 0)
    };
    let e = ((x.to_bits() >> 52) & 0x7FF) as i32 - 1022;
    let m = f64::from_bits(x.to_bits() & !(0x7FF << 52) | 1022 << 52);
    (m, e - bias)
}
