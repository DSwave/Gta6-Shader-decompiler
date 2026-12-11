//! Memory instructions: LDS (DS), FLAT/GLOBAL, MUBUF and SMEM.
//!
//! Every lane computes its address and runs its access in lane order, so
//! atomics from several lanes to one address serialize lowest lane first.
//! FLAT addresses are treated as global virtual addresses (no LDS or scratch
//! aperture); scratch, GDS, formatted buffer accesses, swizzled buffers and
//! the LDS-return forms are reported as unsupported.

use super::valu::{max_f, min_f};
use super::{
    InterpError, Interpreter, MemoryAccessEvent, MemorySpace, NULL, Operand, offset_register,
};

/// A read-modify-write operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Atomic {
    Add,
    Sub,
    Rsub,
    /// Subtract, clamped at 0 (`*_atomic_csub`).
    Csub,
    Inc,
    Dec,
    MinS,
    MaxS,
    MinU,
    MaxU,
    MinF,
    MaxF,
    AddF,
    And,
    Or,
    Xor,
    /// `(old & ~mask) | src`.
    Mskor,
    Swap,
    CmpSwap,
    CmpSwapF,
}

/// What a vector memory opcode does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    /// `bytes` loaded; sub-dword loads sign- or zero-extend, or with `d16`
    /// write the low (`Some(false)`) or high (`Some(true)`) half.
    Load {
        bytes: usize,
        signed: bool,
        d16: Option<bool>,
    },
    /// `bytes` stored; `d16_hi` stores from bits 16 and up.
    Store {
        bytes: usize,
        d16_hi: bool,
    },
    Atomic(Atomic, u32),
}

/// The access of a FLAT/GLOBAL/MUBUF opcode, from its name after the prefix.
fn vmem_access(op: &str) -> Option<Access> {
    let load = |bytes, signed, d16| Some(Access::Load { bytes, signed, d16 });
    let store = |bytes, d16_hi| Some(Access::Store { bytes, d16_hi });
    match op {
        "load_ubyte" => load(1, false, None),
        "load_sbyte" => load(1, true, None),
        "load_ushort" => load(2, false, None),
        "load_sshort" => load(2, true, None),
        "load_dword" => load(4, false, None),
        "load_dwordx2" => load(8, false, None),
        "load_dwordx3" => load(12, false, None),
        "load_dwordx4" => load(16, false, None),
        "load_ubyte_d16" => load(1, false, Some(false)),
        "load_ubyte_d16_hi" => load(1, false, Some(true)),
        "load_sbyte_d16" => load(1, true, Some(false)),
        "load_sbyte_d16_hi" => load(1, true, Some(true)),
        "load_short_d16" => load(2, false, Some(false)),
        "load_short_d16_hi" => load(2, false, Some(true)),
        "store_byte" => store(1, false),
        "store_byte_d16_hi" => store(1, true),
        "store_short" => store(2, false),
        "store_short_d16_hi" => store(2, true),
        "store_dword" => store(4, false),
        "store_dwordx2" => store(8, false),
        "store_dwordx3" => store(12, false),
        "store_dwordx4" => store(16, false),
        _ => {
            let atomic = op.strip_prefix("atomic_")?;
            let (base, bits) = match atomic.strip_suffix("_x2") {
                Some(b) => (b, 64),
                None => (atomic, 32),
            };
            let a = match base {
                "swap" => Atomic::Swap,
                "cmpswap" => Atomic::CmpSwap,
                "fcmpswap" => Atomic::CmpSwapF,
                "add" => Atomic::Add,
                "sub" => Atomic::Sub,
                "csub" => Atomic::Csub,
                "smin" => Atomic::MinS,
                "umin" => Atomic::MinU,
                "smax" => Atomic::MaxS,
                "umax" => Atomic::MaxU,
                "and" => Atomic::And,
                "or" => Atomic::Or,
                "xor" => Atomic::Xor,
                "inc" => Atomic::Inc,
                "dec" => Atomic::Dec,
                "fmin" => Atomic::MinF,
                "fmax" => Atomic::MaxF,
                _ => return None,
            };
            Some(Access::Atomic(a, bits))
        }
    }
}

/// A DS atomic (`ds_add_u32`, `ds_min_rtn_f64`, `ds_cmpst_b32`...).
fn ds_atomic(name: &str) -> Option<(Atomic, u32)> {
    let rest = name.strip_prefix("ds_")?;
    let (op, ty) = rest.rsplit_once('_')?;
    let op = op.strip_suffix("_rtn").unwrap_or(op);
    let bits = match &ty[1..] {
        "32" => 32,
        "64" => 64,
        _ => return None,
    };
    let kind = ty.as_bytes()[0];
    let a = match (op, kind) {
        ("add", b'f') => Atomic::AddF,
        ("add", _) => Atomic::Add,
        ("sub", _) => Atomic::Sub,
        ("rsub", _) => Atomic::Rsub,
        ("inc", _) => Atomic::Inc,
        ("dec", _) => Atomic::Dec,
        ("min", b'i') => Atomic::MinS,
        ("max", b'i') => Atomic::MaxS,
        ("min", b'u') => Atomic::MinU,
        ("max", b'u') => Atomic::MaxU,
        ("min", b'f') => Atomic::MinF,
        ("max", b'f') => Atomic::MaxF,
        ("and", _) => Atomic::And,
        ("or", _) => Atomic::Or,
        ("xor", _) => Atomic::Xor,
        ("mskor", _) => Atomic::Mskor,
        ("wrxchg", _) => Atomic::Swap,
        ("cmpst", b'f') => Atomic::CmpSwapF,
        ("cmpst", _) => Atomic::CmpSwap,
        _ => return None,
    };
    Some((a, bits))
}

/// The new memory value of atomic `a` on `bits`-wide values. `aux` is the
/// compare value (compare-swap) or the mask (`Mskor`).
fn atomic_apply(a: Atomic, bits: u32, old: u64, src: u64, aux: u64) -> u64 {
    let mask = if bits == 64 { u64::MAX } else { 0xFFFF_FFFF };
    let signed = |x: u64| {
        if bits == 64 {
            x as i64
        } else {
            i64::from(x as u32 as i32)
        }
    };
    let float = |x: u64| {
        if bits == 64 {
            f64::from_bits(x)
        } else {
            f64::from(f32::from_bits(x as u32))
        }
    };
    let unfloat = |f: f64| {
        if bits == 64 {
            f.to_bits()
        } else {
            u64::from((f as f32).to_bits())
        }
    };
    let r = match a {
        Atomic::Add => old.wrapping_add(src),
        Atomic::Sub => old.wrapping_sub(src),
        Atomic::Rsub => src.wrapping_sub(old),
        Atomic::Csub => old.saturating_sub(src),
        Atomic::Inc => {
            if old >= src {
                0
            } else {
                old + 1
            }
        }
        Atomic::Dec => {
            if old == 0 || old > src {
                src
            } else {
                old - 1
            }
        }
        Atomic::MinS => {
            if signed(old) <= signed(src) {
                old
            } else {
                src
            }
        }
        Atomic::MaxS => {
            if signed(old) >= signed(src) {
                old
            } else {
                src
            }
        }
        Atomic::MinU => old.min(src),
        Atomic::MaxU => old.max(src),
        Atomic::MinF => unfloat(min_f(float(old), float(src))),
        Atomic::MaxF => unfloat(max_f(float(old), float(src))),
        Atomic::AddF => unfloat(float(old) + float(src)),
        Atomic::And => old & src,
        Atomic::Or => old | src,
        Atomic::Xor => old ^ src,
        Atomic::Mskor => old & !aux | src,
        Atomic::Swap => src,
        Atomic::CmpSwap => {
            if old == aux {
                src
            } else {
                old
            }
        }
        #[allow(clippy::float_cmp)]
        Atomic::CmpSwapF => {
            if float(old) == float(aux) {
                src
            } else {
                old
            }
        }
    };
    r & mask
}

/// `bytes` (at most 8) little-endian bytes of `data` at `off`, or `None` out of range.
fn lds_get(lds: &[u8], off: u64, bytes: usize) -> Option<u64> {
    let off = usize::try_from(off).ok()?;
    let s = lds.get(off..off.checked_add(bytes)?)?;
    Some(s.iter().rev().fold(0u64, |a, &b| a << 8 | u64::from(b)))
}

fn lds_put(lds: &mut [u8], off: u64, bytes: usize, val: u64) -> Option<()> {
    let off = usize::try_from(off).ok()?;
    let s = lds.get_mut(off..off.checked_add(bytes)?)?;
    for (i, b) in s.iter_mut().enumerate() {
        *b = (val >> (8 * i)) as u8;
    }
    Some(())
}

fn vreg(op: Option<&Operand>) -> Option<u8> {
    match op {
        Some(Operand::Vector { reg, .. }) => Some(*reg),
        _ => None,
    }
}

impl Interpreter {
    fn mem_unsupported(&self, offset: usize, what: impl Into<String>) -> InterpError {
        InterpError::UnsupportedInstruction {
            offset,
            mnemonic: what.into(),
        }
    }

    fn read_vgpr_bits(&self, reg: u8, lane: u32, bits: u32) -> Result<u64, InterpError> {
        let lo = u64::from(self.state.read_vgpr(reg, lane)?);
        Ok(if bits == 64 {
            lo | u64::from(self.state.read_vgpr(offset_register(reg, 1)?, lane)?) << 32
        } else {
            lo
        })
    }

    fn write_vgpr_bits(
        &mut self,
        reg: u8,
        lane: u32,
        bits: u32,
        val: u64,
    ) -> Result<(), InterpError> {
        self.state.write_vgpr(reg, lane, val as u32)?;
        if bits == 64 {
            self.state
                .write_vgpr(offset_register(reg, 1)?, lane, (val >> 32) as u32)?;
        }
        Ok(())
    }

    fn log_access(
        &mut self,
        offset: usize,
        space: MemorySpace,
        addr: u64,
        bytes: usize,
        is_write: bool,
    ) {
        self.state.mem_log.push(MemoryAccessEvent {
            step: self.state.steps,
            offset,
            space,
            addr,
            bytes,
            is_write,
            active_lanes: self.state.exec,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_ds(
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
        let offset16 = u64::from(u16::from_le_bytes([offset0, offset1]));
        let unsupported = |s: &Self| s.mem_unsupported(offset_pc, name);
        match name {
            "ds_nop" => return Ok(()),
            "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32" => {
                return self.exec_ds_lanes(name, offset_pc, dst, addr, data, offset16);
            }
            _ => {}
        }
        let addr_reg = vreg(addr.as_ref()).ok_or_else(|| unsupported(self))?;
        let oob = |addr: u64, bytes: usize| InterpError::InvalidMemoryAccess {
            space: MemorySpace::GroupSharedLds,
            op: name.to_owned(),
            addr,
            bytes,
            reason: "LDS access out of bounds".into(),
        };
        let atomic = ds_atomic(name);
        for l in 0..lanes {
            if !self.state.lane_active(l) {
                continue;
            }
            let a = u64::from(self.state.read_vgpr(addr_reg, l)?);
            if let Some(rest) = name
                .strip_prefix("ds_read2")
                .or_else(|| name.strip_prefix("ds_write2"))
            {
                // ds_read2[st64]_b32/b64, ds_write2[st64]_b32/b64.
                let (st64, ty) = match rest.strip_prefix("st64") {
                    Some(t) => (true, t),
                    None => (false, rest),
                };
                let bytes: usize = match ty {
                    "_b32" => 4,
                    "_b64" => 8,
                    _ => return Err(unsupported(self)),
                };
                let unit = bytes as u64 * if st64 { 64 } else { 1 };
                let bits = bytes as u32 * 8;
                let addrs = [a + u64::from(offset0) * unit, a + u64::from(offset1) * unit];
                if name.starts_with("ds_read2") {
                    let reg = vreg(dst.as_ref()).ok_or_else(|| unsupported(self))?;
                    for (i, &at) in addrs.iter().enumerate() {
                        let v =
                            lds_get(&self.state.lds, at, bytes).ok_or_else(|| oob(at, bytes))?;
                        let r = offset_register(reg, (i * bytes / 4) as u8)?;
                        self.write_vgpr_bits(r, l, bits, v)?;
                    }
                } else {
                    for (i, &at) in addrs.iter().enumerate() {
                        let reg = vreg(data.get(i)).ok_or_else(|| unsupported(self))?;
                        let v = self.read_vgpr_bits(reg, l, bits)?;
                        lds_put(&mut self.state.lds, at, bytes, v).ok_or_else(|| oob(at, bytes))?;
                    }
                }
                self.log_access(
                    offset_pc,
                    MemorySpace::GroupSharedLds,
                    addrs[0],
                    2 * bytes,
                    name.starts_with("ds_write"),
                );
                continue;
            }
            let at = a + offset16;
            if let Some((op, bits)) = atomic {
                let bytes = bits as usize / 8;
                let operand = |s: &Self, i: usize| -> Result<u64, InterpError> {
                    let reg = vreg(data.get(i)).ok_or_else(|| unsupported(s))?;
                    s.read_vgpr_bits(reg, l, bits)
                };
                // cmpst: DATA0 is the compare value, DATA1 the new one;
                // mskor: DATA0 the mask, DATA1 the bits.
                let (src, aux) = match op {
                    Atomic::CmpSwap | Atomic::CmpSwapF | Atomic::Mskor => {
                        (operand(self, 1)?, operand(self, 0)?)
                    }
                    _ => (operand(self, 0)?, 0),
                };
                let old = lds_get(&self.state.lds, at, bytes).ok_or_else(|| oob(at, bytes))?;
                lds_put(
                    &mut self.state.lds,
                    at,
                    bytes,
                    atomic_apply(op, bits, old, src, aux),
                )
                .ok_or_else(|| oob(at, bytes))?;
                if let Some(reg) = vreg(dst.as_ref()) {
                    self.write_vgpr_bits(reg, l, bits, old)?;
                }
                self.log_access(offset_pc, MemorySpace::GroupSharedLds, at, bytes, true);
                continue;
            }
            let (load, bytes, signed, d16): (bool, usize, bool, Option<bool>) = match name {
                "ds_read_b32" => (true, 4, false, None),
                "ds_read_b64" => (true, 8, false, None),
                "ds_read_b96" => (true, 12, false, None),
                "ds_read_b128" => (true, 16, false, None),
                "ds_read_u8" => (true, 1, false, None),
                "ds_read_i8" => (true, 1, true, None),
                "ds_read_u16" => (true, 2, false, None),
                "ds_read_i16" => (true, 2, true, None),
                "ds_read_u8_d16" => (true, 1, false, Some(false)),
                "ds_read_u8_d16_hi" => (true, 1, false, Some(true)),
                "ds_read_i8_d16" => (true, 1, true, Some(false)),
                "ds_read_i8_d16_hi" => (true, 1, true, Some(true)),
                "ds_read_u16_d16" => (true, 2, false, Some(false)),
                "ds_read_u16_d16_hi" => (true, 2, false, Some(true)),
                "ds_write_b8" => (false, 1, false, None),
                "ds_write_b16" => (false, 2, false, None),
                "ds_write_b32" => (false, 4, false, None),
                "ds_write_b64" => (false, 8, false, None),
                "ds_write_b96" => (false, 12, false, None),
                "ds_write_b128" => (false, 16, false, None),
                "ds_write_b8_d16_hi" => (false, 1, false, Some(true)),
                "ds_write_b16_d16_hi" => (false, 2, false, Some(true)),
                _ => return Err(unsupported(self)),
            };
            if load {
                let reg = vreg(dst.as_ref()).ok_or_else(|| unsupported(self))?;
                if bytes >= 4 {
                    for w in 0..bytes / 4 {
                        let at = at + 4 * w as u64;
                        let v = lds_get(&self.state.lds, at, 4).ok_or_else(|| oob(at, 4))?;
                        self.state
                            .write_vgpr(offset_register(reg, w as u8)?, l, v as u32)?;
                    }
                } else {
                    let v = lds_get(&self.state.lds, at, bytes).ok_or_else(|| oob(at, bytes))?;
                    let old = self.state.read_vgpr(reg, l)?;
                    self.state
                        .write_vgpr(reg, l, narrow_load(v, bytes, signed, d16, old))?;
                }
            } else {
                let reg = vreg(data.first()).ok_or_else(|| unsupported(self))?;
                if bytes >= 4 {
                    for w in 0..bytes / 4 {
                        let at = at + 4 * w as u64;
                        let v = self.state.read_vgpr(offset_register(reg, w as u8)?, l)?;
                        lds_put(&mut self.state.lds, at, 4, u64::from(v))
                            .ok_or_else(|| oob(at, 4))?;
                    }
                } else {
                    let v = self.state.read_vgpr(reg, l)? >> if d16 == Some(true) { 16 } else { 0 };
                    lds_put(&mut self.state.lds, at, bytes, u64::from(v))
                        .ok_or_else(|| oob(at, bytes))?;
                }
            }
            self.log_access(offset_pc, MemorySpace::GroupSharedLds, at, bytes, !load);
        }
        Ok(())
    }

    /// `ds_swizzle_b32`, `ds_bpermute_b32` and `ds_permute_b32`. These go
    /// through the LDS crossbar without touching LDS memory. A lane that
    /// reads an inactive lane gets 0. In wave64 the permutes stay within each
    /// half of 32 lanes (GFX10 behaviour), with lane = address bits 6:2.
    fn exec_ds_lanes(
        &mut self,
        name: &str,
        offset_pc: usize,
        dst: Option<Operand>,
        addr: Option<Operand>,
        data: &[Operand],
        offset16: u64,
    ) -> Result<(), InterpError> {
        let lanes = self.state.wave_width.lane_count();
        let unsupported =
            |s: &Self, what: &str| s.mem_unsupported(offset_pc, format!("{name}{what}"));
        let dst = vreg(dst.as_ref()).ok_or_else(|| unsupported(self, " without a destination"))?;
        // ds_swizzle_b32 reads the VGPR in its ADDR field; the permutes read DATA0.
        let src = if name == "ds_swizzle_b32" {
            vreg(addr.as_ref())
        } else {
            vreg(data.first())
        }
        .ok_or_else(|| unsupported(self, " without a source"))?;
        let value = |s: &Self, l: u32| -> Result<u32, InterpError> {
            if s.state.lane_active(l) {
                s.state.read_vgpr(src, l)
            } else {
                Ok(0)
            }
        };
        let lane_of = |l: u32, a: u32| (l & !31) | (a.wrapping_add(offset16 as u32) >> 2 & 31);
        let mut out = vec![None; lanes as usize];
        match name {
            "ds_swizzle_b32" => {
                let off = offset16 as u32;
                for l in (0..lanes).filter(|&l| self.state.lane_active(l)) {
                    let from = if off & 0x8000 == 0 {
                        // Bitmask mode, within 32 lanes.
                        let (and, or, xor) = (off & 31, off >> 5 & 31, off >> 10 & 31);
                        (l & !31) | ((l & 31 & and | or) ^ xor)
                    } else if off & 0xFF00 == 0x8000 {
                        // Quad permute.
                        (l & !3) | off >> (2 * (l & 3)) & 3
                    } else {
                        return Err(unsupported(
                            self,
                            &format!(" with offset {off:#x} (rotate/FFT mode)"),
                        ));
                    };
                    out[l as usize] = Some(value(self, from)?);
                }
            }
            "ds_bpermute_b32" => {
                let a =
                    vreg(addr.as_ref()).ok_or_else(|| unsupported(self, " without an address"))?;
                for l in (0..lanes).filter(|&l| self.state.lane_active(l)) {
                    let from = lane_of(l, self.state.read_vgpr(a, l)?);
                    out[l as usize] = Some(value(self, from)?);
                }
            }
            _ => {
                // ds_permute_b32: each active lane sends its value to a lane;
                // lanes nobody sends to read 0, the highest sender wins.
                let a =
                    vreg(addr.as_ref()).ok_or_else(|| unsupported(self, " without an address"))?;
                let mut sent = vec![0u32; lanes as usize];
                for l in (0..lanes).filter(|&l| self.state.lane_active(l)) {
                    let to = lane_of(l, self.state.read_vgpr(a, l)?);
                    sent[to as usize] = self.state.read_vgpr(src, l)?;
                }
                for l in (0..lanes).filter(|&l| self.state.lane_active(l)) {
                    out[l as usize] = Some(sent[l as usize]);
                }
            }
        }
        for (l, v) in out.into_iter().enumerate() {
            if let Some(v) = v {
                self.state.write_vgpr(dst, l as u32, v)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_flat(
        &mut self,
        name: &str,
        offset_pc: usize,
        dst: Option<Operand>,
        addr: Option<Operand>,
        data: Option<Operand>,
        saddr: Option<Operand>,
        offset: i16,
    ) -> Result<(), InterpError> {
        let op = name
            .strip_prefix("global_")
            .or_else(|| name.strip_prefix("flat_"))
            .ok_or_else(|| {
                self.mem_unsupported(offset_pc, format!("{name} (no scratch memory)"))
            })?;
        let access = vmem_access(op).ok_or_else(|| self.mem_unsupported(offset_pc, name))?;
        let addr_reg = vreg(addr.as_ref()).ok_or_else(|| self.mem_unsupported(offset_pc, name))?;
        let sbase = match saddr {
            Some(Operand::Scalar { code, .. }) if code != NULL => {
                Some(self.state.read_sgpr_u64(code))
            }
            _ => None,
        };
        let lanes = self.state.wave_width.lane_count();
        for l in 0..lanes {
            if !self.state.lane_active(l) {
                continue;
            }
            // With an SGPR base the VGPR is a 32-bit offset, else a 64-bit address.
            let va = match sbase {
                Some(base) => base.wrapping_add(u64::from(self.state.read_vgpr(addr_reg, l)?)),
                None => self.read_vgpr_bits(addr_reg, l, 64)?,
            }
            .wrapping_add_signed(i64::from(offset));
            self.vmem_lane(
                MemorySpace::GlobalVirtualAddress,
                offset_pc,
                access,
                l,
                va,
                dst,
                data,
                &|_, _| false,
            )?;
        }
        Ok(())
    }

    /// One lane of a vector memory access at `va`. `ret` receives loads and
    /// returned atomic values; `data` holds stores and atomic operands.
    /// `oob(byte, size)` says whether those bytes of the access are out of
    /// range: such loads read 0, such stores and atomics do nothing.
    #[allow(clippy::too_many_arguments)]
    fn vmem_lane(
        &mut self,
        space: MemorySpace,
        offset_pc: usize,
        access: Access,
        lane: u32,
        va: u64,
        ret: Option<Operand>,
        data: Option<Operand>,
        oob: &dyn Fn(u64, usize) -> bool,
    ) -> Result<(), InterpError> {
        let missing =
            |s: &Self| s.mem_unsupported(offset_pc, "memory access without its VGPR operand");
        match access {
            Access::Load { bytes, signed, d16 } => {
                let reg = vreg(ret.as_ref());
                if bytes >= 4 {
                    for w in 0..bytes / 4 {
                        let at = 4 * w as u64;
                        let v = if oob(at, 4) {
                            0
                        } else {
                            self.state.vmem.read_bytes(space, va + at, 4)? as u32
                        };
                        if let Some(reg) = reg {
                            self.state
                                .write_vgpr(offset_register(reg, w as u8)?, lane, v)?;
                        }
                    }
                } else {
                    let v = if oob(0, bytes) {
                        0
                    } else {
                        self.state.vmem.read_bytes(space, va, bytes)?
                    };
                    if let Some(reg) = reg {
                        let old = self.state.read_vgpr(reg, lane)?;
                        self.state.write_vgpr(
                            reg,
                            lane,
                            narrow_load(v, bytes, signed, d16, old),
                        )?;
                    }
                }
                self.log_access(offset_pc, space, va, bytes, false);
            }
            Access::Store { bytes, d16_hi } => {
                let reg = vreg(data.as_ref()).ok_or_else(|| missing(self))?;
                if bytes >= 4 {
                    for w in 0..bytes / 4 {
                        let at = 4 * w as u64;
                        if !oob(at, 4) {
                            let v = self.state.read_vgpr(offset_register(reg, w as u8)?, lane)?;
                            self.state
                                .vmem
                                .write_bytes(space, va + at, 4, u64::from(v))?;
                        }
                    }
                } else if !oob(0, bytes) {
                    let v = self.state.read_vgpr(reg, lane)? >> if d16_hi { 16 } else { 0 };
                    self.state
                        .vmem
                        .write_bytes(space, va, bytes, u64::from(v))?;
                }
                self.log_access(offset_pc, space, va, bytes, true);
            }
            Access::Atomic(op, bits) => {
                let reg = vreg(data.as_ref()).ok_or_else(|| missing(self))?;
                let bytes = bits as usize / 8;
                let src = self.read_vgpr_bits(reg, lane, bits)?;
                // Compare-swap data is [new, compare].
                let aux = if matches!(op, Atomic::CmpSwap | Atomic::CmpSwapF) {
                    self.read_vgpr_bits(offset_register(reg, (bits / 32) as u8)?, lane, bits)?
                } else {
                    0
                };
                let old = if oob(0, bytes) {
                    0
                } else {
                    let old = self.state.vmem.read_bytes(space, va, bytes)?;
                    self.state.vmem.write_bytes(
                        space,
                        va,
                        bytes,
                        atomic_apply(op, bits, old, src, aux),
                    )?;
                    old
                };
                if let Some(r) = vreg(ret.as_ref()) {
                    self.write_vgpr_bits(r, lane, bits, old)?;
                }
                self.log_access(offset_pc, space, va, bytes, true);
            }
        }
        Ok(())
    }

    /// MUBUF through a buffer descriptor: base, stride, `num_records` and the
    /// out-of-range mode (descriptor word 3 bits 29:28, OOB_SELECT):
    /// 0 index >= records or offset + size > stride, 1 index >= records,
    /// 2 records == 0, 3 (raw) index * stride + offset + size > records.
    /// The SGPR offset is not part of the range check.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_buffer(
        &mut self,
        name: &str,
        offset_pc: usize,
        data: Option<Operand>,
        addr: Operand,
        rsrc: Operand,
        soffset: Operand,
        imm_offset: u16,
        offen: bool,
        idxen: bool,
        glc: bool,
    ) -> Result<(), InterpError> {
        if name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
            return Ok(());
        }
        let access = name
            .strip_prefix("buffer_")
            .and_then(vmem_access)
            .ok_or_else(|| self.mem_unsupported(offset_pc, name))?;
        let Operand::Scalar { code, .. } = rsrc else {
            return Err(self.mem_unsupported(offset_pc, name));
        };
        let w: Vec<u32> = (0..4)
            .map(|i| Ok(self.state.read_sgpr(offset_register(code, i)?)))
            .collect::<Result<_, InterpError>>()?;
        let base = u64::from(w[0]) | u64::from(w[1] & 0xFFFF) << 32;
        let stride = u64::from(w[1] >> 16 & 0x3FFF);
        let records = u64::from(w[2]);
        let oob_select = w[3] >> 28 & 3;
        if w[1] >> 31 != 0 || w[3] >> 23 & 1 != 0 {
            return Err(self.mem_unsupported(
                offset_pc,
                format!("{name} with a swizzled or ADD_TID buffer"),
            ));
        }
        let s_off = u64::from(self.eval_scalar_operand_u32(&soffset)?);
        let Operand::Vector { reg: vaddr, .. } = addr else {
            return Err(self.mem_unsupported(offset_pc, name));
        };
        // Atomics return in their data VGPRs with glc; loads always do.
        let ret = match access {
            Access::Load { .. } => data,
            Access::Atomic(..) if glc => data,
            _ => None,
        };
        let lanes = self.state.wave_width.lane_count();
        for l in 0..lanes {
            if !self.state.lane_active(l) {
                continue;
            }
            let index = if idxen {
                u64::from(self.state.read_vgpr(vaddr, l)?)
            } else {
                0
            };
            let voff = if offen {
                u64::from(
                    self.state
                        .read_vgpr(offset_register(vaddr, u8::from(idxen))?, l)?,
                )
            } else {
                0
            };
            let offset = voff + u64::from(imm_offset);
            let oob = move |at: u64, size: usize| match oob_select {
                0 => index >= records || offset + at + size as u64 > stride,
                1 => index >= records,
                2 => records == 0,
                _ => index * stride + offset + at + size as u64 > records,
            };
            let va = base + s_off + offset + index * stride;
            self.vmem_lane(
                MemorySpace::BufferSrvUav,
                offset_pc,
                access,
                l,
                va,
                ret,
                data,
                &oob,
            )?;
        }
        Ok(())
    }

    pub(super) fn exec_smem(
        &mut self,
        name: &str,
        offset_pc: usize,
        data: Option<Operand>,
        base: Operand,
        imm_offset: i32,
        soffset: Operand,
    ) -> Result<(), InterpError> {
        if matches!(
            name,
            "s_dcache_inv"
                | "s_dcache_wb"
                | "s_gl1_inv"
                | "s_dcache_discard"
                | "s_dcache_discard_x2"
        ) {
            return Ok(());
        }
        let (buffer, dwords) = match name {
            "s_load_dword" => (false, 1),
            "s_load_dwordx2" => (false, 2),
            "s_load_dwordx4" => (false, 4),
            "s_load_dwordx8" => (false, 8),
            "s_load_dwordx16" => (false, 16),
            "s_buffer_load_dword" => (true, 1),
            "s_buffer_load_dwordx2" => (true, 2),
            "s_buffer_load_dwordx4" => (true, 4),
            "s_buffer_load_dwordx8" => (true, 8),
            "s_buffer_load_dwordx16" => (true, 16),
            _ => return Err(self.mem_unsupported(offset_pc, name)),
        };
        let Operand::Scalar {
            code: base_code, ..
        } = base
        else {
            return Err(self.mem_unsupported(offset_pc, name));
        };
        let base_addr = self.state.read_sgpr_u64(base_code) & 0x0000_FFFF_FFFF_FFFF;
        let offset =
            i64::from(imm_offset) + i64::from(self.eval_scalar_operand_u32(&soffset)? as i32);
        // s_buffer_load reads 0 past num_records (bytes, times the stride if any).
        let limit = if buffer {
            let w1 = self.state.read_sgpr(offset_register(base_code, 1)?);
            let records = u64::from(self.state.read_sgpr(offset_register(base_code, 2)?));
            let stride = u64::from(w1 >> 16 & 0x3FFF);
            Some(if stride == 0 {
                records
            } else {
                records * stride
            })
        } else {
            None
        };
        // The low two address bits are ignored.
        let addr = (base_addr as i64 + offset) as u64 & !3;
        let Some(Operand::Scalar { code, .. }) = data else {
            return Err(self.mem_unsupported(offset_pc, name));
        };
        for w in 0..dwords {
            let at = (offset as u64 & !3).wrapping_add(4 * w);
            let val = match limit {
                Some(limit) if at.saturating_add(4) > limit => 0,
                _ => self
                    .state
                    .vmem
                    .read_u32(MemorySpace::ConstantBuffer, addr.wrapping_add(4 * w))?,
            };
            self.state.write_sgpr(offset_register(code, w as u8)?, val);
        }
        self.log_access(
            offset_pc,
            MemorySpace::ConstantBuffer,
            addr,
            dwords as usize * 4,
            false,
        );
        Ok(())
    }
}

/// A sub-dword load into a VGPR holding `old`: extended to 32 bits, or with
/// `d16` into the low/high half (8-bit values first extended to 16).
fn narrow_load(v: u64, bytes: usize, signed: bool, d16: Option<bool>, old: u32) -> u32 {
    let bits = 8 * bytes as u32;
    let v = v as u32 & ((1u32 << bits) - 1);
    let ext = if signed && v >> (bits - 1) & 1 != 0 {
        v | u32::MAX << bits
    } else {
        v
    };
    match d16 {
        None => ext,
        Some(false) => old & 0xFFFF_0000 | ext & 0xFFFF,
        Some(true) => old & 0xFFFF | ext << 16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomics_follow_the_isa() {
        assert_eq!(atomic_apply(Atomic::Inc, 32, 5, 5, 0), 0);
        assert_eq!(atomic_apply(Atomic::Inc, 32, 4, 5, 0), 5);
        assert_eq!(atomic_apply(Atomic::Dec, 32, 0, 7, 0), 7);
        assert_eq!(atomic_apply(Atomic::Dec, 32, 9, 7, 0), 7);
        assert_eq!(atomic_apply(Atomic::Dec, 32, 3, 7, 0), 2);
        assert_eq!(
            atomic_apply(Atomic::MinS, 32, 0xFFFF_FFFF, 1, 0),
            0xFFFF_FFFF
        );
        assert_eq!(atomic_apply(Atomic::Csub, 32, 3, 5, 0), 0);
        assert_eq!(atomic_apply(Atomic::Rsub, 32, 3, 5, 0), 2);
        assert_eq!(atomic_apply(Atomic::Mskor, 32, 0xFF, 0x100, 0x0F), 0x1F0);
        assert_eq!(atomic_apply(Atomic::CmpSwap, 64, 7, 9, 7), 9);
        assert_eq!(atomic_apply(Atomic::CmpSwap, 64, 7, 9, 8), 7);
        let f = |x: f32| u64::from(x.to_bits());
        assert_eq!(
            atomic_apply(Atomic::MinF, 32, f(f32::NAN), f(2.0), 0),
            f(2.0)
        );
        assert_eq!(atomic_apply(Atomic::AddF, 32, f(1.5), f(2.0), 0), f(3.5));
    }

    #[test]
    fn names_map_to_accesses() {
        assert_eq!(ds_atomic("ds_min_rtn_f64"), Some((Atomic::MinF, 64)));
        assert_eq!(ds_atomic("ds_cmpst_b32"), Some((Atomic::CmpSwap, 32)));
        assert_eq!(ds_atomic("ds_wrxchg_rtn_b64"), Some((Atomic::Swap, 64)));
        assert_eq!(ds_atomic("ds_read_b32"), None);
        assert_eq!(
            vmem_access("atomic_umax_x2"),
            Some(Access::Atomic(Atomic::MaxU, 64))
        );
        assert_eq!(
            vmem_access("load_sbyte_d16_hi"),
            Some(Access::Load {
                bytes: 1,
                signed: true,
                d16: Some(true)
            })
        );
        assert_eq!(
            narrow_load(0x80, 1, true, Some(true), 0x1234_5678),
            0xFF80_5678
        );
        assert_eq!(narrow_load(0x8001, 2, true, None, 0), 0xFFFF_8001);
    }
}
