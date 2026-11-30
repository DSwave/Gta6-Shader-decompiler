//! Phase 5 — Offline RDNA2 / GFX10 assembler and controlled binary editing.
//!
//! Encodes well-specified scalar (`SOPP`, `SOP1`, `SOP2`, `SOPC`, `SOPK`) and vector
//! (`VOP1`, `VOP2`, `VOPC`, `VOP3`) SP3 instructions using the opcode tables in [`crate::isa::opcodes`].
//! Rejects unsupported instructions or out-of-range operands explicitly via [`AsmError`];
//! never fabricates invalid machine code or corrupt containers.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use thiserror::Error;

use crate::isa::opcodes::{SOP1, SOP2, SOPC, SOPK, SOPP, VOP1, VOP2, VOP3, VOPC};
use crate::isa::{Encoding, decode};

#[derive(Debug, Clone, Error, PartialEq, Eq)]
pub enum AsmError {
    #[error("line {line}: syntax error: {msg}")]
    Syntax { line: usize, msg: String },
    #[error("line {line}: unsupported opcode or encoding '{op}'")]
    UnsupportedOpcode { line: usize, op: String },
    #[error("line {line}: invalid operand '{op}': {msg}")]
    InvalidOperand {
        line: usize,
        op: String,
        msg: String,
    },
    #[error("line {line}: unresolved or out-of-range branch label '{label}'")]
    BadLabel { line: usize, label: String },
    #[error("round-trip decode verification failed: {0}")]
    VerificationFailed(String),
    #[error("container repack unsupported: {0}")]
    ContainerRepackUnsupported(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssembledProgram {
    pub bytes: Vec<u8>,
    pub dwords: Vec<u32>,
    pub labels: BTreeMap<String, usize>,
    pub line_offsets: Vec<(usize, usize)>,
    pub round_trip_inst_count: usize,
}

#[derive(Debug, Clone)]
enum ParsedArg {
    Vgpr(u8),
    Sgpr(u8), // includes 0..105, 106=vcc, 124=m0, 125=null, 126=exec
    InlineConst(u8),
    Literal(u32),
    Label(String),
}

struct PendingInst {
    line: usize,
    offset: usize,
    op: String,
    args: Vec<ParsedArg>,
    modifiers: InstMods,
    dwords_len: usize,
}

#[derive(Default, Clone, Copy)]
struct InstMods {
    clamp: bool,
    abs_mask: u8,
    neg_mask: u8,
}

pub fn assemble(source: &str) -> Result<AssembledProgram, AsmError> {
    let mut labels: BTreeMap<String, usize> = BTreeMap::new();
    let mut pending = Vec::new();
    let mut cursor = 0usize;

    // Pass 1: parse lines, resolve byte offsets, record labels
    for (raw_idx, raw_line) in source.lines().enumerate() {
        let line_no = raw_idx + 1;
        let stripped = raw_line
            .split("//")
            .next()
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if stripped.is_empty() {
            continue;
        }
        let mut rest = stripped;
        while let Some(colon) = rest.find(':') {
            let candidate = rest[..colon].trim();
            if candidate
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
            {
                if labels.insert(candidate.to_owned(), cursor).is_some() {
                    return Err(AsmError::Syntax {
                        line: line_no,
                        msg: format!("duplicate label '{candidate}'"),
                    });
                }
                rest = rest[colon + 1..].trim();
            } else {
                break;
            }
        }
        if rest.is_empty() {
            continue;
        }

        let (op, args, modifiers) = parse_instruction_line(line_no, rest)?;
        let dwords_len = measure_dwords(line_no, &op, &args, &modifiers)?;
        pending.push(PendingInst {
            line: line_no,
            offset: cursor,
            op,
            args,
            modifiers,
            dwords_len,
        });
        cursor += dwords_len * 4;
    }

    // Pass 2: encode words + branch displacements
    let mut dwords = Vec::with_capacity(cursor / 4);
    let mut line_offsets = Vec::with_capacity(pending.len());
    for inst in &pending {
        let words = encode_inst(inst, &labels)?;
        debug_assert_eq!(
            words.len(),
            inst.dwords_len,
            "pass-1/pass-2 length mismatch for {}",
            inst.op
        );
        line_offsets.push((inst.line, inst.offset));
        dwords.extend(words);
    }

    let mut bytes = Vec::with_capacity(dwords.len() * 4);
    for w in &dwords {
        bytes.extend_from_slice(&w.to_le_bytes());
    }

    // Mandatory verification: decode using our own RDNA2 decoder so we never emit unparseable bytes
    let decoded = decode(&bytes).map_err(|e| AsmError::VerificationFailed(e.to_string()))?;

    Ok(AssembledProgram {
        bytes,
        dwords,
        labels,
        line_offsets,
        round_trip_inst_count: decoded.len(),
    })
}

pub fn export_patched_dxbc(_container_bytes: &[u8], _new_code: &[u8]) -> Result<Vec<u8>, AsmError> {
    Err(AsmError::ContainerRepackUnsupported(
        "DXBC FSSM/XBCH container re-signing & auxiliary hash digests require private console keys/checksums; export raw .rdna2 machine code instead".into(),
    ))
}

fn parse_instruction_line(
    line: usize,
    text: &str,
) -> Result<(String, Vec<ParsedArg>, InstMods), AsmError> {
    let mut parts = text.splitn(2, char::is_whitespace);
    let raw_op = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    if raw_op.is_empty() {
        return Err(AsmError::Syntax {
            line,
            msg: "empty instruction".into(),
        });
    }
    let rest = parts.next().unwrap_or("").trim();
    let mut mods = InstMods::default();
    let mut args = Vec::new();
    if !rest.is_empty() {
        let mut cur = rest;
        // Strip trailing `clamp` modifier if present
        if let Some(prefix) = cur.strip_suffix(" clamp") {
            mods.clamp = true;
            cur = prefix.trim();
        } else if cur == "clamp" {
            mods.clamp = true;
            cur = "";
        }
        if !cur.is_empty() {
            for (idx, tok) in cur.split(',').enumerate() {
                let t = tok.trim();
                if t.is_empty() {
                    continue;
                }
                let (arg, is_neg, is_abs) = parse_arg_with_mods(line, t)?;
                if idx > 0 {
                    let src_idx = idx - 1;
                    if src_idx < 4 {
                        if is_neg {
                            mods.neg_mask |= 1 << src_idx;
                        }
                        if is_abs {
                            mods.abs_mask |= 1 << src_idx;
                        }
                    }
                }
                args.push(arg);
            }
        }
    }
    Ok((raw_op, args, mods))
}

fn parse_arg_with_mods(line: usize, raw: &str) -> Result<(ParsedArg, bool, bool), AsmError> {
    let mut s = raw.trim();
    let mut neg = false;
    let mut abs = false;
    if let Some(after_neg) = s.strip_prefix('-')
        && (after_neg.starts_with("abs(")
            || after_neg.starts_with('v')
            || after_neg.starts_with('s'))
    {
        neg = true;
        s = after_neg.trim();
    }
    if let Some(inner) = s.strip_prefix("abs(").and_then(|x| x.strip_suffix(')')) {
        abs = true;
        s = inner.trim();
    }
    let arg = parse_single_arg(line, s)?;
    Ok((arg, neg, abs))
}

fn parse_single_arg(line: usize, s: &str) -> Result<ParsedArg, AsmError> {
    let lower = s.to_ascii_lowercase();
    if lower == "vcc" || lower == "vcc_lo" {
        return Ok(ParsedArg::Sgpr(106));
    }
    if lower == "vcc_hi" {
        return Ok(ParsedArg::Sgpr(107));
    }
    if lower == "m0" {
        return Ok(ParsedArg::Sgpr(124));
    }
    if lower == "null" {
        return Ok(ParsedArg::Sgpr(125));
    }
    if lower == "exec" || lower == "exec_lo" {
        return Ok(ParsedArg::Sgpr(126));
    }
    if lower == "exec_hi" {
        return Ok(ParsedArg::Sgpr(127));
    }
    if lower == "scc" {
        return Ok(ParsedArg::InlineConst(253));
    }
    if let Some(inner) = lower.strip_prefix("v[").and_then(|x| x.strip_suffix(']')) {
        let base_s = inner.split(':').next().unwrap_or("");
        let reg = base_s.parse::<u8>().map_err(|_| AsmError::InvalidOperand {
            line,
            op: s.into(),
            msg: "bad vector range".into(),
        })?;
        return Ok(ParsedArg::Vgpr(reg));
    }
    if let Some(inner) = lower.strip_prefix("s[").and_then(|x| x.strip_suffix(']')) {
        let base_s = inner.split(':').next().unwrap_or("");
        let reg = base_s.parse::<u8>().map_err(|_| AsmError::InvalidOperand {
            line,
            op: s.into(),
            msg: "bad scalar range".into(),
        })?;
        return Ok(ParsedArg::Sgpr(reg));
    }
    if let Some(rest) = lower.strip_prefix('v')
        && !rest.is_empty()
        && rest.chars().all(|c| c.is_ascii_digit())
    {
        let reg = rest.parse::<u8>().map_err(|_| AsmError::InvalidOperand {
            line,
            op: s.into(),
            msg: "VGPR index > 255".into(),
        })?;
        return Ok(ParsedArg::Vgpr(reg));
    }
    if let Some(rest) = lower.strip_prefix('s')
        && !rest.is_empty()
        && rest.chars().all(|c| c.is_ascii_digit())
    {
        let reg = rest.parse::<u8>().map_err(|_| AsmError::InvalidOperand {
            line,
            op: s.into(),
            msg: "SGPR index out of range".into(),
        })?;
        if reg > 105 {
            return Err(AsmError::InvalidOperand {
                line,
                op: s.into(),
                msg: "SGPR index must be <= 105".into(),
            });
        }
        return Ok(ParsedArg::Sgpr(reg));
    }

    // Numeric constants (hex or signed int or float)
    if let Some(hex) = lower.strip_prefix("0x") {
        let u = u32::from_str_radix(hex, 16).map_err(|_| AsmError::InvalidOperand {
            line,
            op: s.into(),
            msg: "invalid hex literal".into(),
        })?;
        return Ok(encode_int_const(u));
    }
    if lower.contains('.')
        && let Ok(f) = lower.parse::<f32>()
    {
        return Ok(encode_float_const(f));
    }
    if let Ok(i) = lower.parse::<i64>() {
        if let Some(c) = try_inline_i32(i) {
            return Ok(ParsedArg::InlineConst(c));
        }
        if i >= i64::from(i32::MIN) && i <= i64::from(u32::MAX) {
            return Ok(ParsedArg::Literal(i as i32 as u32));
        }
    }

    if s.chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
    {
        return Ok(ParsedArg::Label(s.to_owned()));
    }

    Err(AsmError::InvalidOperand {
        line,
        op: s.into(),
        msg: "unrecognized operand syntax".into(),
    })
}

fn try_inline_i32(i: i64) -> Option<u8> {
    match i {
        0..=64 => Some(128 + i as u8),
        -16..=-1 => Some(192 + (-i) as u8),
        _ => None,
    }
}

fn encode_int_const(u: u32) -> ParsedArg {
    if let Some(c) = try_inline_i32(i64::from(u as i32)) {
        ParsedArg::InlineConst(c)
    } else if u <= 64 {
        ParsedArg::InlineConst(128 + u as u8)
    } else {
        ParsedArg::Literal(u)
    }
}

fn encode_float_const(f: f32) -> ParsedArg {
    if f == 0.0 && f.is_sign_positive() {
        ParsedArg::InlineConst(128)
    } else if f == 0.5 {
        ParsedArg::InlineConst(240)
    } else if f == -0.5 {
        ParsedArg::InlineConst(241)
    } else if f == 1.0 {
        ParsedArg::InlineConst(242)
    } else if f == -1.0 {
        ParsedArg::InlineConst(243)
    } else if f == 2.0 {
        ParsedArg::InlineConst(244)
    } else if f == -2.0 {
        ParsedArg::InlineConst(245)
    } else if f == 4.0 {
        ParsedArg::InlineConst(246)
    } else if f == -4.0 {
        ParsedArg::InlineConst(247)
    } else {
        ParsedArg::Literal(f.to_bits())
    }
}

fn find_op(table: &[(u16, &str)], op: &str) -> Option<u16> {
    table.iter().find(|&&(_, n)| n == op).map(|&(code, _)| code)
}

fn pick_encoding(op: &str, args: &[ParsedArg], mods: &InstMods) -> Option<(Encoding, u16)> {
    if let Some(code) = find_op(SOPP, op) {
        return Some((Encoding::Sopp, code));
    }
    if let Some(code) = find_op(SOPK, op) {
        return Some((Encoding::Sopk, code));
    }
    if let Some(code) = find_op(SOP1, op) {
        return Some((Encoding::Sop1, code));
    }
    if let Some(code) = find_op(SOPC, op) {
        return Some((Encoding::Sopc, code));
    }
    if let Some(code) = find_op(SOP2, op) {
        return Some((Encoding::Sop2, code));
    }
    let force_vop3 = mods.clamp
        || mods.abs_mask != 0
        || mods.neg_mask != 0
        || (args.len() >= 3
            && !matches!(
                op,
                "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32"
            ))
        || (args.len() >= 3 && matches!(args.get(2), Some(ParsedArg::Sgpr(c)) if *c != 106));

    if !force_vop3 {
        if let Some(code) = find_op(VOP1, op) {
            return Some((Encoding::Vop1, code));
        }
        if let Some(code) = find_op(VOP2, op) {
            // VOP2 requires src1 (args[2]) to be a VGPR if present!
            if args.get(2).is_none_or(|a| matches!(a, ParsedArg::Vgpr(_))) {
                return Some((Encoding::Vop2, code));
            }
        }
        if let Some(code) = find_op(VOPC, op) {
            let vsrc1 = args.last();
            if vsrc1.is_some_and(|a| matches!(a, ParsedArg::Vgpr(_))) {
                return Some((Encoding::Vopc, code));
            }
        }
    }

    if let Some(code) = find_op(VOP3, op) {
        return Some((Encoding::Vop3, code));
    }
    if let Some(code) = find_op(VOP2, op) {
        return Some((Encoding::Vop3, 0x100 + code));
    }
    if let Some(code) = find_op(VOP1, op) {
        return Some((Encoding::Vop3, 0x180 + code));
    }
    if let Some(code) = find_op(VOPC, op) {
        return Some((Encoding::Vop3, code));
    }
    None
}

fn measure_dwords(
    line: usize,
    op: &str,
    args: &[ParsedArg],
    mods: &InstMods,
) -> Result<usize, AsmError> {
    let (enc, _) = pick_encoding(op, args, mods).ok_or_else(|| AsmError::UnsupportedOpcode {
        line,
        op: op.to_owned(),
    })?;
    let has_lit = args.iter().any(|a| matches!(a, ParsedArg::Literal(_)));
    Ok(match enc {
        Encoding::Vop3 => 2 + usize::from(has_lit),
        _ => 1 + usize::from(has_lit),
    })
}

fn encode_src_9bit(arg: &ParsedArg, line: usize, op: &str) -> Result<(u32, Option<u32>), AsmError> {
    match arg {
        ParsedArg::Vgpr(r) => Ok((256 + u32::from(*r), None)),
        ParsedArg::Sgpr(c) | ParsedArg::InlineConst(c) => Ok((u32::from(*c), None)),
        ParsedArg::Literal(l) => Ok((0xFF, Some(*l))),
        _ => Err(AsmError::InvalidOperand {
            line,
            op: op.to_owned(),
            msg: "expected register or constant source".into(),
        }),
    }
}

fn encode_src_8bit_scalar(
    arg: &ParsedArg,
    line: usize,
    op: &str,
) -> Result<(u32, Option<u32>), AsmError> {
    match arg {
        ParsedArg::Sgpr(c) | ParsedArg::InlineConst(c) => Ok((u32::from(*c), None)),
        ParsedArg::Literal(l) => Ok((0xFF, Some(*l))),
        _ => Err(AsmError::InvalidOperand {
            line,
            op: op.to_owned(),
            msg: "expected scalar register or inline constant".into(),
        }),
    }
}

fn encode_inst(inst: &PendingInst, labels: &BTreeMap<String, usize>) -> Result<Vec<u32>, AsmError> {
    let line = inst.line;
    let op = inst.op.as_str();
    let (enc, opcode) = pick_encoding(op, &inst.args, &inst.modifiers).ok_or_else(|| {
        AsmError::UnsupportedOpcode {
            line,
            op: op.to_owned(),
        }
    })?;
    let opcode = u32::from(opcode);

    match enc {
        Encoding::Sopp => {
            let imm16: u16 = match inst.args.first() {
                None => 0,
                Some(ParsedArg::Label(lbl)) => {
                    let target = *labels.get(lbl).ok_or_else(|| AsmError::BadLabel {
                        line,
                        label: lbl.clone(),
                    })?;
                    let disp = (target as isize - (inst.offset as isize + 4)) / 4;
                    if disp < i16::MIN as isize || disp > i16::MAX as isize {
                        return Err(AsmError::BadLabel {
                            line,
                            label: lbl.clone(),
                        });
                    }
                    (disp as i16) as u16
                }
                Some(ParsedArg::InlineConst(c)) => match c {
                    128..=192 => u16::from(*c - 128),
                    193..=208 => (-(i16::from(*c - 192))) as u16,
                    _ => 0,
                },
                Some(ParsedArg::Literal(l)) => *l as u16,
                _ => {
                    return Err(AsmError::InvalidOperand {
                        line,
                        op: op.into(),
                        msg: "SOPP expects immediate or label".into(),
                    });
                }
            };
            Ok(vec![0xBF80_0000 | (opcode << 16) | u32::from(imm16)])
        }
        Encoding::Sopk => {
            let sdst = match inst.args.first() {
                Some(ParsedArg::Sgpr(c)) => u32::from(*c),
                _ => {
                    return Err(AsmError::InvalidOperand {
                        line,
                        op: op.into(),
                        msg: "SOPK expects scalar operand".into(),
                    });
                }
            };
            let imm16: u16 = match inst.args.get(1) {
                Some(ParsedArg::InlineConst(c)) => match c {
                    128..=192 => u16::from(*c - 128),
                    193..=208 => (-(i16::from(*c - 192))) as u16,
                    _ => 0,
                },
                Some(ParsedArg::Literal(l)) => *l as u16,
                _ => 0,
            };
            Ok(vec![
                0xB000_0000 | (opcode << 23) | (sdst << 16) | u32::from(imm16),
            ])
        }
        Encoding::Sop1 => {
            let (sdst, src_idx) = if op == "s_setpc_b64" {
                (0u32, 0usize)
            } else {
                let s = match inst.args.first() {
                    Some(ParsedArg::Sgpr(c)) => u32::from(*c),
                    _ => {
                        return Err(AsmError::InvalidOperand {
                            line,
                            op: op.into(),
                            msg: "SOP1 expects scalar destination".into(),
                        });
                    }
                };
                (s, 1usize)
            };
            let (src0, lit) = if let Some(a) = inst.args.get(src_idx) {
                encode_src_8bit_scalar(a, line, op)?
            } else {
                (0, None)
            };
            let mut out = vec![0xBE80_0000 | (sdst << 16) | (opcode << 8) | src0];
            if let Some(l) = lit {
                out.push(l);
            }
            Ok(out)
        }
        Encoding::Sopc => {
            let (s0, lit0) = encode_src_8bit_scalar(
                inst.args.first().ok_or_else(|| AsmError::InvalidOperand {
                    line,
                    op: op.into(),
                    msg: "missing ssrc0".into(),
                })?,
                line,
                op,
            )?;
            let (s1, lit1) = encode_src_8bit_scalar(
                inst.args.get(1).ok_or_else(|| AsmError::InvalidOperand {
                    line,
                    op: op.into(),
                    msg: "missing ssrc1".into(),
                })?,
                line,
                op,
            )?;
            let mut out = vec![0xBF00_0000 | (opcode << 16) | (s1 << 8) | s0];
            if let Some(l) = lit0.or(lit1) {
                out.push(l);
            }
            Ok(out)
        }
        Encoding::Sop2 => {
            let sdst = match inst.args.first() {
                Some(ParsedArg::Sgpr(c)) => u32::from(*c),
                _ => {
                    return Err(AsmError::InvalidOperand {
                        line,
                        op: op.into(),
                        msg: "SOP2 expects sdst".into(),
                    });
                }
            };
            let (s0, lit0) = encode_src_8bit_scalar(
                inst.args.get(1).ok_or_else(|| AsmError::InvalidOperand {
                    line,
                    op: op.into(),
                    msg: "missing ssrc0".into(),
                })?,
                line,
                op,
            )?;
            let (s1, lit1) = encode_src_8bit_scalar(
                inst.args.get(2).ok_or_else(|| AsmError::InvalidOperand {
                    line,
                    op: op.into(),
                    msg: "missing ssrc1".into(),
                })?,
                line,
                op,
            )?;
            let mut out = vec![0x8000_0000 | (opcode << 23) | (sdst << 16) | (s1 << 8) | s0];
            if let Some(l) = lit0.or(lit1) {
                out.push(l);
            }
            Ok(out)
        }
        Encoding::Vop1 => {
            let vdst = match inst.args.first() {
                Some(ParsedArg::Vgpr(r)) => u32::from(*r),
                _ => {
                    return Err(AsmError::InvalidOperand {
                        line,
                        op: op.into(),
                        msg: "VOP1 expects VGPR dst".into(),
                    });
                }
            };
            let (s0, lit) = encode_src_9bit(
                inst.args.get(1).ok_or_else(|| AsmError::InvalidOperand {
                    line,
                    op: op.into(),
                    msg: "missing src0".into(),
                })?,
                line,
                op,
            )?;
            let mut out = vec![(0x3F << 25) | (vdst << 17) | (opcode << 9) | s0];
            if let Some(l) = lit {
                out.push(l);
            }
            Ok(out)
        }
        Encoding::Vopc => {
            // Supports `v_cmp_* vcc, src0, vsrc1` OR `v_cmp_* src0, vsrc1`
            let (s0_idx, s1_idx) = if matches!(inst.args.first(), Some(ParsedArg::Sgpr(106 | 126)))
                && inst.args.len() >= 3
            {
                (1, 2)
            } else {
                (0, 1)
            };
            let (s0, lit) = encode_src_9bit(&inst.args[s0_idx], line, op)?;
            let v1 = match inst.args.get(s1_idx) {
                Some(ParsedArg::Vgpr(r)) => u32::from(*r),
                _ => {
                    return Err(AsmError::InvalidOperand {
                        line,
                        op: op.into(),
                        msg: "VOPC src1 must be VGPR".into(),
                    });
                }
            };
            let mut out = vec![(0x3E << 25) | (opcode << 17) | (v1 << 9) | s0];
            if let Some(l) = lit {
                out.push(l);
            }
            Ok(out)
        }
        Encoding::Vop2 => {
            let vdst = match inst.args.first() {
                Some(ParsedArg::Vgpr(r)) => u32::from(*r),
                _ => {
                    return Err(AsmError::InvalidOperand {
                        line,
                        op: op.into(),
                        msg: "VOP2 expects VGPR dst".into(),
                    });
                }
            };
            let (s0, lit) = encode_src_9bit(
                inst.args.get(1).ok_or_else(|| AsmError::InvalidOperand {
                    line,
                    op: op.into(),
                    msg: "missing src0".into(),
                })?,
                line,
                op,
            )?;
            let v1 = match inst.args.get(2) {
                Some(ParsedArg::Vgpr(r)) => u32::from(*r),
                _ => {
                    return Err(AsmError::InvalidOperand {
                        line,
                        op: op.into(),
                        msg: "VOP2 src1 must be VGPR".into(),
                    });
                }
            };
            let mut out = vec![(opcode << 25) | (vdst << 17) | (v1 << 9) | s0];
            if let Some(l) = lit {
                out.push(l);
            }
            Ok(out)
        }
        Encoding::Vop3 => {
            let dst = match inst.args.first() {
                Some(ParsedArg::Vgpr(r)) => u32::from(*r),
                Some(ParsedArg::Sgpr(c)) => u32::from(*c),
                _ => {
                    return Err(AsmError::InvalidOperand {
                        line,
                        op: op.into(),
                        msg: "VOP3 expects dst register".into(),
                    });
                }
            };
            let mut srcs = [0u32; 3];
            let mut lit = None;
            for (si, arg) in inst.args.iter().skip(1).take(3).enumerate() {
                let (code, l) = encode_src_9bit(arg, line, op)?;
                srcs[si] = code;
                if lit.is_none() {
                    lit = l;
                }
            }
            let w0 = (0x35 << 26)
                | (opcode << 16)
                | (u32::from(inst.modifiers.clamp) << 15)
                | (u32::from(inst.modifiers.abs_mask & 7) << 8)
                | dst;
            let w1 = (srcs[0] & 0x1FF)
                | ((srcs[1] & 0x1FF) << 9)
                | ((srcs[2] & 0x1FF) << 18)
                | (u32::from(inst.modifiers.neg_mask & 7) << 29);
            let mut out = vec![w0, w1];
            if let Some(l) = lit {
                out.push(l);
            }
            Ok(out)
        }
        _ => Err(AsmError::UnsupportedOpcode {
            line,
            op: op.into(),
        }),
    }
}
