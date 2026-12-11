use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::analysis::cfg::{ControlFlowGraph, EdgeKind};
use crate::ir::{BinOp, IrExpr, IrProgram, IrStmt, UnOp};

/// Five explicit, independent verification states.
/// Nothing is conflated: e.g. `decompiled == true` never implies `compiled` or `semantically_validated`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationStatus {
    pub decoded: bool,
    pub lifted: bool,
    pub decompiled: bool,
    pub compiled_dxil: Option<bool>,
    pub compiled_note: String,
    pub semantically_validated: Option<bool>,
    pub validation_note: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SimValue {
    F32(f32),
    U32(u32),
    I32(i32),
    Bool(bool),
}

impl SimValue {
    pub fn as_f32(self) -> f32 {
        match self {
            SimValue::F32(f) => f,
            SimValue::U32(u) => f32::from_bits(u),
            SimValue::I32(i) => f32::from_bits(i as u32),
            SimValue::Bool(b) => {
                if b {
                    1.0
                } else {
                    0.0
                }
            }
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            SimValue::F32(f) => f.to_bits(),
            SimValue::U32(u) => u,
            SimValue::I32(i) => i as u32,
            SimValue::Bool(b) => u32::from(b),
        }
    }

    pub fn as_i32(self) -> i32 {
        self.as_u32() as i32
    }

    pub fn as_bool(self) -> bool {
        match self {
            SimValue::Bool(b) => b,
            SimValue::U32(u) => u != 0,
            SimValue::I32(i) => i != 0,
            SimValue::F32(f) => f != 0.0,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SimState {
    pub inputs: HashMap<String, SimValue>,
    pub ssa: HashMap<u32, SimValue>,
    pub exports: Vec<(String, Vec<SimValue>)>,
    pub steps: usize,
}

/// Evaluates `ir` across lane `lane_id` under `exec_mask` (up to `max_steps` basic block hops)
/// as a reference semantic interpreter for IR-level differential testing.
pub fn eval_ir_lane(
    ir: &IrProgram,
    cfg: &ControlFlowGraph,
    inputs: HashMap<String, SimValue>,
    wave_lanes: u32,
    lane_id: u32,
    exec_mask: u64,
    max_steps: usize,
) -> Result<SimState, String> {
    let lane_active = if lane_id < wave_lanes {
        ((exec_mask >> lane_id) & 1) != 0
    } else {
        false
    };
    let mut state = SimState {
        inputs,
        ..Default::default()
    };
    if ir.blocks.is_empty() || cfg.blocks.is_empty() {
        return Ok(state);
    }

    let mut cur = 0usize;
    let mut prev_bid = 0usize;

    while state.steps < max_steps {
        state.steps += 1;
        let blk = &ir.blocks[cur];

        for st in &blk.stmts {
            match st {
                IrStmt::Phi { dst, incoming, .. } => {
                    if let Some(&(_, src_id)) = incoming.iter().find(|&&(p, _)| p == prev_bid)
                        && let Some(&v) = state.ssa.get(&src_id.0)
                    {
                        state.ssa.insert(dst.0, v);
                    }
                }
                IrStmt::Assign {
                    dst,
                    expr,
                    exec_guarded,
                    ..
                } => {
                    if *exec_guarded && !lane_active {
                        continue;
                    }
                    let val = eval_expr(expr, &state)?;
                    state.ssa.insert(dst.0, val);
                }
                IrStmt::Export { target, values, .. } => {
                    if lane_active {
                        let ev = values
                            .iter()
                            .map(|v| eval_expr(v, &state))
                            .collect::<Result<Vec<_>, _>>()?;
                        state.exports.push((target.clone(), ev));
                    }
                }
                IrStmt::Effect { op, .. } if op.starts_with("UNSUPPORTED") => {
                    return Err(format!("cannot interpret unsupported op: {op}"));
                }
                _ => {}
            }
        }

        if cfg.blocks[cur].ends_with_endpgm || cfg.blocks[cur].succs.is_empty() {
            break;
        }
        let succs = &cfg.blocks[cur].succs;
        prev_bid = cur;
        if succs.len() == 1 {
            cur = succs[0].to;
        } else if let Some(ref cond) = blk.term_cond {
            let take = eval_expr(cond, &state)?.as_bool();
            let target_kind = if take {
                EdgeKind::CondTaken
            } else {
                EdgeKind::CondNotTaken
            };
            if let Some(edge) = succs.iter().find(|e| e.kind == target_kind) {
                cur = edge.to;
            } else {
                break;
            }
        } else {
            return Err(format!(
                "block B{cur} has symbolic non-interpretable branch condition"
            ));
        }
    }

    if state.steps >= max_steps {
        return Err("interpreter hit max_steps guard (infinite loop)".into());
    }
    Ok(state)
}

fn eval_expr(e: &IrExpr, state: &SimState) -> Result<SimValue, String> {
    match e {
        IrExpr::Val(id) => state
            .ssa
            .get(&id.0)
            .copied()
            .ok_or_else(|| format!("undefined SSA value %{}", id.0)),
        IrExpr::Input { name, .. } => state
            .inputs
            .get(name)
            .copied()
            .ok_or_else(|| format!("missing simulation input '{name}'")),
        IrExpr::ConstF32(f) => Ok(SimValue::F32(*f)),
        IrExpr::ConstU32(u) => Ok(SimValue::U32(*u)),
        IrExpr::ConstI32(i) => Ok(SimValue::I32(*i)),
        IrExpr::UnsupportedOp { mnemonic, .. } => Err(format!(
            "unsupported instruction '{mnemonic}' has no IR semantics"
        )),
        IrExpr::Unary(op, x) => {
            let v = eval_expr(x, state)?;
            Ok(match op {
                UnOp::Neg => SimValue::F32(-v.as_f32()),
                UnOp::Abs => SimValue::F32(v.as_f32().abs()),
                UnOp::BitNot => SimValue::U32(!v.as_u32()),
                UnOp::LogNot => SimValue::Bool(!v.as_bool()),
                UnOp::Sqrt => SimValue::F32(v.as_f32().sqrt()),
                UnOp::Rsqrt => SimValue::F32(1.0 / v.as_f32().sqrt()),
                UnOp::Rcp => SimValue::F32(1.0 / v.as_f32()),
                UnOp::Sin => SimValue::F32(v.as_f32().sin()),
                UnOp::Cos => SimValue::F32(v.as_f32().cos()),
                UnOp::Exp2 => SimValue::F32(v.as_f32().exp2()),
                UnOp::Log2 => SimValue::F32(v.as_f32().log2()),
                UnOp::Floor => SimValue::F32(v.as_f32().floor()),
                UnOp::Ceil => SimValue::F32(v.as_f32().ceil()),
                UnOp::Trunc => SimValue::F32(v.as_f32().trunc()),
                UnOp::Frac => {
                    // GPU frac: below 1.0 for tiny negatives, NaN for NaN and infinities.
                    let x = v.as_f32();
                    let r = x - x.floor();
                    SimValue::F32(if r.is_nan() {
                        r
                    } else {
                        r.min(f32::from_bits(0x3F7F_FFFF))
                    })
                }
                UnOp::Saturate => {
                    let f = v.as_f32();
                    // HLSL/DXIL saturate(NaN) == 0.0
                    SimValue::F32(if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) })
                }
                UnOp::FToI => SimValue::I32(v.as_f32() as i32),
                UnOp::FToU => SimValue::U32(v.as_f32() as u32),
                UnOp::IToF => SimValue::F32(v.as_i32() as f32),
                UnOp::UToF => SimValue::F32(v.as_u32() as f32),
                UnOp::F16ToF32 => SimValue::F32(crate::interp::f16_to_f32(v.as_u32() as u16)),
                UnOp::F32ToF16 => {
                    SimValue::U32(u32::from(crate::interp::f32_to_f16(v.as_f32(), false)))
                }
                UnOp::AsInt => SimValue::I32(v.as_u32() as i32),
                UnOp::AsUint => SimValue::U32(v.as_u32()),
                UnOp::AsFloat => SimValue::F32(f32::from_bits(v.as_u32())),
            })
        }
        IrExpr::Binary(op, a, b) => {
            let va = eval_expr(a, state)?;
            let vb = eval_expr(b, state)?;
            let prefer_float = matches!(va, SimValue::F32(_)) || matches!(vb, SimValue::F32(_));
            // Integer compares and min/max are signed when an operand is.
            let signed = matches!(va, SimValue::I32(_)) || matches!(vb, SimValue::I32(_));
            Ok(match op {
                BinOp::Add if prefer_float => SimValue::F32(va.as_f32() + vb.as_f32()),
                BinOp::Add => SimValue::U32(va.as_u32().wrapping_add(vb.as_u32())),
                BinOp::Sub if prefer_float => SimValue::F32(va.as_f32() - vb.as_f32()),
                BinOp::Sub => SimValue::U32(va.as_u32().wrapping_sub(vb.as_u32())),
                BinOp::Mul if prefer_float => SimValue::F32(va.as_f32() * vb.as_f32()),
                BinOp::Mul => SimValue::U32(va.as_u32().wrapping_mul(vb.as_u32())),
                BinOp::Div if prefer_float => SimValue::F32(va.as_f32() / vb.as_f32()),
                BinOp::Div => {
                    SimValue::U32(va.as_u32().checked_div(vb.as_u32()).unwrap_or(u32::MAX))
                }
                BinOp::Min if prefer_float => SimValue::F32(ieee_min(va.as_f32(), vb.as_f32())),
                BinOp::Min if signed => SimValue::I32(va.as_i32().min(vb.as_i32())),
                BinOp::Min => SimValue::U32(va.as_u32().min(vb.as_u32())),
                BinOp::Max if prefer_float => SimValue::F32(ieee_max(va.as_f32(), vb.as_f32())),
                BinOp::Max if signed => SimValue::I32(va.as_i32().max(vb.as_i32())),
                BinOp::Max => SimValue::U32(va.as_u32().max(vb.as_u32())),
                BinOp::BitAnd => SimValue::U32(va.as_u32() & vb.as_u32()),
                BinOp::BitOr => SimValue::U32(va.as_u32() | vb.as_u32()),
                BinOp::BitXor => SimValue::U32(va.as_u32() ^ vb.as_u32()),
                BinOp::Shl => SimValue::U32(va.as_u32().wrapping_shl(vb.as_u32())),
                BinOp::Shr => SimValue::U32(va.as_u32().wrapping_shr(vb.as_u32())),
                BinOp::Ashr => SimValue::I32(va.as_i32().wrapping_shr(vb.as_u32())),
                BinOp::Eq if prefer_float => SimValue::Bool(va.as_f32() == vb.as_f32()),
                BinOp::Eq => SimValue::Bool(va.as_u32() == vb.as_u32()),
                BinOp::Ne if prefer_float => SimValue::Bool(va.as_f32() != vb.as_f32()),
                BinOp::Ne => SimValue::Bool(va.as_u32() != vb.as_u32()),
                BinOp::Lt if prefer_float => SimValue::Bool(va.as_f32() < vb.as_f32()),
                BinOp::Lt if signed => SimValue::Bool(va.as_i32() < vb.as_i32()),
                BinOp::Lt => SimValue::Bool(va.as_u32() < vb.as_u32()),
                BinOp::Le if prefer_float => SimValue::Bool(va.as_f32() <= vb.as_f32()),
                BinOp::Le if signed => SimValue::Bool(va.as_i32() <= vb.as_i32()),
                BinOp::Le => SimValue::Bool(va.as_u32() <= vb.as_u32()),
                BinOp::Gt if prefer_float => SimValue::Bool(va.as_f32() > vb.as_f32()),
                BinOp::Gt if signed => SimValue::Bool(va.as_i32() > vb.as_i32()),
                BinOp::Gt => SimValue::Bool(va.as_u32() > vb.as_u32()),
                BinOp::Ge if prefer_float => SimValue::Bool(va.as_f32() >= vb.as_f32()),
                BinOp::Ge if signed => SimValue::Bool(va.as_i32() >= vb.as_i32()),
                BinOp::Ge => SimValue::Bool(va.as_u32() >= vb.as_u32()),
            })
        }
        IrExpr::Fma(a, b, c) => {
            let va = eval_expr(a, state)?.as_f32();
            let vb = eval_expr(b, state)?.as_f32();
            let vc = eval_expr(c, state)?.as_f32();
            Ok(SimValue::F32(va.mul_add(vb, vc)))
        }
        IrExpr::Lerp(a, b, t) => {
            let va = eval_expr(a, state)?.as_f32();
            let vb = eval_expr(b, state)?.as_f32();
            let vt = eval_expr(t, state)?.as_f32();
            Ok(SimValue::F32(va + (vb - va) * vt))
        }
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => {
            if eval_expr(cond, state)?.as_bool() {
                eval_expr(if_true, state)
            } else {
                eval_expr(if_false, state)
            }
        }
        IrExpr::LoadSpilledParam { user_data_idx, .. } => state
            .inputs
            .get(&format!("root_spilled[{user_data_idx}]"))
            .copied()
            .ok_or_else(|| format!("missing spilled param root_spilled[{user_data_idx}]")),
        IrExpr::Intrinsic { name, .. } => Err(format!(
            "memory/hardware intrinsic '{name}' not mocked in pure arithmetic evaluator"
        )),
    }
}

/// IEEE 754-2008 minNum / AMD RDNA v_min_f32 semantics: returns the non-NaN operand if one is NaN.
fn ieee_min(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == b {
        // -0 is below +0.
        f32::from_bits(a.to_bits() | b.to_bits())
    } else {
        a.min(b)
    }
}

fn ieee_max(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == b {
        // +0 is above -0.
        f32::from_bits(a.to_bits() & b.to_bits())
    } else {
        a.max(b)
    }
}
