pub mod lift;
pub mod opt;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IrType {
    F32,
    F16,
    U32,
    I32,
    U64,
    Bool,
    Vec4F32,
    Unknown,
}

impl IrType {
    pub fn hlsl_name(&self) -> &'static str {
        match self {
            IrType::F32 => "float",
            IrType::F16 => "half",
            IrType::U32 => "uint",
            IrType::I32 => "int",
            IrType::U64 => "uint64_t",
            IrType::Bool => "bool",
            IrType::Vec4F32 => "float4",
            IrType::Unknown => "uint",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Uniformity {
    Uniform,
    Divergent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BitWidth {
    B1,
    B16,
    B32,
    B64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FpPrecision {
    IntegerOrMask,
    ExactIEEE,
    F16Half,
    ApproxTranscendental,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemorySpace {
    RootUserData,
    ConstantBuffer,
    BufferSrvUav,
    TypedImage,
    GlobalVirtualAddress,
    GroupSharedLds,
    ThreadScratch,
    AccelerationStructure,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValueMeta {
    pub ty: IrType,
    pub width: BitWidth,
    pub uniformity: Uniformity,
    pub precision: FpPrecision,
    pub reg_hint: String,
    pub def_block: usize,
    pub def_offset: Option<usize>,
    pub use_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ValueId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnOp {
    Neg,
    Abs,
    BitNot,
    LogNot,
    Sqrt,
    Rsqrt,
    Rcp,
    Sin,
    Cos,
    Exp2,
    Log2,
    Floor,
    Ceil,
    Trunc,
    Frac,
    Saturate,
    FToI,
    FToU,
    IToF,
    UToF,
    F16ToF32,
    F32ToF16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Ashr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone)]
pub enum IrExpr {
    Val(ValueId),
    Input {
        name: String,
        ty: IrType,
    },
    ConstF32(f32),
    ConstU32(u32),
    ConstI32(i32),
    Unary(UnOp, Box<IrExpr>),
    Binary(BinOp, Box<IrExpr>, Box<IrExpr>),
    Fma(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    Lerp(Box<IrExpr>, Box<IrExpr>, Box<IrExpr>),
    Select {
        cond: Box<IrExpr>,
        if_true: Box<IrExpr>,
        if_false: Box<IrExpr>,
    },
    LoadSpilledParam {
        user_data_idx: u32,
        slot_desc: String,
    },
    Intrinsic {
        name: String,
        args: Vec<IrExpr>,
    },
    UnsupportedOp {
        mnemonic: String,
        raw_words: Vec<u32>,
    },
}

#[derive(Debug, Clone)]
pub enum IrStmt {
    Phi {
        dst: ValueId,
        reg_hint: String,
        ty: IrType,
        incoming: Vec<(usize, ValueId)>,
    },
    Assign {
        dst: ValueId,
        reg_hint: String,
        ty: IrType,
        expr: IrExpr,
        exec_guarded: bool,
        source_offset: usize,
    },
    Effect {
        op: String,
        space: MemorySpace,
        is_write: bool,
        args: Vec<IrExpr>,
        comment: Option<String>,
        source_offset: usize,
    },
    BvhIntersect {
        dst_regs: String,
        is_64bit: bool,
        node_addr: IrExpr,
        ray_extent: IrExpr,
        origin_or_addrs: Vec<IrExpr>,
        source_offset: usize,
    },
    Export {
        target: String,
        values: Vec<IrExpr>,
        done: bool,
        source_offset: usize,
    },
    Barrier {
        kind: String,
        source_offset: usize,
    },
}

#[derive(Debug, Clone)]
pub struct IrBlock {
    pub id: usize,
    pub stmts: Vec<IrStmt>,
    pub term_cond: Option<IrExpr>,
    pub term_cond_raw: Option<String>,
    pub term_uniform: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryDependency {
    pub block_id: usize,
    pub from_offset: usize,
    pub to_offset: usize,
    pub space: MemorySpace,
    pub kind: String,
}

#[derive(Debug, Clone)]
pub struct IrProgram {
    pub blocks: Vec<IrBlock>,
    pub inputs: Vec<(String, IrType)>,
    pub value_count: u32,
    pub values: BTreeMap<u32, ValueMeta>,
    pub memory_deps: Vec<MemoryDependency>,
    pub live_in: HashMap<usize, HashMap<String, (ValueId, IrType)>>,
    pub live_out: HashMap<usize, HashMap<String, (ValueId, IrType)>>,
}

impl IrProgram {
    pub fn dump_text(&self) -> String {
        let mut s = String::new();
        let phi_cnt: usize = self
            .blocks
            .iter()
            .flat_map(|b| &b.stmts)
            .filter(|st| matches!(st, IrStmt::Phi { .. }))
            .count();
        let div_cnt = self
            .values
            .values()
            .filter(|m| m.uniformity == Uniformity::Divergent)
            .count();
        let _ = writeln!(
            s,
            "// ShaderLab Typed SSA IR ({} blocks, {} values [{} divergent], {} phi nodes, {} mem deps)",
            self.blocks.len(),
            self.value_count,
            div_cnt,
            phi_cnt,
            self.memory_deps.len()
        );
        for b in &self.blocks {
            let div_tag = if b.term_cond.is_some() || b.term_cond_raw.is_some() {
                if b.term_uniform {
                    " [uniform_br]"
                } else {
                    " [divergent_br]"
                }
            } else {
                ""
            };
            let _ = writeln!(s, "\nblock B{}{}:", b.id, div_tag);
            for st in &b.stmts {
                match st {
                    IrStmt::Phi {
                        dst,
                        reg_hint,
                        ty,
                        incoming,
                    } => {
                        let args: Vec<String> = incoming
                            .iter()
                            .map(|(pred, vid)| format!("[B{}: %{}]", pred, vid.0))
                            .collect();
                        let _ = writeln!(
                            s,
                            "  %{} : {} /* {reg_hint} */ = phi({})",
                            dst.0,
                            ty.hlsl_name(),
                            args.join(", ")
                        );
                    }
                    IrStmt::Assign {
                        dst,
                        reg_hint,
                        ty,
                        expr,
                        source_offset,
                        ..
                    } => {
                        let meta_tag = self
                            .values
                            .get(&dst.0)
                            .map(|m| format!("{:?}/{:?}/{:?}", m.width, m.uniformity, m.precision))
                            .unwrap_or_default();
                        let _ = writeln!(
                            s,
                            "  @{source_offset:#06x}  %{} : {} /* {reg_hint} {meta_tag} */ = {}",
                            dst.0,
                            ty.hlsl_name(),
                            fmt_ir_expr(expr)
                        );
                    }
                    IrStmt::Effect {
                        op,
                        space,
                        is_write,
                        args,
                        comment,
                        source_offset,
                    } => {
                        let a: Vec<String> = args.iter().map(fmt_ir_expr).collect();
                        let rw = if *is_write { "W" } else { "R" };
                        let note = comment.as_deref().unwrap_or("");
                        let _ = writeln!(
                            s,
                            "  @{source_offset:#06x}  mem[{space:?}:{rw}] {op}({})  // {note}",
                            a.join(", ")
                        );
                    }
                    IrStmt::BvhIntersect {
                        dst_regs,
                        is_64bit,
                        node_addr,
                        ray_extent,
                        origin_or_addrs,
                        source_offset,
                    } => {
                        let a: Vec<String> = origin_or_addrs.iter().map(fmt_ir_expr).collect();
                        let _ = writeln!(
                            s,
                            "  @{source_offset:#06x}  {dst_regs} = bvh{}_intersect_ray(node={}, tmax={}, [{}])",
                            if *is_64bit { "64" } else { "" },
                            fmt_ir_expr(node_addr),
                            fmt_ir_expr(ray_extent),
                            a.join(", ")
                        );
                    }
                    IrStmt::Export {
                        target,
                        values,
                        done,
                        source_offset,
                    } => {
                        let a: Vec<String> = values.iter().map(fmt_ir_expr).collect();
                        let tag = if *done { " [done]" } else { "" };
                        let _ = writeln!(
                            s,
                            "  @{source_offset:#06x}  export {target} = ({}){tag}",
                            a.join(", ")
                        );
                    }
                    IrStmt::Barrier {
                        kind,
                        source_offset,
                    } => {
                        let _ = writeln!(s, "  @{source_offset:#06x}  barrier({kind})");
                    }
                }
            }
            if let Some(ref c) = b.term_cond {
                let _ = writeln!(s, "  br_cond ({})", fmt_ir_expr(c));
            } else if let Some(ref raw) = b.term_cond_raw {
                let _ = writeln!(s, "  br_cond ({raw})");
            }
        }
        s
    }
}

pub fn fmt_ir_expr(e: &IrExpr) -> String {
    match e {
        IrExpr::Val(v) => format!("%{}", v.0),
        IrExpr::Input { name, .. } => name.clone(),
        IrExpr::ConstF32(f) => fmt_f32(*f),
        IrExpr::ConstU32(u) => {
            if *u <= 64 {
                format!("{u}u")
            } else {
                format!("{u:#x}u")
            }
        }
        IrExpr::ConstI32(i) => format!("{i}"),
        IrExpr::Unary(op, x) => {
            let xs = fmt_ir_expr(x);
            match op {
                UnOp::Neg => format!("-({xs})"),
                UnOp::Abs => format!("abs({xs})"),
                UnOp::BitNot => format!("~({xs})"),
                UnOp::LogNot => format!("!({xs})"),
                UnOp::Sqrt => format!("sqrt({xs})"),
                UnOp::Rsqrt => format!("rsqrt({xs})"),
                UnOp::Rcp => format!("rcp({xs})"),
                UnOp::Sin => format!("sin({xs})"),
                UnOp::Cos => format!("cos({xs})"),
                UnOp::Exp2 => format!("exp2({xs})"),
                UnOp::Log2 => format!("log2({xs})"),
                UnOp::Floor => format!("floor({xs})"),
                UnOp::Ceil => format!("ceil({xs})"),
                UnOp::Trunc => format!("trunc({xs})"),
                UnOp::Frac => format!("frac({xs})"),
                UnOp::Saturate => format!("saturate({xs})"),
                UnOp::FToI => format!("(int)({xs})"),
                UnOp::FToU => format!("(uint)({xs})"),
                UnOp::IToF | UnOp::UToF => format!("(float)({xs})"),
                UnOp::F16ToF32 => format!("f16tof32({xs})"),
                UnOp::F32ToF16 => format!("f32tof16({xs})"),
            }
        }
        IrExpr::Binary(op, a, b) => {
            let sa = fmt_ir_expr(a);
            let sb = fmt_ir_expr(b);
            match op {
                BinOp::Add => format!("({sa} + {sb})"),
                BinOp::Sub => format!("({sa} - {sb})"),
                BinOp::Mul => format!("({sa} * {sb})"),
                BinOp::Div => format!("({sa} / {sb})"),
                BinOp::Min => format!("min({sa}, {sb})"),
                BinOp::Max => format!("max({sa}, {sb})"),
                BinOp::BitAnd => format!("({sa} & {sb})"),
                BinOp::BitOr => format!("({sa} | {sb})"),
                BinOp::BitXor => format!("({sa} ^ {sb})"),
                BinOp::Shl => format!("({sa} << {sb})"),
                BinOp::Shr | BinOp::Ashr => format!("({sa} >> {sb})"),
                BinOp::Eq => format!("({sa} == {sb})"),
                BinOp::Ne => format!("({sa} != {sb})"),
                BinOp::Lt => format!("({sa} < {sb})"),
                BinOp::Le => format!("({sa} <= {sb})"),
                BinOp::Gt => format!("({sa} > {sb})"),
                BinOp::Ge => format!("({sa} >= {sb})"),
            }
        }
        IrExpr::Fma(a, b, c) => format!(
            "fma({}, {}, {})",
            fmt_ir_expr(a),
            fmt_ir_expr(b),
            fmt_ir_expr(c)
        ),
        IrExpr::Lerp(a, b, t) => format!(
            "lerp({}, {}, {})",
            fmt_ir_expr(a),
            fmt_ir_expr(b),
            fmt_ir_expr(t)
        ),
        IrExpr::Select {
            cond,
            if_true,
            if_false,
        } => format!(
            "({} ? {} : {})",
            fmt_ir_expr(cond),
            fmt_ir_expr(if_true),
            fmt_ir_expr(if_false)
        ),
        IrExpr::LoadSpilledParam {
            user_data_idx,
            slot_desc,
        } => format!("root_spilled[{user_data_idx} /* {slot_desc} */]"),
        IrExpr::Intrinsic { name, args } => {
            let a: Vec<String> = args.iter().map(fmt_ir_expr).collect();
            format!("{name}({})", a.join(", "))
        }
        IrExpr::UnsupportedOp {
            mnemonic,
            raw_words,
        } => {
            format!("UNSUPPORTED_{mnemonic}(/* words={} */)", raw_words.len())
        }
    }
}

pub fn fmt_f32(f: f32) -> String {
    if !f.is_finite() {
        return format!("asfloat({:#x}u)", f.to_bits());
    }
    if (f - f.round()).abs() < 1e-6 && f.abs() < 1e6 {
        format!("{:.1}", f)
    } else {
        let s = format!("{f:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned() + "f"
    }
}
